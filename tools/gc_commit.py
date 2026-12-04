#!/usr/bin/env python3
"""Write a miner's GPU capacity on chain for Green Compute (Bittensor subnet
110), and read it back.

Each GPU provider has its own miner hotkey on the subnet. That hotkey states
on chain how many GPUs it has, in the chain's Commitments pallet. The subnet
owner's validator audits what is stated against what the machines connected
to the network report (signed by their hotkey) and the contracts on file, and
publishes the result; anyone can read both. See greencompute-audit for what
can and cannot be checked from outside.

This tool is run by whoever holds the miner hotkey: the provider, or the
subnet owner for a provider it runs. Green Compute's servers never hold these
keys, and this file sends nothing anywhere but to the chain endpoint you give
it. It needs only `substrate-interface` (pip install substrate-interface).

The commitment is one line of text, at most 128 bytes:

    gc1;od=<model>:<n>[,<model>:<n>...];ct=<model>:<n>[,...]

    od = GPUs on demand (machines connected to the network)
    ct = GPUs under private contract
    a model is lowercase letters and digits ("RTX 4090" is rtx4090);
    a count is 1 to 99999. A hotkey has one commitment: a new one replaces it.

Usage:

    # 1. See the line before anything is signed
    python gc_commit.py build --on-demand rtx4090:16,rtx5090:8 --contract h100:20

    # 2. Write it (asks before it signs; the hotkey must be registered on the subnet)
    python gc_commit.py commit --netuid 110 --wallet-name mywallet --hotkey miner1 \\
        --on-demand rtx4090:16,rtx5090:8 --contract h100:20

    # 3. Read what a hotkey has on chain
    python gc_commit.py show --netuid 110 --hotkey-address 5F...

`commit --dry-run` does everything but send the transaction. `--yes` skips
the question (for scripts). The wallet is the usual Bittensor one:
<wallet-path>/<wallet-name>/hotkeys/<hotkey>, default ~/.bittensor/wallets.
Only the hotkey file is read; the coldkey is never needed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_ENDPOINT = "wss://entrypoint-finney.opentensor.ai:443"
DEFAULT_WALLET_PATH = "~/.bittensor/wallets"

# ------------------------------- the format -------------------------------
# Kept in step, byte for byte, with the validator's and the auditor's reading
# of it (greencompute-audit/audit/commitments.py).

MAX_BYTES = 128
CAPACITY_PREFIX = "gc1;"
AUDIT_PREFIX = "gca1;"
SECTIONS = ("od", "ct")

_MODEL = re.compile(r"[a-z0-9]{2,16}")
_COUNT = re.compile(r"[1-9][0-9]{0,4}")
_KEY = re.compile(r"[a-z0-9_]+")


class CommitmentError(ValueError):
    """A capacity commitment that breaks the format; the message says how."""


def model_key(name: str) -> str:
    """A GPU model as it is written on chain: "RTX 4090" -> "rtx4090"."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _check_section(name: str, counts: dict) -> dict:
    out = {}
    for model, n in counts.items():
        if not isinstance(model, str) or not _MODEL.fullmatch(model):
            raise CommitmentError(f"{name}: model {model!r} must be 2 to 16 lowercase letters or digits")
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 99999:
            raise CommitmentError(f"{name}: {model} needs a whole number of GPUs from 1 to 99999, not {n!r}")
        out[model] = n
    return out


def encode_capacity(od: dict | None = None, ct: dict | None = None) -> str:
    """The commitment for these GPUs: {"rtx4090": 16} on demand and
    {"h100": 20} under contract give "gc1;od=rtx4090:16;ct=h100:20"."""
    sections = {"od": _check_section("od", od or {}), "ct": _check_section("ct", ct or {})}
    if not sections["od"] and not sections["ct"]:
        raise CommitmentError("nothing to commit: give on-demand or contract GPUs")
    parts = ["gc1"]
    for name in SECTIONS:
        if sections[name]:
            parts.append(f"{name}=" + ",".join(f"{m}:{n}" for m, n in sorted(sections[name].items())))
    text = ";".join(parts)
    if len(text.encode("ascii")) > MAX_BYTES:
        raise CommitmentError(f"{len(text)} bytes: a commitment holds at most {MAX_BYTES}")
    return text


def _parse_section(name: str, value: str) -> dict:
    if not value:
        raise CommitmentError(f"{name}= is empty")
    out = {}
    previous = ""
    for item in value.split(","):
        model, sep, count = item.partition(":")
        if not sep or not _MODEL.fullmatch(model) or not _COUNT.fullmatch(count):
            raise CommitmentError(f"{name}: {item!r} is not <model>:<count>")
        if model <= previous:
            raise CommitmentError(f"{name}: models must be in alphabetical order, each once ({model!r})")
        previous = model
        out[model] = int(count)
    return out


def parse_capacity_strict(text) -> dict | None:
    """The capacity a commitment states: {"version": 1, "od": {...},
    "ct": {...}}. None when the text is not a capacity commitment at all
    (it does not start with "gc1;"); CommitmentError when it starts like one
    and breaks the format."""
    if isinstance(text, (bytes, bytearray)):
        try:
            text = bytes(text).decode("ascii")
        except UnicodeDecodeError:
            return None
    if not isinstance(text, str) or not text.startswith(CAPACITY_PREFIX):
        return None
    if not text.isascii():
        raise CommitmentError("not ASCII")
    if len(text) > MAX_BYTES:
        raise CommitmentError(f"{len(text)} bytes: a commitment holds at most {MAX_BYTES}")
    out = {"version": 1, "od": {}, "ct": {}}
    # 0: nothing yet, 1: od seen, 2: ct seen, 3: in the sections we ignore.
    stage = 0
    for token in text.split(";")[1:]:
        key, sep, value = token.partition("=")
        if not sep or not _KEY.fullmatch(key):
            raise CommitmentError(f"{token!r} is not <key>=<value>")
        if key == "od":
            if stage != 0:
                raise CommitmentError("od= comes first, once")
            out["od"], stage = _parse_section("od", value), 1
        elif key == "ct":
            if stage > 1:
                raise CommitmentError("ct= comes once, straight after od=")
            out["ct"], stage = _parse_section("ct", value), 2
        else:
            if stage == 0:
                raise CommitmentError("a commitment starts with od= or ct=")
            stage = 3
    if not out["od"] and not out["ct"]:
        raise CommitmentError("neither od= nor ct=")
    return out


def parse_capacity(text) -> dict | None:
    """As parse_capacity_strict, with None for a commitment that breaks the
    format too: it then states no capacity."""
    try:
        return parse_capacity_strict(text)
    except CommitmentError:
        return None


# ------------------------------ command line ------------------------------


def parse_gpus(value: str | None, name: str) -> dict:
    """"rtx4090:16,RTX 5090:8" from the command line -> {"rtx4090": 16,
    "rtx5090": 8}. Models may be written as people write them; order doesn't
    matter here (the commitment sorts them)."""
    out: dict = {}
    for item in (value or "").split(","):
        item = item.strip()
        if not item:
            continue
        model, sep, count = item.rpartition(":")
        key = model_key(model)
        if not sep or not key:
            raise CommitmentError(f"{name}: {item!r} is not <model>:<count>, for example rtx4090:16")
        if not _COUNT.fullmatch(count.strip()):
            raise CommitmentError(f"{name}: {item!r} needs a whole number of GPUs from 1 to 99999")
        if key in out:
            raise CommitmentError(f"{name}: {key} is given twice")
        out[key] = int(count)
    return out


def _field_bytes(value) -> bytes | None:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, str):
        if value.startswith("0x"):
            try:
                return bytes.fromhex(value[2:])
            except ValueError:
                return None
        return value.encode("utf-8")
    if isinstance(value, (list, tuple)) and all(isinstance(b, int) and 0 <= b < 256 for b in value):
        return bytes(value)
    return None


def _walk_fields(node, out: list) -> None:
    if isinstance(node, dict):
        for tag, value in node.items():
            if str(tag) == "None":
                continue
            raw = _field_bytes(value)
            if raw is not None:
                out.append(raw)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _walk_fields(item, out)


def decode_commitment(value) -> dict | None:
    """A `Commitments.CommitmentOf` value as substrate-interface gives it:
    {"block": the block it was written at, "fields": [bytes, ...]}. None
    when there is no commitment."""
    value = getattr(value, "value", value)
    if not isinstance(value, dict):
        return None
    info = value.get("info") if isinstance(value.get("info"), dict) else value
    fields: list = []
    _walk_fields(info.get("fields"), fields)
    return {"block": value.get("block"), "fields": fields}


def describe_field(raw: bytes) -> str:
    """One field of a commitment, in words."""
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        text = None
    if text is not None and text.startswith(CAPACITY_PREFIX):
        try:
            stated = parse_capacity_strict(text)
        except CommitmentError as exc:
            return f"capacity commitment that breaks the format ({exc}): {text}"
        parts = []
        for name, label in (("od", "on demand"), ("ct", "under contract")):
            if stated[name]:
                parts.append(f"{label}: " + ", ".join(f"{n} x {m}" for m, n in stated[name].items()))
        return f"capacity commitment: {text}\n      " + "; ".join(parts)
    if text is not None and text.startswith(AUDIT_PREFIX):
        return f"validator's capacity audit result: {text}"
    if len(raw) == 32:
        return f"32-byte hash: {raw.hex()}"
    if text is not None and text.isprintable():
        return f"text ({len(raw)} bytes): {text}"
    return f"{len(raw)} bytes: 0x{raw.hex()}"


def load_hotkey(wallet_path: str, wallet_name: str, hotkey: str):
    """The hotkey's keypair from its Bittensor wallet file. Only the hotkey
    file is opened."""
    from substrateinterface import Keypair

    path = Path(wallet_path).expanduser() / wallet_name / "hotkeys" / hotkey
    if not path.is_file():
        raise SystemExit(f"No hotkey file at {path}. Check --wallet-path, --wallet-name and --hotkey.")
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
    except ValueError:
        raise SystemExit(
            f"{path} is not a plain hotkey file. It looks encrypted (password-protected). This tool does not ask "
            "for passwords: commit from a machine where the hotkey file is unencrypted, as Bittensor creates "
            "hotkeys by default."
        ) from None
    seed = data.get("secretSeed") or data.get("privateKey") or data.get("seed") or data.get("private_key")
    if not seed:
        raise SystemExit(f"{path} has no secretSeed: it is not a Bittensor hotkey file.")
    if isinstance(seed, str) and seed.startswith("0x"):
        seed = seed[2:]
    keypair = Keypair.create_from_seed(seed)
    stated = data.get("ss58Address")
    if stated and stated != keypair.ss58_address:
        raise SystemExit(f"{path}: the key in the file does not match the address it states ({stated}).")
    return keypair


def connect(endpoint: str):
    from substrateinterface import SubstrateInterface

    return SubstrateInterface(url=endpoint, ss58_format=42, type_registry_preset="substrate-node-template")


def compose(substrate, netuid: int, text: str):
    """The set_commitment call for one line of text: one Raw field, its tag
    the text's exact length."""
    raw = text.encode("ascii")
    return substrate.compose_call(
        call_module="Commitments",
        call_function="set_commitment",
        call_params={"netuid": netuid, "info": {"fields": [[{f"Raw{len(raw)}": "0x" + raw.hex()}]]}},
    )


def cmd_build(args) -> int:
    text = encode_capacity(parse_gpus(args.on_demand, "--on-demand"), parse_gpus(args.contract, "--contract"))
    print(text)
    print(f"{len(text)} of {MAX_BYTES} bytes", file=sys.stderr)
    return 0


def cmd_show(args) -> int:
    substrate = connect(args.endpoint)
    try:
        block_hash = substrate.get_block_hash(args.block) if args.block is not None else substrate.get_chain_head()
        if not block_hash:
            raise SystemExit(f"The endpoint has no block {args.block} (an old block needs an archive endpoint).")
        result = substrate.query("Commitments", "CommitmentOf", [args.netuid, args.hotkey_address],
                                 block_hash=block_hash)
        uid = substrate.query("SubtensorModule", "Uids", [args.netuid, args.hotkey_address], block_hash=block_hash)
    finally:
        substrate.close()
    uid = getattr(uid, "value", uid)
    print(f"hotkey  {args.hotkey_address}")
    print(f"netuid  {args.netuid}" + (f" (uid {uid})" if uid is not None else " (not registered on this subnet)"))
    commitment = decode_commitment(result)
    if commitment is None or not commitment["fields"]:
        print("no commitment on chain")
        return 0
    print(f"written at block {commitment['block']}")
    for index, raw in enumerate(commitment["fields"], 1):
        print(f"  {index}. {describe_field(raw)}")
    return 0


def cmd_commit(args) -> int:
    text = encode_capacity(parse_gpus(args.on_demand, "--on-demand"), parse_gpus(args.contract, "--contract"))
    keypair = load_hotkey(args.wallet_path, args.wallet_name, args.hotkey)
    print(f"hotkey    {keypair.ss58_address}  ({args.wallet_name}/{args.hotkey})")
    print(f"netuid    {args.netuid}")
    print(f"endpoint  {args.endpoint}")
    print(f"commit    {text}  ({len(text)} of {MAX_BYTES} bytes)")
    print(f"          {describe_field(text.encode('ascii')).splitlines()[-1].strip()}")
    substrate = connect(args.endpoint)
    try:
        uid = substrate.query("SubtensorModule", "Uids", [args.netuid, keypair.ss58_address])
        uid = getattr(uid, "value", uid)
        if uid is None:
            raise SystemExit(
                f"This hotkey is not registered on netuid {args.netuid}, and the chain only takes commitments from "
                f"registered hotkeys. Register it first (btcli subnet register --netuid {args.netuid}).")
        print(f"uid       {uid}")
        current = decode_commitment(substrate.query("Commitments", "CommitmentOf", [args.netuid, keypair.ss58_address]))
        if current and current["fields"]:
            print(f"replaces  what it wrote at block {current['block']}:")
            for raw in current["fields"]:
                print(f"            {describe_field(raw).splitlines()[0]}")
        call = compose(substrate, args.netuid, text)
        if args.dry_run:
            print("dry run: nothing was signed or sent")
            return 0
        if not args.yes:
            answer = input("Write this on chain, signed by the hotkey above? Type yes: ").strip().lower()
            if answer != "yes":
                print("nothing was sent")
                return 1
        extrinsic = substrate.create_signed_extrinsic(call=call, keypair=keypair)
        receipt = substrate.submit_extrinsic(extrinsic, wait_for_inclusion=True)
        if getattr(receipt, "is_success", True) is False:
            raise SystemExit(f"The chain refused it: {getattr(receipt, 'error_message', None)}")
        block_hash = getattr(receipt, "block_hash", None)
        number = substrate.get_block_number(block_hash) if block_hash else None
        print(f"written   block {number}  extrinsic {getattr(receipt, 'extrinsic_hash', receipt)}")
        return 0
    finally:
        substrate.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gc_commit.py", description="Write a miner's GPU capacity on chain for Green Compute, and read it back.")
    sub = parser.add_subparsers(dest="command", required=True)

    def gpus(p):
        p.add_argument("--on-demand", metavar="MODEL:N,...", help="GPUs on demand, e.g. rtx4090:16,rtx5090:8")
        p.add_argument("--contract", metavar="MODEL:N,...", help="GPUs under private contract, e.g. h100:20")

    build = sub.add_parser("build", help="print the commitment line for these GPUs; nothing is sent")
    gpus(build)
    build.set_defaults(run=cmd_build)

    show = sub.add_parser("show", help="print what a hotkey has committed on chain")
    show.add_argument("--netuid", type=int, required=True)
    show.add_argument("--hotkey-address", required=True, metavar="SS58")
    show.add_argument("--block", type=int, default=None, help="as it stood at this block (needs an archive endpoint)")
    show.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    show.set_defaults(run=cmd_show)

    commit = sub.add_parser("commit", help="write the commitment on chain, signed by the miner hotkey")
    commit.add_argument("--netuid", type=int, required=True)
    commit.add_argument("--wallet-name", required=True)
    commit.add_argument("--hotkey", required=True, help="the hotkey's name in the wallet")
    commit.add_argument("--wallet-path", default=DEFAULT_WALLET_PATH)
    commit.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    commit.add_argument("--dry-run", action="store_true", help="do everything but sign and send")
    commit.add_argument("--yes", action="store_true", help="don't ask before sending")
    gpus(commit)
    commit.set_defaults(run=cmd_commit)
    return parser


def main(argv: list | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except CommitmentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
