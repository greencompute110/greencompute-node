"""The miner's commitment tool: the format, the command line, and reading a
hotkey file. No chain: nothing here connects anywhere, and the keys are made
on the spot and thrown away.

Run:  python -m pytest tools/test_gc_commit.py
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gc_commit as g  # noqa: E402


# ------------------------------- the format -------------------------------


def test_the_line_for_some_gpus():
    assert g.encode_capacity({"rtx5090": 8, "rtx4090": 16}, {"h100": 20}) == "gc1;od=rtx4090:16,rtx5090:8;ct=h100:20"
    assert g.encode_capacity({"rtx4090": 1}) == "gc1;od=rtx4090:1"
    assert g.encode_capacity(None, {"h100": 99999}) == "gc1;ct=h100:99999"
    assert g.parse_capacity("gc1;od=rtx4090:16,rtx5090:8;ct=h100:20") == {
        "version": 1, "od": {"rtx4090": 16, "rtx5090": 8}, "ct": {"h100": 20}}
    # Sections after od/ct are a later version's, and ignored.
    assert g.parse_capacity("gc1;od=rtx4090:16;loc=uk") == {"version": 1, "od": {"rtx4090": 16}, "ct": {}}


@pytest.mark.parametrize("od,ct", [
    ({}, {}), ({"RTX4090": 1}, {}), ({"rtx4090": 0}, {}), ({"rtx4090": 100000}, {}), ({"rtx4090": True}, {}),
    ({"rtx4090": 1.5}, {}), ({"a": 1}, {}), ({"rtx 4090": 1}, {}), ({"a" * 17: 1}, {}),
])
def test_what_cant_be_committed(od, ct):
    with pytest.raises(g.CommitmentError):
        g.encode_capacity(od, ct)


def test_128_bytes_is_the_limit():
    od = {f"m{i}" + "a" * 14: 99999 for i in range(4)} | {"z" * 15: 99999}
    assert len(g.encode_capacity(od, {"a1": 9})) == 128
    with pytest.raises(g.CommitmentError, match="at most 128"):
        g.encode_capacity(od, {"a1": 10})


@pytest.mark.parametrize("bad", [
    "gc1;", "gc1;od=", "gc1;loc=uk", "gc1;loc=uk;od=rtx4090:1", "gc1;ct=h100:1;od=rtx4090:1",
    "gc1;od=rtx4090:1;od=rtx5090:1", "gc1;od=rtx5090:1,rtx4090:1", "gc1;od=rtx4090:1,rtx4090:2", "gc1;od=rtx4090:0",
    "gc1;od=rtx4090:016", "gc1;od=rtx4090:100000", "gc1;od=RTX4090:5", "gc1;od=rtx 4090:5", "gc1;od=a:5",
    "gc1;od=rtx4090", "gc1;od=rtx4090:5,", "gc1;od=rtx4090:5;", "gc1;od=rtx4090:5;junk",
])
def test_a_line_that_breaks_the_format_states_nothing(bad):
    with pytest.raises(g.CommitmentError):
        g.parse_capacity_strict(bad)
    assert g.parse_capacity(bad) is None


def test_what_is_not_a_capacity_commitment_at_all():
    for other in ("", "gc2;od=rtx4090:1", "gca1;e=110-1;b=2", "hello", b"\xff\x00", None):
        assert g.parse_capacity_strict(other) is None


# ------------------------------ command line ------------------------------


def test_gpus_as_people_type_them():
    assert g.parse_gpus("rtx4090:16,rtx5090:8", "--on-demand") == {"rtx4090": 16, "rtx5090": 8}
    assert g.parse_gpus(" RTX 5090:8 , rtx-4090 : 16 ", "--on-demand") == {"rtx5090": 8, "rtx4090": 16}
    assert g.parse_gpus(None, "--contract") == {} and g.parse_gpus("", "--contract") == {}
    for bad in ("rtx4090", "rtx4090:", ":5", "rtx4090:0", "rtx4090:1.5", "rtx4090:-1", "rtx4090:5,RTX 4090:6",
                "rtx4090:100000", "rtx4090:05"):
        with pytest.raises(g.CommitmentError):
            g.parse_gpus(bad, "--on-demand")


def test_build_prints_the_line_and_nothing_else_on_stdout(capsys):
    assert g.main(["build", "--on-demand", "RTX 5090:8,rtx4090:16", "--contract", "h100:20"]) == 0
    out = capsys.readouterr()
    assert out.out == "gc1;od=rtx4090:16,rtx5090:8;ct=h100:20\n" and "38 of 128 bytes" in out.err


def test_build_says_what_is_wrong_and_exits_2(capsys):
    assert g.main(["build"]) == 2
    assert "nothing to commit" in capsys.readouterr().err
    assert g.main(["build", "--on-demand", "rtx4090:0"]) == 2
    assert "1 to 99999" in capsys.readouterr().err
    assert g.main(["build", "--on-demand", "x:5"]) == 2      # a one-letter model
    assert "2 to 16" in capsys.readouterr().err


def test_commit_and_show_need_their_arguments():
    parser = g.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["commit", "--netuid", "110"])
    with pytest.raises(SystemExit):
        parser.parse_args(["show", "--netuid", "110"])
    with pytest.raises(SystemExit):
        parser.parse_args([])
    args = parser.parse_args(["commit", "--netuid", "110", "--wallet-name", "w", "--hotkey", "h", "--on-demand",
                              "rtx4090:16", "--dry-run"])
    assert (args.netuid, args.wallet_name, args.hotkey, args.dry_run, args.yes) == (110, "w", "h", True, False)
    assert args.wallet_path == "~/.bittensor/wallets" and args.endpoint.startswith("wss://")
    args = parser.parse_args(["show", "--netuid", "110", "--hotkey-address", "5F", "--block", "9"])
    assert (args.hotkey_address, args.block) == ("5F", 9)


def test_a_bad_line_is_refused_before_any_key_is_read(tmp_path, capsys):
    # No wallet exists at this path: the format error comes first.
    code = g.main(["commit", "--netuid", "110", "--wallet-name", "w", "--hotkey", "h", "--wallet-path",
                   str(tmp_path), "--on-demand", "rtx4090:0"])
    assert code == 2 and "1 to 99999" in capsys.readouterr().err


# ------------------------------ the hotkey file ------------------------------


def wallet(tmp_path, content) -> Path:
    path = tmp_path / "w" / "hotkeys"
    path.mkdir(parents=True)
    (path / "h").write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode())
    return tmp_path


def test_the_hotkey_is_read_from_a_bittensor_wallet_file(tmp_path):
    from substrateinterface import Keypair

    seed = "0x" + "11" * 32
    expected = Keypair.create_from_seed("11" * 32)
    root = wallet(tmp_path, {"secretSeed": seed, "ss58Address": expected.ss58_address, "publicKey": "0x00"})
    keypair = g.load_hotkey(str(root), "w", "h")
    assert keypair.ss58_address == expected.ss58_address
    # It signs as that hotkey (checked locally; nothing is sent).
    assert expected.verify(b"gc1;od=rtx4090:16", keypair.sign(b"gc1;od=rtx4090:16"))


def test_a_missing_encrypted_or_wrong_hotkey_file_is_refused_in_plain_words(tmp_path):
    with pytest.raises(SystemExit, match="No hotkey file"):
        g.load_hotkey(str(tmp_path), "w", "h")
    for content, words in ((b"$NACL\x00\x01\x02not json", "looks encrypted"),
                           ({"publicKey": "0x00"}, "no secretSeed"),
                           ({"secretSeed": "0x" + "11" * 32, "ss58Address": "5SomebodyElse"}, "does not match")):
        root = wallet(tmp_path / str(abs(hash(words))), content)
        with pytest.raises(SystemExit, match=words):
            g.load_hotkey(str(root), "w", "h")


# ------------------------------ reading storage ------------------------------


def test_a_commitment_as_the_chain_returns_it():
    h = "7f52496745bad198462e3e411c4a42eb1278dc1adb300b556e1a34417a919d01"
    # As read from mainnet: the validator's audit hash.
    c = g.decode_commitment({"deposit": 0, "block": 9626405, "info": {"fields": [{"Raw32": "0x" + h}]}})
    assert c == {"block": 9626405, "fields": [bytes.fromhex(h)]}
    assert g.describe_field(c["fields"][0]) == f"32-byte hash: {h}"
    assert g.decode_commitment(None) is None

    class Scale:
        value = None

    assert g.decode_commitment(Scale()) is None
    line = "gc1;od=rtx4090:16,rtx5090:8;ct=h100:20"
    c = g.decode_commitment({"block": 5, "info": {"fields": [{f"Raw{len(line)}": "0x" + line.encode().hex()}]}})
    said = g.describe_field(c["fields"][0])
    assert said.startswith(f"capacity commitment: {line}")
    assert "on demand: 16 x rtx4090, 8 x rtx5090; under contract: 20 x h100" in said
    assert "breaks the format" in g.describe_field(b"gc1;od=rtx4090:0")
    assert g.describe_field(b"gca1;e=110-1;b=2;1=ok:8").startswith("validator's capacity audit result")
    assert g.describe_field(b"hello there") == "text (11 bytes): hello there"
    assert g.describe_field(b"\xff\x00") == "2 bytes: 0xff00"


def test_the_call_is_one_raw_field_of_the_lines_exact_length():
    class Recorder:
        def compose_call(self, **kw):
            return kw

    line = "gc1;od=rtx4090:16"
    call = g.compose(Recorder(), 110, line)
    assert call == {"call_module": "Commitments", "call_function": "set_commitment",
                    "call_params": {"netuid": 110, "info": {"fields": [[{"Raw17": "0x" + line.encode().hex()}]]}}}
