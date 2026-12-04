# greencompute-node

Unified miner daemon for the Green Compute Bittensor subnet — **netuid 110 on mainnet**, **netuid 16 on testnet**. One process handles inference (vLLM + diffusion) and GPU rental pods. VMs are on the roadmap. No separate miner repos to run.

## what you earn for

Your node-agent receives two kinds of inference work automatically:

1. **Subnet catalog models** — once you're registered + whitelisted, the validator's Flux orchestrator assigns catalog models (currently `qwen2.5-7b-instruct`, `qwen2-vl-7b-instruct`, etc.) to your GPUs based on demand. You pull the vLLM image, serve the model, and the validator probes them with nonce-bearing canaries; failed probes count against you.
2. **Private endpoints** — users can deploy their own HuggingFace model onto your GPUs for hourly-billed dedicated capacity.

Plus:

3. **GPU pods** — SSH-accessible Docker containers users rent by the hour.
4. **VMs** — not supported yet (roadmap); a VM lease is failed, not served.

Onboarding is permissioned: the control plane only accepts requests from whitelisted miner hotkeys (others get 403 "hotkey not whitelisted"), and a machine's GPUs count as on-demand evidence only when its hotkey is whitelisted or staff have linked it to a provider.

## GPU capacity on chain

Each miner hotkey states its GPUs on chain, in the Commitments pallet, as one line of text (at most 128 bytes, one commitment per hotkey; a new one replaces it):

```
gc1;od=<model>:<n>[,...];ct=<model>:<n>[,...]
```

`od` = GPUs on demand (machines connected to the network), `ct` = GPUs under private contract. Write and read it with `tools/gc_commit.py` (needs `pip install substrate-interface`; only the hotkey file is read):

```bash
# see the line before anything is signed
python tools/gc_commit.py build --on-demand <model>:<n>

# write it (drop --dry-run to send; asks before it signs)
python tools/gc_commit.py commit --netuid 110 --wallet-name <w> --hotkey <h> --on-demand <model>:<n> --dry-run

# read what a hotkey has on chain
python tools/gc_commit.py show --netuid 110 --hotkey-address <ss58>
```

The subnet owner's validator audits each commitment every epoch against the machines reporting under your hotkey (on demand) and the contracts on file (contract), and publishes the result. Its incentive rule (`capacity_audit.incentive`) counts verified GPUs at list price; on-demand GPUs count only on machines that are online, times the share of probes passed. Each report says whether these weights are the ones in use (`capacity_audit.incentive.in_use`); otherwise weights come from the probe scorecard. To recompute: https://github.com/greencompute110/greencompute-audit.

## Verify it yourself

1. `python tools/gc_commit.py show --netuid 110 --hotkey-address <ss58>` reads `Commitments.CommitmentOf(110, hotkey)` from the chain (default endpoint `wss://entrypoint-finney.opentensor.ai:443`; use `--block` with an archive endpoint for history).
2. The same command with `--hotkey-address 5CCf21ieTFDMkVMs9BHe2Tb6ysVDGVHqbgKjU21CURLPq32d` (the owner validator) shows the 32-byte hash of its latest signed report and, when written, its `gca1` audit result.
3. Reports: https://validator.green-compute.com/validator/v1/capacity-audit, `/validator/v1/audit/reports`, `/validator/v1/audit/reports/<epoch_id>`, `/validator/v1/audit/hotkey.pub`.
4. Recompute: run [greencompute-audit](https://github.com/greencompute110/greencompute-audit), which checks the hash against the chain, the signature, and the capacity audit, and recomputes the weights (`docker compose run --rm auditor --epoch <epoch_id>` from that repo).

The evidence itself (which machines report, which are online, what the contracts say) is the validator's own record; the auditor checks the rules applied to it, not the hardware. A machine's GPU model and count are what its node agent is configured with (see [environment variables](#environment-variables)), not measured.

## quick start

### prerequisites

- Linux with NVIDIA GPU (RTX 4090, **5090**, A100, H100, L40S, etc.)
- **NVIDIA driver**: 580+ for RTX 5090 (Blackwell). Other GPUs run on older drivers: the node reads `compute_cap` and `driver_version` with nvidia-smi and picks the vLLM image (see [inference runtimes](#inference-runtimes)).
- Docker Engine 20.10+
- NVIDIA Container Toolkit

```bash
# install nvidia container toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# check the driver version
nvidia-smi | grep "Driver Version"
```

### clone

```bash
mkdir greencompute-ai && cd greencompute-ai
git clone https://github.com/greencompute110/greencompute.git        # protocol
git clone https://github.com/greencompute110/greencompute-node.git   # this repo
cd greencompute-node
```

### configure

```bash
cp .env.example .env
```

Edit `.env` — fill in validator IP, hotkey, hardware specs, HF token. See `.env.example` for the full list with comments.

### run

```bash
docker compose up -d
```

### verify

```bash
curl http://localhost:8007/readyz
```

### firewall

```
8007/tcp         - node-agent API (control-plane connects here)
30000-31000/tcp  - SSH port range for pod tenants
31001-32000/tcp  - ports users expose from their pods
```

## how it works

1. Agent registers with the control plane (GPU model, count, VRAM, supported workload kinds).
2. Sends heartbeats + capacity updates every ~1s.
3. Polls `GET /miner/v1/leases/{hotkey}` for assigned work.
4. On a new lease, dispatches by workload kind:
   - **Inference (catalog or private)** — pulls vLLM image, spawns container with `--model <hf_repo>` + model-specific flags (vision caps, `max_model_len`, `--limit-mm-per-prompt '{"image":4}'` for VL models), proxies requests from gateway.
   - **Pod** — Docker container with SSH port.
   - **VM** — not supported yet; the lease is failed.
5. Reports state transitions back to control plane (`pulling` → `starting` → `ready`).
6. Validator fires periodic probe canaries; your responses must include the random nonce the validator generates to pass fraud detection.

## inference runtimes

| Template | Docker image (default) | Example models |
|---|---|---|
| `vllm` | `vllm/vllm-openai:v0.19.1-cu130-ubuntu2404` | Qwen 2.5, Llama 3, Mistral, Phi |
| `vllm-vision` | `vllm/vllm-openai:v0.19.1-cu130-ubuntu2404` | Qwen2-VL, LLaVA, Phi-3.5-vision |
| `diffusion` | `ghcr.io/greencompute110/diffusion:latest` | SDXL, FLUX, SD3 |

Image choice (automatic): RTX 5090 → v0.19.1-cu130 (driver 580+); Ada (RTX 4090) → cu130 with driver 580+, else `vllm/vllm-openai:v0.8.5` (CUDA 12); pre-Ada (A100, A4000, …) → v0.8.5. `GREENCOMPUTE_VLLM_IMAGE` overrides.

Images pull automatically on first use. Model weights cache in `~/.cache/huggingface` (shared between catalog + private deploys of the same repo).

## updating

```bash
git pull
docker compose restart node-agent
```

Node-agent code is volume-mounted — the restart picks up the new Python without pulling new images. Catalog containers keep running through the restart (they're `docker run`'d outside compose) and the node-agent reattaches to them on startup.

## environment variables

See `.env.example` for the full list. Key ones:

| Variable | What to set |
|---|---|
| `GREENCOMPUTE_CONTROL_PLANE_URL` | Validator IP + port 28001 |
| `GREENCOMPUTE_MINER_VALIDATOR_URL` | Validator IP + port 28002 |
| `GREENCOMPUTE_MINER_HOTKEY` | Your Bittensor hotkey (SS58) |
| `GREENCOMPUTE_MINER_NODE_ID` | Unique per machine |
| `GREENCOMPUTE_AUTH_MODE` | `hotkey` (required by the public control plane: every request is signed by your miner hotkey; needs `GREENCOMPUTE_COLDKEY_NAME` + `_HOTKEY_NAME`). `hmac` is for local development only. |
| `GREENCOMPUTE_COLDKEY_NAME` + `_HOTKEY_NAME` | Names in `~/.bittensor/wallets/` for sr25519 signing (the Bittensor hotkey) |
| `GREENCOMPUTE_GPU_MODEL` / `GPU_COUNT` / `VRAM_GB_PER_GPU` | Your actual hardware |
| `GREENCOMPUTE_INFERENCE_BACKEND` | `docker` (production) |
| `HF_TOKEN` | HuggingFace token for gated models (Llama, etc.) |
| `GREENCOMPUTE_SSH_HOST` | Your public IP (for pod SSH) |
| `GREENCOMPUTE_VLLM_IMAGE` | Override the default vLLM image tag if needed |

`GPU_MODEL` / `GPU_COUNT` / `VRAM_GB_PER_GPU` are reported as set (not measured), signed by your hotkey, and checked against your on-chain commitment and the validator's probes. GPUs that nvidia-smi shows busy with processes the agent did not start are left out of the free count it reports.

## HuggingFace token

Required for gated models. Get a read token at https://huggingface.co/settings/tokens, accept the model license on HuggingFace, set `HF_TOKEN=hf_xxx` in your `.env`. The token is passed into vLLM containers automatically.

## directory structure

```
greencompute-node/
├── services/node-agent/          # agent source (Python FastAPI + worker loop)
│   └── src/greencompute_node_agent/
│       ├── application/services.py  # reconcile loop + capacity reports
│       ├── domain/
│       │   ├── inference.py         # vLLM / diffusion container orchestration
│       │   ├── pod.py               # pod backend
│       │   ├── vm.py                # VM placeholder (roadmap)
│       │   ├── gpu_probe.py         # nvidia-smi check for busy GPUs
│       │   └── gpu_allocator.py     # device assignment
│       └── transport/routes.py      # /inference/<id>/v1/chat/completions proxy + /pods/<id>/stats, exec, terminal (WebSocket)
├── tools/gc_commit.py            # write / read your GPU capacity commitment on chain
├── images/diffusion/             # diffusion server image Dockerfile
└── docker-compose.yml            # production compose for the node-agent
```

## troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| vLLM exits with `Error 804: forward compatibility was attempted on non supported HW` | Driver too old for the CUDA 13 image | Install driver 580+ and reboot, or set `GREENCOMPUTE_VLLM_IMAGE=vllm/vllm-openai:v0.8.5` (not on RTX 5090) |
| `limit-mm-per-prompt: Value image=4 cannot be converted to loads` | Old vLLM arg syntax | Update node-agent code (`git pull` this repo) — new code passes `'{"image": 4}'` JSON |
| Deployment stuck `scheduled` forever | Node-agent can't reach control-plane | Check `GREENCOMPUTE_CONTROL_PLANE_URL` + firewall |
| Node never registers (401 "miner requests must be signed with the miner hotkey") | `GREENCOMPUTE_AUTH_MODE` is not `hotkey`, or `GREENCOMPUTE_COLDKEY_NAME` is empty | Set both, plus `GREENCOMPUTE_HOTKEY_NAME` |
| Miner keeps respawning same failed catalog model | Validator applied a 15-min cooldown | Wait; if permanent, fix host (driver/VRAM/etc) then validator auto-retries |
| Probes keep failing | Your miner returned a cached/proxied response missing the validator's random nonce | Ensure your vLLM container is actually running the declared model + isn't being proxied |

More: [greencompute-audit](https://github.com/greencompute110/greencompute-audit) (verify reports and recompute weights), [greencompute-api](https://github.com/greencompute110/greencompute-api) (validator; audit and weight rules in `services/validator/src/greencompute_validator/domain/capacity.py`), [greencompute](https://github.com/greencompute110/greencompute) (protocol), https://green-compute.com/docs.
