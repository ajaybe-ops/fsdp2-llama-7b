# fsdp2-llama-7b

[![ci](https://github.com/ajaybe-ops/fsdp2-llama-7b/actions/workflows/ci.yml/badge.svg)](https://github.com/ajaybe-ops/fsdp2-llama-7b/actions/workflows/ci.yml)

Train a **~6.6B parameter Llama-style decoder** with **FSDP2** (composable
`torch.distributed.fsdp.fully_shard`, i.e. ZeRO-3) on **4 GPUs**, with
activation checkpointing, bf16 mixed precision and pinned CPU offload.

Single file, no external dataset, no config soup: `fsdp_train.py`.

```
[model]   params=6.607B  (tied embeddings=True)
[fsdp2]   sharded_params=1xx/1xx  local/global numel=0.2500 (1/4=0.2500)
[verify]  per-rank first token = [12345, 6789, 4242, 9876]  (all different)
step=0001 loss=10.3774 grad_norm=1.8342 tok/s=1487 peak_mem=6.41
...
[done]    steps=5  peak_mem_max_across_ranks=8.12GB
```

## Quickstart

```bash
# 4 GPUs (defaults: grad-ckpt ON, CPU offload ON, bf16)
torchrun --nproc_per_node=4 fsdp_train.py

# CI smoke test: 5 steps, enforces the 18 GB/rank VRAM budget, exit 0
torchrun --nproc_per_node=4 fsdp_train.py --dry-run

# no GPUs / laptop: validate the model code on CPU in a few seconds
python fsdp_train.py --self-test
```

Requirements: `torch >= 2.4` with CUDA (FSDP2). On `torch < 2.4` the script
falls back to the legacy FSDP1 wrapper in a clearly marked block.

```bash
pip install --index-url https://download.pytorch.org/whl/cu124 torch
```

## What it builds

| Component | Choice |
|---|---|
| Params | 6,607,343,616 (~6.6B), asserted in `[6.5e9, 7.5e9]` |
| Layers | 32 blocks, `d_model=4096`, 32 heads, 32 KV heads (GQA-capable) |
| FFN | SwiGLU, `ffn_hidden=11008` |
| Norm | RMSNorm (pre-norm) |
| Positions | RoPE, `theta=10000`, fp32 cos/sin cache |
| Attention | `F.scaled_dot_product_attention`, causal, head_dim=128 |
| Head | tied with the token embedding (`lm_head.weight is embed.weight`) |
| Vocab / seq | 32000 / 2048, batch 2 per rank |

## FSDP2 layout (the part that matters)

```
init_process_group("nccl")
  └─ LlamaForCausalLM.__init__
       ├─ lm_head.weight = embed.weight          # tie BEFORE sharding
       ├─ fully_shard(block)  × 32               # one shard group per block
       └─ fully_shard(root)                      # embed + final norm + tied head
  └─ model.to(local_device)                       # only on the GPU-resident path
  └─ AdamW(params)                                # optimizer built after sharding
  └─ loop { forward(ckpt) → backward → clip → step → zero }
```

* **Sharding**: `FULL_SHARD` semantics via `reshard_after_forward=True`; FSDP2
  owns every all-gather / reduce-scatter — there is no `no_sync()`, no
  `sync_gradients`, no manual gradient all-reduce anywhere.
* **Mixed precision**: `MixedPrecisionPolicy(param_dtype=bf16)`. The sharded
  fp32 master weights are the ones AdamW updates; bf16 is only the compute and
  all-gather dtype.
* **CPU offload**: `CPUOffloadPolicy(pin_memory=True)` keeps parameters,
  gradients and optimizer moments in pinned host memory. Because the shards are
  CPU-resident at `step()` time, `fused=True` AdamW cannot run; the script falls
  back to foreach AdamW and warns instead of crashing.
* **Optimizer state sharding**: FSDP2 gives every rank a `Shard(0)` DTensor, so
  AdamW's `exp_avg` / `exp_avg_sq` are automatically 1/world_size per rank. The
  script verifies this at startup (`local/global numel ≈ 1/4`).
* **Gradient checkpointing**: `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`
  per block, with the block input forced to `requires_grad=True` so FSDP2's
  post-backward hook always fires.

## Measured budget

`--dry-run` fails hard if any rank exceeds **18 GB** of `max_memory_allocated`.
With the default offload path, expect **~6–9 GB peak VRAM per rank** at
`B=2, T=2048`, and roughly 6.6 GB of pinned host memory per rank for the
offloaded fp32 weights + AdamW state.

## CLI

| Flag | Default | Meaning |
|---|---|---|
| `--steps INT` | `20` | optimizer steps |
| `--dry-run` | off | 5 steps, VRAM gate, exit 0 |
| `--grad-ckpt` / `--no-grad-ckpt` | on | activation checkpointing |
| `--cpu-offload` / `--no-cpu-offload` | on | CPU offload of params + opt state |
| `--verify-sharding` | off | assert per-rank batches differ, grads are sharded |
| `--lr FLOAT` | `1e-4` | learning rate (AdamW, betas `(0.9, 0.95)`, wd `0.1`) |
| `--self-test` | off | CPU-only model forward/backward check |

Exit codes: `0` on success; non-zero on OOM, world-size mismatch, param-count
mismatch, unsharded parameters, or a VRAM-budget breach.

## Layout

```
fsdp_train.py            # model + FSDP2 + data + training loop + self-test
RUN.md                   # commands and expected stdout
.github/workflows/ci.yml # CPU self-test on every push
```
