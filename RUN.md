# RUN.md — `fsdp_train.py` (FSDP2, 4× GPU, 6.6B Llama decoder)

## 1. Full run (defaults: grad-ckpt ON, CPU offload ON, bf16, 20 steps)

```bash
torchrun --nproc_per_node=4 fsdp_train.py

# with sharding verification:
torchrun --nproc_per_node=4 fsdp_train.py --steps 20 --verify-sharding

# fully GPU-resident (fused AdamW, ~30 GB/rank, 34 GB gate):
torchrun --nproc_per_node=4 fsdp_train.py --no-cpu-offload

# different seed / learning rate:
torchrun --nproc_per_node=4 fsdp_train.py --seed 7 --lr 3e-5
```

Requires `world_size == 4`; override with `FSDP_ALLOW_ANY_WORLD_SIZE=1` for a
single-GPU smoke test.

## 2. Acceptance test (5 steps, VRAM gate, exit code 0)

```bash
torchrun --nproc_per_node=4 fsdp_train.py --dry-run
```

The gate is **18 GB/rank** on the default offload path and **34 GB/rank** with
`--no-cpu-offload`. A breach raises
`RuntimeError: VRAM budget exceeded: peak_mem=... GB >= ... GB` and exits
non-zero.

## 3. No GPU? Two seconds of model validation

```bash
python fsdp_train.py --self-test
```

## 4. Prove the sharding with 2 CPU ranks

```bash
torchrun --standalone --nproc_per_node=2 tests/fsdp2_cpu_shard_test.py
```

## 5. Expected stdout

The first four lines are deterministic and are the ones worth checking by eye.
Everything after them depends on the GPUs. `<...>` marks values the run has to
measure; `loss` is `≈ ln(32000) = 10.3735` at initialisation.

```
[startup] world_size=4 backend=nccl gpu=<device> vram=<gb>GB compute_dtype=bfloat16 grad_ckpt=True cpu_offload=True fsdp=FSDP2(fully_shard)
[model] params=6.607B (tied embeddings=True)
[fsdp2] sharded_params=290/290 local/global numel=0.2500 (1/4=0.2500)
[optim] CPU offload is ON -> fused=True AdamW cannot run on host-resident shards; using foreach AdamW. Optimizer state is still FSDP2-sharded (1/world_size per rank).

step=0001 loss=<10.37> grad_norm=<n> tok/s=<n> peak_mem=<n.nn>
step=0002 loss=<10.37> grad_norm=<n> tok/s=<n> peak_mem=<n.nn>
step=0003 loss=<10.37> grad_norm=<n> tok/s=<n> peak_mem=<n.nn>
step=0004 loss=<10.37> grad_norm=<n> tok/s=<n> peak_mem=<n.nn>
step=0005 loss=<10.37> grad_norm=<n> tok/s=<n> peak_mem=<n.nn>
[done] steps=5 last_loss=<10.37> last_grad_norm=<n> last_tok/s=<n> peak_mem_max_across_ranks=<n.nn>GB vram_gate=18GB skipped_fp16_steps=0
```

Why the deterministic values are what they are:

* `params=6.607B` — 6,607,343,616, asserted in `[6.5e9, 7.5e9]`.
* `sharded_params=290/290` — 9 parameter tensors per block × 32 blocks, plus the
  tied embedding and the final norm.
* `local/global numel=0.2500` — exactly `1/world_size`; anything ≥ 0.6 raises
  "parameters are NOT sharded".
* `loss ≈ ln(32000) = 10.3735` — an untrained model on random tokens predicts
  the uniform distribution, so the first loss sits at `ln(vocab_size)` and barely
  moves in 5 steps.
* `grad_norm` is the global pre-clipping L2 norm (clipped to 1.0 afterwards);
  `tok/s` is `B·T·world_size / step_time` = `2·2048·4 / step_time`.

## 6. Memory expectations

| Path | Per-rank VRAM | Where it comes from |
|---|---|---|
| `--cpu-offload` (default) | ≈ 7 GB analytical | 26.43 GB of params/grads/moments in pinned host RAM; GPU holds one block's bf16 all-gather + checkpointed activations + logits |
| `--no-cpu-offload` | ≈ 30 GB analytical | the same 26.43 GB stays resident on the GPU |

The derivation is in [`docs/DESIGN.md`](docs/DESIGN.md) §4. `--dry-run` prints
`max_memory_allocated` per rank, so the first real run replaces these estimates
with measurements.

## 7. Typical wall-clock warning

Building the model allocates 26.4 GB of fp32 weights **per rank** before
sharding, so each rank needs ~27 GB of host RAM at startup. On a node with
4×40 GB cards and 256 GB RAM this is comfortable; on a 128 GB node, reduce
`n_layers` or build on the meta device first.
