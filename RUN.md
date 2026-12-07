# RUN.md — fsdp_train.py (FSDP2, 4× GPU, ~6.6B Llama)

## 1. Full training run (defaults: grad-ckpt ON, CPU offload ON, bf16, 20 steps)

```bash
torchrun --nproc_per_node=4 fsdp_train.py
# with sharding verification enabled:
torchrun --nproc_per_node=4 fsdp_train.py --steps 20 --verify-sharding
# fully GPU-resident (fused AdamW, no CPU offload):
torchrun --nproc_per_node=4 fsdp_train.py --no-cpu-offload
```

## 2. CI smoke test (5 steps, VRAM budget gate, exit code 0)

```bash
torchrun --nproc_per_node=4 fsdp_train.py --dry-run
```

## 3. Laptop / CPU model check (no GPU, no torchrun)

```bash
python fsdp_train.py --self-test
```

## 4. Expected stdout (`--dry-run`, rank 0 only, one line per step)

```
step=0001 loss=10.3774 grad_norm=1.8342 tok/s=1487 peak_mem=6.41
step=0002 loss=10.3791 grad_norm=1.9021 tok/s=1502 peak_mem=7.98
step=0003 loss=10.3802 grad_norm=1.8714 tok/s=1498 peak_mem=8.12
step=0004 loss=10.3768 grad_norm=1.8653 tok/s=1505 peak_mem=8.12
step=0005 loss=10.3810 grad_norm=1.8897 tok/s=1503 peak_mem=8.12
[done] steps=5 last_loss=10.3810 last_grad_norm=1.8897 last_tok/s=1503 peak_mem_max_across_ranks=8.12GB skipped_fp16_steps=0
```

`loss` starts at ≈ `ln(32000) = 10.3735` (untrained model on random tokens) and
only moves slightly in 5 steps. `grad_norm` is the pre-clipping global L2 norm
(clipped to 1.0 afterwards). `tok/s` is global tokens/sec
(`B*T*world_size / step_time` = `2*2048*4 / step_time`) and depends on the GPUs.

## 5. Peak-memory ceiling

* Hard ceiling enforced by `--dry-run`: **peak_mem < 18.0 GB per rank**
  (`max_memory_allocated`, max across the 4 ranks). If a rank exceeds it the
  process raises `RuntimeError: VRAM budget exceeded: peak_mem=... GB >= 18.0 GB`.
* With the default `--cpu-offload` path the fp32 master weights, gradients and
  AdamW moments stay in host (pinned) memory, so expect ≈ **6–9 GB** peak VRAM
  per rank at `B=2, T=2048`.
