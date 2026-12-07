# fsdp2-llama-7b

[![ci](https://github.com/ajaybe-ops/fsdp2-llama-7b/actions/workflows/ci.yml/badge.svg)](https://github.com/ajaybe-ops/fsdp2-llama-7b/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-3776ab)
![torch](https://img.shields.io/badge/torch-%E2%89%A52.5-ee4c2c)
![license](https://img.shields.io/badge/license-MIT-3da639)

Train a **6.6B-parameter Llama-style decoder on 4 GPUs with FSDP2**
(`torch.distributed.fsdp.fully_shard`, i.e. ZeRO-3) — one file, no training
framework, no config soup, and a hard **18 GB/rank** VRAM budget that CI
enforces.

![Architecture](assets/architecture.svg)

```console
$ torchrun --nproc_per_node=4 fsdp_train.py --dry-run
[startup] world_size=4 backend=nccl gpu=<device> vram=<gb>GB compute_dtype=bfloat16 grad_ckpt=True cpu_offload=True fsdp=FSDP2(fully_shard)
[model] params=6.607B (tied embeddings=True)
[fsdp2] sharded_params=290/290 local/global numel=0.2500 (1/4=0.2500)
[optim] CPU offload is ON -> fused=True AdamW cannot run on host-resident shards; using foreach AdamW. Optimizer state is still FSDP2-sharded (1/world_size per rank).
step=0001 loss=<10.37> grad_norm=<n> tok/s=<n> peak_mem=<n.nn>
step=0002 loss=<10.37> grad_norm=<n> tok/s=<n> peak_mem=<n.nn>
...
[done] steps=5 last_loss=<10.37> last_grad_norm=<n> last_tok/s=<n> peak_mem_max_across_ranks=<n.nn>GB vram_gate=18GB skipped_fp16_steps=0
```

Deterministic and checkable by eye: **6.607B** parameters, **290/290** sharded
tensors (9 per block × 32 + the tied embedding + the final norm), **0.2500**
local ratio (= 1/4), and a first loss of ≈ `ln(32000) = 10.3735` because an
untrained model predicts the uniform distribution. Everything else depends on
the hardware — that is precisely what `--dry-run` is there to measure.

---

## At a glance

| | |
|---|---|
| Parameters | **6,607,343,616** (~6.6B), asserted in `[6.5e9, 7.5e9]` |
| Sharding | FSDP2 `fully_shard`, one group per block + root (ZeRO-3) |
| Precision | bf16 compute, **fp32 master weights** (AdamW updates fp32) |
| Optimizer state | 1/`world_size` per rank, verified at startup |
| Per-rank VRAM | ≈7 GB analytical on the offload path; **18 GB gate** in `--dry-run` |
| Activation memory | per-block checkpointing, non-reentrant |
| Verified in CI | model math, loss, backward, ckpt equivalence, GQA, 2-rank sharding |
| Needs 4 GPUs | the NCCL run itself, real VRAM/time numbers |

## Quickstart

```bash
# 4 GPUs. Defaults: gradient checkpointing ON, CPU offload ON, bf16.
torchrun --nproc_per_node=4 fsdp_train.py

# Acceptance test: 5 steps, hard VRAM gate, non-zero exit on breach.
torchrun --nproc_per_node=4 fsdp_train.py --dry-run

# No GPU? Validate the model code in two seconds.
python fsdp_train.py --self-test

# 2 ranks are enough to prove the sharding (CPU, gloo, no GPU).
torchrun --standalone --nproc_per_node=2 tests/fsdp2_cpu_shard_test.py
```

Requires Python 3.10+, `torch >= 2.5` with CUDA. On `torch < 2.4` the script
falls back to the legacy FSDP1 wrapper in a clearly marked block.

```bash
pip install --index-url https://download.pytorch.org/whl/cu124 torch
```

## What is and isn't verified

This is the honest version, because a repo that claims a measured 7 GB peak it
never ran is worse than one that says what it tested.

| Claim | Status | Where it is proved |
|---|---|---|
| exactly 6,607,343,616 params | ✅ | `test_real_config_parameter_count_is_exact` |
| analytic counter == materialised model | ✅ | 3 parametrised configs |
| causal masking (no future leakage) | ✅ | `test_attention_is_causal` |
| GQA expansion + divisibility guard | ✅ | `test_gqa_*` |
| tied embedding / LM head, counted once | ✅ | `test_*tied*` |
| `ignore_index=-100` loss semantics | ✅ | `test_loss_respects_ignore_index` |
| gradient checkpointing == plain forward | ✅ | self-test + unit test |
| backward reaches every parameter | ✅ | `test_backward_reaches_every_parameter` |
| params are `Shard(0)` DTensors | ✅ | 2-rank gloo test |
| local shard == 1/world_size | ✅ | `local/global numel=0.5000 (1/2=0.5000)` |
| AdamW moments are per-shard | ✅ | `local_state == 2 * local_params` |
| the loop actually learns | ✅ | tiny demo, 4.20 → 0.02 |
| **4-GPU NCCL run, VRAM peak, tokens/s** | ⚠️ | needs 4× GPU; `--dry-run` is the gate |

## The training loop learns

`scripts/tiny_demo.py` runs the real `LlamaForCausalLM`, the real cross-entropy
and the real checkpointing path on a 746k-parameter model, on a synthetic
counting task (`next = (current + 1) mod 64`), in ~3 s on a CI CPU runner:

![Loss curve](assets/loss_curve.svg)

| | |
|---|---|
| Loss | **4.1973 → 0.0163** (uniform baseline `ln 64 = 4.1589`) |
| Params / step | 746,624 · 60 steps · batch 8×64 · lr 3e-3 cosine |
| Throughput | ~11k tok/s on a 2-core CI runner |
| Artifacts | `assets/tiny_demo.json`, `assets/loss_curve.svg` |

This is not a 6.6B curve — it is proof that the code path trains, with every
loss value recoverable from `assets/tiny_demo.json`.

## How FSDP2 is wired

```
init_process_group("nccl")                      # 1
  └─ LlamaForCausalLM.__init__                  # 2
       ├─ lm_head.weight = embed.weight         #    tie BEFORE sharding
       ├─ fully_shard(block)  × 32              # 3  one group per block
       └─ fully_shard(root)                     # 4  embed + norm + tied head
  └─ model.to(local_device)                     #    GPU path only
  └─ AdamW(model.parameters())                  # 5  built AFTER sharding
  └─ loop { forward(ckpt) → backward → clip → step → zero }
```

Four decisions carry the design, and each is defended in
[`docs/DESIGN.md`](docs/DESIGN.md):

* **`fully_shard` lives inside `__init__`**, before any device placement, so
  FSDP2's own `_move_states_to_device` is the single source of truth for where
  a shard lives.
* **No `model.to(cuda)` on the offload path.** A blanket move would drag the
  host-resident shards back to the GPU and silently disable the offload — the
  buffer-only `move_buffers_to_device` is used instead.
* **The optimizer is constructed after sharding**, which is what makes AdamW's
  `exp_avg` / `exp_avg_sq` shards rather than replicas.
* **No `no_sync()`, no `sync_gradients`, no manual all-reduce.** FSDP2 owns
  every collective; the training loop is plain PyTorch.

## Memory budget

Per rank, `P = 6.607e9`, world size 4 (`docs/DESIGN.md` has the arithmetic):

| Component | Formula | Size |
|---|---|---|
| fp32 master weights | `P·4/4` | 6.61 GB |
| fp32 gradients | `P·4/4` | 6.61 GB |
| AdamW `m` + `v` | `2·P·4/4` | 13.21 GB |
| **always-resident subtotal** | | **26.43 GB** |
| largest block, bf16 all-gather | `202.4M·2` | 0.40 GB |
| second all-gather (backward prefetch) | | 0.40 GB |
| checkpointed activations | `32·B·T·d·2` | 1.07 GB |
| recompute peak inside a block | | ~0.31 GB |
| logits (fp32) | `B·T·V·4` | 0.52 GB |

So: **≈30 GB** with everything resident (hence `--no-cpu-offload` has its own
**34 GB** gate), and **≈7 GB** once params, grads and moments live in pinned
host memory. The 18 GB gate is set for the default offload path.

## CLI

| Flag | Default | Meaning |
|---|---|---|
| `--steps INT` | `20` | optimizer steps |
| `--dry-run` | off | 5 steps, VRAM gate, exit 0 / non-zero |
| `--grad-ckpt` / `--no-grad-ckpt` | on | per-block activation checkpointing |
| `--cpu-offload` / `--no-cpu-offload` | on | offload params + grads + optimizer state |
| `--verify-sharding` | off | assert batches differ per rank, grads are sharded |
| `--lr FLOAT` | `1e-4` | AdamW `(0.9, 0.95)`, wd `0.1` |
| `--seed INT` | `1234` | global RNG + data stream seed |
| `--self-test` | off | CPU-only model check, no torchrun |

Exit codes: `0` on success; non-zero on OOM, world-size mismatch, param-count
mismatch, unsharded parameters, or a VRAM-gate breach.

## Tests

```console
$ python -m pytest -q
28 passed in 1.59s

$ python fsdp_train.py --self-test
[self-test] torch 2.15.0+cpu | cuda available: False
[self-test] analytic 7B param count: 6.607B
[self-test] tiny model params: 434816 (expected 434816)
[self-test] loss(ckpt)=6.282402 loss(no ckpt)=6.282402
[self-test] grad norm before clipping: 2.5419
[self-test] OK: forward/backward/optimizer/ckpt/GQA/tying/clip/data all pass

$ torchrun --standalone --nproc_per_node=2 tests/fsdp2_cpu_shard_test.py
[fsdp2] sharded_params=20/20 local/global numel=0.5000 (1/2=0.5000)
[rank 0] gradients are sharded DTensors (20 params)
[fsdp2-cpu] OK world_size=2 params=108864 local_ratio=0.5000 loss 5.5499 -> 1.9676
```

CI runs four jobs on every push: `ruff`, the unit tests + self-test, the 2-rank
gloo sharding test, and the tiny demo (whose chart is uploaded as an artifact).

## Layout

```
fsdp_train.py                  model + FSDP2 + data + loop + self-test (~1.3k LOC)
tests/test_model.py            28 unit tests, CPU, no distributed
tests/fsdp2_cpu_shard_test.py  2-rank fully_shard test on gloo
scripts/tiny_demo.py           trains the real code on a toy task
scripts/plot_curve.py          renders the loss curve (no torch import)
assets/architecture.svg        pipeline + sharding + memory diagram
assets/loss_curve.svg          generated by scripts/tiny_demo.py
docs/DESIGN.md                 why every FSDP2 decision is what it is
RUN.md                         copy-paste commands + expected stdout
.github/workflows/ci.yml       lint · tests · 2-rank sharding · demo
```

## Design notes

The parts that are easy to get subtly wrong, and what this repo does instead:

<details>
<summary><b>Why <code>fully_shard</code> is called inside <code>__init__</code></b></summary>

Sharding before device placement means FSDP2's state-placement pass is the only
thing that decides whether a shard lives in host or device memory. Sharding
afterwards means every later `.to()` can silently undo it — which is exactly how
offload configurations "work" while using full VRAM.
</details>

<details>
<summary><b>Why the tied embedding survives sharding</b></summary>

`lm_head.weight = embed.weight` is assigned before `fully_shard`. FSDP2
deduplicates parameters by identity, so the shared tensor is sharded exactly
once by the root group; sharding the two modules separately would try to shard
one tensor twice.
</details>

<details>
<summary><b>Why the optimizer is built after the model</b></summary>

`AdamW(model.parameters())` allocates `exp_avg`/`exp_avg_sq` with
`zeros_like(param)`. With DTensor params that produces 1/`world_size` moments
per rank. Building the optimizer first would allocate full-size fp32 moments —
**52.9 GB/rank** instead of 13.2 GB.
</details>

<details>
<summary><b>Why <code>fused=True</code> is dropped under CPU offload</b></summary>

The fused CUDA kernel needs device-resident parameters; offloaded masters are
in host memory at `step()` time by definition. The script reports this once and
uses foreach AdamW — the state is still sharded, so the memory win is intact.
</details>

<details>
<summary><b>Why checkpointed inputs are forced to require grad</b></summary>

Non-reentrant checkpointing does not run a block's backward if its input has no
gradient. With FSDP2 that means the post-backward hook never fires and the
shard is never resharded. The input is detached and re-armed per block.
</details>

## References

* PyTorch FSDP2 / `fully_shard` — <https://pytorch.org/docs/stable/distributed.fsdp.fully_shard.html>
* `MixedPrecisionPolicy`, `CPUOffloadPolicy` — `torch.distributed.fsdp`
* Llama: RMSNorm, RoPE, SwiGLU, GQA — *Llama 2* (Touvron et al., 2023)
* ZeRO-3 — Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training
  Trillion Parameter Models* (2019)

## License

MIT © 2026 Ajay Krishna M. — see [LICENSE](LICENSE).
