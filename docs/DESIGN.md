# Design notes

Why `fsdp_train.py` is shaped the way it is. Every number here is either
computed from the config or asserted in CI; the two that need GPUs are marked.

---

## 1. The model is a parameter-count exercise first

A "7B" claim is worth nothing unless the arithmetic closes, so the config is
sized to land at an exact number and the number is asserted at startup and in
the test suite.

| Term | Formula | Value |
|---|---|---|
| `q` | `d · n_heads · head_dim` = 4096·32·128 | 16,777,216 |
| `k` | `d · n_kv_heads · head_dim` | 16,777,216 |
| `v` | same as `k` | 16,777,216 |
| `o` | `n_heads · head_dim · d` | 16,777,216 |
| MLP (SwiGLU) | `3 · d · ffn` = 3·4096·11008 | 135,266,304 |
| 2 × RMSNorm | `2 · d` | 8,192 |
| **per block** | | **202,383,360** |
| **32 blocks** | | **6,476,267,520** |
| embedding (tied with head) | `vocab · d` = 32000·4096 | 131,072,000 |
| final RMSNorm | `d` | 4,096 |
| **total** | | **6,607,343,616** |

`n_kv_heads = 32 = n_heads` means plain multi-head attention at this size; the
code path is GQA-capable and the test suite exercises `n_kv_heads < n_heads`
(including the divisibility guard).

## 2. What FSDP2 actually does per step

`fully_shard(module)` replaces each parameter with a DTensor whose placement is
`Shard(0)` and registers pre/post-forward and pre/post-backward hooks.
Per iteration, for each shard group:

1. **pre-forward**: all-gather the shards into a full parameter (bf16 on the
   mixed-precision path),
2. run the block,
3. **post-forward**: free the full parameter; with
   `reshard_after_forward=True` this is *every* forward — ZeRO-3, not ZeRO-2,
4. **pre-backward**: all-gather again to recompute,
5. **post-backward**: reduce-scatter the gradients so each rank ends up with
   the fp32 gradient shard it owns.

That is why there is no `no_sync()`, no `sync_gradients`, and no manual
all-reduce in the training loop: the hooks own every collective.

## 3. Decisions that carry the design

### 3.1 `fully_shard` runs inside `__init__`

The model constructor applies `fully_shard` to each block and then to the root,
*before* anything is moved to a device. Consequences:

* FSDP2's `_move_states_to_device` is the only code that decides whether a
  parameter shard lands in host or device memory — one source of truth, no
  double moves.
* The optimizer is therefore built against DTensors, which is what shards the
  optimizer state (section 4).
* No `FSDP(...)` wrapper around a model, so `model.parameters()` stays the
  thing you think it is.

### 3.2 No `model.to(cuda)` on the offload path

```python
if args.cpu_offload:
    move_buffers_to_device(model, device)   # RoPE cos/sin only
else:
    model.to(device)
```

A blanket `model.to(cuda)` after sharding would pull the host-resident shards
back onto the GPU and then AdamW would allocate its moments there too — the
configured 7 GB budget becomes 30 GB, and the failure shows up as an OOM two
minutes into training rather than as a wrong line of code. Buffers are plain
tensors and still have to follow the device, hence the narrow helper.

### 3.3 The tie happens before the shard

```python
self.lm_head.weight = self.embed.weight   # before fully_shard
...
fully_shard(self)                          # root group owns the shared tensor
```

FSDP2 deduplicates parameters by identity. Sharding `embed` and `lm_head` in
separate groups would ask it to shard one tensor twice; keeping both in the root
group means the shared tensor is sharded exactly once. The unit test asserts
`lm_head.weight is embed.weight` and that the parameter count matches the
closed form (which counts the embedding once).

### 3.4 The optimizer is constructed after sharding

`AdamW` allocates state with `torch.zeros_like(param)`. If `param` is a
`Shard(0)` DTensor, the moments are shards too. Constructing the optimizer
before sharding would allocate full-size fp32 `m` and `v` and add ~13 GB per
rank on top of everything else.

`verify_optimizer_sharding()` proves this at startup rather than trusting it:
every optimizer parameter must be a `Shard(0)` DTensor and the local/global
numel ratio must be ~`1/world_size`. The 2-rank CI test then checks the
optimizer state directly (`local_state == 2 * local_params`).

### 3.5 `fused=True` is dropped when parameters are offloaded

The fused AdamW kernel is CUDA-only and needs device-resident parameters.
Offloaded masters are in host memory at `step()` time by construction, so the
script reports the substitution once and uses foreach AdamW. This is a property
of the configuration, not a degradation the user can fix — so it is printed as
information, not as a warning that looks like something broke.

On the GPU-resident path `fused=True` is attempted first, with a rebuild-on-
failure fallback at step 0 (where no optimizer state exists yet, so the rebuild
is lossless).

### 3.6 Checkpointed blocks must see a grad-requiring input

Non-reentrant `torch.utils.checkpoint` only runs a block's backward if the
block output participates in the graph. If the first block's input has no
gradient, FSDP2's post-backward hook never fires and that shard never gets
resharded — memory creeps up every step until the job dies. `_run_block`
detaches and re-arms `requires_grad` on the input so the hook always fires.

The equivalence test (`ckpt` vs plain forward, `atol=1e-4`) catches the
opposite failure: checkpointing that silently changes the math.

### 3.7 Gradient clipping through DTensors

`clip_grad_norm_` is not uniformly available on `FSDPModule` across releases, so
`clip_gradients()` tries it and falls back to an explicitly shard-aware global
norm: sum the squared local shard norms, one scalar all-reduce, then scale each
local shard in place. The reduction buffer follows CUDA when available and
falls back to the shard's own device, which is what makes the same helper work
under NCCL and under gloo/CPU.

### 3.8 Determinism without touching global state

The data stream is seeded per `(seed, rank)` with a dedicated
`torch.Generator`; `(rank, step) -> tokens` is a pure function. The dataset
deliberately does *not* reseed the process-wide RNG — a dataset that mutates
global RNG state makes every other source of randomness in the process depend on
when the loader is iterated. A unit test pins this behaviour.

Rank-local seeds also mean ranks see different batches, which
`--verify-sharding` proves with a tensor all-gather (not `all_gather_object`,
which would pull in a hidden NumPy dependency).

## 4. Memory arithmetic

Per rank, `P = 6.607e9`, world size `W = 4`:

| Component | Formula | GB |
|---|---|---|
| fp32 master weights | `P · 4 / W` | 6.61 |
| fp32 gradients | `P · 4 / W` | 6.61 |
| AdamW `exp_avg` + `exp_avg_sq` | `2 · P · 4 / W` | 13.21 |
| **always-resident subtotal** | | **26.43** |
| largest block, bf16 all-gather | `202.4e6 · 2` | 0.40 |
| second all-gather (backward prefetch) | | 0.40 |
| checkpointed activations | `32 · B·T·d · 2` = 32·2·2048·4096·2 | 1.07 |
| recompute peak inside a block | `B·T·(4d + 2·ffn) · 2` | 0.31 |
| logits, fp32 | `B·T·V · 4` = 2·2048·32000·4 | 0.52 |
| allocator slack | | ~1 |

* **GPU-resident** (`--no-cpu-offload`): 26.43 + ~3.5 + slack ≈ **30 GB/rank**,
  which is why that path gets its own 34 GB gate instead of failing the 18 GB
  offload gate by construction.
* **Offload** (default): the 26.43 GB lives in pinned host memory, the GPU keeps
  the transient ~3.5 GB plus slack ≈ **7 GB/rank** — under the 18 GB gate with
  room for the activation spike at `B=2, T=2048`.
* Host cost of the default path: ~26.4 GB of pinned RAM per rank.

These are analytical, from the table. `--dry-run` prints the measured
`max_memory_allocated` and fails the job if it exceeds the gate, so the claim
becomes a measurement the moment the repo runs on real GPUs.

## 5. Failure modes this code is written against

| # | Failure | Defence |
|---|---|---|
| 1 | uneven shards starve a rank | FSDP2 pads shards; all ranks assert the same global count |
| 2 | bf16 unsupported, silent fp32 fallback | sm_80+ asserts bf16; older cards get fp16 + `GradScaler` |
| 3 | activation memory blows up | per-block non-reentrant checkpointing |
| 4 | checkpoint kills the post-backward hook | input re-armed with `requires_grad` |
| 5 | offload silently disabled by `.to(cuda)` | buffers-only move on the offload path |
| 6 | ranks see identical batches | per-rank seeded generator + `--verify-sharding` |
| 7 | optimizer state replicated, not sharded | ratio check at startup, exact check in the 2-rank test |
| 8 | fused AdamW dispatch failure on DTensors | one-shot rebuild at step 0 |
| 9 | hung job when one rank dies | `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, 30 min timeout |
| 10 | hidden NumPy dependency in collectives | tensor `all_gather`, min/max reductions |

## 6. What CI proves, and what it cannot

Verified on every push, CPU only:

* exact parameter count, analytic vs materialised, for four configs;
* causal masking, GQA expansion and the divisibility guard, RoPE bounds,
  RMSNorm normalisation, `ignore_index` loss semantics;
* checkpointed forward == plain forward; backward reaches every parameter;
  an optimizer step moves the weights; clipping rescales gradients;
* **2 ranks, gloo**: every parameter is a `Shard(0)` DTensor, local shard is
  exactly 1/2, AdamW state is per-shard, loss decreases, ranks agree;
* the real model/loss loop learns a toy task (4.20 → 0.02).

Not verifiable without hardware: the NCCL path, the actual VRAM peak, and
tokens/s. The repository ships the gate (`--dry-run`) instead of a fabricated
number.

## 7. Why FSDP2 and not the alternatives

* **DDP**: replicates params + AdamW state on every rank — 26.4 GB before a
  single activation, which does not fit the 18 GB budget at all.
* **FSDP1**: works, but wraps the model, exposes `no_sync()` and
  `sync_gradients`, and its flat parameter model makes per-module sharding
  policies awkward. FSDP2's DTensor parameters compose with the rest of the
  stack (`torch.distributed.checkpoint`, tensor parallelism, compile) without a
  wrapper in the middle.
* **DeepSpeed ZeRO-3**: excellent, but it is a second framework to install,
  configure and version-match; this repo is about the PyTorch-native way.

## 8. Deliberate non-goals

* **Checkpoint save/load** — the supported FSDP2 path is
  `torch.distributed.checkpoint` with `get_model_state_dict` (DTensor-aware).
  Left out so the diff stays reviewable; bolting on a half-tested I/O path
  would be worse than not having one.
* **Real data** — the dataset is synthetic and rank-sharded on purpose: the
  repo is about the sharding configuration, and a tokenizer would only add
  failure modes.
* **`torch.compile`** — composable with FSDP2, but it changes the memory
  profile enough that the 18 GB gate would need re-deriving.

## 9. Reading

* PyTorch, `torch.distributed.fsdp.fully_shard` and `MixedPrecisionPolicy`
* Rajbhandari et al., *ZeRO* (2019) — the memory decomposition in section 4 is
  ZeRO's, applied to 4 ranks
* Touvron et al., *Llama 2* (2023) — RMSNorm, RoPE, SwiGLU, GQA
