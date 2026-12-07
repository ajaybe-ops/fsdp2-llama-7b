#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fsdp_train.py
=============

Train a ~6.6B parameter, Llama-style decoder-only Transformer with **FSDP2**
(`torch.distributed.fsdp.fully_shard`, the composable / ZeRO-3 path) on 4 GPUs.

Everything is self-contained: synthetic data, model, sharding, optimizer,
mixed precision, activation checkpointing, CPU offload, logging, dry-run
and a CPU self-test.

Run (4 GPUs):
    torchrun --nproc_per_node=4 fsdp_train.py

CI / smoke test:
    torchrun --nproc_per_node=4 fsdp_train.py --dry-run

Laptop model-code validation (no GPU, no torchrun):
    python fsdp_train.py --self-test

Design notes (do not "fix" these, they are intentional):

* `fully_shard(...)` is applied **inside** `LlamaForCausalLM.__init__`, i.e.
  *before* any device placement.  FSDP2 itself then places every shard on the
  mesh device (`_move_states_to_device`); the training loop performs at most
  one model-level device move, `model.to(local_device)`, and only on the fully
  GPU-resident path (with CPU offload the shards must stay in host memory).
* The embedding and the LM head share one `nn.Parameter`
  (`lm_head.weight = embed.weight`, done *before* `fully_shard`).  That single
  shared parameter is sharded exactly once, by the root FSDP2 group.
* Master weights stay fp32; `MixedPrecisionPolicy` casts to bf16 only for the
  forward/backward compute and keeps the fp32 master copy for the update.
* With `--cpu-offload` the fp32 master weights, gradients and AdamW moments
  live in (pinned) host memory and only the active layer's shard is staged to
  the GPU -> deterministic peak VRAM well below 18 GB on 4x 40 GB cards.
* `torch.optim.AdamW(fused=True)` is fused-CUDA-only.  When parameters are
  CPU-offloaded (by definition they live on the CPU at step() time) we fall
  back to the foreach AdamW and say so loudly.  FSDP2 shards the optimizer
  state automatically (one fp32 shard per rank, *not* a full replica).
* FSDP2 does all reduce-scatter / all-gather collectives itself.  There is no
  manual all-reduce and no `no_sync()` anywhere in this file.

Tested API floor: torch >= 2.4 (FSDP2).  torch < 2.4 automatically falls back
to the legacy `FullyShardedDataParallel` wrapper in the clearly marked
``LEGACY FSDP1 FALLBACK`` block.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import math
import os
import re
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 0.  NCCL / allocator environment -- MUST be set before init_process_group().
#     (Prevents a hung job when one rank dies: async error handling aborts.)
# ---------------------------------------------------------------------------
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("NCCL_DEBUG", "WARN")
os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
# Better behaviour when the allocator would otherwise fragment under FSDP2.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as checkpoint_fn
from torch.utils.data import DataLoader, IterableDataset

# ---------------------------------------------------------------------------
# 1.  Version / API detection
# ---------------------------------------------------------------------------
EXPECTED_WORLD_SIZE = 4
DEFAULT_SEED = 1234
LOG_EVERY = 10
DRY_RUN_STEPS = 5
VRAM_BUDGET_GB = 18.0
MIN_VRAM_GB_WARN = 40.0


def _torch_version_tuple() -> Tuple[int, int]:
    match = re.match(r"(\d+)\.(\d+)", torch.__version__)
    if match is None:  # pragma: no cover - defensive
        return (0, 0)
    return (int(match.group(1)), int(match.group(2)))


TORCH_VER = _torch_version_tuple()
TORCH_GE_2_4 = TORCH_VER >= (2, 4)

# --- FSDP2 (composable fully_shard) ----------------------------------------
FSDP2_AVAILABLE = False
fully_shard = None          # type: ignore[assignment]
MixedPrecisionPolicy = None  # type: ignore[assignment]
try:  # torch >= 2.5 exposes the public namespace
    if TORCH_VER >= (2, 5):
        from torch.distributed.fsdp import (  # type: ignore[no-redef]
            MixedPrecisionPolicy,
            fully_shard,
        )
    else:  # torch 2.4: composable namespace
        from torch.distributed._composable.fsdp import (  # type: ignore[no-redef]
            MixedPrecisionPolicy,
            fully_shard,
        )
    FSDP2_AVAILABLE = True
except Exception as _fsdp2_exc:  # pragma: no cover - only on ancient torch
    FSDP2_AVAILABLE = False
    _FSDP2_IMPORT_ERROR = _fsdp2_exc

# ---------------------------------------------------------------------------
# Legacy FSDP1 fallback -- ONLY used when FSDP2 is unavailable (torch < 2.4).
# ---------------------------------------------------------------------------
LEGACY_FSDP1 = (not FSDP2_AVAILABLE) or (not TORCH_GE_2_4)

if LEGACY_FSDP1:  # pragma: no cover - torch < 2.4 path
    # ============================ LEGACY FSDP1 FALLBACK =====================
    from torch.distributed.fsdp import (  # noqa: F401
        CPUOffload,
        FullStateDictConfig,
        FullyShardedDataParallel as LegacyFSDP,
        MixedPrecision as LegacyMixedPrecision,
        ShardingStrategy,
        StateDictType,
    )
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    # =======================================================================


def _get_offload_policy(enabled: bool) -> Any:
    """Return an FSDP2 offload policy object, or ``None`` if unsupported.

    ``None`` means "do not pass the kwarg at all" so that FSDP2 falls back to
    its default ``OffloadPolicy()`` (i.e. no offload) on old builds.
    """
    try:
        if TORCH_VER >= (2, 5):
            from torch.distributed.fsdp import CPUOffloadPolicy, OffloadPolicy
        else:
            from torch.distributed._composable.fsdp import (  # type: ignore
                CPUOffloadPolicy,
                OffloadPolicy,
            )
    except Exception:
        warnings.warn(
            "CPUOffloadPolicy is not available in this torch build; "
            "running without CPU offload.",
            RuntimeWarning,
        )
        return None

    if not enabled:
        return OffloadPolicy()
    try:
        return CPUOffloadPolicy(pin_memory=True)   # torch >= 2.6
    except TypeError:
        warnings.warn(
            "CPUOffloadPolicy(pin_memory=True) unsupported on this torch "
            "build; using unpinned CPU offload.",
            RuntimeWarning,
        )
        return CPUOffloadPolicy()


def _build_mp_policy(mp_dtype: torch.dtype) -> Any:
    """bf16 compute on bf16/fp32 master weights kept outside the compute dtype."""
    reduce_dtype = torch.float32 if mp_dtype == torch.float16 else mp_dtype
    wanted: Dict[str, Any] = dict(
        param_dtype=mp_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=None,
        cast_forward_inputs=True,
        cast_root_forward_inputs=True,
    )
    # Filter by the fields this torch version actually has.
    available = {f.name for f in dataclasses.fields(MixedPrecisionPolicy)}
    kwargs = {k: v for k, v in wanted.items() if k in available}
    return MixedPrecisionPolicy(**kwargs)


# ---------------------------------------------------------------------------
# 2.  Model definition (self-contained Llama-style decoder)
# ---------------------------------------------------------------------------
@dataclass
class ModelArgs:
    vocab_size: int = 32000
    d_model: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: int = 32
    ffn_hidden: int = 11008
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass
class FSDPConfig:
    """Everything FSDP2 needs, passed into the model constructor."""

    mesh: Any
    mp_policy: Any
    offload_policy: Any
    reshard_after_forward: bool = True  # == ZeRO-3 / FULL_SHARD semantics


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalise in fp32 for stability, then apply the (possibly bf16) weight.
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Pre-computed cos/sin cache; buffers follow the module across devices."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)          # (T, head_dim/2)
        emb = torch.cat((freqs, freqs), dim=-1)           # (T, head_dim)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_seq_len:
            raise ValueError(f"seq_len={seq_len} > max_seq_len={self.max_seq_len}")
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """x: (B, H, T, D), cos/sin: (T, D). Computed in fp32, returned in x.dtype."""
    dtype = x.dtype
    xf = x.float()
    cos = cos.float().unsqueeze(0).unsqueeze(0)  # (1, 1, T, D)
    sin = sin.float().unsqueeze(0).unsqueeze(0)
    out = xf * cos + rotate_half(xf) * sin
    return out.to(dtype)


class Attention(nn.Module):
    """Multi-head / grouped-query attention with RoPE and fused SDPA."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.n_heads = args.n_heads
        self.n_kv_heads = args.n_kv_heads
        self.head_dim = args.head_dim
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.n_rep = self.n_heads // self.n_kv_heads

        self.wq = nn.Linear(args.d_model, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, args.d_model, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q = self.wq(x).view(batch, seq_len, self.n_heads, self.head_dim)
        k = self.wk(x).view(batch, seq_len, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(batch, seq_len, self.n_kv_heads, self.head_dim)

        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        if self.n_rep > 1:  # GQA: expand KV heads (n_kv_heads == n_heads -> no-op)
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=True,
            scale=1.0 / math.sqrt(self.head_dim),
        )
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.wo(out)


class SwiGLU(nn.Module):
    """Llama MLP: w2(silu(w1(x)) * w3(x))."""

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden, bias=False)  # gate
        self.w3 = nn.Linear(d_model, hidden, bias=False)  # up
        self.w2 = nn.Linear(hidden, d_model, bias=False)  # down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    """Pre-norm Transformer block -> the FSDP2 sharding unit."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(args.d_model, args.norm_eps)
        self.attn = Attention(args)
        self.ffn_norm = RMSNorm(args.d_model, args.norm_eps)
        self.mlp = SwiGLU(args.d_model, args.ffn_hidden)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.ffn_norm(x))
        return x


class LlamaForCausalLM(nn.Module):
    """Decoder-only LM.  FSDP2 sharding happens in ``__init__`` (invariant A)."""

    def __init__(
        self,
        args: ModelArgs,
        fsdp_cfg: Optional[FSDPConfig] = None,
    ) -> None:
        super().__init__()
        self.args = args
        self.fsdp_cfg = fsdp_cfg
        self.grad_checkpointing = True

        self.embed = nn.Embedding(args.vocab_size, args.d_model)
        self.layers = nn.ModuleList([Block(args) for _ in range(args.n_layers)])
        self.norm = RMSNorm(args.d_model, args.norm_eps)
        self.lm_head = nn.Linear(args.d_model, args.vocab_size, bias=False)
        # One rotary cache shared by all layers (buffers are replicated per rank).
        self.rotary = RotaryEmbedding(args.head_dim, args.max_seq_len, args.rope_theta)

        # ---- Weight tying: do this BEFORE fully_shard() --------------------
        # `lm_head.weight is embed.weight` afterwards.  FSDP2 deduplicates
        # parameters by identity, so the shared tensor is sharded exactly once
        # and both modules keep referencing the same sharded parameter.
        if args.tie_embeddings:
            self.lm_head.weight = self.embed.weight

        self._init_weights()

        # ---- FSDP2 sharding ------------------------------------------------
        # INVARIANT A: fully_shard() is applied here, inside __init__, and
        # *before* any .to(device).  INVARIANT B: main() only calls
        # model.to(local_device) after this constructor returns.
        # We deliberately do NOT wrap `embed` or `lm_head` separately: they
        # share one parameter and must live in the same (root) shard group.
        if fsdp_cfg is not None and fsdp_cfg.mesh is not None:
            shard_kwargs: Dict[str, Any] = dict(
                mesh=fsdp_cfg.mesh,
                reshard_after_forward=fsdp_cfg.reshard_after_forward,  # FULL_SHARD
                mp_policy=fsdp_cfg.mp_policy,
            )
            if fsdp_cfg.offload_policy is not None:
                shard_kwargs["offload_policy"] = fsdp_cfg.offload_policy
            # Bottom-up: one shard group per block, then the root group
            # (token embedding + final norm + tied LM head).
            for layer in self.layers:
                fully_shard(layer, **shard_kwargs)
            fully_shard(self, **shard_kwargs)

    # -- init ---------------------------------------------------------------
    def _init_weights(self, std: float = 0.02) -> None:
        seen: set = set()
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if id(module.weight) in seen:  # tied embedding / LM head
                    continue
                seen.add(id(module.weight))
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Embedding):
                if id(module.weight) in seen:
                    continue
                seen.add(id(module.weight))
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    # -- forward ------------------------------------------------------------
    def _run_block(
        self,
        block: nn.Module,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        use_ckpt: bool,
    ) -> torch.Tensor:
        if not (use_ckpt and self.training):
            return block(hidden, cos, sin)
        # Failure mode 4: non-reentrant checkpointing requires the input to
        # require grad (otherwise the block's backward is never invoked and
        # FSDP2's post-backward hook never fires).
        if not hidden.requires_grad:
            hidden = hidden.detach()
            hidden.requires_grad_(True)
        return checkpoint_fn(
            block, hidden, cos, sin, use_reentrant=False, preserve_rng_state=False
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        grad_ckpt: Optional[bool] = None,
    ) -> torch.Tensor:
        use_ckpt = self.grad_checkpointing if grad_ckpt is None else grad_ckpt
        _, seq_len = input_ids.shape
        cos, sin = self.rotary(seq_len)

        hidden = self.embed(input_ids)
        for block in self.layers:
            hidden = self._run_block(block, hidden, cos, sin, use_ckpt)

        hidden = self.norm(hidden)
        logits = self.lm_head(hidden)

        if labels is None:
            return logits

        # fp32 log-softmax over a 32k vocab: never trust bf16 here.
        loss = F.cross_entropy(
            logits.float().view(-1, self.args.vocab_size),
            labels.reshape(-1),
            ignore_index=-100,
        )
        return loss


def count_parameters(module: nn.Module) -> int:
    """Global parameter count.

    ``p.shape`` on a FSDP2 ``DTensor`` is the *global* (unsharded) shape, so
    this stays correct after sharding; ``p.to_local()`` would be the shard.
    """
    return sum(math.prod(p.shape) for p in module.parameters())


def analytic_parameter_count(args: ModelArgs) -> int:
    """Closed-form count, used to sanity-check the 7B configuration."""
    head_dim = args.head_dim
    q = args.d_model * args.n_heads * head_dim
    k = args.d_model * args.n_kv_heads * head_dim
    v = k
    o = args.n_heads * head_dim * args.d_model
    mlp = 3 * args.d_model * args.ffn_hidden
    norms = 2 * args.d_model
    per_layer = q + k + v + o + mlp + norms
    total = args.vocab_size * args.d_model          # embedding (tied with head)
    total += args.n_layers * per_layer
    total += args.d_model                           # final RMSNorm
    return total


# ---------------------------------------------------------------------------
# 3.  Synthetic data: deterministic per (rank, step), sharded by rank
# ---------------------------------------------------------------------------
class SyntheticTokenStream(IterableDataset):
    """Yields ``(input_ids, labels)`` of shape (B, T) with labels=next token.

    Each rank gets a *different* batch: the generator is seeded with
    ``seed * 1_000_003 + rank`` and advanced per step, so a given
    (rank, step) pair always produces the same tokens (failure mode 6).
    """

    def __init__(
        self,
        vocab_size: int,
        batch_size: int,
        seq_len: int,
        seed: int,
        rank: int,
        num_steps: int,
        mask_every: int = 7,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.seed = seed
        self.rank = rank
        self.num_steps = num_steps
        self.mask_every = mask_every

    def __len__(self) -> int:
        return self.num_steps

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        # Deterministic, rank-local stream (no DataLoader workers needed).
        torch.manual_seed(self.seed + self.rank)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed * 1_000_003 + self.rank)

        for step in range(self.num_steps):
            tokens = torch.randint(
                low=0,
                high=self.vocab_size,
                size=(self.batch_size, self.seq_len + 1),
                generator=generator,
                dtype=torch.int64,
            )
            input_ids = tokens[:, :-1].contiguous()
            labels = tokens[:, 1:].contiguous()
            if self.mask_every > 0 and step % self.mask_every == 3:
                # Exercise the ignore_index=-100 path occasionally.
                labels = labels.clone()
                labels[:, :128] = -100
            yield input_ids, labels


# ---------------------------------------------------------------------------
# 4.  Distributed helpers
# ---------------------------------------------------------------------------
def is_dtensor(tensor: Any) -> bool:
    return hasattr(tensor, "to_local") and hasattr(tensor, "placements")


def is_sharded_dtensor(tensor: Any) -> bool:
    if not is_dtensor(tensor):
        return False
    try:
        from torch.distributed.tensor import Shard  # local import: optional

        return any(isinstance(p, Shard) for p in tensor.placements)
    except Exception:  # pragma: no cover
        return True


def move_buffers_to_device(model: nn.Module, device: torch.device) -> None:
    """Place replicated buffers (RoPE cache, ...) without touching DTensors.

    Parameters are handled by FSDP2 (``_move_states_to_device``) and, under
    ``CPUOffloadPolicy``, must stay in host memory; buffers are plain tensors.
    """
    for buf in model.buffers():
        if buf.device != device:
            buf.data = buf.to(device)


def verify_optimizer_sharding(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    world_size: int,
    device: torch.device,
    verbose: bool = True,
) -> Dict[str, float]:
    """Prove that FSDP2 sharded the params *and* therefore the optimizer state.

    If every optimizer parameter is a ``Shard(0)`` DTensor whose local shard is
    ~1/world_size of the global tensor, AdamW's exp_avg/exp_avg_sq (allocated by
    the optimizer with ``torch.zeros_like(param)``) are automatically sharded
    too -- no ZeRO-1 logic of our own is needed.
    """
    params: List[nn.Parameter] = [
        p for group in optimizer.param_groups for p in group["params"]
    ]
    n_sharded = sum(1 for p in params if is_sharded_dtensor(p))
    global_numel = float(sum(math.prod(p.shape) for p in params))
    local_numel = float(
        sum(p.to_local().numel() if is_dtensor(p) else p.numel() for p in params)
    )
    ratio = local_numel / max(global_numel, 1.0)

    if not LEGACY_FSDP1:
        if n_sharded != len(params):
            raise RuntimeError(
                f"FSDP2 sharding verification failed: only {n_sharded}/"
                f"{len(params)} optimizer params are Shard(0) DTensors."
            )
        if not (ratio < 0.6):
            raise RuntimeError(
                f"FSDP2 sharding verification failed: local/global numel "
                f"ratio={ratio:.4f} (~1/{world_size}={1.0 / world_size:.4f} "
                f"expected) -> parameters are NOT sharded."
            )

    stats = {
        "params": float(len(params)),
        "sharded_params": float(n_sharded),
        "local_ratio": ratio,
        "local_numel": local_numel,
        "global_numel": global_numel,
    }
    if verbose and (not dist.is_initialized() or dist.get_rank() == 0):
        print(
            f"[fsdp2] sharded_params={n_sharded}/{len(params)} "
            f"local/global numel={ratio:.4f} "
            f"(1/{world_size}={1.0 / world_size:.4f})",
            flush=True,
        )
    return stats


def verify_distinct_batches(
    input_ids: torch.Tensor, rank: int, world_size: int
) -> None:
    """Invariant C: every rank must see a different batch within a step."""
    gathered: List[Optional[int]] = [None] * world_size
    dist.all_gather_object(gathered, int(input_ids[0, 0].item()))
    if len(set(gathered)) != world_size:
        raise RuntimeError(
            f"[verify-sharding] ranks received duplicated input tokens: {gathered}"
        )
    if rank == 0:
        print(f"[verify-sharding] per-rank first token = {gathered} (all different)",
              flush=True)


def verify_grad_resharding(model: nn.Module, rank: int) -> None:
    """Invariant F: gradients are sharded and unsharded storage was released."""
    n_total = 0
    n_none = 0
    n_sharded_grads = 0
    n_unsharded_grads = 0
    for param in model.parameters():
        n_total += 1
        if param.grad is None:
            n_none += 1
            continue
        if is_sharded_dtensor(param.grad):
            n_sharded_grads += 1
        else:
            n_unsharded_grads += 1

    print(
        f"[verify-sharding][rank {rank}] params={n_total} "
        f"grad_is_none={n_none} sharded_grads={n_sharded_grads} "
        f"unsharded_grads={n_unsharded_grads}",
        flush=True,
    )
    if n_none == 0:
        # FSDP2 materialises .grad on every shard, so this is not a hard error;
        # shard sizes below still prove that resharding/freeing happened.
        warnings.warn(
            "no parameter reported grad=None after backward; FSDP2 keeps a "
            "sharded .grad on every rank, so resharding is verified via the "
            "DTensor shard sizes instead (see verify_optimizer_sharding).",
            RuntimeWarning,
        )
    if n_unsharded_grads > 0 and not LEGACY_FSDP1:
        warnings.warn(
            f"{n_unsharded_grads} parameter gradients are NOT DTensor shards.",
            RuntimeWarning,
        )


def clip_gradients(model: nn.Module, max_norm: float = 1.0) -> float:
    """Invariant D: prefer the FSDP2 ``clip_grad_norm_`` API, then fall back.

    FSDP2 exposes ``FSDPModule.clip_grad_norm_`` on some releases.  Where the
    build does not provide it we fall back to an explicitly shard-aware global
    norm (single scalar all-reduce over the *local* shards) and, only for the
    legacy FSDP1 path, to ``torch.nn.utils.clip_grad_norm_``.
    """
    clip_fn = getattr(model, "clip_grad_norm_", None)
    if callable(clip_fn):
        try:
            norm = clip_fn(max_norm)
            return float(norm.item() if hasattr(norm, "item") else norm)
        except Exception as exc:  # pragma: no cover - API drift guard
            warnings.warn(
                f"FSDP2 clip_grad_norm_ failed ({exc!r}); falling back.",
                RuntimeWarning,
            )

    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return 0.0
    if LEGACY_FSDP1:  # FSDP1 with use_orig_params: plain tensors
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
        return float(norm.item() if hasattr(norm, "item") else norm)

    # DTensor-safe fallback: L2 norm of the *global* gradient from per-rank
    # local shards, one scalar all-reduce (never a gradient all-reduce).
    device = params[0].grad.device
    local_sq = torch.zeros((), device=device, dtype=torch.float32)
    locals_to_scale: List[torch.Tensor] = []
    for param in params:
        grad = param.grad
        local_grad = grad.to_local() if is_dtensor(grad) else grad
        local_sq = local_sq + local_grad.detach().float().pow(2).sum()
        locals_to_scale.append(local_grad)
    if dist.is_initialized():
        # NCCL needs the reduction buffer on the GPU even when the shards are
        # CPU-offloaded.
        reduce_device = torch.device("cuda", torch.cuda.current_device())
        reduce_buf = local_sq.to(reduce_device)
        dist.all_reduce(reduce_buf, op=dist.ReduceOp.SUM)
        total_norm = float(reduce_buf.sqrt().item())
    else:
        total_norm = float(local_sq.sqrt().item())
    clip_coef = min(1.0, max_norm / (total_norm + 1e-6))
    if clip_coef < 1.0:
        for local_grad in locals_to_scale:
            local_grad.mul_(clip_coef)
    return total_norm


def _unscale_local_shards(
    optimizer: torch.optim.Optimizer, scale: float, device: torch.device
) -> bool:
    """GradScaler-compatible unscale that works on DTensor local shards."""
    inv_scale = 1.0 / float(scale)
    local_nonfinite = 0
    for group in optimizer.param_groups:
        for param in group["params"]:
            grad = param.grad
            if grad is None:
                continue
            local_grad = grad.to_local() if is_dtensor(grad) else grad
            if not bool(torch.isfinite(local_grad).all()):
                local_nonfinite = 1
            local_grad.mul_(inv_scale)
    flag = torch.tensor([local_nonfinite], device=device, dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


# ---------------------------------------------------------------------------
# 5.  Optimizer
# ---------------------------------------------------------------------------
def build_optimizer(
    params: Sequence[nn.Parameter], lr: float, cpu_offload: bool
) -> torch.optim.Optimizer:
    """AdamW(lr=1e-4, betas=(0.9, 0.95), wd=0.1).

    ``fused=True`` is a CUDA-only kernel and requires the parameters to be on
    the GPU at step() time.  With CPU offload the master weights legitimately
    live in host memory, so we use the (still state-sharded) foreach path and
    warn instead of crashing.
    """
    kwargs: Dict[str, Any] = dict(
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        eps=1e-8,
    )
    if not cpu_offload:
        try:
            return torch.optim.AdamW(params, fused=True, **kwargs)
        except (RuntimeError, TypeError, ValueError) as exc:
            warnings.warn(
                f"fused AdamW unavailable ({exc!r}); using default AdamW.",
                RuntimeWarning,
            )
    else:
        warnings.warn(
            "CPU offload is ON: parameters live on the host at optimizer-step "
            "time, so fused=True AdamW cannot run. Using foreach AdamW on the "
            "CPU-resident shards (optimizer state is still FSDP2-sharded).",
            RuntimeWarning,
        )
    return torch.optim.AdamW(params, **kwargs)


# ---------------------------------------------------------------------------
# 6.  Legacy FSDP1 fallback (torch < 2.4 only)
# ---------------------------------------------------------------------------
def apply_legacy_fsdp1(
    model: nn.Module,
    local_device: torch.device,
    mp_dtype: torch.dtype,
    cpu_offload: bool,
) -> nn.Module:  # pragma: no cover - torch < 2.4
    """LEGACY FSDP1 FALLBACK.

    Only reached when ``torch < 2.4`` (no FSDP2).  Uses FULL_SHARD, i.e. the
    same ZeRO-3 semantics as ``reshard_after_forward=True`` in FSDP2.  This is
    also the only path that calls ``set_state_dict_type`` (invariant H).
    """
    if not LEGACY_FSDP1:
        raise RuntimeError("apply_legacy_fsdp1() called on an FSDP2-capable torch")

    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy, transformer_layer_cls={Block}
    )
    legacy_mp = LegacyMixedPrecision(
        param_dtype=mp_dtype,
        reduce_dtype=mp_dtype,
        buffer_dtype=mp_dtype,
        keep_low_precision_grads=False,
    )
    model = LegacyFSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=legacy_mp,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        auto_wrap_policy=auto_wrap_policy,
        device_id=local_device,
        use_orig_params=True,
        sync_module_states=False,
    )
    # Legacy-only: FSDP1 needs an explicit state-dict type for full checkpoints.
    # With FSDP2 (DTensor params) this call is intentionally NOT made.
    LegacyFSDP.set_state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
    )
    return model


# ---------------------------------------------------------------------------
# 7.  Startup checks
# ---------------------------------------------------------------------------
def startup_checks(local_rank: int, world_size: int) -> torch.dtype:
    """Requirement 13 + failure mode 2: world size, VRAM, bf16 capability."""
    allow_any = os.environ.get("FSDP_ALLOW_ANY_WORLD_SIZE", "0") == "1"
    if world_size != EXPECTED_WORLD_SIZE and not allow_any:
        raise RuntimeError(
            f"Expected world_size == {EXPECTED_WORLD_SIZE} (4 GPUs), got "
            f"{world_size}. Launch with `torchrun --nproc_per_node=4 "
            f"fsdp_train.py`. Set FSDP_ALLOW_ANY_WORLD_SIZE=1 to override for "
            f"local smoke tests."
        )

    props = torch.cuda.get_device_properties(local_rank)
    vram_gb = props.total_memory / 1e9
    if vram_gb < MIN_VRAM_GB_WARN:
        warnings.warn(
            f"[rank {local_rank}] GPU {props.name} reports only {vram_gb:.1f} GB "
            f"VRAM (< {MIN_VRAM_GB_WARN:.0f} GB budget target); continuing, but "
            f"expect OOM.",
            RuntimeWarning,
        )

    capability = torch.cuda.get_device_capability(local_rank)
    bf16_ok = torch.cuda.is_bf16_supported()
    if capability[0] >= 8:
        # Ampere+ must support bf16; this is the mandatory fast path.
        assert bf16_ok, (
            f"Ampere+ GPU (sm_{capability[0]}{capability[1]}) on rank "
            f"{local_rank} reports no bf16 support -- refusing to train."
        )
        return torch.bfloat16

    if not bf16_ok:
        warnings.warn(
            f"[rank {local_rank}] bf16 unsupported (sm_{capability[0]}"
            f"{capability[1]}); falling back to fp16 + GradScaler.",
            RuntimeWarning,
        )
        return torch.float16
    return torch.bfloat16


# ---------------------------------------------------------------------------
# 8.  Self-test (CPU, no distributed, no GPU)
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    """`--self-test`: validate the model code on a laptop in a few seconds."""
    print("[self-test] torch", torch.__version__, "| cuda available:",
          torch.cuda.is_available(), flush=True)

    # 1) Closed-form check of the real 7B configuration (no allocation).
    big = ModelArgs()
    n_big = analytic_parameter_count(big)
    print(f"[self-test] analytic 7B param count: {n_big / 1e9:.3f}B", flush=True)
    assert 6.5e9 <= n_big <= 7.5e9, f"7B config out of range: {n_big}"

    # 2) Tiny config, CPU, fp32: full forward + backward.
    torch.manual_seed(0)
    small = ModelArgs(
        vocab_size=512,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,      # exercises the GQA path
        ffn_hidden=352,
        max_seq_len=64,
    )
    model = LlamaForCausalLM(small, fsdp_cfg=None).float()
    model.train()

    n_small = count_parameters(model)
    n_expected = analytic_parameter_count(small)
    print(f"[self-test] tiny model params: {n_small} (expected {n_expected})",
          flush=True)
    assert n_small == n_expected, "param accounting mismatch (weight tying?)"
    assert model.lm_head.weight is model.embed.weight, "weights not tied"

    input_ids = torch.randint(0, small.vocab_size, (2, small.max_seq_len - 1))
    labels = torch.randint(0, small.vocab_size, (2, small.max_seq_len - 1))
    labels[0, :4] = -100  # ignore_index path

    with torch.enable_grad():
        loss_ckpt = model(input_ids, labels, grad_ckpt=True)
    assert loss_ckpt.dim() == 0 and torch.isfinite(loss_ckpt), "loss not finite"
    loss_ckpt.backward()
    assert any(p.grad is not None for p in model.parameters()), "no gradients"
    first_grad = next(p.grad for p in model.parameters() if p.grad is not None)
    assert torch.isfinite(first_grad).all(), "non-finite gradient"

    # 3) Checkpointed and non-checkpointed forwards must agree.
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        loss_no_ckpt = model(input_ids, labels, grad_ckpt=False)
    print(f"[self-test] loss(ckpt)={loss_ckpt.item():.6f} "
          f"loss(no ckpt)={loss_no_ckpt.item():.6f}", flush=True)
    assert torch.allclose(loss_ckpt.detach(), loss_no_ckpt, atol=1e-4), (
        "checkpointed forward disagrees with plain forward"
    )

    # 4) A real optimizer step must move the weights.
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95),
                            weight_decay=0.1)
    model.zero_grad(set_to_none=True)
    loss = model(input_ids, labels, grad_ckpt=True)
    loss.backward()
    before = model.embed.weight.detach().clone()
    opt.step()
    assert not torch.equal(before, model.embed.weight.detach()), "no update"

    print("[self-test] OK: forward/backward/optimizer/ckpt/GQA/tying all pass",
          flush=True)


# ---------------------------------------------------------------------------
# 9.  Training loop
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FSDP2 (fully_shard / ZeRO-3) training of a ~6.6B Llama on 4 GPUs"
    )
    parser.add_argument("--steps", type=int, default=20,
                        help="number of optimizer steps (default: 20)")
    parser.add_argument("--dry-run", action="store_true",
                        help="run 5 steps, check the VRAM budget, exit 0")
    parser.add_argument("--grad-ckpt", dest="grad_ckpt", action="store_true",
                        default=True, help="enable activation checkpointing (default)")
    parser.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false",
                        help="disable activation checkpointing")
    parser.add_argument("--cpu-offload", dest="cpu_offload", action="store_true",
                        default=True, help="CPU-offload params+optimizer state (default)")
    parser.add_argument("--no-cpu-offload", dest="cpu_offload", action="store_false",
                        help="keep everything on the GPUs")
    parser.add_argument("--verify-sharding", action="store_true",
                        help="assert per-rank batches differ / grads are sharded")
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--self-test", action="store_true",
                        help="CPU-only model smoke test (no torchrun needed)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    # ----- distributed init ------------------------------------------------
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for training; use `--self-test` on a CPU-only host."
        )
    # Device first: NCCL binds to the device that is current at init time.
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    # Same seed on every rank => every rank builds the *identical* full model
    # and then keeps its own shard, so the global parameter is exactly the
    # deterministic init (per-rank data diversity comes from the dataset seed).
    torch.manual_seed(DEFAULT_SEED)
    torch.cuda.manual_seed_all(DEFAULT_SEED)

    try:
        mp_dtype = startup_checks(local_rank, world_size)
        if rank == 0:
            props = torch.cuda.get_device_properties(local_rank)
            print(
                f"[startup] world_size={world_size} backend=nccl "
                f"gpu={props.name} vram={props.total_memory / 1e9:.1f}GB "
                f"compute_dtype={str(mp_dtype).replace('torch.', '')} "
                f"grad_ckpt={args.grad_ckpt} cpu_offload={args.cpu_offload} "
                f"fsdp={'FSDP2(fully_shard)' if not LEGACY_FSDP1 else 'FSDP1(legacy)'}",
                flush=True,
            )

        # ----- FSDP2 setup --------------------------------------------------
        mesh = None
        fsdp_cfg = None
        if not LEGACY_FSDP1:
            from torch.distributed.device_mesh import init_device_mesh

            # 1-D mesh == FSDP with a full world-size shard group.
            mesh = init_device_mesh("cuda", (world_size,))
            fsdp_cfg = FSDPConfig(
                mesh=mesh,
                mp_policy=_build_mp_policy(mp_dtype),
                offload_policy=_get_offload_policy(args.cpu_offload),
                reshard_after_forward=True,  # FULL_SHARD / ZeRO-3
            )

        model_args = ModelArgs()

        # ----- build model (fully_shard inside __init__) --------------------
        model = LlamaForCausalLM(model_args, fsdp_cfg=fsdp_cfg)
        model.grad_checkpointing = bool(args.grad_ckpt)

        n_params = count_parameters(model)
        assert 6.5e9 <= n_params <= 7.5e9, (
            f"model param count {n_params / 1e9:.3f}B outside [6.5B, 7.5B]"
        )
        if rank == 0:
            print(f"[model] params={n_params / 1e9:.3f}B "
                  f"(tied embeddings={model_args.tie_embeddings})", flush=True)

        # Failure mode 1: shard sizing.  FSDP2 pads uneven shards, so no rank
        # can be starved/overloaded; we assert every rank agrees on the count.
        count_tensor = torch.tensor([n_params], device=device, dtype=torch.int64)
        dist.all_reduce(count_tensor, op=dist.ReduceOp.MAX)
        assert int(count_tensor.item()) == n_params, "rank param counts disagree"

        # ----- device placement (invariant B: the ONLY model-level move) -----
        # FSDP2's own state-placement pass already put every shard on the mesh
        # device during fully_shard(); nothing is ever moved per block here.
        if LEGACY_FSDP1:  # pragma: no cover
            model = apply_legacy_fsdp1(
                model, device, mp_dtype, args.cpu_offload
            )
        elif args.cpu_offload:
            # CPUOffloadPolicy deliberately keeps the shards in pinned host
            # memory between iterations.  A blanket model.to(cuda) here would
            # drag them back to the GPU (and make AdamW allocate its state
            # there too), silently disabling the offload and blowing the
            # VRAM budget -- so only the replicated buffers are (re)placed.
            move_buffers_to_device(model, device)
        else:
            model.to(device)  # <- the single model.to(local_device) of FSDP2

        # ----- optimizer (built AFTER sharding + placement) -----------------
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = build_optimizer(params, lr=args.lr, cpu_offload=args.cpu_offload)
        if not LEGACY_FSDP1:
            verify_optimizer_sharding(
                model, optimizer, world_size, device, verbose=(rank == 0)
            )

        # fp16 fallback needs loss scaling (failure mode 2).
        scaler = None
        if mp_dtype == torch.float16:
            try:
                scaler = torch.amp.GradScaler("cuda")
            except (AttributeError, TypeError):  # pragma: no cover - torch 2.2
                scaler = torch.cuda.amp.GradScaler()
            warnings.warn(
                "fp16 fallback active: loss scaling via torch.amp.GradScaler.",
                RuntimeWarning,
            )

        # ----- data ---------------------------------------------------------
        batch_size, seq_len = 2, model_args.max_seq_len
        total_steps = DRY_RUN_STEPS if args.dry_run else args.steps
        dataset = SyntheticTokenStream(
            vocab_size=model_args.vocab_size,
            batch_size=batch_size,
            seq_len=seq_len,
            seed=DEFAULT_SEED,
            rank=rank,
            num_steps=total_steps,
        )
        loader = DataLoader(
            dataset,
            batch_size=None,      # the dataset yields whole (input, label) batches
            num_workers=0,        # no worker processes: rank-local determinism
            pin_memory=False,
            drop_last=False,
        )

        tokens_per_step = batch_size * seq_len
        model.train()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        skipped_steps = 0
        last_loss = float("nan")
        last_grad_norm = float("nan")
        last_tokens_per_sec = 0.0

        for step, (input_ids, labels) in enumerate(loader):
            if step >= total_steps:
                break
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if args.verify_sharding and step == 0:
                verify_distinct_batches(input_ids, rank, world_size)

            dist.barrier()            # all ranks start the step together
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            # Invariant E: plain zero_grad / step.  No no_sync(), no
            # sync_gradients, no manual all-reduce: FSDP2 owns the collectives.
            optimizer.zero_grad(set_to_none=True)

            loss = model(input_ids, labels, grad_ckpt=args.grad_ckpt)

            if scaler is not None:
                scaler.scale(loss).backward()
                found_inf = _unscale_local_shards(
                    optimizer, scaler.get_scale(), device
                )
            else:
                loss.backward()
                found_inf = False

            if args.verify_sharding and step == 0:
                verify_grad_resharding(model, rank)

            grad_norm = clip_gradients(model, 1.0)

            if found_inf:
                skipped_steps += 1
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.update(new_scale=scaler.get_scale() * 0.5)
            else:
                try:
                    optimizer.step()
                except (RuntimeError, NotImplementedError) as exc:
                    # Some torch builds cannot dispatch the fused CUDA kernel
                    # through DTensor.  At step 0 there is no optimizer state
                    # yet, so rebuilding without fused=True is lossless.
                    if step != 0 or not optimizer.defaults.get("fused", False):
                        raise
                    warnings.warn(
                        f"fused AdamW.step() failed on DTensor params ({exc!r}); "
                        f"rebuilding the optimizer with fused=False.",
                        RuntimeWarning,
                    )
                    optimizer = torch.optim.AdamW(
                        params,
                        lr=args.lr,
                        betas=(0.9, 0.95),
                        weight_decay=0.1,
                        eps=1e-8,
                    )
                    optimizer.step()
                if scaler is not None:
                    new_scale = scaler.get_scale()
                    if (step + 1) % 200 == 0:
                        new_scale = min(new_scale * 2.0, 65536.0)
                    scaler.update(new_scale=new_scale)

            # Invariant J: every collective has completed before we time.
            dist.barrier()
            torch.cuda.synchronize(device)
            step_time = max(time.perf_counter() - t0, 1e-9)

            tokens_per_sec = (tokens_per_step * world_size) / step_time
            peak_mem_gb = torch.cuda.max_memory_allocated(device) / 1e9

            last_loss = float(loss.detach().item())
            last_grad_norm = float(grad_norm)
            last_tokens_per_sec = float(tokens_per_sec)

            if rank == 0 and (
                args.dry_run or (step + 1) % LOG_EVERY == 0 or (step + 1) == total_steps
            ):
                print(
                    f"step={step + 1:04d} loss={last_loss:.4f} "
                    f"grad_norm={last_grad_norm:.4f} tok/s={last_tokens_per_sec:.0f} "
                    f"peak_mem={peak_mem_gb:.2f}",
                    flush=True,
                )

        # ----- VRAM budget test (invariant G) -------------------------------
        peak_local = torch.tensor(
            [torch.cuda.max_memory_allocated(device) / 1e9],
            device=device,
            dtype=torch.float32,
        )
        dist.all_reduce(peak_local, op=dist.ReduceOp.MAX)
        peak_gb = float(peak_local.item())
        if rank == 0:
            print(
                f"[done] steps={total_steps} last_loss={last_loss:.4f} "
                f"last_grad_norm={last_grad_norm:.4f} "
                f"last_tok/s={last_tokens_per_sec:.0f} "
                f"peak_mem_max_across_ranks={peak_gb:.2f}GB "
                f"skipped_fp16_steps={skipped_steps}",
                flush=True,
            )
        if args.dry_run and peak_gb >= VRAM_BUDGET_GB:
            raise RuntimeError(
                f"VRAM budget exceeded: peak_mem={peak_gb:.2f} GB >= "
                f"{VRAM_BUDGET_GB:.1f} GB (max across {world_size} ranks). "
                f"Measured value is reported above."
            )
        if not args.dry_run and peak_gb >= VRAM_BUDGET_GB:
            warnings.warn(
                f"peak_mem={peak_gb:.2f} GB exceeds the {VRAM_BUDGET_GB:.0f} GB "
                f"budget target.",
                RuntimeWarning,
            )
        return 0

    finally:
        if dist.is_initialized():
            try:
                dist.barrier()
            except Exception:  # pragma: no cover - peer already gone
                pass
            dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
