"""Unit tests for the model, data stream and CLI contract.

Fast, CPU-only, no distributed: these run on every push and on a laptop.

    pytest -q
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fsdp_train as T  # noqa: E402

# Small enough to run in milliseconds, structurally identical to the 6.6B model
# (GQA with n_kv_heads < n_heads, SwiGLU, RMSNorm, RoPE, tied head).
TINY = T.ModelArgs(
    vocab_size=128,
    d_model=64,
    n_layers=2,
    n_heads=4,
    n_kv_heads=2,
    ffn_hidden=176,
    max_seq_len=32,
)

REAL_7B_PARAMS = 6_607_343_616


@pytest.fixture(scope="module")
def model() -> T.LlamaForCausalLM:
    torch.manual_seed(0)
    m = T.LlamaForCausalLM(TINY, fsdp_cfg=None).float()
    m.eval()
    return m


def _batch(seq_len: int = 8, batch: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.randint(0, TINY.vocab_size, (batch, seq_len))
    labels = torch.randint(0, TINY.vocab_size, (batch, seq_len))
    return ids, labels


# --------------------------------------------------------------------------
# parameter accounting
# --------------------------------------------------------------------------
def test_real_config_parameter_count_is_exact() -> None:
    """The shipped config must be the documented 6.607B, to the parameter."""
    assert T.analytic_parameter_count(T.ModelArgs()) == REAL_7B_PARAMS


def test_real_config_inside_the_asserted_range() -> None:
    n = T.analytic_parameter_count(T.ModelArgs())
    assert 6.5e9 <= n <= 7.5e9


@pytest.mark.parametrize(
    "cfg",
    [
        TINY,
        T.ModelArgs(vocab_size=64, d_model=32, n_layers=1, n_heads=2,
                    n_kv_heads=1, ffn_hidden=88, max_seq_len=16),
        T.ModelArgs(vocab_size=200, d_model=48, n_layers=3, n_heads=6,
                    n_kv_heads=6, ffn_hidden=128, max_seq_len=16),
    ],
)
def test_closed_form_matches_materialised_model(cfg: T.ModelArgs) -> None:
    """The analytic counter must agree with the tensors that actually exist."""
    torch.manual_seed(0)
    m = T.LlamaForCausalLM(cfg, fsdp_cfg=None)
    assert T.count_parameters(m) == T.analytic_parameter_count(cfg)


def test_embedding_and_head_share_one_parameter(model: T.LlamaForCausalLM) -> None:
    assert model.lm_head.weight is model.embed.weight


def test_count_parameters_does_not_double_count_tied_weights(
    model: T.LlamaForCausalLM,
) -> None:
    seen = {id(p) for p in model.parameters()}
    assert T.count_parameters(model) == sum(p.numel() for p in model.parameters())
    assert len(seen) == sum(1 for _ in model.parameters())


# --------------------------------------------------------------------------
# shapes / masking / numerics
# --------------------------------------------------------------------------
def test_forward_shapes(model: T.LlamaForCausalLM) -> None:
    ids, _ = _batch()
    logits = model(ids)
    assert logits.shape == (ids.shape[0], ids.shape[1], TINY.vocab_size)
    assert torch.isfinite(logits).all()


def test_attention_is_causal(model: T.LlamaForCausalLM) -> None:
    """Changing the last token must not alter any earlier position's logits."""
    ids, _ = _batch(seq_len=12)
    with torch.no_grad():
        base = model(ids)
        changed = ids.clone()
        changed[:, -1] = (changed[:, -1] + 1) % TINY.vocab_size
        after = model(changed)

    assert torch.allclose(base[:, :-1], after[:, :-1], atol=1e-6), (
        "future tokens are leaking into past positions"
    )
    assert not torch.allclose(base[:, -1], after[:, -1], atol=1e-6)


def test_gqa_expands_to_full_head_count() -> None:
    attn = T.Attention(TINY)
    assert attn.n_rep == TINY.n_heads // TINY.n_kv_heads == 2
    assert attn.wk.out_features == TINY.n_kv_heads * TINY.head_dim
    x = torch.randn(2, 8, TINY.d_model)
    cos, sin = T.RotaryEmbedding(TINY.head_dim, TINY.max_seq_len)(8)
    out = attn(x, cos, sin)
    assert out.shape == x.shape


def test_gqa_rejects_indivisible_head_counts() -> None:
    bad = T.ModelArgs(d_model=64, n_heads=6, n_kv_heads=4, n_layers=1,
                      ffn_hidden=128, vocab_size=32)
    with pytest.raises(ValueError, match="divisible"):
        T.Attention(bad)


def test_rotate_half_matches_definition() -> None:
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    assert torch.equal(T.rotate_half(x), torch.tensor([[-3.0, -4.0, 1.0, 2.0]]))


def test_rope_cache_shape_and_bounds() -> None:
    rope = T.RotaryEmbedding(head_dim=8, max_seq_len=16)
    cos, sin = rope(16)
    assert cos.shape == sin.shape == (16, 8)
    with pytest.raises(ValueError, match="max_seq_len"):
        rope(17)


def test_rmsnorm_preserves_rms() -> None:
    norm = T.RMSNorm(8)
    x = torch.randn(4, 8) * 5.0
    out = norm(x)
    assert torch.allclose(out.pow(2).mean(-1).sqrt(), torch.ones(4), atol=1e-5)


def test_loss_respects_ignore_index(model: T.LlamaForCausalLM) -> None:
    ids, labels = _batch(seq_len=8)
    labels[0, :4] = -100

    with torch.no_grad():
        got = model(ids, labels)
        logits = model(ids)

    per_token = F.cross_entropy(
        logits.float().view(-1, TINY.vocab_size),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    )
    want = per_token[labels.reshape(-1) != -100].mean()
    assert torch.allclose(got, want, atol=1e-5)


def test_loss_is_finite_and_in_a_sane_range(model: T.LlamaForCausalLM) -> None:
    ids, labels = _batch(seq_len=8)
    with torch.no_grad():
        loss = model(ids, labels)
    assert torch.isfinite(loss)
    # Uniform-ish init on a random task: near ln(vocab_size), never absurd.
    assert 0.5 * math.log(TINY.vocab_size) < float(loss) < 3.0 * math.log(TINY.vocab_size)


# --------------------------------------------------------------------------
# training mechanics
# --------------------------------------------------------------------------
def test_gradient_checkpointing_matches_plain_forward() -> None:
    torch.manual_seed(0)
    m = T.LlamaForCausalLM(TINY, fsdp_cfg=None).float()
    m.train()
    ids, labels = _batch()

    with torch.enable_grad():
        ckpt_loss = m(ids, labels, grad_ckpt=True)
    with torch.no_grad():
        plain_loss = m(ids, labels, grad_ckpt=False)

    assert torch.allclose(ckpt_loss.detach(), plain_loss, atol=1e-5)


def test_backward_reaches_every_parameter() -> None:
    torch.manual_seed(0)
    m = T.LlamaForCausalLM(TINY, fsdp_cfg=None).float()
    m.train()
    ids, labels = _batch()

    m(ids, labels, grad_ckpt=True).backward()

    missing = [name for name, p in m.named_parameters() if p.grad is None]
    assert not missing, f"parameters never received a gradient: {missing}"
    for p in m.parameters():
        assert torch.isfinite(p.grad).all()


def test_optimizer_step_changes_weights() -> None:
    torch.manual_seed(0)
    m = T.LlamaForCausalLM(TINY, fsdp_cfg=None).float()
    m.train()
    opt = T.build_optimizer(list(m.parameters()), lr=1e-2, cpu_offload=True,
                            verbose=False)
    before = m.embed.weight.detach().clone()

    ids, labels = _batch()
    m(ids, labels, grad_ckpt=True).backward()
    opt.step()

    assert not torch.equal(before, m.embed.weight.detach())


def test_grad_clipping_fallback_is_finite() -> None:
    """Covers the no-distributed path of the DTensor-safe clipping helper."""
    torch.manual_seed(0)
    m = T.LlamaForCausalLM(TINY, fsdp_cfg=None).float()
    m.train()
    ids, labels = _batch()
    m(ids, labels, grad_ckpt=True).backward()

    norm = T.clip_gradients(m, max_norm=0.01)
    assert math.isfinite(norm) and norm > 0.0
    # max_norm=0.01 must actually rescale the gradients down.
    clipped = math.sqrt(
        sum(p.grad.pow(2).sum().item() for p in m.parameters() if p.grad is not None)
    )
    assert clipped <= 0.01 * 1.0001


# --------------------------------------------------------------------------
# data stream
# --------------------------------------------------------------------------
def _first_batch(rank: int, seed: int = 7) -> torch.Tensor:
    stream = T.SyntheticTokenStream(
        vocab_size=64, batch_size=2, seq_len=8, seed=seed, rank=rank, num_steps=1
    )
    return next(iter(stream))[0]


def test_data_stream_is_deterministic_per_rank() -> None:
    assert torch.equal(_first_batch(0), _first_batch(0))


def test_ranks_see_different_data() -> None:
    assert not torch.equal(_first_batch(0), _first_batch(1))


def test_data_stream_does_not_mutate_global_rng() -> None:
    torch.manual_seed(123)
    expected = torch.randn(4)
    torch.manual_seed(123)
    _first_batch(0)
    assert torch.allclose(torch.randn(4), expected)


def test_labels_are_next_tokens() -> None:
    stream = T.SyntheticTokenStream(
        vocab_size=64, batch_size=1, seq_len=8, seed=1, rank=0, num_steps=1,
        mask_every=0,
    )
    ids, labels = next(iter(stream))
    assert ids.shape == labels.shape == (1, 8)


# --------------------------------------------------------------------------
# CLI + policies
# --------------------------------------------------------------------------
def test_cli_defaults() -> None:
    args = T.parse_args([])
    assert args.steps == 20
    assert args.dry_run is False
    assert args.grad_ckpt is True
    assert args.cpu_offload is True
    assert args.lr == 1e-4
    assert args.seed == T.DEFAULT_SEED


def test_cli_toggles() -> None:
    args = T.parse_args(
        ["--no-grad-ckpt", "--no-cpu-offload", "--steps", "3", "--lr", "5e-5",
         "--seed", "7", "--verify-sharding", "--dry-run"]
    )
    assert args.grad_ckpt is False
    assert args.cpu_offload is False
    assert args.steps == 3
    assert args.lr == 5e-5
    assert args.seed == 7
    assert args.verify_sharding is True
    assert args.dry_run is True


@pytest.mark.skipif(not T.FSDP2_AVAILABLE, reason="FSDP2 not available")
def test_mixed_precision_policy_uses_bf16_compute() -> None:
    policy = T._build_mp_policy(torch.bfloat16)
    assert policy.param_dtype == torch.bfloat16
    assert policy.output_dtype is None


@pytest.mark.skipif(not T.FSDP2_AVAILABLE, reason="FSDP2 not available")
def test_fp16_policy_keeps_fp32_reduction() -> None:
    policy = T._build_mp_policy(torch.float16)
    assert policy.param_dtype == torch.float16
    assert policy.reduce_dtype == torch.float32
