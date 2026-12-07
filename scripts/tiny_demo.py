#!/usr/bin/env python3
"""Tiny CPU demo: train the real model code on a synthetic task, plot the loss.

    python scripts/tiny_demo.py

Why this exists
---------------
The 6.6B / 4-GPU run needs hardware nobody has in CI, so the repository would
otherwise ship no training curve at all.  This script trains a small model
(``d_model=128``, 4 layers) with the *same* ``LlamaForCausalLM``, the same
cross-entropy loss and the same gradient-checkpointing path as
``fsdp_train.py``, on a task that is actually learnable:

    token[b, t] = (offset[b] + t) mod vocab

i.e. "predict the next number".  A random-token stream would only let the model
learn the unigram distribution and the curve would sit flat at ln(vocab) --
which would look like a bug.  The counting task instead gives a curve that
falls to ~0, which is the honest way to show the training loop works.

Writes ``assets/loss_curve.svg`` and ``assets/tiny_demo.json``.  Runs in well
under a minute on a laptop CPU, no GPU and no torchrun.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fsdp_train as T  # noqa: E402

CONFIG = T.ModelArgs(
    vocab_size=64,
    d_model=128,
    n_layers=4,
    n_heads=4,
    n_kv_heads=2,      # GQA
    ffn_hidden=352,
    max_seq_len=64,
)


def batch(batch_size: int, seq_len: int, generator: torch.Generator):
    """A learnable next-token task: sequences are (offset + t) mod vocab."""
    offsets = torch.randint(
        0, CONFIG.vocab_size, (batch_size, 1), generator=generator
    )
    positions = torch.arange(seq_len + 1).unsqueeze(0)
    tokens = (offsets + positions) % CONFIG.vocab_size
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


def lr_at(step: int, steps: int, peak_lr: float, warmup: int) -> float:
    if step < warmup:
        return peak_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def plot(losses, out_path: Path, peak_lr: float, params: int, seconds: float) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - chart is optional
        print("[demo] matplotlib not installed; skipping the SVG plot.")
        return False

    steps = list(range(1, len(losses) + 1))
    ema, acc = [], None
    for value in losses:
        acc = value if acc is None else 0.85 * acc + 0.15 * value
        ema.append(acc)

    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=110)
    fig.patch.set_facecolor("white")

    uniform = math.log(CONFIG.vocab_size)
    ax.axhline(uniform, color="#94a3b8", lw=1.2, ls=":", zorder=1)
    ax.annotate(
        f"uniform baseline  ln({CONFIG.vocab_size}) = {uniform:.2f}",
        xy=(steps[-1], uniform), xytext=(-6, 8), textcoords="offset points",
        ha="right", va="bottom", fontsize=8.5, color="#64748b",
    )

    ax.plot(steps, losses, color="#c7d2fe", lw=1.4, zorder=2, label="train loss")
    ax.plot(steps, ema, color="#4f46e5", lw=2.2, zorder=3, label="EMA (0.85)")

    ax.scatter([steps[-1]], [losses[-1]], s=26, color="#4f46e5", zorder=4)
    ax.annotate(
        f"{losses[-1]:.4f}", xy=(steps[-1], losses[-1]), xytext=(-8, 12),
        textcoords="offset points", ha="right", fontsize=9, color="#312e81",
        fontweight="bold",
    )

    ax.set_xlabel("optimizer step", fontsize=9.5, color="#334155")
    ax.set_ylabel("cross-entropy loss", fontsize=9.5, color="#334155")
    ax.set_title(
        "Tiny CPU demo — same model/loss code as the 6.6B run",
        fontsize=11.5, color="#0f172a", loc="left", pad=12,
    )
    ax.text(
        0.0, 1.015,
        f"{params:,} params · {len(losses)} steps · lr {peak_lr:g} · "
        f"{seconds:.1f}s on CPU · synthetic counting task",
        transform=ax.transAxes, fontsize=8.5, color="#64748b", va="bottom",
    )
    ax.grid(axis="y", color="#e2e8f0", lw=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cbd5e1")
    ax.tick_params(colors="#64748b", labelsize=8.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "assets")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    model = T.LlamaForCausalLM(CONFIG, fsdp_cfg=None).float()
    model.train()
    params = T.count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1
    )

    generator = torch.Generator().manual_seed(args.seed)
    tokens_per_step = args.batch_size * args.seq_len

    print(f"[demo] params={params:,} steps={args.steps} "
          f"batch={args.batch_size}x{args.seq_len} lr={args.lr:g} "
          f"torch={torch.__version__}", flush=True)

    losses = []
    started = time.perf_counter()
    for step in range(args.steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, args.steps, args.lr, warmup=5)

        input_ids, labels = batch(args.batch_size, args.seq_len, generator)
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids, labels, grad_ckpt=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(float(loss.detach()))
        if (step + 1) % 10 == 0 or step == 0 or step + 1 == args.steps:
            print(f"step={step + 1:03d} loss={losses[-1]:.4f} "
                  f"lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)

    seconds = time.perf_counter() - started
    out_svg = args.out_dir / "loss_curve.svg"
    out_json = args.out_dir / "tiny_demo.json"

    plotted = plot(losses, out_svg, args.lr, params, seconds)

    metrics = {
        "params": params,
        "config": {
            "vocab_size": CONFIG.vocab_size,
            "d_model": CONFIG.d_model,
            "n_layers": CONFIG.n_layers,
            "n_heads": CONFIG.n_heads,
            "n_kv_heads": CONFIG.n_kv_heads,
            "ffn_hidden": CONFIG.ffn_hidden,
            "max_seq_len": CONFIG.max_seq_len,
        },
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "peak_lr": args.lr,
        "seed": args.seed,
        "device": "cpu",
        "torch": torch.__version__,
        "seconds": round(seconds, 2),
        "tokens_per_sec": round(tokens_per_step * args.steps / seconds, 1),
        "loss_first": round(losses[0], 4),
        "loss_last": round(losses[-1], 4),
        "uniform_baseline": round(math.log(CONFIG.vocab_size), 4),
        "losses": [round(value, 5) for value in losses],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"[demo] loss {losses[0]:.4f} -> {losses[-1]:.4f} in {seconds:.1f}s "
          f"({metrics['tokens_per_sec']:.0f} tok/s)", flush=True)
    print(f"[demo] wrote {out_json.name}"
          + (f" and {out_svg.name}" if plotted else ""), flush=True)

    if not losses[-1] < losses[0] * 0.5:
        print("[demo] WARNING: loss did not halve; the loop may be broken.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
