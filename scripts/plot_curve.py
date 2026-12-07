"""Loss-curve rendering for ``scripts/tiny_demo.py``.

Deliberately free of any torch import: this module can be used to re-render a
chart from a saved ``tiny_demo.json`` on a machine without PyTorch (or in a
test), which is exactly how the committed chart is checked.

    python -c "import json,sys; sys.path.insert(0,'scripts'); \
        from pathlib import Path; from plot_curve import plot; \
        d=json.load(open('assets/tiny_demo.json')); \
        plot(d['losses'], Path('assets/loss_curve.svg'), d['peak_lr'], \
             d['params'], d['seconds'])"
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence


def plot(
    losses: Sequence[float],
    out_path: Path,
    peak_lr: float,
    params: int,
    seconds: float,
    vocab_size: int = 64,
) -> bool:
    """Render the training curve to ``out_path``.  Returns False without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - chart is optional
        print("[demo] matplotlib not installed; skipping the SVG plot.")
        return False

    steps = list(range(1, len(losses) + 1))
    ema: list[float] = []
    acc = None
    for value in losses:
        acc = value if acc is None else 0.85 * acc + 0.15 * value
        ema.append(acc)

    fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=110)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.845, bottom=0.135)

    # Headline block, kept out of the axes so it cannot collide with the curve.
    fig.text(
        0.008, 0.965, "Tiny CPU demo — same model and loss as the 6.6B run",
        fontsize=12, color="#0f172a", fontweight="bold", va="top",
    )
    fig.text(
        0.008, 0.912,
        f"{params:,} params · {len(losses)} steps · lr {peak_lr:g} · "
        f"{seconds:.1f}s on CPU · synthetic counting task",
        fontsize=8.8, color="#64748b", va="top",
    )

    uniform = math.log(vocab_size)
    ax.axhline(uniform, color="#94a3b8", lw=1.1, ls=":", zorder=1)
    ax.annotate(
        f"uniform baseline  ln({vocab_size}) = {uniform:.2f}",
        xy=(len(losses) * 0.5, uniform), xytext=(0, 7),
        textcoords="offset points", ha="center", va="bottom",
        fontsize=8.4, color="#64748b",
    )

    ax.plot(steps, losses, color="#c7d2fe", lw=1.3, zorder=2, label="train loss")
    ax.plot(steps, ema, color="#4f46e5", lw=2.1, zorder=3, label="EMA (0.85)")

    ax.scatter([steps[-1]], [losses[-1]], s=24, color="#4f46e5", zorder=4)
    ax.annotate(
        f"{losses[-1]:.4f}", xy=(steps[-1], losses[-1]), xytext=(-8, 11),
        textcoords="offset points", ha="right", fontsize=9, color="#312e81",
        fontweight="bold",
    )

    ax.set_xlabel("optimizer step", fontsize=9.2, color="#334155")
    ax.set_ylabel("cross-entropy loss", fontsize=9.2, color="#334155")
    ax.set_ylim(-0.15, uniform * 1.14)
    ax.set_xlim(0, steps[-1] * 1.02)

    ax.grid(axis="y", color="#e2e8f0", lw=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cbd5e1")
    ax.tick_params(colors="#64748b", labelsize=8.4)
    ax.legend(
        frameon=False, fontsize=8.4, loc="upper right",
        bbox_to_anchor=(1.0, 0.88),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return True
