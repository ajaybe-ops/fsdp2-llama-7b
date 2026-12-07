# Contributing

Small repo, short rules.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Before you open a PR

```bash
ruff check .                       # must be clean
python -m pytest -q                # 28 tests, ~2 s
python fsdp_train.py --self-test   # must print "OK"
```

If you touched anything under `tests/fsdp2_cpu_shard_test.py` or the sharding
code path in `fsdp_train.py`, also run:

```bash
torchrun --standalone --nproc_per_node=2 tests/fsdp2_cpu_shard_test.py
```

If you touched the plot or the demo:

```bash
python scripts/tiny_demo.py        # rewrites assets/loss_curve.svg
```

## Ground rules

* **No fabricated numbers.** If a claim needs a 4-GPU box, mark it as
  analytical and keep the `--dry-run` gate honest.
* **Don't add a wrapper.** FSDP2 is composable; a `FSDP(...)` wrapper or a
  `no_sync()` call defeats the point of the design (see `docs/DESIGN.md` §3).
* **Every runtime guard is an exception, not an `assert`** — `assert` is
  stripped under `python -O`.
* **No new hard dependencies.** `torch` (+ `numpy`/`matplotlib` for the
  optional demo) is the whole list.
* **Formatting**: `ruff check` is the contract; there is no formatter gate, so
  match the surrounding style.

## Reporting a bug

Open an issue with the command you ran, the full stdout, `python -c "import
torch; print(torch.__version__, torch.cuda.is_available())"`, and your GPU model
if relevant.
