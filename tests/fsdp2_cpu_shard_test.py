#!/usr/bin/env python3
"""Two-rank FSDP2 sharding test on CPU / gloo.

    torchrun --standalone --nproc_per_node=2 tests/fsdp2_cpu_shard_test.py

No GPU required.  This exercises the *real* sharding code path from
``fsdp_train.py`` (``fully_shard`` per block + root, DTensor parameters, the
optimizer built after sharding) and asserts the properties that make FSDP2
ZeRO-3 rather than just "DDP with extra steps":

  1. every parameter is a ``Shard(0)`` DTensor,
  2. the local shard is ~1/world_size of the global tensor (padded),
  3. AdamW's moments are allocated per shard, not per replica,
  4. forward -> backward -> clip -> step runs and the loss decreases,
  5. all ranks agree on the global parameter count and the loss.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fsdp_train as T  # noqa: E402


def _fail(msg: str) -> None:
    print(f"FAIL: {msg}", flush=True)
    raise SystemExit(1)


def main() -> int:
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    world = dist.get_world_size()

    try:
        if world != 2:
            _fail(f"this test needs 2 ranks, got {world}")
        if T.LEGACY_FSDP1:
            _fail("FSDP2 is unavailable in this torch build")

        torch.manual_seed(0)
        torch.set_num_threads(1)

        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Shard

        mesh = init_device_mesh("cpu", (world,))

        args = T.ModelArgs(
            vocab_size=256,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,      # GQA path
            ffn_hidden=176,
            max_seq_len=32,
        )
        cfg = T.FSDPConfig(
            mesh=mesh,
            mp_policy=T._build_mp_policy(torch.float32),
            offload_policy=None,          # CPU mesh: no pinned-memory offload
            reshard_after_forward=True,   # FULL_SHARD / ZeRO-3
        )

        # ---- 1. build through the real constructor -----------------------
        model = T.LlamaForCausalLM(args, fsdp_cfg=cfg)
        model.train()

        n_params = T.count_parameters(model)
        expected = T.analytic_parameter_count(args)
        if n_params != expected:
            _fail(f"param count {n_params} != analytic {expected}")

        # ---- 2. every parameter is a sharded DTensor ---------------------
        unsharded = []
        for name, param in model.named_parameters():
            if not isinstance(param, DTensor):
                unsharded.append(f"{name} (plain tensor)")
            elif not any(isinstance(p, Shard) for p in param.placements):
                unsharded.append(f"{name} (DTensor, not Shard)")
        if unsharded:
            _fail(f"parameters not sharded: {unsharded[:5]}")

        # ---- 3. optimizer built after sharding; state is per-shard -------
        params = list(model.parameters())
        optimizer = T.build_optimizer(
            params, lr=1e-2, cpu_offload=False, verbose=False
        )
        stats = T.verify_optimizer_sharding(
            model, optimizer, world, torch.device("cpu"), verbose=(rank == 0)
        )
        if stats["sharded_params"] != stats["params"]:
            _fail(f"only {stats['sharded_params']}/{stats['params']} params sharded")
        if not (abs(stats["local_ratio"] - 1.0 / world) < 0.05):
            _fail(f"local/global ratio {stats['local_ratio']:.4f} != 1/{world}")

        # ---- 4. train: forward / backward / clip / step -------------------
        torch.manual_seed(1)
        input_ids = torch.randint(0, args.vocab_size, (2, 8))
        labels = torch.randint(0, args.vocab_size, (2, 8))

        losses = []
        for step in range(8):
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids, labels, grad_ckpt=True)
            loss.backward()

            if step == 0:
                for name, param in model.named_parameters():
                    if param.grad is None:
                        _fail(f"{name} received no gradient")
                    if not any(
                        isinstance(p, Shard) for p in param.grad.placements
                    ):
                        _fail(f"{name}.grad is not sharded")
                print(
                    f"[rank {rank}] gradients are sharded DTensors "
                    f"({len(params)} params)",
                    flush=True,
                )

            grad_norm = T.clip_gradients(model, max_norm=1.0)
            if not torch.isfinite(torch.tensor(grad_norm)):
                _fail("non-finite gradient norm")
            optimizer.step()
            losses.append(float(loss.detach()))

        # AdamW state must be two DTensor moments per parameter, i.e. 1/world
        # the size of a replicated optimizer.
        local_state = 0
        local_params = 0
        for param in params:
            local_params += param.to_local().numel()
            for value in optimizer.state[param].values():
                if isinstance(value, DTensor):
                    local_state += value.to_local().numel()
        if local_state != 2 * local_params:
            _fail(
                f"optimizer state is not sharded: local_state={local_state} "
                f"!= 2 * local_params={2 * local_params}"
            )

        # ---- 5. ranks agree, and the model actually learns ----------------
        # Plain tensor reductions: all_gather_object() pickles through numpy,
        # which torch does not require, so keep this dependency-free.
        lo = torch.tensor([losses[-1]], dtype=torch.float64)
        hi = lo.clone()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX)
        if float(hi - lo) > 1e-5:
            _fail(f"ranks disagree on the loss: min={float(lo):.6f} max={float(hi):.6f}")

        count = torch.tensor([n_params], dtype=torch.int64)
        dist.all_reduce(count, op=dist.ReduceOp.MAX)
        if int(count.item()) != n_params:
            _fail("ranks disagree on the global parameter count")

        if not losses[-1] < losses[0]:
            _fail(f"loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}")

        if rank == 0:
            print(
                f"[fsdp2-cpu] OK world_size={world} params={n_params} "
                f"local_ratio={stats['local_ratio']:.4f} "
                f"loss {losses[0]:.4f} -> {losses[-1]:.4f}",
                flush=True,
            )
        return 0
    finally:
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
