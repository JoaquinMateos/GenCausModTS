#!/usr/bin/env python
"""Benchmark one TDRL training step under prior chunk/vectorisation settings."""

from __future__ import annotations

import argparse
import os
import time

import torch

from gcmts.causal_representation_learning.methods.tdrl_official import TDRLOfficial
from gcmts.core.trainer import training_view
from gcmts.data.synthetic import TDRLGenerator


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--obs-dim", type=int, default=6)
    parser.add_argument("--fix-dim", type=int, default=1)
    parser.add_argument("--chg-dim", type=int, default=1)
    parser.add_argument("--obs-latent-dim", type=int, default=1)
    parser.add_argument("--n-regimes", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=0, help="0 uses the adaptive default")
    parser.add_argument("--vectorize", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.chunk > 0:
        os.environ["GCMTS_TDRL_PRIOR_CHUNK"] = str(args.chunk)
    else:
        os.environ.pop("GCMTS_TDRL_PRIOR_CHUNK", None)
    if args.vectorize != "auto":
        os.environ["GCMTS_TDRL_VECTORIZE"] = "1" if args.vectorize == "on" else "0"
    else:
        os.environ.pop("GCMTS_TDRL_VECTORIZE", None)
    generator = TDRLGenerator(
        observed_dim=args.obs_dim,
        fix_dim=args.fix_dim,
        chg_dim=args.chg_dim,
        obs_dim=args.obs_latent_dim,
        horizon=args.horizon,
        n_regimes=args.n_regimes,
        seed=0,
    )
    from gcmts.core.trainer import move_batch

    batch = move_batch(training_view(generator.sample(args.batch_size)), torch.device(args.device))
    model = TDRLOfficial(
        observed_dim=args.obs_dim,
        latent_fix_dim=args.fix_dim,
        latent_dyn_dim=args.chg_dim,
        latent_obs_dim=args.obs_latent_dim,
        u_dim=args.n_regimes,
        max_lag=1,
    ).to(args.device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(args.warmup):
        optimiser.zero_grad(set_to_none=True)
        outputs = model.forward(batch)
        loss = model.loss(outputs, batch)["loss"]
        loss.backward()
        optimiser.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(args.steps):
        optimiser.zero_grad(set_to_none=True)
        outputs = model.forward(batch)
        loss = model.loss(outputs, batch)["loss"]
        loss.backward()
        optimiser.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / args.steps
    print(
        f"chunk={args.chunk or 'auto'} vectorize={args.vectorize} "
        f"batch={args.batch_size} horizon={args.horizon} "
        f"seconds_per_step={seconds:.4f} loss={loss.item():.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
