"""Diagnostic child-cell implementations AB1--AB6.

The ablations are diagnostic records, never rankable cells.  Each function
returns a list of flat rows with the parent cell, the perturbed coordinate and
the metric values; the runner writes them to a separate output tree so they can
never be pooled with a parent cell.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable

import torch
from torch import Tensor

from gcmts.benchmark.cells import load_cell_plans
from gcmts.benchmark.metrics import (
    ctee_metrics,
    evaluate_crl,
    evaluate_ctee,
    evaluate_structure,
)
from gcmts.benchmark.registry import MethodRecord
from gcmts.benchmark.suites import SuiteSpec, SUITES
from gcmts.core.trainer import SimpleTrainer, training_view
from gcmts.data.protocol_suites import (
    NonlinearMixingGenerator,
    RankDeficientMixingGenerator,
)

__all__ = [
    "AblationRow",
    "run_ab1",
    "run_ab2",
    "run_ab3",
    "run_ab4",
    "run_ab5",
    "run_ab6",
]


@dataclass(frozen=True)
class AblationRow:
    ablation: str
    parent_cell: str
    method: str
    suite: str
    seed: int
    factor: str
    level: str
    metrics: dict[str, float]
    provenance: str
    note: str = ""

    def to_row(self) -> dict[str, Any]:
        import json

        return {
            "ablation": self.ablation,
            "parent_cell": self.parent_cell,
            "method": self.method,
            "suite": self.suite,
            "seed": self.seed,
            "factor": self.factor,
            "level": self.level,
            "metrics": json.dumps(self.metrics, sort_keys=True),
            "provenance": self.provenance,
            "note": self.note,
        }


def _fit(
    record: MethodRecord,
    spec: SuiteSpec,
    cell: str,
    seed: int,
    *,
    device: str,
    epochs: int,
    steps: int,
    batch_size: int = 32,
) -> Any:
    torch.manual_seed(seed)
    generator = spec.build(seed)
    validation = spec.build(seed + 100003)
    model = record.factory(spec, cell)
    trainer = SimpleTrainer(
        max_epochs=max(1, epochs),
        lr=1e-3,
        batch_size=batch_size,
        steps_per_epoch=max(1, steps),
        device=device,
        seed=seed,
        scheduler="cosine",
        val_size=128,
        val_every=max(1, epochs),
        log_every=0,
        early_stopping_patience=max(1, epochs),
        restore_best_weights=True,
        kl_warmup_epochs=1 if record.family == "crl" else 0,
    )
    trainer.fit(model, generator, validation)
    return model


def _eval_batch(spec: SuiteSpec, seed: int, n: int = 128) -> Any:
    return spec.build(seed + 200003).sample(n)


def _zeros_like(noise: dict[str, Any]) -> dict[str, Any]:
    reset: dict[str, Any] = {}
    for key, value in noise.items():
        if torch.is_tensor(value):
            reset[key] = torch.zeros_like(value)
        else:
            reset[key] = value
    return reset


def _action(batch: Any, spec: SuiteSpec) -> Tensor:
    if batch.context is not None and "A" in batch.context:
        return batch.context["A"].float()
    return torch.zeros(
        batch.x.shape[0], batch.x.shape[1], spec.treatment_dim, device=batch.x.device
    )


def run_ab1(
    cells: Iterable[str] = ("C7-obs", "C7-graph", "C8"),
    *,
    device: str = "cpu",
    epochs: int = 2,
    steps: int = 8,
    seed_limit: int = 1,
    methods: Iterable[str] | None = None,
) -> list[AblationRow]:
    """AB1: full factual-noise abduction versus reset noise."""

    plans = load_cell_plans()
    rows: list[AblationRow] = []
    for cell_id in cells:
        plan = plans[cell_id]
        for record in plan.methods:
            if record.family != "ctee":
                continue
            if methods and record.name not in set(methods):
                continue
            for spec in plan.available_suites(record):
                for seed in range(min(seed_limit, plan.seeds)):
                    model = _fit(
                        record, spec, cell_id, seed, device=device, epochs=epochs, steps=steps
                    )
                    batch = _eval_batch(spec, seed)
                    full = evaluate_ctee(model, batch, spec)
                    rows.append(
                        AblationRow("AB1", cell_id, record.name, spec.name, seed, "abduction", "full", full, record.implementation_provenance)
                    )
                    try:
                        noise = model.abduction(batch)
                        reset_context = model.action(_zeros_like(noise), {"A": torch.zeros_like(_action(batch, spec))})
                        reset_cf = model.prediction(reset_context, batch.x.shape[1])
                        factual_context = model.action(noise, {"A": _action(batch, spec)})
                        factual_hat = model.prediction(factual_context, batch.x.shape[1])
                        reset = ctee_metrics(reset_cf, factual_hat, batch, spec)
                    except Exception as error:
                        reset = {"error": float("nan")}
                        rows[-1] = replace(rows[-1], note=str(error))
                    rows.append(
                        AblationRow("AB1", cell_id, record.name, spec.name, seed, "abduction", "reset", reset, record.implementation_provenance)
                    )
    return rows


def run_ab2(
    cells: Iterable[str] = ("C7-obs",),
    *,
    device: str = "cpu",
    epochs: int = 2,
    steps: int = 8,
    seed_limit: int = 1,
    methods: Iterable[str] | None = None,
) -> list[AblationRow]:
    """AB2: full history, last-treatment-only, masked history."""

    plans = load_cell_plans()
    rows: list[AblationRow] = []
    for cell_id in cells:
        plan = plans[cell_id]
        for record in plan.methods:
            if record.family != "ctee":
                continue
            if methods and record.name not in set(methods):
                continue
            for spec in plan.available_suites(record):
                for seed in range(min(seed_limit, plan.seeds)):
                    model = _fit(
                        record, spec, cell_id, seed, device=device, epochs=epochs, steps=steps
                    )
                    batch = _eval_batch(spec, seed)
                    action = _action(batch, spec)
                    variants = {
                        "full": action,
                        "last_only": action[:, -1:].expand_as(action).clone(),
                        "masked": torch.cat(
                            [torch.zeros_like(action[:, :-1]), action[:, -1:]], dim=1
                        ),
                    }
                    for level, mutated in variants.items():
                        context = dict(batch.context or {})
                        context["A"] = mutated
                        mutated_batch = replace(batch, context=context)
                        metrics = evaluate_ctee(model, mutated_batch, spec)
                        rows.append(
                            AblationRow("AB2", cell_id, record.name, spec.name, seed, "treatment_history", level, metrics, record.implementation_provenance)
                        )
    return rows


def run_ab3(
    *,
    device: str = "cpu",
    epochs: int = 2,
    steps: int = 8,
    seed_limit: int = 1,
    methods: Iterable[str] | None = None,
) -> list[AblationRow]:
    """AB3: given mechanism, perturbed mechanism, estimated mechanism."""

    plan = load_cell_plans()["C8"]
    rows: list[AblationRow] = []
    for record in plan.methods:
        if methods and record.name not in set(methods):
            continue
        for spec in plan.available_suites(record):
            for seed in range(min(seed_limit, plan.seeds)):
                model = _fit(
                    record, spec, "C8", seed, device=device, epochs=epochs, steps=steps
                )
                batch = _eval_batch(spec, seed)
                rows.append(
                    AblationRow("AB3", "C8", record.name, spec.name, seed, "mechanism", "given", evaluate_ctee(model, batch, spec), record.implementation_provenance)
                )
                if hasattr(model, "transition"):
                    state = copy.deepcopy(model.transition.data)
                    model.transition.data = model.transition.data + 0.1 * torch.randn_like(
                        model.transition.data
                    )
                    rows.append(
                        AblationRow("AB3", "C8", record.name, spec.name, seed, "mechanism", "perturbed", evaluate_ctee(model, batch, spec), record.implementation_provenance)
                    )
                    model.transition.data = state
                    # Replace with an OLS estimate of the latent AR mechanism.
                    x = batch.x[:, :-1].reshape(-1, batch.x.shape[-1])
                    action = _action(batch, spec)[:, 1:].reshape(-1, spec.treatment_dim)
                    target = batch.x[:, 1:].reshape(-1, batch.x.shape[-1])
                    design = torch.cat([x, action], dim=-1)
                    solution = torch.linalg.lstsq(design, target).solution
                    if hasattr(model, "treatment_effect"):
                        model.transition.data = solution[: batch.x.shape[-1], :].T.contiguous()
                        model.treatment_effect.data = solution[batch.x.shape[-1] :, :].T.contiguous()
                        rows.append(
                            AblationRow("AB3", "C8", record.name, spec.name, seed, "mechanism", "estimated", evaluate_ctee(model, batch, spec), record.implementation_provenance)
                        )
    return rows


class _HeavyTailedWrapper:
    """Add Student-t observation noise (violates the Gaussian-noise assumption)."""

    def __init__(self, base: Any, *, df: float = 3.0, scale: float = 0.05, seed: int = 0) -> None:
        self.base = base
        self.df = df
        self.scale = scale
        self.rng = torch.Generator().manual_seed(seed)
        self.observed_dim = base.observed_dim
        self.horizon = base.horizon

    def sample(self, n_samples: int, horizon: int | None = None, **kwargs: Any) -> Any:
        batch = self.base.sample(n_samples, horizon, **kwargs)
        noise = torch.distributions.StudentT(self.df).sample(batch.x.shape)
        return replace(batch, x=batch.x + self.scale * noise)


class _CoarseWrapper:
    """Subsample every ``stride``-th step (violates fine-grained sampling)."""

    def __init__(self, base: Any, *, stride: int = 3) -> None:
        self.base = base
        self.stride = stride
        self.observed_dim = base.observed_dim
        self.horizon = max(1, base.horizon // stride)

    def sample(self, n_samples: int, horizon: int | None = None, **kwargs: Any) -> Any:
        batch = self.base.sample(n_samples, horizon, **kwargs)
        def coarse(value: Any) -> Any:
            if torch.is_tensor(value) and value.ndim >= 2 and value.shape[1] == batch.x.shape[1]:
                return value[:, :: self.stride]
            return value
        return replace(
            batch,
            x=batch.x[:, :: self.stride],
            z=coarse(batch.z) if batch.z is not None else None,
            context={key: coarse(value) for key, value in (batch.context or {}).items()},
            counterfactual=coarse(batch.counterfactual) if batch.counterfactual is not None else None,
        )


def run_ab4(
    *,
    device: str = "cpu",
    epochs: int = 2,
    steps: int = 8,
    seed_limit: int = 1,
    methods: Iterable[str] | None = None,
) -> list[AblationRow]:
    """AB4: one violated assumption at a time."""

    rows: list[AblationRow] = []
    variants: dict[str, tuple[SuiteSpec, str]] = {}
    base = SUITES["nonlinear_mixing_suite"]
    variants["stationarity_violated"] = (
        replace(
            base,
            factory=lambda seed: NonlinearMixingGenerator(persistence=0.95, seed=seed),
            note="persistence=0.95",
        ),
        "C2",
    )
    variants["gaussian_noise_violated"] = (
        replace(
            base,
            factory=lambda seed: _HeavyTailedWrapper(
                NonlinearMixingGenerator(seed=seed), seed=seed
            ),
            note="Student-t(3) noise",
        ),
        "C2",
    )
    variants["injective_mixing_violated"] = (
        replace(
            SUITES["caring_rank_deficient"],
            note="rank-deficient mixing",
        ),
        "C2",
    )
    variants["coarse_sampling_violated"] = (
        replace(
            base,
            factory=lambda seed: _CoarseWrapper(NonlinearMixingGenerator(seed=seed)),
            note="stride=3 sub-sampling",
        ),
        "C2",
    )
    plans = load_cell_plans()
    for level, (spec, cell_id) in variants.items():
        plan = plans[cell_id]
        for record in plan.methods:
            if record.family != "crl":
                continue
            if methods and record.name not in set(methods):
                continue
            for seed in range(min(seed_limit, 2)):
                try:
                    model = _fit(
                        record, spec, cell_id, seed, device=device, epochs=epochs, steps=steps
                    )
                    batch = _eval_batch(spec, seed)
                    metrics = evaluate_crl(model, batch, spec)
                    if not metrics:
                        metrics = evaluate_structure(model, batch, spec)
                except Exception as error:
                    metrics = {"error": float("nan")}
                    rows.append(
                        AblationRow("AB4", cell_id, record.name, spec.name, seed, "assumption", level, metrics, record.implementation_provenance, str(error))
                    )
                    continue
                rows.append(
                    AblationRow("AB4", cell_id, record.name, spec.name, seed, "assumption", level, metrics, record.implementation_provenance, spec.note)
                )
    return rows


def run_ab5(
    *,
    device: str = "cpu",
    epochs: int = 2,
    steps: int = 8,
    seed_limit: int = 1,
    methods: Iterable[str] | None = None,
) -> list[AblationRow]:
    """AB5: true / shuffled / permuted / withheld intervention targets."""

    plan = load_cell_plans()["C5"]
    rows: list[AblationRow] = []
    for record in plan.methods:
        if methods and record.name not in set(methods):
            continue
        for spec in plan.suites:
            for seed in range(min(seed_limit, plan.seeds)):
                model = _fit(
                    record, spec, "C5", seed, device=device, epochs=epochs, steps=steps
                )
                batch = _eval_batch(spec, seed)
                targets = batch.context.get("I") if batch.context else None
                if targets is None:
                    continue
                variants = {"true": targets}
                shuffled = targets.clone()
                index = torch.randperm(shuffled.shape[1])
                shuffled[:, :] = shuffled[:, index]
                variants["shuffled_time"] = shuffled
                permuted = targets.clone()
                columns = torch.randperm(permuted.shape[-1])
                permuted = permuted[..., columns]
                variants["permuted_targets"] = permuted
                variants["withheld"] = torch.zeros_like(targets)
                for level, value in variants.items():
                    context = dict(batch.context or {})
                    context["I"] = value
                    metrics = evaluate_crl(model, replace(batch, context=context), spec)
                    rows.append(
                        AblationRow("AB5", "C5", record.name, spec.name, seed, "intervention_target", level, metrics, record.implementation_provenance)
                    )
    return rows


def run_ab6(
    *,
    device: str = "cpu",
    epochs: int = 2,
    steps: int = 8,
    seed_limit: int = 1,
    methods: Iterable[str] | None = None,
) -> list[AblationRow]:
    """AB6: re-score the same predictions with alternative estimators."""

    from gcmts.benchmark.metrics import _mcc_spearman, _r2_linear
    from gcmts.evaluation.metrics import EdgeAUPRCMetric, MCCMetric, R2DiagMetric, SHDMetric

    plans = load_cell_plans()
    rows: list[AblationRow] = []
    for cell_id in ("C1-obs", "C3", "C7-obs"):
        plan = plans[cell_id]
        for record in plan.methods:
            if methods and record.name not in set(methods):
                continue
            for spec in plan.available_suites(record):
                for seed in range(min(seed_limit, 1)):
                    model = _fit(
                        record, spec, cell_id, seed, device=device, epochs=epochs, steps=steps
                    )
                    batch = _eval_batch(spec, seed)
                    metrics: dict[str, float] = {}
                    if record.family == "crl" and batch.z is not None:
                        with torch.no_grad():
                            z = model.encode(batch.x, batch.context)
                        pearson = MCCMetric()(z, batch.z).value
                        spearman = _mcc_spearman(z, batch.z)
                        r2_nonlinear = R2DiagMetric()(z, batch.z).value
                        r2_linear_value = _r2_linear(z, batch.z)
                        metrics.update(
                            {
                                "mcc_pearson": pearson,
                                "mcc_spearman": spearman,
                                "mcc_delta": spearman - pearson,
                                "r2_nonlinear": r2_nonlinear,
                                "r2_linear": r2_linear_value,
                                "r2_delta": r2_linear_value - r2_nonlinear,
                            }
                        )
                    adjacency = model.get_latent_adjacency()
                    target = batch.adjacency
                    if adjacency is not None and target is not None:
                        aligned = SHDMetric(aligned=True)(adjacency, target).value
                        plain = SHDMetric(aligned=False)(adjacency, target).value
                        metrics.update(
                            {
                                "shd_aligned": aligned,
                                "shd_plain": plain,
                                "shd_delta": plain - aligned,
                                "auprc": EdgeAUPRCMetric()(adjacency.abs(), target.abs()).value,
                            }
                        )
                    if record.family == "ctee":
                        metrics = evaluate_ctee(model, batch, spec)
                        metrics["mae_rmse_delta"] = metrics.get("cf_mae_long", float("nan")) - metrics.get(
                            "nrmse", float("nan")
                        )
                    finite = [value for value in metrics.values() if math.isfinite(value)]
                    agreement = 1.0 - abs(metrics.get("mcc_delta", 0.0))
                    metrics["conclusion_agreement"] = max(0.0, agreement)
                    rows.append(
                        AblationRow("AB6", cell_id, record.name, spec.name, seed, "estimator", "alternative", metrics, record.implementation_provenance)
                    )
    return rows
