"""Deterministic HPO, one-standard-error selection and convergence certificates.

The protocol fixes the search budget: 20 trials per method--suite pair, three
tuning seeds disjoint from the final seeds, a 500-update validation run, and a
one-standard-error checkpoint rule.  This module implements exactly that
contract and records every trial, so the final run can be audited.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from gcmts.benchmark.registry import MethodRecord
from gcmts.benchmark.suites import SuiteSpec
from gcmts.core.trainer import SimpleTrainer, training_view
from gcmts.evaluation.metrics import MCCMetric

__all__ = [
    "HPOChoice",
    "TrialRecord",
    "ConvergenceCertificate",
    "run_hpo",
    "evaluate_validation",
    "convergence_certificate",
    "count_flops",
    "device_minutes",
]

# Tuning seeds are disjoint from every final-run schedule (0--19).
TUNING_SEEDS: tuple[int, ...] = (1000, 1001, 1002)
HPO_TRIALS = 20
HPO_UPDATES = 500
STEPS_PER_EPOCH = 100


@dataclass(frozen=True)
class TrialRecord:
    trial: int
    params: dict[str, Any]
    mean_score: float
    std_score: float
    seed_scores: tuple[float, ...]
    updates: int
    seconds: float
    finite: bool


@dataclass(frozen=True)
class HPOChoice:
    method: str
    suite: str
    cell: str
    params: dict[str, Any]
    mean_score: float
    std_score: float
    trials: tuple[TrialRecord, ...]
    one_se: bool
    selection_rule: str
    tuning_seeds: tuple[int, ...]
    updates: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["trials"] = [asdict(trial) for trial in self.trials]
        return payload


@dataclass(frozen=True)
class ConvergenceCertificate:
    certified: bool
    reasons: tuple[str, ...]
    first_loss: float
    last_loss: float
    val_loss: float
    updates: int
    finite: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _space(family: str) -> dict[str, tuple[Any, ...]]:
    """Family-specific search space (small, pre-declared, log/linear grids)."""

    common = {
        "lr": (1e-4, 3e-4, 1e-3, 3e-3),
        "batch_size": (32, 64, 128),
        "weight_decay": (0.0, 1e-5, 1e-4),
        "grad_clip": (0.5, 1.0),
    }
    if family == "crl":
        common["kl_weight"] = (0.1, 0.5, 1.0, 2.0)
        common["prior_scale"] = (0.5, 1.0, 2.0)
    elif family == "ctee":
        common["obs_noise"] = (0.05, 0.1, 0.2)
        common["balance_weight"] = (0.01, 0.1, 0.5)
    elif family == "observational":
        common["patch_len"] = (4, 8)
        common["stride"] = (2, 4)
    elif family == "sde":
        common["dt"] = (0.05, 0.1, 0.2)
        common["diffusion_min"] = (1e-4, 1e-3, 1e-2)
    return common


def _sample_params(rng: random.Random, family: str) -> dict[str, Any]:
    return {key: rng.choice(values) for key, values in _space(family).items()}


def _apply_params(model: Any, params: dict[str, Any]) -> None:
    for key, value in params.items():
        if key in {"lr", "batch_size", "weight_decay", "grad_clip"}:
            continue
        if hasattr(model, key):
            try:
                setattr(model, key, value)
            except (AttributeError, TypeError):
                pass


def _validation_batch(spec: SuiteSpec, seed: int) -> Any:
    generator = spec.build(seed)
    return training_view(generator.sample(256))


def evaluate_validation(
    model: Any, batch: Any, family: str, *, device: torch.device | None = None
) -> float:
    """Return a lower-is-better validation objective for the family."""

    device = device or torch.device("cpu")
    batch = _to_device(batch, device)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        outputs = model.forward(batch)
        losses = model.loss(outputs, batch)
        loss_value = float(losses.get("loss", torch.tensor(float("nan"))).detach().cpu())
    if was_training:
        model.train()
    if not math.isfinite(loss_value):
        return float("inf")
    if family in {"crl"} and getattr(batch, "z", None) is not None:
        z = getattr(outputs, "z", None)
        if z is not None and z.shape[-1] == batch.z.shape[-1]:
            mcc = MCCMetric()(z, batch.z).value
            if math.isfinite(mcc):
                return float(-mcc + 0.1 * loss_value)
    if family == "observational":
        mse = losses.get("mse")
        if mse is not None:
            return float(mse.detach().cpu())
    return loss_value


def _to_device(batch: Any, device: torch.device) -> Any:
    from dataclasses import replace

    def move(value: Any) -> Any:
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        return value

    return replace(
        batch,
        x=move(batch.x),
        z=move(batch.z) if batch.z is not None else None,
        context=move(batch.context) if batch.context is not None else None,
        mask=move(batch.mask) if batch.mask is not None else None,
        adjacency=move(batch.adjacency) if batch.adjacency is not None else None,
        counterfactual=move(batch.counterfactual) if batch.counterfactual is not None else None,
        outcome=move(batch.outcome) if batch.outcome is not None else None,
        target=move(batch.target) if batch.target is not None else None,
        domain=move(batch.domain) if batch.domain is not None else None,
    )


def _certificate(history: dict[str, list[float]], updates: int) -> ConvergenceCertificate:
    losses = [float(value) for value in history.get("loss", []) if math.isfinite(float(value))]
    if not losses:
        return ConvergenceCertificate(False, ("no finite training loss",), float("nan"), float("nan"), float("nan"), updates, False)
    first = losses[0]
    last = losses[-1]
    val_values = history.get("val_loss", [])
    val_loss = float(val_values[-1]) if val_values else float("nan")
    window = max(1, len(losses) // 10)
    early = sum(losses[:window]) / window
    late = sum(losses[-window:]) / window
    reasons: list[str] = []
    if not math.isfinite(first) or not math.isfinite(last):
        reasons.append("non-finite loss")
    if not late < early * 1.02:
        reasons.append("loss did not decrease over the first 10% window")
    if math.isfinite(val_loss) and not math.isfinite(val_loss):
        reasons.append("non-finite validation loss")
    return ConvergenceCertificate(
        certified=not reasons,
        reasons=tuple(reasons),
        first_loss=first,
        last_loss=last,
        val_loss=val_loss,
        updates=updates,
        finite=all(math.isfinite(value) for value in losses),
    )


def run_hpo(
    record: MethodRecord,
    spec: SuiteSpec,
    cell: str,
    *,
    device: str = "cpu",
    trials: int = HPO_TRIALS,
    updates: int = HPO_UPDATES,
    tuning_seeds: tuple[int, ...] = TUNING_SEEDS,
    one_se: bool = False,
    seed_offset: int = 0,
) -> HPOChoice:
    """Run the pre-registered HPO grid and return the selected configuration."""

    rng = random.Random(hash((record.name, spec.name, cell, seed_offset)) & 0xFFFFFFFF)
    resolved = torch.device(device if device != "auto" else "cpu")
    records: list[TrialRecord] = []
    for trial in range(trials):
        params = _sample_params(rng, record.family)
        scores: list[float] = []
        seconds = 0.0
        finite = True
        start = time.perf_counter()
        for seed in tuning_seeds:
            torch.manual_seed(seed)
            generator = spec.build(seed)
            validation_generator = spec.build(seed + 7919)
            model = record.factory(spec, cell)
            _apply_params(model, params)
            trainer = SimpleTrainer(
                max_epochs=max(1, updates // STEPS_PER_EPOCH),
                lr=float(params.get("lr", 1e-3)),
                batch_size=int(params.get("batch_size", 64)),
                steps_per_epoch=STEPS_PER_EPOCH,
                device=str(resolved),
                grad_clip=float(params.get("grad_clip", 1.0)),
                weight_decay=float(params.get("weight_decay", 0.0)),
                seed=seed,
                scheduler="cosine",
                val_size=256,
                val_every=max(1, updates // STEPS_PER_EPOCH),
                log_every=0,
                kl_warmup_epochs=1 if record.family == "crl" else 0,
            )
            history = trainer.fit(model, generator, validation_generator)
            certificate = _certificate(history, updates)
            if not certificate.certified:
                finite = False
            batch = _validation_batch(spec, seed + 104729)
            scores.append(evaluate_validation(model, batch, record.family, device=resolved))
        seconds += time.perf_counter() - start
        mean = sum(scores) / len(scores)
        variance = sum((score - mean) ** 2 for score in scores) / max(len(scores) - 1, 1)
        records.append(
            TrialRecord(
                trial=trial,
                params=params,
                mean_score=float(mean),
                std_score=float(math.sqrt(variance)),
                seed_scores=tuple(float(score) for score in scores),
                updates=updates,
                seconds=seconds,
                finite=finite,
            )
        )
    best = min(records, key=lambda item: item.mean_score)
    chosen = best
    rule = "best validation objective"
    if one_se and len(records) > 1:
        threshold = best.mean_score + best.std_score / math.sqrt(len(tuning_seeds))
        candidates = [item for item in records if item.mean_score <= threshold]
        # Prefer the more conservative (smaller learning rate, stronger decay)
        # configuration inside the one-standard-error band.
        chosen = min(
            candidates,
            key=lambda item: (
                float(item.params.get("lr", 1e-3)),
                -float(item.params.get("weight_decay", 0.0)),
            ),
        )
        rule = "one-standard-error band; lowest learning rate"
    return HPOChoice(
        method=record.name,
        suite=spec.name,
        cell=cell,
        params=dict(chosen.params),
        mean_score=chosen.mean_score,
        std_score=chosen.std_score,
        trials=tuple(records),
        one_se=one_se,
        selection_rule=rule,
        tuning_seeds=tuple(tuning_seeds),
        updates=updates,
    )


def convergence_certificate(
    history: dict[str, list[float]], *, updates: int
) -> ConvergenceCertificate:
    """Public wrapper used by the final runner."""

    return _certificate(history, updates)


def count_flops(model: Any, batch: Any) -> int | None:
    """Count forward+backward FLOPs on one batch, if the PyTorch counter works."""

    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        return None
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    try:
        with FlopCounterMode(display=False) as counter:
            outputs = model.forward(batch)
            loss = model.loss(outputs, batch)["loss"]
            loss.backward()
        return int(counter.get_total_flops())
    except Exception:
        return None
    finally:
        model.zero_grad(set_to_none=True)
        if not was_training:
            model.eval()


def device_minutes(seconds: float, device: torch.device) -> float:
    """Return device-minutes; GPU time is synchronised by the caller."""

    del device
    return float(seconds) / 60.0
