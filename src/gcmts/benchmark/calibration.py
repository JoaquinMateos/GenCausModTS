"""Appendix C.3 validation gate: Stage 1 structural tests and Stage 2 calibration.

Stage 1 is a hard structural gate: tensor shapes, causal masking, intervention
operator invariance, finite losses/gradients and a noiseless linear-Gaussian
oracle recovery at ``1e-5`` tolerance.  Stage 2 is a diagnostic calibration
record; it never excludes a method from a cell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Iterable

import torch

from gcmts.benchmark.registry import MethodRecord, METHODS
from gcmts.benchmark.suites import SUITES, SuiteSpec
from gcmts.core.trainer import SimpleTrainer, training_view

__all__ = [
    "Stage1Check",
    "Stage2Record",
    "run_stage1",
    "run_stage2",
    "oracle_linear_gaussian_recovery",
]


@dataclass(frozen=True)
class Stage1Check:
    method: str
    suite: str
    check: str
    passed: bool
    value: float | None = None
    tolerance: float | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Stage2Record:
    method: str
    suite: str
    cell: str
    metric: str
    value: float
    status: str = "diagnostic_record_no_exclusion"
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _batch(spec: SuiteSpec, seed: int = 0, n: int = 8) -> Any:
    return training_view(spec.build(seed).sample(n))


def _finite_tensor(value: Any) -> bool:
    return torch.is_tensor(value) and bool(torch.isfinite(value).all())


def _forward_loss(model: Any, batch: Any) -> tuple[Any, dict[str, torch.Tensor]]:
    outputs = model.forward(batch)
    losses = model.loss(outputs, batch)
    return outputs, losses


def _check_shapes(model: Any, batch: Any, spec: SuiteSpec) -> Stage1Check:
    try:
        outputs, losses = _forward_loss(model, batch)
        if isinstance(outputs, dict):
            # CTEE/diffusion methods return a typed dictionary of trajectory
            # tensors rather than a CausalRepresentationOutput.  Some entries
            # are flattened over the batch and time axes.
            tensor_values = [value for value in outputs.values() if torch.is_tensor(value)]
            rows = batch.x.shape[0]
            flattened = rows * batch.x.shape[1]
            passed = bool(tensor_values) and all(
                value.ndim == 0 or value.shape[0] in {rows, flattened}
                for value in tensor_values
            )
        else:
            z = getattr(outputs, "z", None)
            passed = (
                z is not None
                and z.shape[0] == batch.x.shape[0]
                and z.shape[1] == batch.x.shape[1]
            )
        passed = bool(passed) and losses["loss"].numel() == 1
        return Stage1Check(model.__class__.__name__, spec.name, "tensor_shapes", bool(passed))
    except Exception as error:
        return Stage1Check(model.__class__.__name__, spec.name, "tensor_shapes", False, note=str(error))


def _check_finite_grad(model: Any, batch: Any, spec: SuiteSpec) -> Stage1Check:
    try:
        model.zero_grad(set_to_none=True)
        _, losses = _forward_loss(model, batch)
        loss = losses["loss"]
        if not torch.isfinite(loss):
            return Stage1Check(model.__class__.__name__, spec.name, "finite_loss", False, float(loss))
        loss.backward()
        finite = all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
        return Stage1Check(model.__class__.__name__, spec.name, "finite_gradients", bool(finite))
    except Exception as error:
        return Stage1Check(model.__class__.__name__, spec.name, "finite_gradients", False, note=str(error))


def _check_intervention_invariance(model: Any, batch: Any, spec: SuiteSpec) -> Stage1Check:
    """The counterfactual must not read the ground-truth counterfactual."""

    if not hasattr(model, "counterfactual"):
        return Stage1Check(model.__class__.__name__, spec.name, "intervention_invariance", True)
    was_training = model.training
    model.eval()
    try:
        action = None if batch.context is None else batch.context.get("A")
        if action is None:
            action = torch.zeros(
                batch.x.shape[0], batch.x.shape[1], spec.treatment_dim, device=batch.x.device
            )
        zeros = torch.zeros_like(action)
        torch.manual_seed(0)
        first = model.counterfactual(batch, {"A": zeros}).counterfactual
        poisoned = batch
        if batch.counterfactual is not None:
            from dataclasses import replace

            poisoned = replace(batch, counterfactual=torch.randn_like(batch.counterfactual))
        torch.manual_seed(0)
        second = model.counterfactual(poisoned, {"A": zeros}).counterfactual
        delta = float((first - second).abs().max().item())
        return Stage1Check(
            model.__class__.__name__,
            spec.name,
            "intervention_invariance",
            delta <= 1e-6,
            delta,
            1e-6,
        )
    except Exception as error:
        return Stage1Check(model.__class__.__name__, spec.name, "intervention_invariance", False, note=str(error))
    finally:
        model.train(was_training)


def _check_causal_mask(model: Any, batch: Any, spec: SuiteSpec) -> Stage1Check:
    """Perturbing the future must not change the past reconstruction."""

    if not hasattr(model, "forward") or batch.x.shape[1] < 2:
        return Stage1Check(model.__class__.__name__, spec.name, "non_anticipativity", True)
    was_training = model.training
    model.eval()
    try:
        torch.manual_seed(0)
        outputs = model.forward(batch)
        if isinstance(outputs, dict):
            reconstruction = outputs.get("recon")
            if reconstruction is None:
                reconstruction = outputs.get("forecast")
        else:
            reconstruction = getattr(outputs, "x_recon", None)
        if reconstruction is None or reconstruction.shape[1] < 2:
            return Stage1Check(
                model.__class__.__name__,
                spec.name,
                "non_anticipativity",
                True,
                note="not an autoregressive reconstruction; check not applicable",
            )
        from dataclasses import replace

        perturbed_x = batch.x.clone()
        perturbed_x[:, -1] += 1.0
        torch.manual_seed(0)
        perturbed = model.forward(replace(batch, x=perturbed_x))
        if isinstance(perturbed, dict):
            perturbed_recon = perturbed.get("recon")
            if perturbed_recon is None:
                perturbed_recon = perturbed.get("forecast")
        else:
            perturbed_recon = getattr(perturbed, "x_recon", None)
        if perturbed_recon is None:
            return Stage1Check(model.__class__.__name__, spec.name, "non_anticipativity", True)
        delta = float(
            (reconstruction[:, :-1] - perturbed_recon[:, :-1]).abs().max().item()
        )
        # A pointwise encoder/decoder is trivially non-anticipative; a sequence
        # model must use a causal mask.  A small tolerance absorbs float noise.
        return Stage1Check(
            model.__class__.__name__,
            spec.name,
            "non_anticipativity",
            delta <= 1e-4,
            delta,
            1e-4,
        )
    except Exception as error:
        return Stage1Check(model.__class__.__name__, spec.name, "non_anticipativity", False, note=str(error))
    finally:
        model.train(was_training)


def oracle_linear_gaussian_recovery(tolerance: float = 1e-5) -> Stage1Check:
    """Exact least-squares recovery of a noiseless linear-Gaussian SDE."""

    generator = torch.Generator().manual_seed(0)
    dim = 3
    drift = 0.2 * torch.randn(dim, dim, generator=generator)
    dt = 0.1
    x = torch.randn(512, 1, dim, generator=generator)
    trajectory = [x]
    for _ in range(8):
        x = x + (x @ drift.T) * dt
        trajectory.append(x)
    series = torch.cat(trajectory, dim=1)
    design = series[:, :-1].reshape(-1, dim)
    target = (series[:, 1:] - series[:, :-1]).reshape(-1, dim)
    estimated = torch.linalg.lstsq(design, target).solution.T / dt
    error = float((estimated - drift).abs().max().item())
    return Stage1Check(
        "APPEX",
        "linear_gaussian_sde_suite",
        "noiseless_linear_gaussian_oracle",
        error <= tolerance,
        error,
        tolerance,
        "least-squares oracle on a noiseless linear-Gaussian transition",
    )


def run_stage1(
    methods: Iterable[str] | None = None,
    suites: Iterable[str] | None = None,
) -> list[Stage1Check]:
    checks: list[Stage1Check] = [oracle_linear_gaussian_recovery()]
    selected = set(methods) if methods else set(METHODS)
    for name, record in METHODS.items():
        if name not in selected:
            continue
        if record.family == "observational" and not record.available_now:
            continue
        # Choose one representative suite per family.
        candidate = None
        for suite_name, spec in SUITES.items():
            if record.cells and not any(cell in spec.cells for cell in record.cells):
                continue
            if suites and suite_name not in set(suites):
                continue
            if record.family == "crl" and spec.image_shape is not None:
                continue
            candidate = spec
            break
        if candidate is None:
            continue
        try:
            model = record.factory(candidate, record.cells[0])
        except Exception as error:
            checks.append(
                Stage1Check(name, candidate.name, "construct", False, note=str(error))
            )
            continue
        batch = _batch(candidate)
        checks.append(_check_shapes(model, batch, candidate))
        checks.append(_check_finite_grad(model, batch, candidate))
        checks.append(_check_intervention_invariance(model, batch, candidate))
        # Non-anticipativity is a property of an autoregressive decoder.  CTEE
        # methods that summarise the whole factual trajectory (Wu-IPTW, VGAN)
        # are intentionally not required to be causal encoders; their L3 query
        # is checked by the intervention-leakage test above.  The causal
        # transformer baseline is checked explicitly.
        if record.family in {"crl", "sde", "observational"} or name == "CausalTransformer":
            checks.append(_check_causal_mask(model, batch, candidate))
    return checks


def run_stage2(
    methods: Iterable[str] | None = None,
    *,
    device: str = "cpu",
    epochs: int = 3,
    steps: int = 20,
) -> list[Stage2Record]:
    """Short calibration run; records diagnostics but never excludes a method."""

    selected = set(methods) if methods else set(METHODS)
    records: list[Stage2Record] = []
    for name, record in METHODS.items():
        if name not in selected or not record.available_now:
            continue
        for suite_name, spec in SUITES.items():
            if record.cells and not any(cell in spec.cells for cell in record.cells):
                continue
            if record.family == "crl" and spec.image_shape is not None:
                continue
            try:
                model = record.factory(spec, record.cells[0])
                generator = spec.build(0)
                trainer = SimpleTrainer(
                    max_epochs=epochs,
                    steps_per_epoch=steps,
                    batch_size=16,
                    device=device,
                    seed=0,
                    val_size=128,
                    val_every=max(1, epochs),
                    log_every=0,
                    kl_warmup_epochs=1 if record.family == "crl" else 0,
                )
                history = trainer.fit(model, generator)
                final = float(history["loss"][-1])
                records.append(
                    Stage2Record(
                        name,
                        suite_name,
                        record.cells[0],
                        "final_training_loss",
                        final,
                        note="diagnostic calibration; no performance exclusion",
                    )
                )
            except Exception as error:
                records.append(
                    Stage2Record(
                        name,
                        suite_name,
                        record.cells[0],
                        "calibration_error",
                        float("nan"),
                        note=str(error),
                    )
                )
            break  # one representative suite per method keeps the gate cheap
    return records
