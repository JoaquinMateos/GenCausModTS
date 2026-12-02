"""Cell-native metric evaluation.

Every function returns a flat ``dict[str, float]``.  A metric whose ground truth
is absent is omitted (never imputed); the caller records the missing metric.
The CTEE evaluator reports every horizon separately and never averages
``tau_short`` and ``tau_long``.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from torch import Tensor

from gcmts.benchmark.suites import SuiteSpec
from gcmts.core.solvers import bures_w2
from gcmts.core.utils import hungarian_match
from gcmts.evaluation.metrics import (
    CFMAEMetric,
    DCIDisentanglementMetric,
    EdgeAUPRCMetric,
    MBEMetric,
    MCCMetric,
    MMD2Metric,
    R2DiagMetric,
    R2SepMetric,
    SHDMetric,
)

__all__ = [
    "evaluate_crl",
    "evaluate_structure",
    "evaluate_ctee",
    "evaluate_observational",
    "ctee_metrics",
]


def _flatten(z: Tensor) -> Tensor:
    return z.reshape(-1, z.shape[-1])


def _mcc_spearman(prediction: Tensor, target: Tensor) -> float:
    pred = _flatten(prediction).detach().cpu().numpy()
    tgt = _flatten(target).detach().cpu().numpy()
    if pred.shape[0] < 4 or pred.shape[0] != tgt.shape[0]:
        return float("nan")
    matrix = np.zeros((tgt.shape[1], pred.shape[1]))
    for i in range(tgt.shape[1]):
        for j in range(pred.shape[1]):
            value = spearmanr(tgt[:, i], pred[:, j]).statistic
            matrix[i, j] = 0.0 if not np.isfinite(value) else value
    row, col = hungarian_match(torch.from_numpy(-np.abs(matrix)))
    return float(np.mean(np.abs(matrix[row, col])))


def _r2_linear(prediction: Tensor, target: Tensor, seed: int = 0) -> float:
    pred = _flatten(prediction).detach().cpu().numpy()
    tgt = _flatten(target).detach().cpu().numpy()
    if pred.shape[0] < 40 or pred.shape[0] != tgt.shape[0]:
        return float("nan")
    x_train, x_test, y_train, y_test = train_test_split(
        pred, tgt, test_size=0.3, random_state=seed
    )
    model = LinearRegression().fit(x_train, y_train)
    return float(r2_score(y_test, model.predict(x_test)))


def _isolation(model: Any, batch: Any) -> float:
    if batch.context is None or "I" not in batch.context:
        return float("nan")
    with torch.no_grad():
        z = model.encode(batch.x, batch.context)
    targets = batch.context["I"]
    if targets.ndim == 3:
        targets = targets.reshape(-1, targets.shape[-1])
    z = _flatten(z).detach().cpu()
    targets = targets.detach().cpu().float()
    if z.shape[0] != targets.shape[0]:
        return float("nan")
    values = []
    for j in range(targets.shape[-1]):
        indicator = targets[:, j]
        if indicator.std() < 1e-8:
            continue
        for k in range(z.shape[-1]):
            if k == j:
                continue
            column = z[:, k]
            if column.std() < 1e-8:
                continue
            correlation = torch.corrcoef(torch.stack([indicator, column]))[0, 1]
            if torch.isfinite(correlation):
                values.append(abs(float(correlation)))
    return float(np.mean(values)) if values else float("nan")


def evaluate_crl(model: Any, batch: Any, spec: SuiteSpec) -> dict[str, float]:
    """MCC/R2/DCI metrics for C1, C2, C5 and C6."""

    del spec
    with torch.no_grad():
        z = model.encode(batch.x, batch.context)
    if batch.z is None:
        return {}
    result = {
        "mcc": MCCMetric()(z, batch.z).value,
        "mcc_spearman": _mcc_spearman(z, batch.z),
        "r2_diag": R2DiagMetric()(z, batch.z).value,
        "r2_sep": R2SepMetric()(z, batch.z).value,
        "r2_linear": _r2_linear(z, batch.z),
        "dci": DCIDisentanglementMetric()(z, batch.z).value,
    }
    isolation = _isolation(model, batch)
    if math.isfinite(isolation):
        result["isolation"] = isolation
    return {key: float(value) for key, value in result.items()}


def _coefficient_error(prediction: Tensor, target: Tensor) -> float:
    pred = prediction.float()
    target = target.float()
    if pred.shape != target.shape:
        # Collapse lag blocks when the method returns a different lag count.
        if pred.ndim == 3 and target.ndim == 3:
            lag = min(pred.shape[-1], target.shape[-1])
            pred = pred[..., :lag].mean(-1)
            target = target[..., :lag].mean(-1)
        if pred.shape != target.shape:
            return float("nan")
    numerator = torch.linalg.norm(pred - target)
    denominator = torch.linalg.norm(target) + 1e-8
    return float((numerator / denominator).item())


def evaluate_structure(model: Any, batch: Any, spec: SuiteSpec) -> dict[str, float]:
    """SHD/AUPRC/coefficient error for C3/C4."""

    adjacency = model.get_latent_adjacency()
    target = batch.adjacency
    if target is None and batch.instantaneous_adjacency is not None:
        target = batch.instantaneous_adjacency.unsqueeze(-1)
    if adjacency is None or target is None:
        return {}
    if not torch.is_tensor(adjacency):
        adjacency = torch.as_tensor(adjacency)
    adjacency = adjacency.detach().cpu()
    target = target.detach().cpu()
    if adjacency.ndim == 2 and target.ndim >= 2 and adjacency.shape[:2] != target.shape[:2]:
        # MOSAIC returns an observation-by-latent module support, not a latent
        # adjacency.  Its native object is the support@k diagnostic; no SHD is
        # fabricated from incompatible shapes.
        active = (adjacency > 0).float()
        return {
            "support_density": float(active.mean().item()),
            "support_at_k": float(active.sum(dim=0).mean().item()),
        }
    result = {
        "shd": SHDMetric(aligned=True)(adjacency, target).value,
        "auprc": EdgeAUPRCMetric()(adjacency.abs(), target.abs()).value,
        "coefficient_error": _coefficient_error(adjacency, target),
    }
    if model.__class__.__name__ == "CEGEN":
        result["w2"] = _w2_from_batches(model, batch)
    return {key: float(value) for key, value in result.items() if math.isfinite(float(value))}


def _w2_from_batches(model: Any, batch: Any) -> float:
    with torch.no_grad():
        x_recon = getattr(model, "decode", lambda value: value)(
            model.encode(batch.x, batch.context)
        )
    if x_recon is None:
        return float("nan")
    pred = x_recon.reshape(x_recon.shape[0], -1).float()
    target = batch.x.reshape(batch.x.shape[0], -1).float()
    n = min(pred.shape[0], target.shape[0])
    pred, target = pred[:n], target[:n]
    if n < 4:
        return float("nan")
    covariance_pred = torch.cov(pred.T) + 1e-6 * torch.eye(pred.shape[1])
    covariance_target = torch.cov(target.T) + 1e-6 * torch.eye(target.shape[1])
    value = bures_w2(
        pred.mean(0, keepdim=True),
        covariance_pred.unsqueeze(0),
        target.mean(0, keepdim=True),
        covariance_target.unsqueeze(0),
    )
    return float(value.item())


def _outcome(trajectory: Tensor, dim: int) -> Tensor:
    return trajectory[:, -1, dim]


def ctee_metrics(
    cf_hat: Tensor,
    factual_hat: Tensor,
    batch: Any,
    spec: SuiteSpec,
    *,
    short_fraction: float = 0.25,
    reversibility: float | None = None,
) -> dict[str, float]:
    """Score a counterfactual/factual pair without calling the model."""

    if batch.counterfactual is None:
        return {}
    true_cf = batch.counterfactual
    dim = spec.outcome_dim
    y_cf_hat = _outcome(cf_hat, dim)
    y_f_hat = _outcome(factual_hat, dim)
    y_cf_true = _outcome(true_cf, dim)
    y_f_true = batch.outcome if batch.outcome is not None else _outcome(batch.x, dim)
    y_f_true = y_f_true.reshape(-1)
    ite_hat = y_cf_hat - y_f_hat
    ite_true = y_cf_true - y_f_true
    pehe = float(torch.sqrt((ite_hat - ite_true).pow(2).mean()).item())
    oracle_mean = float(ite_true.std(unbiased=False).item()) if ite_true.numel() > 1 else 1.0
    skill = 1.0 - pehe / max(oracle_mean, 1e-8)
    epsilon_ate = float(abs(ite_hat.mean().item() - ite_true.mean().item()))
    horizon = cf_hat.shape[1]
    short = max(1, int(round(horizon * short_fraction)))
    result: dict[str, float] = {
        "pehe": pehe,
        "skill": float(skill),
        "epsilon_ate": epsilon_ate,
        "eate": epsilon_ate,
        "cf_mae_short": CFMAEMetric()(cf_hat[:, :short], true_cf[:, :short]).value,
        "cf_mae_long": CFMAEMetric()(cf_hat, true_cf).value,
        "cf_mbe_short": MBEMetric()(cf_hat[:, :short], true_cf[:, :short]).value,
        "cf_mbe_long": MBEMetric()(cf_hat, true_cf).value,
        "cf_mbe_abs_short": abs(MBEMetric()(cf_hat[:, :short], true_cf[:, :short]).value),
        "cf_mbe_abs_long": abs(MBEMetric()(cf_hat, true_cf).value),
        "mmd2_short": MMD2Metric()(cf_hat[:, :short], true_cf[:, :short]).value,
        "mmd2_long": MMD2Metric()(cf_hat, true_cf).value,
        "reconstruction_fidelity": CFMAEMetric()(factual_hat, batch.x).value,
        "effectiveness": float(ite_hat.mean().item() - ite_true.mean().item()),
        "effectiveness_ok": float(
            (torch.sign(ite_hat) == torch.sign(ite_true)).float().mean().item()
        ),
        "nrmse": float(
            torch.sqrt((cf_hat - true_cf).pow(2).mean()).item()
            / (true_cf.std(unbiased=False).item() + 1e-8)
        ),
    }
    if reversibility is not None:
        result["reversibility"] = float(reversibility)
    return {key: float(value) for key, value in result.items()}


def evaluate_ctee(
    model: Any,
    batch: Any,
    spec: SuiteSpec,
    *,
    short_fraction: float = 0.25,
) -> dict[str, float]:
    """PEHE/skill/epsilon_ATE, CF MAE/MBE and MMD2 at both horizons."""

    if batch.counterfactual is None:
        return {}
    action = None if batch.context is None else batch.context.get("A")
    if action is None:
        action = torch.zeros(
            batch.x.shape[0], batch.x.shape[1], spec.treatment_dim, device=batch.x.device
        )
    action = action.float()
    zeros = torch.zeros_like(action)
    with torch.no_grad():
        cf_hat = model.counterfactual(batch, {"A": zeros}).counterfactual
        factual_hat = model.counterfactual(batch, {"A": action}).counterfactual
    reversibility: float | None = None
    try:
        cf_batch = replace(batch, x=cf_hat, context={"A": zeros})
        with torch.no_grad():
            recovered = model.counterfactual(cf_batch, {"A": action}).counterfactual
        reversibility = CFMAEMetric()(recovered, batch.x).value
    except Exception:
        reversibility = float("nan")
    return ctee_metrics(
        cf_hat,
        factual_hat,
        batch,
        spec,
        short_fraction=short_fraction,
        reversibility=reversibility,
    )


def evaluate_observational(model: Any, batch: Any, spec: SuiteSpec) -> dict[str, float]:
    """Held-out OOD forecast MSE/MAE for Level-1 controls."""

    del spec
    with torch.no_grad():
        outputs = model.forward(batch)
    forecast = outputs.get("forecast")
    target = outputs.get("target")
    if forecast is None or target is None:
        return {}
    n = min(forecast.shape[1], target.shape[1])
    forecast = forecast[:, :n]
    target = target[:, :n]
    mse = float(torch.mean((forecast - target) ** 2).item())
    mae = float(torch.mean((forecast - target).abs()).item())
    return {"ood_mse": mse, "ood_mae": mae}
