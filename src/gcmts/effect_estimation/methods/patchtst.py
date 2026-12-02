# Adapted-source provenance:
# Paper: Nie et al., A Time Series is Worth 64 Words: Long-term Forecasting
# with Transformers (PatchTST), ICLR 2023.
# Official implementation: yuqinie98/PatchTST; not wired in this tree.
# Status: paper-faithful `base` observational control.

"""PatchTST: patch-based transformer forecaster.

Reference: Nie et al., *A Time Series is Worth 64 Words*, ICLR 2023 — BibTeX
``nieTimeSeriesWorth2023``.

The series is split into overlapping patches, each patch is linearly embedded,
a transformer encoder models patch interactions, and a linear head predicts the
forecast horizon.  This is a Level-1 observational control for C7-obs: it is
scored on OOD forecast MSE/MAE, never on counterfactual metrics.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from gcmts.effect_estimation.base import BaseEffectEstimator
from gcmts.effect_estimation.methods._protocol_ctee import actions, expand_action
from gcmts.typing import Batch, CausalLevel, CounterfactualOutput

__all__ = ["PatchTST"]


class PatchTST(BaseEffectEstimator):
    """Patch-based transformer forecaster (observational control)."""

    def __init__(
        self,
        *,
        observed_dim: int,
        treatment_dim: int = 1,
        horizon: int = 24,
        patch_len: int = 4,
        stride: int = 2,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        pred_len: int | None = None,
    ) -> None:
        super().__init__(observed_dim=observed_dim, treatment_dim=treatment_dim)
        self.horizon = int(horizon)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.pred_len = int(pred_len or max(1, horizon // 4))
        self.embedding = nn.Linear(self.patch_len * observed_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2 * d_model,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, self.pred_len * observed_dim)

    def _patches(self, x: Tensor) -> Tensor:
        batch, time, dim = x.shape
        if time < self.patch_len:
            pad = self.patch_len - time
            x = torch.cat([x, x[:, -1:].expand(-1, pad, -1)], dim=1)
            time = self.patch_len
        patches = x.unfold(1, self.patch_len, self.stride)
        # patches: (B, n_patches, D, patch_len) -> (B, n_patches, patch_len*D)
        patches = patches.permute(0, 1, 3, 2).reshape(batch, -1, self.patch_len * dim)
        return self.embedding(patches)

    def forecast(self, x: Tensor) -> Tensor:
        hidden = self.encoder(self._patches(x))
        pooled = hidden.mean(dim=1)
        return self.head(pooled).reshape(x.shape[0], self.pred_len, self.observed_dim)

    def abduction(self, batch: Batch) -> dict[str, Tensor]:
        return {
            "prefix": batch.x,
            "action": actions(batch, self.treatment_dim),
            "horizon": torch.tensor(batch.x.shape[1], device=batch.x.device),
        }

    def action(
        self, noise: dict[str, Tensor], intervention: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        horizon = int(noise["horizon"].item())
        return {**noise, "action": expand_action(intervention["A"], horizon)}

    def prediction(self, context: dict[str, Tensor], horizon: int) -> Tensor:
        del horizon
        forecast = self.forecast(context["prefix"])
        prefix = context["prefix"][:, : max(1, context["prefix"].shape[1] - forecast.shape[1])]
        return torch.cat([prefix, forecast], dim=1)

    def intervene(self, batch: Batch, intervention: dict[str, Tensor]) -> Tensor:
        context = self.action(self.abduction(batch), intervention)
        return self.prediction(context, batch.x.shape[1])

    def counterfactual(
        self, batch: Batch, counterfactual_action: dict[str, Tensor]
    ) -> CounterfactualOutput:
        return CounterfactualOutput(
            factual=batch.x,
            counterfactual=self.intervene(batch, counterfactual_action),
            noise=self.abduction(batch),
            intervention=counterfactual_action,
        )

    def forward(self, batch: Batch) -> dict[str, Tensor]:
        input_length = max(self.patch_len, batch.x.shape[1] - self.pred_len)
        forecast = self.forecast(batch.x[:, :input_length])
        return {
            "forecast": forecast,
            "target": batch.x[:, input_length : input_length + self.pred_len],
        }

    def loss(self, outputs: dict[str, Tensor], batch: Batch) -> dict[str, Tensor]:
        target = outputs["target"]
        forecast = outputs["forecast"][:, : target.shape[1]]
        mse = torch.nn.functional.mse_loss(forecast, target)
        return {"loss": mse, "mse": mse}

    def identifiability_statement(self) -> str:
        return (
            "PatchTST: a Level-1 observational forecaster. It is an OOD forecast "
            "control and makes no counterfactual identification claim."
        )

    def causal_level(self) -> str:
        return CausalLevel.ASSOCIATION
