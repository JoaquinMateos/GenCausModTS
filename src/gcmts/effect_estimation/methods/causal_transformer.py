# Adapted-source provenance:
# Paper: Melnychuk et al., Causal Transformer for Estimating Counterfactual
# Outcomes, ICML 2022.
# Official implementation: Valentyn1997/CausalTransformer; not wired in this
# tree.  This is a paper-faithful `base` baseline.
# Status: paper-faithful baseline (`base`).

"""Causal Transformer: autoregressive transformer over factual histories.

Reference: Melnychuk et al., *Causal Transformer for Estimating Counterfactual
Outcomes*, ICML 2022 — BibTeX ``melnychukCausalTransformerEstimating2022``.

A causal transformer consumes ``(x_t, a_{t-1})`` and predicts ``x_t``.  The
abducted prefix is held fixed and the decoder rolls forward under a new
treatment sequence, which is the transformer analogue of the
abduction--action--prediction triple.  The model is a shared-protocol baseline,
not a claim of a new identification result.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from gcmts.core.backbones import MLP
from gcmts.effect_estimation.base import BaseEffectEstimator
from gcmts.effect_estimation.methods._protocol_ctee import (
    actions,
    expand_action,
    lagged_actions,
)
from gcmts.typing import Batch, CounterfactualOutput

__all__ = ["CausalTransformer"]


class CausalTransformer(BaseEffectEstimator):
    """Causal transformer baseline with a fixed-horizon autoregressive rollout."""

    def __init__(
        self,
        *,
        observed_dim: int,
        treatment_dim: int = 1,
        horizon: int = 24,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        obs_noise: float = 0.1,
    ) -> None:
        super().__init__(observed_dim=observed_dim, treatment_dim=treatment_dim)
        self.horizon = int(horizon)
        self.d_model = int(d_model)
        self.input_projection = nn.Linear(observed_dim + treatment_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.position = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)
        self.head = MLP(d_model, observed_dim, hidden_dims=(d_model,))
        self.register_buffer(
            "obs_logvar", torch.log(torch.tensor(obs_noise**2)).expand(1).clone()
        )

    def _causal_mask(self, length: int, device: torch.device) -> Tensor:
        return torch.triu(
            torch.full((length, length), float("-inf"), device=device), diagonal=1
        )

    def _encode(self, x: Tensor, action: Tensor) -> Tensor:
        inputs = torch.cat([x, lagged_actions(action)], dim=-1)
        inputs = self.input_projection(inputs)
        inputs = inputs + self.position[:, : inputs.shape[1]]
        hidden = self.encoder(inputs, mask=self._causal_mask(inputs.shape[1], inputs.device))
        return self.head(hidden)

    def abduction(self, batch: Batch) -> dict[str, Tensor]:
        action = actions(batch, self.treatment_dim)
        time = batch.x.shape[1]
        split = 1 if time <= 1 else max(1, time // 4)
        return {
            "action": action,
            "split": torch.tensor(split, device=batch.x.device),
            "horizon": torch.tensor(time, device=batch.x.device),
            "prefix": batch.x[:, :split],
        }

    def action(
        self, noise: dict[str, Tensor], intervention: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        horizon = int(noise["horizon"].item())
        return {**noise, "action": expand_action(intervention["A"], horizon)}

    def prediction(self, context: dict[str, Tensor], horizon: int) -> Tensor:
        split = int(context["split"].item())
        prefix = context["prefix"]
        action = context["action"][:, :horizon]
        generated = [prefix]
        current = prefix
        for step in range(split, horizon):
            recon = self._encode(current, action[:, :step])
            next_step = recon[:, -1:]
            current = torch.cat([current, next_step], dim=1)
            generated.append(next_step)
        return torch.cat(generated, dim=1)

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
        action = actions(batch, self.treatment_dim)
        recon = self._encode(batch.x, action)
        return {"recon": recon, "action": action}

    def loss(self, outputs: dict[str, Tensor], batch: Batch) -> dict[str, Tensor]:
        target = batch.target if batch.target is not None else batch.x
        recon = torch.nn.functional.mse_loss(outputs["recon"], target)
        return {"loss": recon, "recon": recon}

    def identifiability_statement(self) -> str:
        return (
            "Causal Transformer: a factual-history transformer with a causal "
            "mask; counterfactuals are produced by holding the abducted prefix "
            "fixed and rolling the treatment mechanism forward.  It is a "
            "baseline and assumes sequential ignorability and positivity."
        )

    def causal_level(self) -> str:
        return "L3_counterfactual"
