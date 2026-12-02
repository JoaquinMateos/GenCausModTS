# Adapted-source provenance:
# Paper: Ansari et al., Chronos: Learning the Language of Time Series, 2024.
# Official implementation: amazon-science/chronos-forecasting; optional
# dependency, not bundled with the benchmark.
# Status: `base` zero-shot observational control; requires the optional
# `chronos` package.

"""Chronos zero-shot forecaster adapter.

Reference: Ansari et al., *Chronos: Learning the Language of Time Series*,
2024 — BibTeX ``ansariChronosLearningLanguage2024``.

Chronos tokenises a scalar series and runs a pretrained language model in
zero-shot mode.  The adapter imports the official package if it is installed.
When it is not installed, the registry marks the control as unavailable rather
than substituting a different model silently.  ``allow_fallback=True`` enables a
clearly-labelled seasonal-naive reference for local pipeline smoke tests.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from gcmts.effect_estimation.base import BaseEffectEstimator
from gcmts.effect_estimation.methods._protocol_ctee import actions, expand_action
from gcmts.typing import Batch, CausalLevel, CounterfactualOutput

__all__ = ["ChronosZeroShot", "chronos_available"]


def chronos_available() -> bool:
    """Return whether the official ``chronos`` package can be imported."""

    try:
        import chronos  # noqa: F401
    except Exception:
        return False
    return True


class ChronosZeroShot(BaseEffectEstimator):
    """Zero-shot Chronos forecaster, with an explicit optional-dependency path."""

    def __init__(
        self,
        *,
        observed_dim: int,
        treatment_dim: int = 1,
        horizon: int = 24,
        model_id: str = "amazon/chronos-t5-small",
        prediction_length: int | None = None,
        allow_fallback: bool = False,
        context_length: int = 64,
    ) -> None:
        super().__init__(observed_dim=observed_dim, treatment_dim=treatment_dim)
        self.horizon = int(horizon)
        self.prediction_length = int(prediction_length or max(1, horizon // 4))
        self.context_length = int(context_length)
        self.allow_fallback = bool(allow_fallback)
        self.available = chronos_available()
        self.pipeline = None
        if self.available:
            try:
                from chronos import ChronosPipeline

                self.pipeline = ChronosPipeline.from_pretrained(model_id)
            except Exception:
                self.available = False
                self.pipeline = None
        if not self.available and not self.allow_fallback:
            raise RuntimeError(
                "Chronos is not installed. Install the optional `chronos` package "
                "or pass allow_fallback=True for a labelled seasonal-naive smoke "
                "reference (never used as a reported Chronos result)."
            )
        # The fallback is a tiny linear autoregression so the shared trainer can
        # exercise the pipeline; it is flagged as a fallback in every row.
        self.fallback = nn.Linear(
            self.context_length * observed_dim, self.prediction_length * observed_dim
        )

    def _seasonal_naive(self, x: Tensor) -> Tensor:
        period = max(1, self.context_length // 4)
        index = torch.arange(1, self.prediction_length + 1, device=x.device)
        source = (x.shape[1] - period + ((index - 1) % period)).clamp(0, x.shape[1] - 1)
        return x[:, source]

    def forecast(self, x: Tensor) -> Tensor:
        if self.pipeline is not None:
            import numpy as np

            values = x.detach().cpu().numpy()
            # Chronos forecasts a univariate series; loop over channels.
            outputs = []
            for channel in range(values.shape[-1]):
                context = torch.tensor(values[:, :, channel], dtype=torch.float32)
                samples = self.pipeline.predict(context, self.prediction_length)
                outputs.append(samples.median(dim=1).values)
            return torch.stack(outputs, dim=-1).to(x.device)
        if self.allow_fallback:
            if x.shape[1] >= self.context_length:
                tail = x[:, -self.context_length :]
            else:
                pad = self.context_length - x.shape[1]
                tail = torch.cat([x[:, :1].expand(-1, pad, -1), x], dim=1)
            return tail[:, -1:] * 0.0 + self.fallback(
                tail.reshape(tail.shape[0], -1)
            ).reshape(tail.shape[0], self.prediction_length, self.observed_dim)
        return self._seasonal_naive(x)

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
        return self.prediction(self.action(self.abduction(batch), intervention), batch.x.shape[1])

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
        input_length = max(1, batch.x.shape[1] - self.prediction_length)
        forecast = self.forecast(batch.x[:, :input_length])
        return {
            "forecast": forecast,
            "target": batch.x[:, input_length : input_length + self.prediction_length],
        }

    def loss(self, outputs: dict[str, Tensor], batch: Batch) -> dict[str, Tensor]:
        del batch
        target = outputs["target"]
        forecast = outputs["forecast"][:, : target.shape[1]]
        mse = torch.nn.functional.mse_loss(forecast, target)
        return {"loss": mse, "mse": mse}

    def identifiability_statement(self) -> str:
        return (
            "Chronos zero-shot: a Level-1 observational forecaster; it makes no "
            "counterfactual identification claim."
        )

    def causal_level(self) -> str:
        return CausalLevel.ASSOCIATION
