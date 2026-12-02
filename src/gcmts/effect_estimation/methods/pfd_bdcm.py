# Adapted-source provenance:
# Paper: Liu et al., Partially Functional Dynamic Backdoor Causal Model
# (PFD-BDCM), 2025.
# Official implementation: none wired; paper-faithful `ad` adapter.
# Status: paper-faithful `ad` adapter.

"""PFD-BDCM: partially functional dynamic backdoor diffusion.

Reference: Liu et al., *Partially Functional Dynamic Backdoor Causal Model*,
2025 — BibTeX ``xinwenliuPartiallyFunctionalDynamic2025`` (CTEE II.A.1).

The score network is conditioned on the treatment and on a dynamic backdoor
representation.  When a known skeleton/backdoor set is supplied
(``batch.adjacency`` or ``context["backdoor"]``), it is encoded directly;
otherwise a learned summary of the factual history plays the backdoor role and
an auxiliary head checks that it predicts the treatment.  Counterfactuals use
forward noising (abduction) followed by reverse diffusion under the new action.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gcmts.core.backbones import MLP
from gcmts.effect_estimation.base import BaseEffectEstimator
from gcmts.effect_estimation.methods._protocol_ctee import actions, expand_action
from gcmts.typing import Batch, CounterfactualOutput

__all__ = ["PFDBDCM"]


class PFDBDCM(BaseEffectEstimator):
    """Backdoor-conditioned diffusion for graph-aware counterfactuals."""

    def __init__(
        self,
        *,
        observed_dim: int,
        treatment_dim: int = 1,
        horizon: int = 24,
        hidden_dims: tuple[int, ...] = (128, 128),
        n_steps: int = 20,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        backdoor_dim: int = 8,
    ) -> None:
        super().__init__(observed_dim=observed_dim, treatment_dim=treatment_dim)
        self.horizon = int(horizon)
        self.n_steps = int(n_steps)
        self.backdoor_dim = int(backdoor_dim)
        self.backdoor_encoder = MLP(observed_dim, backdoor_dim, hidden_dims=hidden_dims)
        self.score = MLP(
            observed_dim + treatment_dim + backdoor_dim + 1,
            observed_dim,
            hidden_dims=hidden_dims,
        )
        self.backdoor_head = MLP(backdoor_dim, treatment_dim, hidden_dims=hidden_dims)
        betas = torch.linspace(beta_start, beta_end, self.n_steps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(1.0 - betas, dim=0))

    def _backdoor(self, batch: Batch) -> Tensor:
        if batch.context is not None and "backdoor" in batch.context:
            value = batch.context["backdoor"].float().to(batch.x.device)
            if value.ndim == 2:
                value = value.unsqueeze(1).expand(-1, batch.x.shape[1], -1)
            return value
        if batch.adjacency is not None:
            adjacency = batch.adjacency
            if adjacency.ndim == 3:
                adjacency = adjacency.mean(-1)
            signal = adjacency.mean(dim=-1, keepdim=True)
            if signal.shape[0] != batch.x.shape[0]:
                signal = signal.mean().expand(batch.x.shape[0], 1)
            signal = signal.unsqueeze(1).expand(-1, batch.x.shape[1], -1)
            return self.backdoor_encoder(signal.expand(-1, -1, self.observed_dim))
        return self.backdoor_encoder(batch.x)

    def _predict_noise(
        self, noisy: Tensor, action: Tensor, backdoor: Tensor, step: Tensor
    ) -> Tensor:
        time = step.float().reshape(-1, 1, 1).expand(-1, noisy.shape[1], -1)
        return self.score(torch.cat([noisy, action, backdoor, time], dim=-1))

    def _forward_noise(self, x: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        noise = torch.randn_like(x)
        step = torch.full((x.shape[0],), self.n_steps - 1, device=x.device, dtype=torch.long)
        alpha = self.alphas_cumprod[step].reshape(-1, 1, 1)
        return alpha.sqrt() * x + (1.0 - alpha).sqrt() * noise, noise

    @torch.no_grad()
    def _sample(self, noise: Tensor, action: Tensor, backdoor: Tensor) -> Tensor:
        sample = noise
        for index in reversed(range(self.n_steps)):
            step = torch.full((sample.shape[0],), index, device=sample.device, dtype=torch.long)
            predicted = self._predict_noise(sample, action, backdoor, step)
            alpha = self.alphas_cumprod[index]
            beta = self.betas[index]
            sample = (sample - beta / (1.0 - alpha).sqrt() * predicted) / (1.0 - beta).sqrt()
            if index > 0:
                sample = sample + beta.sqrt() * torch.randn_like(sample)
        return sample

    def abduction(self, batch: Batch) -> dict[str, Tensor]:
        action = actions(batch, self.treatment_dim)
        backdoor = self._backdoor(batch)
        noisy, noise = self._forward_noise(batch.x, action)
        return {
            "noise": noise,
            "noisy": noisy,
            "action": action,
            "backdoor": backdoor,
        }

    def action(
        self, noise: dict[str, Tensor], intervention: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        horizon = noise["action"].shape[1]
        return {**noise, "action": expand_action(intervention["A"], horizon)}

    def prediction(self, context: dict[str, Tensor], horizon: int) -> Tensor:
        del horizon
        return self._sample(context["noise"], context["action"], context["backdoor"])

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
        backdoor = self._backdoor(batch)
        step = torch.randint(0, self.n_steps, (batch.x.shape[0],), device=batch.x.device)
        noise = torch.randn_like(batch.x)
        alpha = self.alphas_cumprod[step].reshape(-1, 1, 1)
        noisy = alpha.sqrt() * batch.x + (1.0 - alpha).sqrt() * noise
        predicted = self._predict_noise(noisy, action, backdoor, step)
        return {
            "predicted": predicted,
            "noise": noise,
            "action": action,
            "backdoor": backdoor,
            "backdoor_logits": self.backdoor_head(backdoor),
        }

    def loss(self, outputs: dict[str, Tensor], batch: Batch) -> dict[str, Tensor]:
        denoise = F.mse_loss(outputs["predicted"], outputs["noise"])
        action = outputs["action"].reshape(-1, self.treatment_dim)
        adjustment = F.binary_cross_entropy_with_logits(
            outputs["backdoor_logits"].reshape(-1, self.treatment_dim), action
        )
        total = denoise + 0.1 * adjustment
        return {"loss": total, "denoise": denoise, "adjustment": adjustment}

    def identifiability_statement(self) -> str:
        return (
            "PFD-BDCM: a dynamic backdoor-conditioned score model; when the "
            "skeleton/backdoor set is known, the backdoor adjustment identifies "
            "the interventional trajectory under sequential ignorability."
        )
