# Adapted-source provenance:
# Paper: CITE-VAE -- Causal Invariant Treatment Effect VAE.
# Official implementation: none wired; paper-faithful `ad` adapter.
# Status: paper-faithful `ad` adapter.

"""CITE-VAE: invariant/responsive latent split for temporal treatment effects.

Reference: CITE-VAE — BibTeX ``citeVAECausalInvariantTreatment`` (CTEE II.B.1).

The latent code is split into an *invariant* block, which should not predict the
treatment, and a *responsive* block, which carries the treatment mechanism.  The
invariant block is trained with a gradient-reversed treatment classifier, while
the responsive block is trained to predict the treatment and to follow a
treatment-conditioned prior.  A counterfactual replaces the treatment, samples
the responsive block from its new prior and decodes the trajectory.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gcmts.core.backbones import MLP, GaussianHead, GradientReversal, gaussian_kl
from gcmts.effect_estimation.base import BaseEffectEstimator
from gcmts.effect_estimation.methods._protocol_ctee import actions, expand_action
from gcmts.typing import Batch, CounterfactualOutput

__all__ = ["CITEVAE"]


class CITEVAE(BaseEffectEstimator):
    """Invariant/responsive VAE for time-varying treatments."""

    def __init__(
        self,
        *,
        observed_dim: int,
        treatment_dim: int = 1,
        latent_dim: int = 12,
        invariant_dim: int = 6,
        hidden_dims: tuple[int, ...] = (128, 128),
        obs_noise: float = 0.1,
        invariance_weight: float = 0.1,
    ) -> None:
        super().__init__(observed_dim=observed_dim, treatment_dim=treatment_dim)
        self.state_dim = int(latent_dim)
        self.invariant_dim = min(int(invariant_dim), self.state_dim - 1)
        self.responsive_dim = self.state_dim - self.invariant_dim
        self.invariance_weight = float(invariance_weight)
        self.encoder = GaussianHead(
            observed_dim + treatment_dim, latent_dim, hidden_dims=hidden_dims
        )
        self.decoder = MLP(
            latent_dim + treatment_dim, observed_dim, hidden_dims=hidden_dims
        )
        self.treatment_head = MLP(self.responsive_dim, treatment_dim, hidden_dims=hidden_dims)
        self.invariant_head = MLP(self.invariant_dim, treatment_dim, hidden_dims=hidden_dims)
        self.reversal = GradientReversal(scale=1.0)
        self.responsive_prior = GaussianHead(
            treatment_dim, self.responsive_dim, hidden_dims=hidden_dims
        )
        self.register_buffer(
            "obs_logvar", torch.log(torch.tensor(obs_noise**2)).expand(1).clone()
        )

    def _encode(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        action = actions(batch, self.treatment_dim)
        features = torch.cat([batch.x, action], dim=-1)
        mean, logvar = self.encoder(features)
        eps = torch.randn_like(mean)
        z = mean + eps * torch.exp(0.5 * logvar)
        return z, mean, logvar, action

    def _decode(self, z: Tensor, action: Tensor) -> Tensor:
        features = torch.cat([z, action], dim=-1)
        return self.decoder(features)

    def abduction(self, batch: Batch) -> dict[str, Tensor]:
        z, _, _, action = self._encode(batch)
        return {
            "z_invariant": z[..., : self.invariant_dim],
            "z_responsive": z[..., self.invariant_dim :],
            "action": action,
            "horizon": torch.tensor(batch.x.shape[1], device=batch.x.device),
        }

    def action(
        self, noise: dict[str, Tensor], intervention: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        horizon = int(noise["horizon"].item())
        action = expand_action(intervention["A"], horizon)
        mean, logvar = self.responsive_prior(action)
        eps = torch.randn_like(mean)
        responsive = mean + eps * torch.exp(0.5 * logvar)
        return {**noise, "action": action, "z_responsive_cf": responsive}

    def prediction(self, context: dict[str, Tensor], horizon: int) -> Tensor:
        del horizon
        z_inv = context["z_invariant"]
        z_resp = context.get("z_responsive_cf", context["z_responsive"])
        z = torch.cat([z_inv, z_resp], dim=-1)
        return self._decode(z, context["action"])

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
        z, mean, logvar, action = self._encode(batch)
        recon = self._decode(z, action)
        responsive = z[..., self.invariant_dim :]
        invariant = z[..., : self.invariant_dim]
        treatment_logits = self.treatment_head(responsive)
        invariant_logits = self.invariant_head(self.reversal(invariant))
        prior_mean, prior_logvar = self.responsive_prior(action)
        return {
            "z": z,
            "mean": mean,
            "logvar": logvar,
            "recon": recon,
            "action": action,
            "treatment_logits": treatment_logits,
            "invariant_logits": invariant_logits,
            "prior_mean": prior_mean,
            "prior_logvar": prior_logvar,
        }

    def loss(self, outputs: dict[str, Tensor], batch: Batch) -> dict[str, Tensor]:
        target = batch.target if batch.target is not None else batch.x
        recon = F.mse_loss(outputs["recon"], target)
        zeros = torch.zeros_like(outputs["mean"])
        kl = gaussian_kl(
            outputs["mean"].reshape(-1, self.state_dim),
            outputs["logvar"].reshape(-1, self.state_dim),
            zeros.reshape(-1, self.state_dim),
            zeros.reshape(-1, self.state_dim),
        ).mean()
        action = outputs["action"].reshape(-1, self.treatment_dim)
        treatment = F.binary_cross_entropy_with_logits(
            outputs["treatment_logits"].reshape(-1, self.treatment_dim), action
        )
        invariant = F.binary_cross_entropy_with_logits(
            outputs["invariant_logits"].reshape(-1, self.treatment_dim), action
        )
        responsive = outputs["z"][..., self.invariant_dim :]
        prior_kl = gaussian_kl(
            responsive.reshape(-1, self.responsive_dim),
            torch.zeros_like(responsive).reshape(-1, self.responsive_dim),
            outputs["prior_mean"].reshape(-1, self.responsive_dim),
            outputs["prior_logvar"].reshape(-1, self.responsive_dim),
        ).mean()
        total = recon + kl + treatment + self.invariance_weight * invariant + 0.1 * prior_kl
        return {
            "loss": total,
            "recon": recon,
            "kl": kl,
            "treatment": treatment,
            "invariance": invariant,
            "prior_kl": prior_kl,
        }

    def identifiability_statement(self) -> str:
        return (
            "CITE-VAE: an invariant block that is uninformative about treatment "
            "and a responsive block that carries the treatment mechanism; "
            "counterfactuals assume sequential ignorability and positivity."
        )
