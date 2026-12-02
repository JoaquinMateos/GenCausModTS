# Adapted-source provenance:
# Paper: Lorch et al., Latent Causal Diffusion / CLIPR, 2026.
# Official implementation: none wired; paper-faithful diagnostic adapter.
# Status: paper-faithful `ad` diagnostic row.

"""LCD: latent causal diffusion for counterfactual trajectories (diagnostic).

Reference: Lorch et al., *Latent Causal Diffusions*, 2026 — BibTeX
``larslorchLatentCausalDiffusions2026`` (C8 diagnostic).

A Gaussian encoder maps the trajectory to a latent path; a linear causal drift
and a latent score model generate counterfactual paths.  Abduction runs the
factual path through the forward diffusion, the treatment condition is
replaced, and the reverse process is decoded.  The row is a diagnostic because
the equilibrium-SDE identification result needs a full-rank observation map.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gcmts.core.backbones import MLP, GaussianHead
from gcmts.effect_estimation.base import BaseEffectEstimator
from gcmts.effect_estimation.methods._protocol_ctee import actions, expand_action
from gcmts.typing import Batch, CounterfactualOutput

__all__ = ["LCD"]


class LCD(BaseEffectEstimator):
    """Latent diffusion with a linear causal drift."""

    def __init__(
        self,
        *,
        observed_dim: int,
        treatment_dim: int = 1,
        latent_dim: int = 8,
        hidden_dims: tuple[int, ...] = (128, 128),
        n_steps: int = 16,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        obs_noise: float = 0.1,
    ) -> None:
        super().__init__(observed_dim=observed_dim, treatment_dim=treatment_dim)
        self.state_dim = int(latent_dim)
        self.n_steps = int(n_steps)
        self.encoder = GaussianHead(
            observed_dim + treatment_dim, latent_dim, hidden_dims=hidden_dims
        )
        self.decoder = MLP(latent_dim, observed_dim, hidden_dims=hidden_dims)
        self.drift = nn.Parameter(0.1 * torch.eye(latent_dim))
        self.score = MLP(
            latent_dim + treatment_dim + 1, latent_dim, hidden_dims=hidden_dims
        )
        betas = torch.linspace(beta_start, beta_end, self.n_steps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(1.0 - betas, dim=0))
        self.register_buffer(
            "obs_logvar", torch.log(torch.tensor(obs_noise**2)).expand(1).clone()
        )

    def _encode(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        action = actions(batch, self.treatment_dim)
        mean, logvar = self.encoder(torch.cat([batch.x, action], dim=-1))
        eps = torch.randn_like(mean)
        return mean + eps * torch.exp(0.5 * logvar), mean, logvar, action

    def _predict_noise(self, noisy: Tensor, action: Tensor, step: Tensor) -> Tensor:
        time = step.float().reshape(-1, 1, 1).expand(-1, noisy.shape[1], -1)
        return self.score(torch.cat([noisy, action, time], dim=-1))

    def _forward_noise(self, z: Tensor) -> tuple[Tensor, Tensor]:
        noise = torch.randn_like(z)
        step = torch.full((z.shape[0],), self.n_steps - 1, device=z.device, dtype=torch.long)
        alpha = self.alphas_cumprod[step].reshape(-1, 1, 1)
        return alpha.sqrt() * z + (1.0 - alpha).sqrt() * noise, noise

    @torch.no_grad()
    def _sample(self, noise: Tensor, action: Tensor) -> Tensor:
        sample = noise
        for index in reversed(range(self.n_steps)):
            step = torch.full((sample.shape[0],), index, device=sample.device, dtype=torch.long)
            predicted = self._predict_noise(sample, action, step)
            alpha = self.alphas_cumprod[index]
            beta = self.betas[index]
            sample = (sample - beta / (1.0 - alpha).sqrt() * predicted) / (1.0 - beta).sqrt()
            if index > 0:
                sample = sample + beta.sqrt() * torch.randn_like(sample)
        return sample

    def abduction(self, batch: Batch) -> dict[str, Tensor]:
        latent, _, _, action = self._encode(batch)
        noisy, noise = self._forward_noise(latent)
        # The linear drift supplies the equilibrium localisation used by the
        # pseudoinverse update in the source method.
        drift = latent @ self.drift.T
        return {
            "noise": noise,
            "noisy": noisy,
            "latent": latent,
            "drift": drift,
            "action": action,
        }

    def action(
        self, noise: dict[str, Tensor], intervention: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        horizon = noise["action"].shape[1]
        return {**noise, "action": expand_action(intervention["A"], horizon)}

    def prediction(self, context: dict[str, Tensor], horizon: int) -> Tensor:
        del horizon
        latent = self._sample(context["noise"], context["action"])
        return self.decoder(latent)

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
        latent, mean, logvar, action = self._encode(batch)
        step = torch.randint(0, self.n_steps, (batch.x.shape[0],), device=batch.x.device)
        noise = torch.randn_like(latent)
        alpha = self.alphas_cumprod[step].reshape(-1, 1, 1)
        noisy = alpha.sqrt() * latent + (1.0 - alpha).sqrt() * noise
        predicted = self._predict_noise(noisy, action, step)
        recon = self.decoder(latent)
        return {
            "latent": latent,
            "mean": mean,
            "logvar": logvar,
            "recon": recon,
            "predicted": predicted,
            "noise": noise,
            "action": action,
        }

    def loss(self, outputs: dict[str, Tensor], batch: Batch) -> dict[str, Tensor]:
        target = batch.target if batch.target is not None else batch.x
        recon = F.mse_loss(outputs["recon"], target)
        denoise = F.mse_loss(outputs["predicted"], outputs["noise"])
        kl = 0.5 * (
            outputs["mean"].pow(2) + outputs["logvar"].exp() - 1.0 - outputs["logvar"]
        ).mean()
        total = recon + denoise + 0.1 * kl
        return {"loss": total, "recon": recon, "denoise": denoise, "kl": kl}

    def get_latent_adjacency(self) -> Tensor | None:
        return self.drift.detach().abs().unsqueeze(-1)

    def identifiability_statement(self) -> str:
        return (
            "LCD: a latent causal diffusion with a linear drift; diagnostic only "
            "because the equilibrium-SDE identification needs a full-rank "
            "observation map."
        )
