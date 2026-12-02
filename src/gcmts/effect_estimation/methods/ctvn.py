# Adapted-source provenance:
# Paper: CTVN -- Causal Treatment-Outcome-Confounder VAE with a total-
# correlation penalty.
# Official implementation: none wired; paper-faithful `ad` adapter.
# Status: paper-faithful `ad` adapter.

"""CTVN: treatment/outcome/confounder factorisation for temporal effects.

Reference: CTVN — BibTeX ``ctvnCausalTreatmentOutcome`` (CTEE II.B.2).

The latent code is partitioned into treatment, outcome and confounding blocks.
A total-correlation penalty discourages information sharing across blocks, and
only the treatment block is re-sampled under a counterfactual action.  This is
the CTVN factorisation used by the graph-conditioned ablation as well.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gcmts.core.backbones import MLP, GaussianHead, gaussian_kl
from gcmts.effect_estimation.base import BaseEffectEstimator
from gcmts.effect_estimation.methods._protocol_ctee import actions, expand_action
from gcmts.typing import Batch, CounterfactualOutput

__all__ = ["CTVN"]


class CTVN(BaseEffectEstimator):
    """Treatment/outcome/confounder VAE with a total-correlation penalty."""

    def __init__(
        self,
        *,
        observed_dim: int,
        treatment_dim: int = 1,
        latent_dim: int = 12,
        hidden_dims: tuple[int, ...] = (128, 128),
        obs_noise: float = 0.1,
        tc_weight: float = 0.1,
        graph_conditioned: bool = False,
    ) -> None:
        super().__init__(observed_dim=observed_dim, treatment_dim=treatment_dim)
        self.state_dim = int(latent_dim)
        self.treatment_latent = max(1, self.state_dim // 3)
        self.outcome_latent = max(1, self.state_dim // 3)
        self.confounder_latent = self.state_dim - self.treatment_latent - self.outcome_latent
        self.tc_weight = float(tc_weight)
        self.graph_conditioned = bool(graph_conditioned)
        self.encoder = GaussianHead(
            observed_dim + treatment_dim, latent_dim, hidden_dims=hidden_dims
        )
        self.decoder = MLP(
            latent_dim + treatment_dim + (1 if graph_conditioned else 0),
            observed_dim,
            hidden_dims=hidden_dims,
        )
        self.treatment_head = MLP(self.treatment_latent, treatment_dim, hidden_dims=hidden_dims)
        self.outcome_head = MLP(self.outcome_latent, 1, hidden_dims=hidden_dims)
        self.treatment_prior = GaussianHead(
            treatment_dim, self.treatment_latent, hidden_dims=hidden_dims
        )
        self.register_buffer(
            "obs_logvar", torch.log(torch.tensor(obs_noise**2)).expand(1).clone()
        )

    def _split(self, z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        t = z[..., : self.treatment_latent]
        y = z[..., self.treatment_latent : self.treatment_latent + self.outcome_latent]
        c = z[..., self.treatment_latent + self.outcome_latent :]
        return t, y, c

    def _graph_signal(self, batch: Batch) -> Tensor | None:
        if not self.graph_conditioned:
            return None
        if batch.adjacency is not None:
            adjacency = batch.adjacency
            if adjacency.ndim == 3:
                adjacency = adjacency.mean(-1)
            signal = adjacency.mean(dim=-1, keepdim=True)
            if signal.shape[0] != batch.x.shape[0]:
                signal = signal.mean().expand(batch.x.shape[0], 1)
            return signal.unsqueeze(1).expand(-1, batch.x.shape[1], -1)
        return torch.zeros(batch.x.shape[0], batch.x.shape[1], 1, device=batch.x.device)

    def _decode(self, z: Tensor, action: Tensor, graph: Tensor | None) -> Tensor:
        features = [z, action]
        if graph is not None:
            features.append(graph)
        return self.decoder(torch.cat(features, dim=-1))

    def _encode(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        action = actions(batch, self.treatment_dim)
        mean, logvar = self.encoder(torch.cat([batch.x, action], dim=-1))
        eps = torch.randn_like(mean)
        return mean + eps * torch.exp(0.5 * logvar), mean, logvar, action

    def abduction(self, batch: Batch) -> dict[str, Tensor]:
        z, _, _, action = self._encode(batch)
        treatment, outcome, confounder = self._split(z)
        return {
            "z_treatment": treatment,
            "z_outcome": outcome,
            "z_confounder": confounder,
            "action": action,
            "graph": self._graph_signal(batch),
            "horizon": torch.tensor(batch.x.shape[1], device=batch.x.device),
        }

    def action(
        self, noise: dict[str, Tensor], intervention: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        horizon = int(noise["horizon"].item())
        action = expand_action(intervention["A"], horizon)
        mean, logvar = self.treatment_prior(action)
        eps = torch.randn_like(mean)
        return {
            **noise,
            "action": action,
            "z_treatment_cf": mean + eps * torch.exp(0.5 * logvar),
        }

    def prediction(self, context: dict[str, Tensor], horizon: int) -> Tensor:
        del horizon
        treatment = context.get("z_treatment_cf", context["z_treatment"])
        z = torch.cat(
            [treatment, context["z_outcome"], context["z_confounder"]], dim=-1
        )
        return self._decode(z, context["action"], context.get("graph"))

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
        graph = self._graph_signal(batch)
        recon = self._decode(z, action, graph)
        treatment, outcome, _ = self._split(z)
        prior_mean, prior_logvar = self.treatment_prior(action)
        return {
            "z": z,
            "mean": mean,
            "logvar": logvar,
            "recon": recon,
            "action": action,
            "treatment_logits": self.treatment_head(treatment),
            "outcome_prediction": self.outcome_head(outcome),
            "prior_mean": prior_mean,
            "prior_logvar": prior_logvar,
        }

    @staticmethod
    def _total_correlation(z: Tensor) -> Tensor:
        flat = z.reshape(-1, z.shape[-1])
        centered = flat - flat.mean(0, keepdim=True)
        covariance = centered.T @ centered / max(flat.shape[0] - 1, 1)
        off_diagonal = covariance - torch.diag(torch.diagonal(covariance))
        return off_diagonal.pow(2).mean()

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
        tc = self._total_correlation(outputs["z"])
        prior_kl = gaussian_kl(
            outputs["z"][..., : self.treatment_latent].reshape(-1, self.treatment_latent),
            torch.zeros_like(outputs["z"][..., : self.treatment_latent]).reshape(
                -1, self.treatment_latent
            ),
            outputs["prior_mean"].reshape(-1, self.treatment_latent),
            outputs["prior_logvar"].reshape(-1, self.treatment_latent),
        ).mean()
        total = recon + kl + treatment + self.tc_weight * tc + 0.1 * prior_kl
        return {
            "loss": total,
            "recon": recon,
            "kl": kl,
            "treatment": treatment,
            "tc": tc,
            "prior_kl": prior_kl,
        }

    def identifiability_statement(self) -> str:
        return (
            "CTVN: treatment, outcome and confounding blocks with a total-"
            "correlation penalty; counterfactuals replace only the treatment "
            "block, assuming sequential ignorability and positivity."
        )
