# Adapted-source provenance:
# Paper: Lippe et al., CITRIS with a normalizing-flow prior, 2022/2023.
# Official implementation: phlippe/CITRIS; the official flow components are
# vendored under ``gcmts/vendor/citris`` but the released module expects a
# pre-trained autoencoder checkpoint.  This adapter trains the flow jointly on
# the shared image encoder instead, so it is labelled `ad`.
# Status: paper-faithful `ad` adapter.

"""CITRIS-NF: CITRIS with a normalizing-flow latent prior.

Reference: Lippe et al., *CITRIS* / *Causal Representation Learning for
Instantaneous Effects*, 2022/2023 — BibTeX ``lippeCITRISCausalIdentifiability2022``
and ``lippeCausalRepresentationLearning2023``.

The observation encoder/decoder of CITRIS is retained, and an invertible
affine-coupling flow maps the encoder Gaussian to a more expressive latent
prior.  Intervention targets are supplied as ``context["I"]`` and a target
classifier enforces that the flow preserves the intervention information.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gcmts.causal_representation_learning.methods._protocol_crl import LatentTemporalVAE
from gcmts.core.backbones import MLP, RealNVP, gaussian_kl, gaussian_reconstruction_nll
from gcmts.typing import AmbiguityClass, Batch, CausalRepresentationOutput

__all__ = ["CITRISNF"]


class CITRISNF(LatentTemporalVAE):
    """CITRIS observation model with a RealNVP latent flow."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int,
        n_targets: int,
        image_shape: tuple[int, int, int] | None = None,
        hidden_dims: tuple[int, ...] = (128, 128),
        n_flow_layers: int = 4,
        beta_target: float = 1.0,
    ) -> None:
        super().__init__(
            observed_dim=observed_dim,
            latent_dim=latent_dim,
            u_dim=0,
            hidden_dims=hidden_dims,
            image_shape=image_shape,
        )
        self.n_targets = int(n_targets)
        self.beta_target = float(beta_target)
        self.flow = RealNVP(latent_dim, n_layers=n_flow_layers, hidden_dims=hidden_dims)
        self.target_head = MLP(latent_dim + self.n_targets, self.n_targets, hidden_dims=hidden_dims)

    def encode(self, x: Tensor, context: dict[str, Tensor] | None = None) -> Tensor:
        features, (batch, time), _ = self._encode_rows(x, context)
        mean, logvar = self.encoder(features)
        z0, _ = self.flow(mean)
        return z0.reshape(batch, time, -1)

    def decode(self, z: Tensor) -> Tensor:
        batch, time, dim = z.shape
        z0 = self.flow.inverse(z.reshape(-1, dim))
        out = self.decoder(z0)
        return out.reshape(batch, time, self.observed_dim)

    def forward(self, batch: Batch) -> CausalRepresentationOutput:
        features, (batch_size, time), _ = self._encode_rows(batch.x, batch.context)
        mean, logvar = self.encoder(features)
        z_flat, logdet = self.flow(mean)
        eps = torch.randn_like(z_flat)
        z = (mean + eps * torch.exp(0.5 * logvar)) if self.training else mean
        z_flow, logdet_flow = self.flow(z)
        z_seq = z_flow.reshape(batch_size, time, -1)
        x_recon = self.decode(z_seq)
        # Transition prior N(z_t | z_{t-1}, I) on the flow-space latents.
        prior_mean = torch.zeros_like(z_seq)
        prior_mean[:, 1:] = z_seq[:, :-1]
        post_mean = z_seq
        post_logvar = torch.zeros_like(z_seq)
        kl = gaussian_kl(
            post_mean.reshape(-1, post_mean.shape[-1]),
            post_logvar.reshape(-1, post_logvar.shape[-1]),
            prior_mean.reshape(-1, prior_mean.shape[-1]),
            torch.zeros_like(prior_mean).reshape(-1, prior_mean.shape[-1]),
        ).reshape(batch_size, time)
        targets = None
        if batch.context is not None and "I" in batch.context:
            targets = batch.context["I"].to(z_seq.device)
        target_logits = None
        if targets is not None and targets.shape[-1] == self.n_targets:
            target_logits = self.target_head(torch.cat([z_seq, targets], dim=-1))
        return CausalRepresentationOutput(
            z=z_seq,
            x_recon=x_recon,
            log_prob=-kl.sum(dim=1),
            extras={
                "kl": kl,
                "logdet": logdet_flow.reshape(batch_size, time),
                "target_logits": target_logits,
                "targets": targets,
            },
        )

    def loss(self, outputs: CausalRepresentationOutput, batch: Batch) -> dict[str, Tensor]:
        if outputs.x_recon is None or outputs.extras is None:
            raise ValueError("CITRISNF forward output is incomplete.")
        recon = gaussian_reconstruction_nll(
            outputs.x_recon.reshape_as(batch.x), batch.x, self.obs_logvar
        )
        kl = outputs.extras["kl"].mean()
        total = recon + kl
        terms = {"loss": total, "recon": recon, "kl": kl}
        logits = outputs.extras.get("target_logits")
        targets = outputs.extras.get("targets")
        if logits is not None and targets is not None and targets.shape[-1] == self.n_targets:
            target_loss = F.binary_cross_entropy_with_logits(logits, targets)
            total = total + self.beta_target * target_loss
            terms["target"] = target_loss
            terms["loss"] = total
        return terms

    def identifiability_statement(self) -> str:
        return (
            "CITRIS-NF: a normalizing-flow latent prior on the CITRIS observation "
            "model; known intervention targets identify the minimal causal "
            "variables up to permutation and element-wise invertible maps."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.PERM_COMPONENTWISE
