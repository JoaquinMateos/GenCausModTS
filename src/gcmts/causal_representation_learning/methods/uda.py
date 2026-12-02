# Adapted-source provenance:
# Paper: Song et al., Causal Temporal Representation Learning under Unknown
# Nonstationarity (UDA / unknown-domain adaptation), 2024.
# Official implementation: paper-first; no author code wired.
# Status: paper-faithful `ad` adapter.

"""UDA: block-wise latent environments with an unknown-domain HMM.

Reference: Song et al., *Causal Temporal Representation Learning with Unknown
Nonstationarity*, 2024 — BibTeX ``songCausalTemporalRepresentation2024``.

The latent vector is split into a time-invariant content block and a
domain-varying block.  A hidden Markov chain over environments modulates the
domain block; the regime posterior is marginalised with the forward algorithm
(:func:`gcmts.causal_representation_learning.methods._temporal.hmm_log_marginal`)
instead of being supervised by domain labels.
"""

from __future__ import annotations

import torch
from torch import Tensor

from gcmts.causal_representation_learning.methods._protocol_crl import LatentTemporalVAE
from gcmts.causal_representation_learning.methods._temporal import hmm_log_marginal
from gcmts.core.backbones import MLP
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["UDA"]


class UDA(LatentTemporalVAE):
    """Block-wise latent VAE with an unknown-domain HMM prior."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int,
        n_domains: int = 3,
        hidden_dims: tuple[int, ...] = (128, 128),
        image_shape: tuple[int, int, int] | None = None,
    ) -> None:
        super().__init__(
            observed_dim=observed_dim,
            latent_dim=latent_dim,
            u_dim=0,
            hidden_dims=hidden_dims,
            image_shape=image_shape,
        )
        self.n_domains = int(n_domains)
        self.content_dim = max(1, latent_dim // 2)
        self.domain_dim = latent_dim - self.content_dim
        # Domain block transition and domain-specific offsets.
        self.register_parameter(
            "domain_transition",
            torch.nn.Parameter(0.5 * torch.eye(self.domain_dim)),
        )
        self.register_parameter(
            "domain_offsets",
            torch.nn.Parameter(torch.zeros(self.n_domains, self.domain_dim)),
        )
        self.domain_head = MLP(latent_dim, self.n_domains, hidden_dims=hidden_dims)
        self.register_buffer(
            "hmm_transition",
            torch.log_softmax(torch.randn(self.n_domains, self.n_domains), dim=-1),
        )
        self.register_buffer(
            "hmm_initial",
            torch.log_softmax(torch.randn(self.n_domains), dim=-1),
        )

    def _domain_logits(self, z: Tensor) -> Tensor:
        return self.domain_head(z.reshape(-1, z.shape[-1])).reshape(
            *z.shape[:-1], self.n_domains
        )

    def _prior(
        self, z_past: Tensor, context: dict[str, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        del context
        last = z_past[:, -1]
        content = last[:, : self.content_dim]
        domain = last[:, self.content_dim :]
        logits = self._domain_logits(last)
        probabilities = torch.softmax(logits, dim=-1)
        offset = probabilities @ self.domain_offsets
        mean = torch.cat(
            [content, domain @ self.domain_transition.T + offset], dim=-1
        )
        return mean, torch.zeros_like(mean)

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del x_recon, batch
        logits = self._domain_logits(z)
        log_emission = torch.log_softmax(logits, dim=-1)
        marginal = hmm_log_marginal(
            log_emission, self.hmm_transition, self.hmm_initial
        ).mean()
        # A small entropy barrier keeps the domain posterior from collapsing.
        probabilities = torch.softmax(logits, dim=-1)
        entropy = -(probabilities.clamp_min(1e-8).log() * probabilities).sum(-1).mean()
        return {
            "aux_hmm": -1e-3 * marginal,
            "aux_domain_entropy": 1e-3 * entropy,
        }

    def identifiability_statement(self) -> str:
        return (
            "UDA: a content block shared across domains and a domain block driven "
            "by an unknown HMM; the marginal regime posterior is integrated out, "
            "so identification is up to permutation and component-wise invertible "
            "maps within each block."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.PERM_COMPONENTWISE
