# Adapted-source provenance:
# Paper: Zhao et al., Generative Causal Interpretation Model (GCIM), 2023.
# Official implementation: none wired; paper-faithful diagnostic adapter.
# Status: paper-faithful `ad` diagnostic row.

"""GCIM: generative causal interpretation with a domain adapter (diagnostic).

Reference: Zhao et al., *Generative Causal Interpretation Model*, 2023 —
BibTeX ``zhaoGenerativeCausalInterpretation2023``.

The encoder is trained to reconstruct the series, to keep a sparse latent code,
and to *remove* domain information through a gradient-reversal classifier.
The spatio-temporal descriptor condition ``R >= 2K + 1`` is exposed as
``n_descriptors``; when it is not satisfied the row is reported as a diagnostic
instead of a rankable method.
"""

from __future__ import annotations

import torch
from torch import Tensor

from gcmts.causal_representation_learning.methods._protocol_crl import LatentTemporalVAE
from gcmts.core.backbones import GradientReversal, MLP
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["GCIM"]


class GCIM(LatentTemporalVAE):
    """Domain-adversarial sparse temporal VAE."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int,
        n_domains: int = 3,
        n_descriptors: int | None = None,
        hidden_dims: tuple[int, ...] = (128, 128),
        image_shape: tuple[int, int, int] | None = None,
        sparsity: float = 0.01,
    ) -> None:
        super().__init__(
            observed_dim=observed_dim,
            latent_dim=latent_dim,
            u_dim=0,
            hidden_dims=hidden_dims,
            image_shape=image_shape,
        )
        self.n_domains = int(n_domains)
        self.n_descriptors = int(n_descriptors or 2 * latent_dim + 1)
        self.sparsity = float(sparsity)
        self.domain_head = MLP(latent_dim, self.n_domains, hidden_dims=hidden_dims)
        self.reversal = GradientReversal(scale=1.0)
        self._last_adjacency = None

    def _domains(self, batch: Batch) -> Tensor | None:
        if batch.context is None:
            return None
        for key in ("u", "e", "r", "domain"):
            if key in batch.context:
                value = batch.context[key]
                if value.ndim > 2:
                    value = value[:, 0]
                if value.ndim == 1:
                    return value.long()
                return value.argmax(dim=-1).long()
        if batch.domain is not None:
            return batch.domain.reshape(-1).long()
        return None

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del x_recon
        flat = z.reshape(-1, z.shape[-1])
        logits = self.domain_head(self.reversal(flat))
        domains = self._domains(batch)
        adversarial = torch.zeros((), device=z.device)
        if domains is not None and domains.numel() == flat.shape[0]:
            adversarial = torch.nn.functional.cross_entropy(logits, domains)
        sparse = flat.abs().mean()
        return {
            "aux_adversarial": 0.1 * adversarial,
            "aux_sparsity": self.sparsity * sparse,
        }

    def identifiability_statement(self) -> str:
        return (
            "GCIM: domain-adversarial sparse latent code; diagnostic only, and "
            "the descriptor condition R >= 2K + 1 is recorded rather than assumed."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.UNKNOWN
