# Adapted-source provenance:
# Paper: APPEX -- Amortised Parameter Estimation of Piecewise linear SDEs.
# Official implementation: guanton/APPEX; not wired in this tree.
# Status: paper-faithful `ad` adapter.

"""APPEX: parameter estimation for a linear-Gaussian SDE.

Reference: APPEX — BibTeX ``appexAmortisedParameterEstimation`` (CRL I.A.2).

The observed process follows

.. math::
    dx_t = A x_t\\,dt + G\\,dW_t,

so the one-step transition is Gaussian with mean ``x_t + A x_t dt`` and
covariance ``dt G G^T``.  The drift ``A`` and the volatility factor ``G`` are
learned by maximising the conditional transition likelihood; ``A`` is the
native coefficient/graph object.  APPEX's amortised estimator is approximated
here by direct gradient-based maximum likelihood on the same object.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from gcmts.causal_representation_learning.base import BaseCausalRepresentationLearner
from gcmts.typing import AmbiguityClass, Batch, CausalRepresentationOutput

__all__ = ["APPEX"]


class APPEX(BaseCausalRepresentationLearner):
    """Linear-Gaussian SDE with a learned drift and volatility factor."""

    def __init__(
        self,
        *,
        observed_dim: int,
        dt: float = 1.0,
        sparsity: float = 0.01,
        diffusion_min: float = 1e-3,
    ) -> None:
        super().__init__(observed_dim=observed_dim, latent_dim=observed_dim, max_lag=1)
        self.dt = float(dt)
        self.sparsity = float(sparsity)
        self.diffusion_min = float(diffusion_min)
        self.drift = nn.Parameter(0.1 * torch.eye(observed_dim))
        self.diffusion_raw = nn.Parameter(0.1 * torch.eye(observed_dim))

    def _scale_tril(self) -> Tensor:
        lower = torch.tril(self.diffusion_raw)
        eye = torch.eye(self.observed_dim, device=lower.device, dtype=lower.dtype)
        return lower + self.diffusion_min * eye

    def encode(self, x: Tensor, context: dict[str, Tensor] | None = None) -> Tensor:
        del context
        return x

    def decode(self, z: Tensor) -> Tensor:
        return z

    def transition(
        self, z_past: Tensor, context: dict[str, Tensor] | None = None
    ) -> Tensor:
        del context
        state = z_past[:, -1]
        return state + state @ self.drift.T * self.dt

    def _nll(self, mean: Tensor, target: Tensor) -> Tensor:
        scale = self._scale_tril() * math.sqrt(self.dt)
        residual = (target - mean).reshape(-1, target.shape[-1])
        solved = torch.linalg.solve_triangular(scale, residual.T, upper=False).T
        log_det = torch.log(torch.diagonal(scale)).sum()
        dim = target.shape[-1]
        return 0.5 * (
            solved.pow(2).sum(-1).mean()
            + 2.0 * log_det
            + dim * math.log(2.0 * math.pi)
        )

    def forward(self, batch: Batch) -> CausalRepresentationOutput:
        x = batch.x
        mean = x[:, :-1] + (x[:, :-1] @ self.drift.T) * self.dt
        target = x[:, 1:]
        nll = self._nll(mean, target)
        x_recon = x.clone()
        x_recon[:, 1:] = mean
        return CausalRepresentationOutput(
            z=x,
            x_recon=x_recon,
            extras={"nll": nll, "drift": self.drift.detach()},
        )

    def loss(self, outputs: CausalRepresentationOutput, batch: Batch) -> dict[str, Tensor]:
        if outputs.extras is None:
            raise ValueError("APPEX forward output is incomplete.")
        nll = outputs.extras["nll"]
        sparse = self.sparsity * self.drift.abs().mean()
        total = nll + sparse
        return {"loss": total, "nll": nll, "sparsity": sparse}

    def get_latent_adjacency(self) -> Tensor | None:
        return self.drift.detach().abs().unsqueeze(-1)

    def identifiability_statement(self) -> str:
        return (
            "APPEX: a linear-Gaussian SDE with additive noise; the drift matrix "
            "is identified up to the observation basis, and the graph is the "
            "support of the drift."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.LINEAR_DEMIXING
