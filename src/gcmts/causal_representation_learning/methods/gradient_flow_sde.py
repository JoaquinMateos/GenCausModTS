# Adapted-source provenance:
# Paper: Gradient-flow SDE (away-from-equilibrium APPEX variant).
# Official implementation: guanton/APPEX; not wired in this tree.
# Status: paper-faithful `ad` adapter.

"""Gradient-flow SDE: transient drift is the negative gradient of a potential.

Reference: APPEX gradient-flow variant — BibTeX ``appexAmortisedParameterEstimation``.

.. math::
    dx_t = -\\nabla V_\\theta(x_t)\\,dt + G\\,dW_t .

The away-from-equilibrium condition makes the potential's Hessian full rank,
so the drift Jacobian is recoverable from the transient path.  The drift
Jacobian at the observed states is exposed as the coefficient object.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from gcmts.causal_representation_learning.base import BaseCausalRepresentationLearner
from gcmts.core.backbones import MLP
from gcmts.typing import AmbiguityClass, Batch, CausalRepresentationOutput

__all__ = ["GradientFlowSDE"]


class GradientFlowSDE(BaseCausalRepresentationLearner):
    """Double-well potential SDE with a learned gradient field."""

    def __init__(
        self,
        *,
        observed_dim: int,
        dt: float = 0.12,
        hidden_dims: tuple[int, ...] = (64, 64),
        diffusion_min: float = 1e-3,
        potential_scale: float = 1.0,
    ) -> None:
        super().__init__(observed_dim=observed_dim, latent_dim=observed_dim, max_lag=1)
        self.dt = float(dt)
        self.diffusion_min = float(diffusion_min)
        # V(x) = 0.5 * scale * ||x||^2 + MLP correction; the quadratic term keeps
        # the process stable while the MLP learns the non-gradient-free part.
        self.potential = MLP(observed_dim, 1, hidden_dims=hidden_dims)
        self.potential_scale = nn.Parameter(torch.tensor(float(potential_scale)))
        self.diffusion_raw = nn.Parameter(0.1 * torch.eye(observed_dim))
        self._last_jacobian: Tensor | None = None
        self._eval_sample: Tensor | None = None

    def _potential(self, x: Tensor) -> Tensor:
        return 0.5 * self.potential_scale * x.pow(2).sum(-1, keepdim=True) + self.potential(x)

    def drift(self, x: Tensor) -> Tensor:
        # The shared trainer evaluates validation batches inside ``no_grad``;
        # the gradient of the potential still needs a local autograd graph.
        with torch.enable_grad():
            if not x.requires_grad:
                x = x.detach().requires_grad_(True)
            potential = self._potential(x).sum()
            gradient = torch.autograd.grad(potential, x, create_graph=True)[0]
        return -gradient

    def _scale_tril(self) -> Tensor:
        lower = torch.tril(self.diffusion_raw)
        eye = torch.eye(self.observed_dim, device=lower.device, dtype=lower.dtype)
        return lower + self.diffusion_min * eye

    def _nll(self, mean: Tensor, target: Tensor) -> Tensor:
        scale = self._scale_tril() * math.sqrt(self.dt)
        residual = (target - mean).reshape(-1, target.shape[-1])
        solved = torch.linalg.solve_triangular(scale, residual.T, upper=False).T
        log_det = torch.log(torch.diagonal(scale)).sum()
        return 0.5 * (
            solved.pow(2).sum(-1).mean()
            + 2.0 * log_det
            + target.shape[-1] * math.log(2.0 * math.pi)
        )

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
        return state + self.drift(state) * self.dt

    def forward(self, batch: Batch) -> CausalRepresentationOutput:
        x = batch.x
        start = x[:, :-1].reshape(-1, self.observed_dim)
        drift = self.drift(start)
        mean = start + drift * self.dt
        target = x[:, 1:].reshape(-1, self.observed_dim)
        nll = self._nll(mean, target)
        # The Jacobian summary is only needed for evaluation.  Computing it on
        # every training step is prohibitively expensive for the 10,000-step
        # C4 budget, so training stores a small evaluation sample and the
        # metric accessor computes the Jacobian lazily.
        self._eval_sample = start[: min(16, start.shape[0])].detach()
        if not self.training:
            self._last_jacobian = self._jacobian_at(self._eval_sample)
        x_recon = x.clone()
        x_recon[:, 1:] = mean.reshape(x.shape[0], x.shape[1] - 1, self.observed_dim)
        return CausalRepresentationOutput(z=x, x_recon=x_recon, extras={"nll": nll})

    def loss(self, outputs: CausalRepresentationOutput, batch: Batch) -> dict[str, Tensor]:
        if outputs.extras is None:
            raise ValueError("GradientFlowSDE forward output is incomplete.")
        nll = outputs.extras["nll"]
        return {"loss": nll, "nll": nll}

    def _jacobian_at(self, sample: Tensor) -> Tensor:
        with torch.enable_grad():
            points = sample.detach()
            jacobians = []
            for index in range(points.shape[0]):
                point = points[index].detach().requires_grad_(True)
                jacobians.append(torch.autograd.functional.jacobian(self.drift, point))
        return torch.stack(jacobians, dim=0).detach().abs().mean(dim=0)

    def get_latent_adjacency(self) -> Tensor | None:
        if self._last_jacobian is None and self._eval_sample is not None:
            self._last_jacobian = self._jacobian_at(self._eval_sample)
        if self._last_jacobian is None:
            return None
        return self._last_jacobian.unsqueeze(-1)

    def identifiability_statement(self) -> str:
        return (
            "Gradient-flow SDE: away from equilibrium the drift is the negative "
            "gradient of a potential; the Hessian identifies the linearised "
            "coefficient matrix up to the observation basis."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.LINEAR_DEMIXING
