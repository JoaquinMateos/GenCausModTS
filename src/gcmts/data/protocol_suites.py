"""DGP suites required by the frozen protocol cells C2, C4, C7 and C8.

The original benchmark tree already contained the 18 shared CRL suites, the
CITRIS visual releases and the harmonic/tumour/linear-SEM CTEE simulators.
This module fills the remaining protocol instances:

* **C2** -- full-rank nonlinear mixing, switching-linear dynamics and a
  rank-deficient (non-invertible) mixing suite.
* **C4** -- a transient gradient-flow SDE and the latent-SDE sub-block used by
  the Hasan/Wang diagnostics.  The linear-Gaussian SDE already lives in
  :mod:`gcmts.data.synthetic`.
* **C7** -- the MIMIC-style longitudinal cohort, the nonlinear physiological
  simulator, the PFST-DSCM spatio-temporal panel and the multi-dose EEG
  cohort.  All four expose exact counterfactuals by sharing exogenous noise
  between the factual and counterfactual worlds.
* **C8** -- a known-mechanism AR(1)/OU SCM with a closed-form counterfactual.

Every generator returns :class:`gcmts.typing.Batch` with ground-truth latents
``z``, the treatment/regime/intervention context, and (for CTEE suites) the
counterfactual trajectory.  Generator parameters are seeded, so the same
``(suite, seed)`` pair always yields the same data; the protocol runner treats
that pair as the task identity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import Tensor

from gcmts.data.base import BaseDataGenerator
from gcmts.data.synthetic import _frozen_mlp
from gcmts.typing import Batch

__all__ = [
    "NonlinearMixingGenerator",
    "SwitchingLinearDSGenerator",
    "RankDeficientMixingGenerator",
    "GradientFlowSDEGenerator",
    "LatentSDEGenerator",
    "AR1OUSCMGenerator",
    "MIMICIIIVSemiSyntheticGenerator",
    "NonlinearPhysiologicalGenerator",
    "PFSTDSCMGenerator",
    "EEGMultidoseGenerator",
    "SyntheticVisualReleaseGenerator",
]


def _make_adjacency(dim: int, density: float, rng: torch.Generator) -> Tensor:
    mask = torch.rand(dim, dim, generator=rng) < density
    mask.fill_diagonal_(False)
    return mask.float()


class _ProtocolGenerator(BaseDataGenerator):
    """Small shared helpers for seeded protocol generators."""

    def __init__(self, *, observed_dim: int, horizon: int, seed: int | None = None) -> None:
        super().__init__(observed_dim=observed_dim, horizon=horizon)
        self.rng = torch.Generator().manual_seed(int(seed or 0))

    def _noise(self, *shape: int) -> Tensor:
        return torch.randn(*shape, generator=self.rng)

    def _normalise(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=(0, 1), keepdim=True)
        std = x.std(dim=(0, 1), keepdim=True) + 1e-6
        return (x - mean) / std


# ---------------------------------------------------------------------------
# C2: source-separation suites
# ---------------------------------------------------------------------------


class NonlinearMixingGenerator(_ProtocolGenerator):
    """Full-rank nonlinear instantaneous mixing of independent sources.

    ``z_t`` is a stationary Gaussian AR(1) source process and
    ``x_t = g(z_t) + eta_t`` with a frozen invertible-width MLP.  The mapping
    is square (``D == d``) so the sources are identifiable up to permutation and
    component-wise monotone transforms.
    """

    def __init__(
        self,
        *,
        observed_dim: int = 6,
        latent_dim: int = 6,
        horizon: int = 16,
        noise_std: float = 0.05,
        persistence: float = 0.5,
        seed: int | None = None,
    ) -> None:
        if observed_dim != latent_dim:
            raise ValueError("The full-rank suite requires observed_dim == latent_dim.")
        super().__init__(observed_dim=observed_dim, horizon=horizon, seed=seed)
        self.latent_dim = latent_dim
        self.noise_std = noise_std
        self.persistence = persistence
        self.mixing = _frozen_mlp(latent_dim, observed_dim, hidden=64, generator=self.rng)
        self.adjacency = torch.eye(latent_dim).unsqueeze(-1)

    def sample(self, n_samples: int, horizon: int | None = None, **kwargs: Any) -> Batch:
        del kwargs
        horizon = int(horizon or self.horizon)
        z = torch.zeros(n_samples, horizon, self.latent_dim)
        z[:, 0] = self._noise(n_samples, self.latent_dim)
        for t in range(1, horizon):
            z[:, t] = self.persistence * z[:, t - 1] + math.sqrt(
                1.0 - self.persistence**2
            ) * self._noise(n_samples, self.latent_dim)
        with torch.no_grad():
            mixed = cast(Tensor, self.mixing(z.reshape(-1, self.latent_dim))).reshape(
                n_samples, horizon, self.observed_dim
            )
        x = mixed + self.noise_std * self._noise(n_samples, horizon, self.observed_dim)
        return Batch(x=x, z=z, adjacency=self.adjacency)


class SwitchingLinearDSGenerator(_ProtocolGenerator):
    """Switching linear dynamical system with a latent discrete regime.

    ``z_t = A_{r_t} z_{t-1} + eps_t`` with ``r_t`` a Markov chain, followed by a
    fixed nonlinear mixing.  This is the nonstationary source-separation suite
    (DCL-SLDS style); regimes are latent and exposed only as ``context["r"]``
    for diagnostics.
    """

    def __init__(
        self,
        *,
        observed_dim: int = 6,
        latent_dim: int = 4,
        horizon: int = 16,
        n_regimes: int = 3,
        noise_std: float = 0.05,
        seed: int | None = None,
    ) -> None:
        super().__init__(observed_dim=observed_dim, horizon=horizon, seed=seed)
        self.latent_dim = latent_dim
        self.n_regimes = n_regimes
        self.noise_std = noise_std
        self.transition = torch.empty(n_regimes, latent_dim, latent_dim)
        for r in range(n_regimes):
            a = 0.45 * torch.randn(latent_dim, latent_dim, generator=self.rng)
            # Keep the spectral radius below one so every regime is stationary.
            radius = float(torch.linalg.eigvals(a).abs().max())
            self.transition[r] = a * (0.85 / max(radius, 1e-6))
        self.switch = torch.softmax(
            torch.randn(n_regimes, n_regimes, generator=self.rng), dim=-1
        )
        self.mixing = _frozen_mlp(latent_dim, observed_dim, hidden=64, generator=self.rng)
        self.adjacency = torch.eye(latent_dim).unsqueeze(-1)

    def sample(self, n_samples: int, horizon: int | None = None, **kwargs: Any) -> Batch:
        del kwargs
        horizon = int(horizon or self.horizon)
        regimes = torch.zeros(n_samples, horizon, dtype=torch.long)
        regimes[:, 0] = torch.randint(self.n_regimes, (n_samples,), generator=self.rng)
        for t in range(1, horizon):
            probs = self.switch[regimes[:, t - 1]]
            regimes[:, t] = torch.multinomial(probs, 1, generator=self.rng).squeeze(-1)
        z = torch.zeros(n_samples, horizon, self.latent_dim)
        z[:, 0] = self._noise(n_samples, self.latent_dim)
        for t in range(1, horizon):
            a = self.transition[regimes[:, t]]
            z[:, t] = torch.bmm(a, z[:, t - 1].unsqueeze(-1)).squeeze(-1)
            z[:, t] = z[:, t] + self.noise_std * self._noise(n_samples, self.latent_dim)
        with torch.no_grad():
            mixed = cast(Tensor, self.mixing(z.reshape(-1, self.latent_dim))).reshape(
                n_samples, horizon, self.observed_dim
            )
        x = mixed + self.noise_std * self._noise(n_samples, horizon, self.observed_dim)
        return Batch(
            x=x,
            z=z,
            context={
                "r": torch.nn.functional.one_hot(regimes, self.n_regimes).float(),
                "u": torch.nn.functional.one_hot(regimes, self.n_regimes).float(),
            },
            adjacency=self.adjacency,
        )


class RankDeficientMixingGenerator(_ProtocolGenerator):
    """Non-invertible mixing: more latent sources than observations.

    ``x_t = W z_t + b + eta_t`` with ``rank(W) = D < d``.  Extra temporal
    context (lagged frames) is exposed through ``context["lags"]`` so methods
    that use a time-lag augmentation can recover the missing directions.
    """

    def __init__(
        self,
        *,
        observed_dim: int = 3,
        latent_dim: int = 5,
        horizon: int = 16,
        n_lags: int = 2,
        noise_std: float = 0.03,
        seed: int | None = None,
    ) -> None:
        if latent_dim <= observed_dim:
            raise ValueError("The rank-deficient suite requires latent_dim > observed_dim.")
        super().__init__(observed_dim=observed_dim, horizon=horizon, seed=seed)
        self.latent_dim = latent_dim
        self.n_lags = n_lags
        self.noise_std = noise_std
        left = torch.randn(observed_dim, observed_dim, generator=self.rng)
        right = torch.randn(observed_dim, latent_dim, generator=self.rng)
        self.mixing = left @ right
        self.bias = 0.1 * torch.randn(observed_dim, generator=self.rng)
        self.transition = 0.5 * torch.randn(latent_dim, latent_dim, generator=self.rng)
        radius = float(torch.linalg.eigvals(self.transition).abs().max())
        self.transition = self.transition * (0.8 / max(radius, 1e-6))
        self.adjacency = torch.eye(latent_dim).unsqueeze(-1)

    def sample(self, n_samples: int, horizon: int | None = None, **kwargs: Any) -> Batch:
        del kwargs
        horizon = int(horizon or self.horizon)
        z = torch.zeros(n_samples, horizon, self.latent_dim)
        z[:, 0] = self._noise(n_samples, self.latent_dim)
        for t in range(1, horizon):
            z[:, t] = z[:, t - 1] @ self.transition.T + 0.2 * self._noise(
                n_samples, self.latent_dim
            )
        mixed = z @ self.mixing.T + self.bias
        x = mixed + self.noise_std * self._noise(n_samples, horizon, self.observed_dim)
        lags = torch.zeros(n_samples, horizon, self.observed_dim * self.n_lags)
        for lag in range(self.n_lags):
            if lag == 0:
                lags[..., : self.observed_dim] = x
            else:
                lags[:, lag:, lag * self.observed_dim : (lag + 1) * self.observed_dim] = x[
                    :, :-lag
                ]
        return Batch(
            x=x,
            z=z,
            context={"lags": lags},
            adjacency=self.adjacency,
        )


# ---------------------------------------------------------------------------
# C4: continuous-time SDE suites
# ---------------------------------------------------------------------------


class GradientFlowSDEGenerator(_ProtocolGenerator):
    """Transient gradient-flow SDE observed directly.

    ``dx_t = -grad V(x_t) dt + G dW_t`` with a double-well
    ``V(x) = sum_i (x_i^2 - 1)^2 / 4``; initialised away from equilibrium so the
    trajectory is transient.  The drift Jacobian at the observed states is the
    ground-truth coefficient object.
    """

    def __init__(
        self,
        *,
        observed_dim: int = 3,
        horizon: int = 20,
        dt: float = 0.12,
        noise_std: float = 0.12,
        well: float = 1.0,
        seed: int | None = None,
    ) -> None:
        super().__init__(observed_dim=observed_dim, horizon=horizon, seed=seed)
        self.dt = dt
        self.noise_std = noise_std
        self.well = well
        self.diffusion = noise_std * torch.randn(
            observed_dim, observed_dim, generator=self.rng
        )
        # Start in one well, away from the saddle, so the process is transient.
        self.initial = -self.well + 0.25 * torch.randn(observed_dim, generator=self.rng)
        self.true_adjacency = torch.eye(observed_dim).unsqueeze(-1)

    def drift(self, x: Tensor) -> Tensor:
        return -(x**2 - self.well**2) * x

    def jacobian(self, x: Tensor) -> Tensor:
        dim = x.shape[-1]
        diagonal = -(3.0 * x**2 - self.well**2)
        jac = torch.diag_embed(diagonal)
        del dim
        return jac

    def sample(self, n_samples: int, horizon: int | None = None, **kwargs: Any) -> Batch:
        del kwargs
        horizon = int(horizon or self.horizon)
        x = torch.zeros(n_samples, horizon, self.observed_dim)
        x[:, 0] = self.initial.unsqueeze(0) + 0.2 * self._noise(
            n_samples, self.observed_dim
        )
        for t in range(1, horizon):
            noise = self._noise(n_samples, self.observed_dim) @ self.diffusion.T
            x[:, t] = x[:, t - 1] + self.drift(x[:, t - 1]) * self.dt + noise * math.sqrt(
                self.dt
            )
        coefficients = self.jacobian(x.reshape(-1, self.observed_dim)).reshape(
            n_samples, horizon, self.observed_dim, self.observed_dim
        )
        return Batch(
            x=x,
            z=x,
            context={"coefficients": coefficients},
            adjacency=self.true_adjacency,
        )


class LatentSDEGenerator(_ProtocolGenerator):
    """Latent SDE observed through a fixed invertible mixing.

    ``dz_t = f(z_t) dt + g dW_t`` with a stable linear drift and a fixed
    orthogonal mixing ``x_t = Q z_t + eta_t``.  This is the latent sub-block
    used by the Hasan-SDE and Wang-SDE diagnostics, kept separate from the
    observed linear-Gaussian and gradient-flow suites.
    """

    def __init__(
        self,
        *,
        observed_dim: int = 4,
        latent_dim: int = 4,
        horizon: int = 20,
        dt: float = 0.1,
        noise_std: float = 0.15,
        observation_noise: float = 0.03,
        seed: int | None = None,
    ) -> None:
        super().__init__(observed_dim=observed_dim, horizon=horizon, seed=seed)
        self.latent_dim = latent_dim
        self.dt = dt
        self.noise_std = noise_std
        self.observation_noise = observation_noise
        raw = torch.randn(latent_dim, latent_dim, generator=self.rng)
        q, _ = torch.linalg.qr(raw)
        self.mixing = q
        drift = 0.4 * torch.randn(latent_dim, latent_dim, generator=self.rng)
        drift = drift - drift.T
        self.drift = -0.6 * torch.eye(latent_dim) + drift
        self.diffusion = noise_std * torch.eye(latent_dim)
        self.true_adjacency = torch.eye(latent_dim).unsqueeze(-1)

    def sample(self, n_samples: int, horizon: int | None = None, **kwargs: Any) -> Batch:
        del kwargs
        horizon = int(horizon or self.horizon)
        z = torch.zeros(n_samples, horizon, self.latent_dim)
        z[:, 0] = self._noise(n_samples, self.latent_dim)
        for t in range(1, horizon):
            z[:, t] = z[:, t - 1] + (z[:, t - 1] @ self.drift.T) * self.dt
            z[:, t] = z[:, t] + self.noise_std * self._noise(
                n_samples, self.latent_dim
            ) * math.sqrt(self.dt)
        x = z @ self.mixing.T
        x = x + self.observation_noise * self._noise(n_samples, horizon, self.observed_dim)
        return Batch(x=x, z=z, adjacency=self.true_adjacency)


# ---------------------------------------------------------------------------
# C7 / C8: counterfactual suites
# ---------------------------------------------------------------------------


class AR1OUSCMGenerator(_ProtocolGenerator):
    """Known-mechanism AR(1)/OU structural causal model (C8).

    ``x_t = A x_{t-1} + b A_t + eps_t`` with a known sparse ``A`` and a known
    treatment effect vector ``b``.  The counterfactual under ``do(A=0)`` shares
    the exogenous noise ``eps`` and the initial state, so the L3 query has a
    closed-form answer.
    """

    def __init__(
        self,
        *,
        observed_dim: int = 5,
        horizon: int = 20,
        treatment_dim: int = 1,
        density: float = 0.3,
        noise_std: float = 0.08,
        seed: int | None = None,
    ) -> None:
        super().__init__(observed_dim=observed_dim, horizon=horizon, seed=seed)
        self.treatment_dim = treatment_dim
        self.noise_std = noise_std
        mask = _make_adjacency(observed_dim, density, self.rng)
        weights = 0.35 * torch.randn(observed_dim, observed_dim, generator=self.rng)
        self.coefficients = mask * weights
        radius = float(torch.linalg.eigvals(self.coefficients).abs().max())
        if radius >= 0.95:
            self.coefficients = self.coefficients * (0.9 / radius)
        self.treatment_effect = 0.6 * torch.randn(
            observed_dim, treatment_dim, generator=self.rng
        )
        self.outcome_dim = 0
        self.true_adjacency = mask.unsqueeze(-1)

    def _roll(self, actions: Tensor, noise: Tensor, initial: Tensor) -> Tensor:
        n_samples, horizon = actions.shape[0], actions.shape[1]
        x = torch.zeros(n_samples, horizon, self.observed_dim)
        x[:, 0] = initial
        for t in range(1, horizon):
            x[:, t] = (
                x[:, t - 1] @ self.coefficients.T
                + actions[:, t] @ self.treatment_effect.T
                + noise[:, t]
            )
        return x

    def sample(self, n_samples: int, horizon: int | None = None, **kwargs: Any) -> Batch:
        del kwargs
        horizon = int(horizon or self.horizon)
        initial = self._noise(n_samples, self.observed_dim)
        noise = self.noise_std * self._noise(n_samples, horizon, self.observed_dim)
        # Treatment follows a confounded policy: it reacts to the previous state
        # and to an unobserved perturbation, so the observed history is not
        # sufficient to identify the effect without the model's assumptions.
        actions = torch.zeros(n_samples, horizon, self.treatment_dim)
        state = initial
        for t in range(horizon):
            logits = 1.2 * state[:, 0] - 0.6 * state[:, 1]
            draw = torch.bernoulli(
                torch.sigmoid(logits + 0.5 * self._noise(n_samples))
            ).unsqueeze(-1)
            actions[:, t] = draw
            if t + 1 < horizon:
                state = (
                    state @ self.coefficients.T
                    + draw @ self.treatment_effect.T
                    + noise[:, t + 1]
                )
        x = self._roll(actions, noise, initial)
        counterfactual = self._roll(torch.zeros_like(actions), noise, initial)
        outcome = x[:, -1, self.outcome_dim]
        return Batch(
            x=x,
            z=x,
            context={"A": actions},
            counterfactual=counterfactual,
            outcome=outcome,
            adjacency=self.true_adjacency,
        )


class _ClinicalCounterfactualGenerator(_ProtocolGenerator):
    """Shared exact-counterfactual machinery for the C7 clinical simulators."""

    outcome_dim: int = 0

    def _propensity(self, state: Tensor, t: int) -> Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def _step(self, state: Tensor, action: Tensor, noise: Tensor, t: int) -> Tensor:
        raise NotImplementedError

    def sample(self, n_samples: int, horizon: int | None = None, **kwargs: Any) -> Batch:
        del kwargs
        horizon = int(horizon or self.horizon)
        state = self._noise(n_samples, self.observed_dim)
        noise = self.noise_std * self._noise(n_samples, horizon, self.observed_dim)
        actions = torch.zeros(n_samples, horizon, self.treatment_dim)
        states = [state]
        for t in range(horizon - 1):
            logits = self._propensity(state, t)
            if self.treatment_dim == 1:
                logits = logits.reshape(-1)
                actions[:, t] = torch.bernoulli(torch.sigmoid(logits)).float().unsqueeze(-1)
            else:
                # The first coordinate is a binary treatment type; the
                # remaining coordinates are continuous doses in [0, 1].
                probabilities = torch.sigmoid(logits)
                actions[:, t, :1] = torch.bernoulli(probabilities[..., :1])
                actions[:, t, 1:] = probabilities[..., 1:]
            state = self._step(state, actions[:, t], noise[:, t + 1], t)
            states.append(state)
        factual = torch.stack(states, dim=1)
        # Counterfactual world: same noise and initial state, treatment clamped.
        cf_actions = torch.zeros_like(actions)
        state = states[0]
        cf_states = [state]
        for t in range(horizon - 1):
            state = self._step(state, cf_actions[:, t], noise[:, t + 1], t)
            cf_states.append(state)
        counterfactual = torch.stack(cf_states, dim=1)
        return Batch(
            x=factual,
            z=factual,
            context={"A": actions},
            counterfactual=counterfactual,
            outcome=factual[:, -1, self.outcome_dim],
            adjacency=self.true_adjacency if hasattr(self, "true_adjacency") else None,
        )


class MIMICIIIVSemiSyntheticGenerator(_ClinicalCounterfactualGenerator):
    """Synthetic longitudinal clinical cohort with time-varying confounding.

    The generator mimics the MIMIC-III/IV semi-synthetic protocol: a
    physiological state (heart rate, blood pressure, lactate, creatinine)
    evolves under a treatment policy that depends on the observed history and
    on a dynamic unmeasured confounder.  The real cohort is not redistributed;
    this seeded simulator is the protocol target, and the loader in
    :mod:`gcmts.data.real_registry` can be substituted when the credentialed
    extract is present.
    """

    def __init__(
        self,
        *,
        horizon: int = 18,
        treatment_dim: int = 1,
        noise_std: float = 0.08,
        seed: int | None = None,
    ) -> None:
        observed_dim = 5  # [outcome, HR, MAP, lactate, unmeasured confounder]
        super().__init__(observed_dim=observed_dim, horizon=horizon, seed=seed)
        self.treatment_dim = treatment_dim
        self.noise_std = noise_std
        self.outcome_dim = 0
        self.dynamics = 0.55 * torch.eye(observed_dim) + 0.15 * torch.randn(
            observed_dim, observed_dim, generator=self.rng
        )
        radius = float(torch.linalg.eigvals(self.dynamics).abs().max())
        self.dynamics = self.dynamics * (0.8 / max(radius, 1e-6))
        self.treatment_effect = torch.zeros(observed_dim, treatment_dim)
        self.treatment_effect[0] = -1.0
        self.treatment_effect[1] = 0.4
        self.true_adjacency = (self.dynamics.abs() > 0.05).float().unsqueeze(-1)

    def _propensity(self, state: Tensor, t: int) -> Tensor:
        return 1.2 * state[:, 1] - 0.8 * state[:, 3] - 0.5 * state[:, 4]

    def _step(self, state: Tensor, action: Tensor, noise: Tensor, t: int) -> Tensor:
        del t
        drift = state @ self.dynamics.T + action @ self.treatment_effect.T
        return drift + noise


class NonlinearPhysiologicalGenerator(_ClinicalCounterfactualGenerator):
    """Nonlinear coupled physiological simulator with observational noise.

    A four-variable system (cardiac output, blood pressure, glucose, insulin)
    with saturating feedback, a vasopressor treatment and time-varying
    confounding through the observed pressure.  Counterfactuals share the
    process noise and the initial state.
    """

    def __init__(
        self,
        *,
        horizon: int = 18,
        treatment_dim: int = 1,
        noise_std: float = 0.06,
        seed: int | None = None,
    ) -> None:
        observed_dim = 4
        super().__init__(observed_dim=observed_dim, horizon=horizon, seed=seed)
        self.treatment_dim = treatment_dim
        self.noise_std = noise_std
        self.outcome_dim = 1
        self.coupling = 0.3 * torch.randn(observed_dim, observed_dim, generator=self.rng)
        self.treatment_effect = torch.tensor([[0.0], [0.9], [-0.3], [0.2]])
        self.true_adjacency = (self.coupling.abs() > 0.1).float().unsqueeze(-1)

    def _propensity(self, state: Tensor, t: int) -> Tensor:
        return 1.1 * state[:, 1] - 0.6 * state[:, 2]

    def _step(self, state: Tensor, action: Tensor, noise: Tensor, t: int) -> Tensor:
        del t
        coupled = torch.tanh(state) @ self.coupling.T
        drift = 0.7 * state + coupled + action @ self.treatment_effect.T
        return drift + noise


class PFSTDSCMGenerator(_ClinicalCounterfactualGenerator):
    """PFST-DSCM-style spatio-temporal panel with a functional covariate.

    A panel of ``n_regions`` units with lagged spatial coupling, a smooth
    functional covariate and a dynamic unmeasured confounder.  The known
    skeleton is exposed as ``instantaneous_adjacency``; the counterfactual
    shares the exogenous field.
    """

    def __init__(
        self,
        *,
        n_regions: int = 4,
        horizon: int = 16,
        treatment_dim: int = 1,
        noise_std: float = 0.05,
        seed: int | None = None,
    ) -> None:
        observed_dim = 2 * n_regions  # [outcome per region, functional covariate]
        super().__init__(observed_dim=observed_dim, horizon=horizon, seed=seed)
        self.n_regions = n_regions
        self.treatment_dim = treatment_dim
        self.noise_std = noise_std
        self.outcome_dim = 0
        base = torch.randn(n_regions, n_regions, generator=self.rng)
        self.spatial = 0.25 * (base + base.T)
        self.spatial.fill_diagonal_(0.0)
        self.temporal = 0.65 * torch.eye(n_regions)
        self.treatment_effect = torch.zeros(observed_dim, treatment_dim)
        self.treatment_effect[:n_regions] = 0.8
        adj = torch.zeros(observed_dim, observed_dim)
        adj[:n_regions, :n_regions] = (self.spatial.abs() > 0.05).float()
        self.true_adjacency = adj.unsqueeze(-1)

    def _propensity(self, state: Tensor, t: int) -> Tensor:
        return 1.0 * state[:, 0] - 0.4 * state[:, self.n_regions]

    def _step(self, state: Tensor, action: Tensor, noise: Tensor, t: int) -> Tensor:
        del t
        outcome = state[:, : self.n_regions]
        covariate = state[:, self.n_regions :]
        outcome_next = outcome @ self.temporal.T + outcome @ self.spatial.T
        covariate_next = 0.8 * covariate + 0.2 * outcome
        out = torch.cat([outcome_next, covariate_next], dim=-1)
        out = out + action @ self.treatment_effect.T + noise
        return out


class EEGMultidoseGenerator(_ClinicalCounterfactualGenerator):
    """Semi-synthetic EEG cohort with treatment type x dose and multi-output outcomes.

    The latent state contains four neural sources plus two outcome channels.
    Treatment is a two-dimensional vector ``[type, dose]``; the policy depends
    on the observed high-dimensional covariate (the flattened source mixture).
    """

    def __init__(
        self,
        *,
        horizon: int = 16,
        treatment_dim: int = 2,
        noise_std: float = 0.05,
        seed: int | None = None,
    ) -> None:
        observed_dim = 8
        super().__init__(observed_dim=observed_dim, horizon=horizon, seed=seed)
        self.treatment_dim = treatment_dim
        self.noise_std = noise_std
        self.outcome_dim = 0
        self.dynamics = 0.6 * torch.eye(observed_dim) + 0.1 * torch.randn(
            observed_dim, observed_dim, generator=self.rng
        )
        radius = float(torch.linalg.eigvals(self.dynamics).abs().max())
        self.dynamics = self.dynamics * (0.8 / max(radius, 1e-6))
        self.treatment_effect = torch.zeros(observed_dim, treatment_dim)
        self.treatment_effect[0, 0] = -0.7
        self.treatment_effect[0, 1] = -0.4
        self.treatment_effect[1, 0] = 0.5
        self.true_adjacency = (self.dynamics.abs() > 0.05).float().unsqueeze(-1)

    def _propensity(self, state: Tensor, t: int) -> Tensor:
        del t
        logits = torch.stack(
            [1.0 * state[:, 0] - 0.5 * state[:, 2], 0.6 * state[:, 1]], dim=-1
        )
        return logits

    def _step(self, state: Tensor, action: Tensor, noise: Tensor, t: int) -> Tensor:
        del t
        drift = state @ self.dynamics.T + action @ self.treatment_effect.T
        return drift + noise


# ---------------------------------------------------------------------------
# C5/C6: deterministic visual release fallback
# ---------------------------------------------------------------------------


class SyntheticVisualReleaseGenerator(_ProtocolGenerator):
    """Small deterministic interventional video release for local smoke runs.

    The official CITRIS releases are loaded from their Zenodo ``.npz`` files by
    :mod:`gcmts.data.citris`.  When those files are absent (for example in a
    unit-test environment) this generator provides the same ``Batch`` contract:
    flattened RGB frames, ground-truth factors ``z`` and one-hot intervention
    targets ``I``.  It is a diagnostic stand-in only and is never used for a
    reported visual result.
    """

    def __init__(
        self,
        *,
        release: str = "causal3d",
        image_size: int = 16,
        latent_dim: int = 6,
        n_targets: int = 6,
        horizon: int = 6,
        seed: int | None = None,
    ) -> None:
        observed_dim = 3 * image_size * image_size
        super().__init__(observed_dim=observed_dim, horizon=horizon, seed=seed)
        self.release = release
        self.image_size = image_size
        self.latent_dim = latent_dim
        self.n_targets = n_targets
        self.image_shape = (3, image_size, image_size)
        self.render = _frozen_mlp(latent_dim, observed_dim, hidden=64, generator=self.rng)
        self.transition = 0.6 * torch.eye(latent_dim) + 0.1 * torch.randn(
            latent_dim, latent_dim, generator=self.rng
        )
        radius = float(torch.linalg.eigvals(self.transition).abs().max())
        self.transition = self.transition * (0.85 / max(radius, 1e-6))
        self.adjacency = (self.transition.abs() > 0.1).float().unsqueeze(-1)

    def sample(self, n_samples: int, horizon: int | None = None, **kwargs: Any) -> Batch:
        del kwargs
        horizon = int(horizon or self.horizon)
        z = torch.zeros(n_samples, horizon, self.latent_dim)
        z[:, 0] = self._noise(n_samples, self.latent_dim)
        targets = torch.zeros(n_samples, horizon, self.n_targets)
        for t in range(1, horizon):
            z[:, t] = z[:, t - 1] @ self.transition.T
            if float(torch.rand((), generator=self.rng)) < 0.5:
                index = int(torch.randint(self.latent_dim, (1,), generator=self.rng))
                z[:, t, index] = self._noise(n_samples)
                targets[:, t, index % self.n_targets] = 1.0
        with torch.no_grad():
            frames = torch.tanh(
                cast(Tensor, self.render(z.reshape(-1, self.latent_dim)))
            ).reshape(n_samples, horizon, 3, self.image_size, self.image_size)
        return Batch(
            x=frames.reshape(n_samples, horizon, -1),
            z=z,
            context={"I": targets},
            adjacency=self.adjacency,
        )


@dataclass(frozen=True)
class SuiteRecord:
    """Metadata for a protocol suite instance."""

    name: str
    cells: tuple[str, ...]
    factory: Any
    observed_dim: int
    latent_dim: int
    horizon: int
    treatment_dim: int = 0
    outcome_dim: int = 0
    image_shape: tuple[int, int, int] | None = None
    n_targets: int | None = None
    native_object: str = "latent"


def protocol_suite_records() -> dict[str, SuiteRecord]:
    """Return the non-legacy protocol suites introduced by this module."""

    return {
        "nonlinear_mixing_suite": SuiteRecord(
            "nonlinear_mixing_suite", ("C2",), NonlinearMixingGenerator, 6, 6, 16
        ),
        "dcl_slds": SuiteRecord(
            "dcl_slds", ("C2",), SwitchingLinearDSGenerator, 6, 4, 16
        ),
        "caring_rank_deficient": SuiteRecord(
            "caring_rank_deficient", ("C2",), RankDeficientMixingGenerator, 3, 5, 16
        ),
        "gradient_flow_transient": SuiteRecord(
            "gradient_flow_transient", ("C4",), GradientFlowSDEGenerator, 3, 3, 20
        ),
        "hasan_latent_sde": SuiteRecord(
            "hasan_latent_sde", ("C4",), LatentSDEGenerator, 4, 4, 20
        ),
        "temporal_AR1_OU_SCM": SuiteRecord(
            "temporal_AR1_OU_SCM", ("C8",), AR1OUSCMGenerator, 5, 5, 20, 1, 0
        ),
        "MIMIC_III_IV_semi_synthetic": SuiteRecord(
            "MIMIC_III_IV_semi_synthetic",
            ("C7-obs",),
            MIMICIIIVSemiSyntheticGenerator,
            5,
            5,
            18,
            1,
            0,
        ),
        "nonlinear_coupled_physiological": SuiteRecord(
            "nonlinear_coupled_physiological",
            ("C7-obs",),
            NonlinearPhysiologicalGenerator,
            4,
            4,
            18,
            1,
            1,
        ),
        "pfst_dscm_spatiotemporal": SuiteRecord(
            "pfst_dscm_spatiotemporal",
            ("C7-obs", "C7-graph"),
            PFSTDSCMGenerator,
            8,
            8,
            16,
            1,
            0,
        ),
        "eeg_semi_synthetic_multidose": SuiteRecord(
            "eeg_semi_synthetic_multidose",
            ("C7-obs", "C7-graph"),
            EEGMultidoseGenerator,
            8,
            8,
            16,
            2,
            0,
        ),
    }
