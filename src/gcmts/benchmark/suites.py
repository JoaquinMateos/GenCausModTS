"""Canonical suite registry for protocol cells C1--C9.

The registry binds each protocol instance in ``BENCHMARK_PROTOCOL.yaml`` to a
seeded generator and to the object/native-metric metadata the runner needs.
It is deliberately explicit: no suite is inferred from a filename and no method
gets a private split.  The runner always draws the same ``(suite, seed)`` task
and hands it to every declared method.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

from gcmts.data.causal3dident import Causal3DIdentImageGenerator
from gcmts.data.citris import (
    BallInBoxesGenerator,
    CausalPinballGenerator,
    InterventionalPongGenerator,
    TemporalCausal3DIdentGenerator,
)
from gcmts.data.control import MountainCarGenerator, PendulumGenerator
from gcmts.data.hierarchical import HierarchicalTemporalGenerator
from gcmts.data.linear_processes import OUProcessGenerator, VARMAProcessGenerator
from gcmts.data.lorenz import LorenzGenerator
from gcmts.data.physics import PhysicsSCMGenerator
from gcmts.data.protocol_suites import (
    AR1OUSCMGenerator,
    EEGMultidoseGenerator,
    GradientFlowSDEGenerator,
    LatentSDEGenerator,
    MIMICIIIVSemiSyntheticGenerator,
    NonlinearMixingGenerator,
    NonlinearPhysiologicalGenerator,
    PFSTDSCMGenerator,
    RankDeficientMixingGenerator,
    SwitchingLinearDSGenerator,
    SyntheticVisualReleaseGenerator,
)
from gcmts.data.sem_effect import TimeVaryingSEMGenerator
from gcmts.data.semi_synthetic import TumourGrowthSimulator
from gcmts.data.synthetic import (
    CartPoleGenerator,
    Causal3DIdentGenerator,
    LinearSDEGenerator,
    TemporalNonlinearGenerator,
)
from gcmts.data.voronoi import VoronoiGenerator
from gcmts.data.synthetic_effect import HarmonicOscillatorGenerator

__all__ = ["SuiteSpec", "SUITES", "suite_names", "make_suite", "suites_for_cell"]


@dataclass(frozen=True)
class SuiteSpec:
    """A seeded protocol suite with its object metadata."""

    name: str
    cells: tuple[str, ...]
    factory: Callable[[int], Any]
    observed_dim: int
    latent_dim: int
    horizon: int
    treatment_dim: int = 0
    outcome_dim: int = 0
    image_shape: tuple[int, int, int] | None = None
    n_targets: int | None = None
    n_regimes: int = 1
    native_object: str = "latent"
    regime: str = "observed"
    native_metric: str = "mcc"
    note: str = ""
    fallback: bool = False
    tags: tuple[str, ...] = field(default_factory=tuple)

    def build(self, seed: int) -> Any:
        return self.factory(int(seed))


# ---------------------------------------------------------------------------
# 18 shared CRL suites (C1-obs / C1-hid / C3)
# ---------------------------------------------------------------------------

_SHARED: dict[str, SuiteSpec] = {
    "npvar": SuiteSpec(
        "npvar",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: TemporalNonlinearGenerator(
            observed_dim=6, latent_dim=3, horizon=16, max_lag=1, n_regimes=4,
            regime_mode="time", mixing="mlp", seed=seed,
        ),
        6, 3, 16, n_regimes=4,
    ),
    "npvar_linear": SuiteSpec(
        "npvar_linear",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: TemporalNonlinearGenerator(
            observed_dim=6, latent_dim=3, horizon=16, max_lag=1, n_regimes=4,
            regime_mode="time", mixing="linear", seed=seed,
        ),
        6, 3, 16, n_regimes=4,
    ),
    "npvar_hard": SuiteSpec(
        "npvar_hard",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: TemporalNonlinearGenerator(
            observed_dim=8, latent_dim=6, horizon=16, max_lag=1, n_regimes=4,
            regime_mode="time", mixing="mlp", noise_std=0.2, seed=seed,
        ),
        8, 6, 16, n_regimes=4,
    ),
    "causal3d": SuiteSpec(
        "causal3d",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: Causal3DIdentGenerator(
            observed_dim=4, latent_dim=4, horizon=16, max_lag=1,
            mixing="invertible", seed=seed,
        ),
        4, 4, 16,
    ),
    "cartpole": SuiteSpec(
        "cartpole",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: CartPoleGenerator(horizon=16, observed_dim=4, n_regimes=3, seed=seed),
        4, 4, 16, n_regimes=3,
    ),
    "voronoi": SuiteSpec(
        "voronoi",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: VoronoiGenerator(n_vars=5, horizon=16, seed=seed),
        6, 6, 16, native_object="support",
    ),
    "child": SuiteSpec(
        "child",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: HierarchicalTemporalGenerator(
            width=4, n_layers=2, horizon=12, observed_dim=4, seed=seed
        ),
        4, 8, 12,
    ),
    "lorenz": SuiteSpec(
        "lorenz",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: LorenzGenerator(
            observed_dim=6, horizon=16, n_regimes=3, mixing="mlp", seed=seed
        ),
        6, 3, 16, n_regimes=3,
    ),
    "lorenz96": SuiteSpec(
        "lorenz96",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: PhysicsSCMGenerator(
            system="lorenz96", observed_dim=10, horizon=16, n_regimes=3, seed=seed
        ),
        10, 5, 16, n_regimes=3,
    ),
    "pcl": SuiteSpec(
        "pcl",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: PhysicsSCMGenerator(
            system="pcl", observed_dim=12, horizon=16, n_regimes=3, seed=seed
        ),
        12, 6, 16, n_regimes=3,
    ),
    "kuramoto": SuiteSpec(
        "kuramoto",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: PhysicsSCMGenerator(
            system="kuramoto", observed_dim=12, horizon=16, n_regimes=3, seed=seed
        ),
        12, 6, 16, n_regimes=3,
    ),
    "lotka_volterra": SuiteSpec(
        "lotka_volterra",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: PhysicsSCMGenerator(
            system="lotka_volterra", observed_dim=8, horizon=16, n_regimes=3, seed=seed
        ),
        8, 4, 16, n_regimes=3,
    ),
    "duffing": SuiteSpec(
        "duffing",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: PhysicsSCMGenerator(
            system="duffing", observed_dim=4, horizon=16, n_regimes=3, seed=seed
        ),
        4, 2, 16, n_regimes=3,
    ),
    "fitzhugh_nagumo": SuiteSpec(
        "fitzhugh_nagumo",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: PhysicsSCMGenerator(
            system="fitzhugh_nagumo", observed_dim=4, horizon=16, n_regimes=3, seed=seed
        ),
        4, 2, 16, n_regimes=3,
    ),
    "chua": SuiteSpec(
        "chua",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: PhysicsSCMGenerator(
            system="chua", observed_dim=6, horizon=16, n_regimes=3, seed=seed
        ),
        6, 3, 16, n_regimes=3,
    ),
    "van_der_pol": SuiteSpec(
        "van_der_pol",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: PhysicsSCMGenerator(
            system="van_der_pol", observed_dim=4, horizon=16, n_regimes=3, seed=seed
        ),
        4, 2, 16, n_regimes=3,
    ),
    "pendulum": SuiteSpec(
        "pendulum",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: PendulumGenerator(observed_dim=4, horizon=16, n_regimes=3, seed=seed),
        4, 2, 16, n_regimes=3,
    ),
    "mountain_car": SuiteSpec(
        "mountain_car",
        ("C1-obs", "C1-hid", "C3"),
        lambda seed: MountainCarGenerator(
            observed_dim=4, horizon=16, n_regimes=3, seed=seed
        ),
        4, 2, 16, n_regimes=3,
    ),
}


# ---------------------------------------------------------------------------
# C2 source-separation suites
# ---------------------------------------------------------------------------

_C2: dict[str, SuiteSpec] = {
    "nonlinear_mixing_suite": SuiteSpec(
        "nonlinear_mixing_suite", ("C2",),
        lambda seed: NonlinearMixingGenerator(seed=seed),
        6, 6, 16, native_metric="mcc",
    ),
    "dcl_slds": SuiteSpec(
        "dcl_slds", ("C2",),
        lambda seed: SwitchingLinearDSGenerator(seed=seed),
        6, 4, 16, n_regimes=3, regime="hidden", native_metric="mcc",
    ),
    "caring_rank_deficient": SuiteSpec(
        "caring_rank_deficient", ("C2",),
        lambda seed: RankDeficientMixingGenerator(seed=seed),
        3, 5, 16, native_metric="mcc",
    ),
}


# ---------------------------------------------------------------------------
# C4 continuous-time suites
# ---------------------------------------------------------------------------

_C4: dict[str, SuiteSpec] = {
    "linear_gaussian_sde_suite": SuiteSpec(
        "linear_gaussian_sde_suite", ("C4",),
        lambda seed: LinearSDEGenerator(observed_dim=4, horizon=20, seed=seed),
        4, 4, 20, native_object="sde", native_metric="shd",
    ),
    "gradient_flow_transient": SuiteSpec(
        "gradient_flow_transient", ("C4",),
        lambda seed: GradientFlowSDEGenerator(seed=seed),
        3, 3, 20, native_object="sde", native_metric="shd",
    ),
    "hasan_latent_sde": SuiteSpec(
        "hasan_latent_sde", ("C4",),
        lambda seed: LatentSDEGenerator(seed=seed),
        4, 4, 20, native_object="latent_sde", native_metric="coefficient_error",
    ),
}


# ---------------------------------------------------------------------------
# C5 / C6 visual releases
# ---------------------------------------------------------------------------


def _visual(release: str, official: Callable[[int], Any], spec: dict[str, Any]) -> SuiteSpec:
    def factory(seed: int) -> Any:
        try:
            return official(seed)
        except (FileNotFoundError, OSError):
            return SyntheticVisualReleaseGenerator(release=release, seed=seed, **spec)

    return SuiteSpec(
        name=release,
        cells=("C5", "C6"),
        factory=factory,
        observed_dim=spec.get("image_size", 32) ** 2 * 3,
        latent_dim=spec.get("latent_dim", 6),
        horizon=spec.get("horizon", 6),
        image_shape=(3, spec.get("image_size", 32), spec.get("image_size", 32)),
        n_targets=spec.get("n_targets", spec.get("latent_dim", 6)),
        native_object="minimal_causal_variables",
        native_metric="mcc",
        note="official CITRIS release when present; synthetic fallback otherwise",
    )


_VISUAL: dict[str, SuiteSpec] = {
    "Causal3DIdent_video": _visual(
        "Causal3DIdent_video",
        lambda seed: TemporalCausal3DIdentGenerator(horizon=6, seed=seed),
        {"image_size": 32, "latent_dim": 7, "n_targets": 7, "horizon": 6},
    ),
    "Interventional_Pong": _visual(
        "Interventional_Pong",
        lambda seed: InterventionalPongGenerator(horizon=6, seed=seed),
        {"image_size": 32, "latent_dim": 8, "n_targets": 8, "horizon": 6},
    ),
    "Causal_Pinball": _visual(
        "Causal_Pinball",
        lambda seed: CausalPinballGenerator(horizon=6, seed=seed),
        {"image_size": 32, "latent_dim": 12, "n_targets": 5, "horizon": 6},
    ),
    "Ball_in_Boxes": _visual(
        "Ball_in_Boxes",
        lambda seed: BallInBoxesGenerator(horizon=6, seed=seed),
        {"image_size": 32, "latent_dim": 3, "n_targets": 3, "horizon": 6},
    ),
}


# ---------------------------------------------------------------------------
# C7 / C8 temporal CTEE suites
# ---------------------------------------------------------------------------

_C7: dict[str, SuiteSpec] = {
    "harmonic": SuiteSpec(
        "harmonic", ("C7-obs",),
        lambda seed: HarmonicOscillatorGenerator(
            n_units=3, observed_dim=6, horizon=24, seed=seed
        ),
        6, 6, 24, treatment_dim=1, outcome_dim=0,
        native_object="counterfactual_trajectory", native_metric="pehe",
    ),
    "linear_SEM": SuiteSpec(
        "linear_SEM", ("C7-obs",),
        lambda seed: TimeVaryingSEMGenerator(n_covariates=4, horizon=20, seed=seed),
        6, 6, 20, treatment_dim=1, outcome_dim=0,
        native_object="counterfactual_trajectory", native_metric="pehe",
    ),
    "tumour_growth": SuiteSpec(
        "tumour_growth", ("C7-obs",),
        lambda seed: TumourGrowthSimulator(horizon=15, seed=seed),
        3, 3, 15, treatment_dim=2, outcome_dim=0,
        native_object="counterfactual_trajectory", native_metric="pehe",
    ),
    "MIMIC_III_IV_semi_synthetic": SuiteSpec(
        "MIMIC_III_IV_semi_synthetic", ("C7-obs",),
        lambda seed: MIMICIIIVSemiSyntheticGenerator(seed=seed),
        5, 5, 18, treatment_dim=1, outcome_dim=0,
        native_object="counterfactual_trajectory", native_metric="pehe",
    ),
    "nonlinear_coupled_physiological": SuiteSpec(
        "nonlinear_coupled_physiological", ("C7-obs",),
        lambda seed: NonlinearPhysiologicalGenerator(seed=seed),
        4, 4, 18, treatment_dim=1, outcome_dim=1,
        native_object="counterfactual_trajectory", native_metric="pehe",
    ),
    "pfst_dscm_spatiotemporal": SuiteSpec(
        "pfst_dscm_spatiotemporal", ("C7-obs", "C7-graph"),
        lambda seed: PFSTDSCMGenerator(seed=seed),
        8, 8, 16, treatment_dim=1, outcome_dim=0,
        native_object="counterfactual_trajectory", native_metric="pehe",
        note="known spatial skeleton supplied for C7-graph",
    ),
    "eeg_semi_synthetic_multidose": SuiteSpec(
        "eeg_semi_synthetic_multidose", ("C7-obs", "C7-graph"),
        lambda seed: EEGMultidoseGenerator(seed=seed),
        8, 8, 16, treatment_dim=2, outcome_dim=0,
        native_object="counterfactual_trajectory", native_metric="pehe",
        note="known multivariate skeleton supplied for C7-graph",
    ),
}

_C8: dict[str, SuiteSpec] = {
    "temporal_AR1_OU_SCM": SuiteSpec(
        "temporal_AR1_OU_SCM", ("C8",),
        lambda seed: AR1OUSCMGenerator(seed=seed),
        5, 5, 20, treatment_dim=1, outcome_dim=0,
        native_object="counterfactual_trajectory", native_metric="mmd2",
    ),
}


SUITES: dict[str, SuiteSpec] = {
    **_SHARED,
    **_C2,
    **_C4,
    **_VISUAL,
    **_C7,
    **_C8,
}


def suite_names(cell: str | None = None) -> list[str]:
    """Return suite names, optionally restricted to a protocol cell."""

    if cell is None:
        return sorted(SUITES)
    return sorted(name for name, spec in SUITES.items() if cell in spec.cells)


def suites_for_cell(cell: str) -> list[SuiteSpec]:
    return [SUITES[name] for name in suite_names(cell)]


def make_suite(name: str, seed: int) -> Any:
    """Build the generator for ``name`` with a deterministic seed."""

    if name not in SUITES:
        raise KeyError(f"unknown protocol suite {name!r}")
    return SUITES[name].build(seed)
