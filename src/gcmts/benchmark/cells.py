"""Protocol-cell planning: bind the YAML register to executable methods/suites.

The planner is the single source of truth for *what* a cell runs.  It never
pools cells, never reuses a final-run seed for HPO, and refuses to run a method
that the protocol does not declare for the cell (diagnostic rows excepted).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from gcmts.benchmark.registry import MethodRecord, METHODS
from gcmts.benchmark.suites import SUITES, SuiteSpec
from gcmts.protocol import ProtocolRegister, load_protocol

__all__ = [
    "CellPlan",
    "load_cell_plans",
    "cell_plan",
    "SUITE_AVAILABILITY",
]

# Method-suite availability for the partially covered diagnostic cells.  A
# missing entry means "available on every suite of the cell".
SUITE_AVAILABILITY: dict[tuple[str, str], tuple[str, ...]] = {
    ("C2", "DCL"): ("nonlinear_mixing_suite", "dcl_slds"),
    ("C2", "SNICA"): ("nonlinear_mixing_suite",),
    ("C2", "CaRiNG"): ("caring_rank_deficient",),
    ("C4", "APPEX"): ("linear_gaussian_sde_suite",),
    ("C4", "Gradient-flow SDE"): ("gradient_flow_transient",),
    ("C4", "Hasan SDE"): ("hasan_latent_sde",),
    ("C4", "CEGEN"): (
        "linear_gaussian_sde_suite",
        "gradient_flow_transient",
    ),
    ("C4", "Latent SDE (Wang)"): ("hasan_latent_sde",),
    ("C8", "TNCM-VAE"): ("temporal_AR1_OU_SCM",),
    ("C8", "LCD"): ("temporal_AR1_OU_SCM",),
}


@dataclass(frozen=True)
class SubBlock:
    """A non-poolable structural sub-block inside a protocol cell.

    C4 is the only current case: the observed linear/gradient-flow SDE pair is a
    separate object from the latent paired-frame SDE sub-block, so the two are
    never pooled even though both belong to cell C4.
    """

    name: str
    suites: tuple[SuiteSpec, ...]
    methods: tuple[MethodRecord, ...]


@dataclass(frozen=True)
class CellPlan:
    """A fully instantiated protocol cell."""

    cell_id: str
    status: str
    seeds: int
    hpo_trials: int
    patience: int
    wall_clock_cap_gpu_minutes: int
    checkpoint_rule: str
    methods: tuple[MethodRecord, ...]
    suites: tuple[SuiteSpec, ...]
    controls: tuple[MethodRecord, ...] = ()
    equivalence_metrics: tuple[str, ...] = ()
    equivalence_bounds: dict[str, float] = field(default_factory=dict)
    tier: str = "tier_a_multi_suite"
    native_object: str = "latent"
    note: str = ""
    subblocks: tuple[SubBlock, ...] = ()

    def available_suites(self, method: MethodRecord) -> tuple[SuiteSpec, ...]:
        allowed = SUITE_AVAILABILITY.get((self.cell_id, method.name))
        if allowed is None:
            return self.suites
        return tuple(spec for spec in self.suites if spec.name in allowed)

    def methods_for_suite(self, suite: SuiteSpec) -> tuple[MethodRecord, ...]:
        return tuple(
            method
            for method in self.methods
            if suite.name in {spec.name for spec in self.available_suites(method)}
        )


def _protocol_path() -> Path:
    return Path(__file__).resolve().parents[4] / "BENCHMARK_PROTOCOL.yaml"


def _method_records(cell: Any) -> tuple[MethodRecord, ...]:
    records: list[MethodRecord] = []
    for entry in cell.method_set:
        name = entry["method"] if isinstance(entry, dict) else entry.method
        if name not in METHODS:
            raise KeyError(f"protocol cell {cell.cell_id} names unregistered method {name!r}")
        records.append(METHODS[name])
    return tuple(records)


def _control_records(cell: Any) -> tuple[MethodRecord, ...]:
    controls = (cell.model_extra or {}).get("observational_controls") or []
    records: list[MethodRecord] = []
    for entry in controls:
        name = entry["method"] if isinstance(entry, dict) else str(entry)
        if name in METHODS:
            records.append(METHODS[name])
    return tuple(records)


def load_cell_plans(path: str | Path | None = None) -> dict[str, CellPlan]:
    """Load every primary cell from the canonical YAML register."""

    register: ProtocolRegister = load_protocol(path or _protocol_path())
    plans: dict[str, CellPlan] = {}
    for cell in register.protocol_cells:
        suites = tuple(
            SUITES[name] for name in SUITES if cell.cell_id in SUITES[name].cells
        )
        budget = cell.budget_spec
        assert budget is not None
        seeds = int(cell.dgp_spec.seeds) if cell.dgp_spec is not None else 1
        plans[cell.cell_id] = CellPlan(
            cell_id=cell.cell_id,
            status=cell.status,
            seeds=seeds,
            hpo_trials=int(budget.hpo_trials),
            patience=int(budget.patience),
            wall_clock_cap_gpu_minutes=int(
                getattr(budget, "wall_clock_cap_gpu_minutes", 0) or 0
            ),
            checkpoint_rule=budget.checkpoint_rule,
            methods=_method_records(cell),
            suites=suites,
            controls=_control_records(cell),
            equivalence_metrics=tuple(cell.equivalence_metrics),
            equivalence_bounds=dict(cell.equivalence_bounds),
            tier=cell.statistical_regime or "tier_a_multi_suite",
            native_object=cell.object_spec.name if cell.object_spec else "latent",
            note=cell.evidence_boundary,
        )
    if "C4" in plans:
        c4 = plans["C4"]
        by_name = {record.name: record for record in c4.methods}
        observed_suites = tuple(
            spec for spec in c4.suites if spec.name != "hasan_latent_sde"
        )
        latent_suites = tuple(
            spec for spec in c4.suites if spec.name == "hasan_latent_sde"
        )
        observed_methods = tuple(
            by_name[name]
            for name in ("APPEX", "Gradient-flow SDE", "CEGEN")
            if name in by_name
        )
        latent_methods = tuple(
            by_name[name]
            for name in ("Hasan SDE", "Latent SDE (Wang)", "CEGEN")
            if name in by_name
        )
        plans["C4"] = replace(
            c4,
            subblocks=(
                SubBlock("C4-obs", observed_suites, observed_methods),
                SubBlock("C4-latent", latent_suites, latent_methods),
            ),
        )
    return plans


def cell_plan(cell_id: str, path: str | Path | None = None) -> CellPlan:
    plans = load_cell_plans(path)
    if cell_id not in plans:
        raise KeyError(f"unknown protocol cell {cell_id!r}")
    return plans[cell_id]
