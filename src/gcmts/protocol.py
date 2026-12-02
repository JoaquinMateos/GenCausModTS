"""Unified protocol-cell schema.

A protocol cell is the atomic, commensurable comparison used by the benchmark:
a fully instantiated six-tuple ``(O, D, I, B, M, A)`` plus metadata.  The schema
replaces the former two-tier distinction between a ``BenchmarkUnit`` and a
``Condition``: a primary cell is a fully bound comparison, while a child cell
names a parent cell and the single coordinate it perturbs.

The module is intentionally independent of the training code.  It validates the
canonical YAML register and can be used by table-generation and CI checks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CellStatus = Literal["target", "diagnostic", "rankable"]
CellKind = Literal["primary", "ablation"]
DeltaAxis = Literal["O", "D", "I", "B", "M", "A"]
Provenance = Literal["off", "ad", "sur", "base"]
Flag = Literal["pending_unexecuted", "pass", "fail"]

PRIMARY_CELL_IDS: tuple[str, ...] = (
    "C1-obs",
    "C1-hid",
    "C2",
    "C3",
    "C4",
    "C5",
    "C6",
    "C7-obs",
    "C7-graph",
    "C8",
)
CHILD_CELL_IDS: tuple[str, ...] = tuple(f"AB{i}" for i in range(1, 7))


class ObjectSpec(BaseModel):
    """``O``: returned object and ambiguity class."""

    model_config = ConfigDict(extra="allow")

    name: str
    ambiguity_class: str
    native_metric: str


class DGPSpec(BaseModel):
    """``D``: data-generating process, split and seed/replication schedule."""

    model_config = ConfigDict(extra="allow")

    task_manifest: str
    split: str
    seeds: int = Field(gt=0)


class InfoSpec(BaseModel):
    """``I``: information set permitted at training and inference time."""

    model_config = ConfigDict(extra="allow")

    regime: str
    description: str


class BudgetSpec(BaseModel):
    """``B``: compute, tuning and checkpoint budget."""

    model_config = ConfigDict(extra="allow")

    policy: str
    schedule: str
    hpo_trials: int = Field(gt=0)
    patience: int = Field(ge=0)
    checkpoint_rule: str


class MetricSpec(BaseModel):
    """``M``: metric, estimator, reference rows and statistical plan."""

    model_config = ConfigDict(extra="allow")

    metrics: list[dict | str] = Field(min_length=1)
    statistical_plan: str | None = None
    reference_rows: str | None = None


class MethodSpec(BaseModel):
    """One entry of ``A``: the declared method set."""

    model_config = ConfigDict(extra="allow")

    method: str
    provenance: Provenance
    n: int = Field(gt=0)
    status: Literal["target"] = "target"
    role: str | None = None
    note: str | None = None


class AuditRecord(BaseModel):
    """Runtime and gate record attached to a cell."""

    model_config = ConfigDict(extra="allow")

    executed: bool = False
    R1: Flag = "pending_unexecuted"
    R2: Flag = "pending_unexecuted"
    R3: Flag = "pending_unexecuted"
    R4: Flag = "pending_unexecuted"
    R5: Flag = "pending_unexecuted"
    R6: Flag = "pending_unexecuted"
    evidence: str = "none in this version"

    @property
    def invariants(self) -> tuple[Flag, ...]:
        return (self.R1, self.R2, self.R3, self.R4, self.R5, self.R6)


class ProtocolCell(BaseModel):
    """A primary or child protocol cell."""

    model_config = ConfigDict(extra="allow")

    cell_id: str
    label: str
    theme_id: str | None = None
    cell_kind: CellKind
    parent_cell_ids: list[str] = Field(default_factory=list)
    delta_axis: DeltaAxis | None = None
    status: CellStatus
    object_spec: ObjectSpec | None = None
    dgp_spec: DGPSpec | None = None
    info_spec: InfoSpec | None = None
    budget_spec: BudgetSpec | None = None
    metric_spec: MetricSpec
    method_set: list[MethodSpec] = Field(default_factory=list)
    audit_record: AuditRecord = Field(default_factory=AuditRecord)
    statistical_regime: str | None = None
    multiplicity_control: str | None = None
    mcs_membership: bool = False
    seed_schedule: str | None = None
    equivalence_metrics: list[str] = Field(default_factory=list)
    equivalence_bounds: dict[str, float] = Field(default_factory=dict)
    claim: str = "none"
    evidence_boundary: str = ""
    legacy_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_cell_kind(self) -> ProtocolCell:
        if self.cell_kind == "primary":
            if self.parent_cell_ids or self.delta_axis is not None:
                raise ValueError("a primary cell cannot have a parent or delta axis")
            missing = [
                name
                for name in ("object_spec", "dgp_spec", "info_spec", "budget_spec")
                if getattr(self, name) is None
            ]
            if missing:
                raise ValueError(f"primary cell {self.cell_id} is missing {missing}")
            if not self.method_set:
                raise ValueError(f"primary cell {self.cell_id} has an empty method set")
        else:
            if not self.parent_cell_ids:
                raise ValueError("a child cell must name at least one parent")
            if self.delta_axis is None:
                raise ValueError("a child cell must declare a delta axis")
            if self.status != "diagnostic":
                raise ValueError("a child cell must have status=diagnostic")
        return self

    @model_validator(mode="after")
    def check_status(self) -> ProtocolCell:
        passed = all(flag == "pass" for flag in self.audit_record.invariants)
        if self.status == "rankable":
            if not self.audit_record.executed or not passed:
                raise ValueError("rankable requires execution and R1-R6 pass")
        if self.status == "target" and self.audit_record.executed:
            raise ValueError("an executed cell cannot remain target")
        return self


class Theme(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    label: str
    cells: list[str]


class ProtocolRegister(BaseModel):
    """Canonical register of primary cells, child cells and themes."""

    model_config = ConfigDict(extra="allow")

    version: int
    protocol_cells: list[ProtocolCell]
    child_cells: list[ProtocolCell]
    themes: list[Theme]

    @model_validator(mode="after")
    def check_register(self) -> ProtocolRegister:
        primary = self.protocol_cells
        child = self.child_cells
        primary_ids = [cell.cell_id for cell in primary]
        child_ids = [cell.cell_id for cell in child]
        if len(primary_ids) != len(set(primary_ids)):
            raise ValueError("duplicate primary cell id")
        if len(child_ids) != len(set(child_ids)):
            raise ValueError("duplicate child cell id")
        if set(primary_ids) != set(PRIMARY_CELL_IDS):
            raise ValueError(f"primary cells must be {PRIMARY_CELL_IDS}")
        if set(child_ids) != set(CHILD_CELL_IDS):
            raise ValueError(f"child cells must be {CHILD_CELL_IDS}")
        for cell in child:
            unknown = set(cell.parent_cell_ids) - set(primary_ids)
            if unknown:
                raise ValueError(f"child {cell.cell_id} has unknown parents {unknown}")
        theme_cells = [cell for theme in self.themes for cell in theme.cells]
        if set(theme_cells) != set(primary_ids):
            raise ValueError("themes must partition exactly the primary cells")
        if len(theme_cells) != len(set(theme_cells)):
            raise ValueError("a primary cell appears in more than one theme")
        return self

    @property
    def by_id(self) -> dict[str, ProtocolCell]:
        return {cell.cell_id: cell for cell in (*self.protocol_cells, *self.child_cells)}


def load_protocol(path: str | Path = "BENCHMARK_PROTOCOL.yaml") -> ProtocolRegister:
    """Load and validate the canonical YAML register."""

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise RuntimeError("PyYAML is required to load the protocol register") from exc
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return ProtocolRegister.model_validate(data)


def assert_same_cell(cell_ids: list[str], register: ProtocolRegister) -> None:
    """Reject any attempt to pool rows from different cells.

    The six divisions are encoded in the cell identity.  If two rows carry
    different ``cell_id`` values they are not commensurable, even when their
    metric names happen to coincide.
    """

    if not cell_ids:
        return
    unknown = set(cell_ids) - set(register.by_id)
    if unknown:
        raise ValueError(f"unknown cell ids: {sorted(unknown)}")
    if len(set(cell_ids)) != 1:
        raise ValueError(f"cross-cell pooling is forbidden: {sorted(set(cell_ids))}")
