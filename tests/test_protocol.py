from pathlib import Path

import pytest
from pydantic import ValidationError

from gcmts.protocol import (
    AuditRecord,
    CHILD_CELL_IDS,
    PRIMARY_CELL_IDS,
    ProtocolCell,
    assert_same_cell,
    load_protocol,
)

ROOT = Path(__file__).resolve().parents[2]
REGISTER = ROOT / "BENCHMARK_PROTOCOL.yaml"


def test_register_shape() -> None:
    register = load_protocol(REGISTER)
    assert register.version == 12
    assert tuple(cell.cell_id for cell in register.protocol_cells) == PRIMARY_CELL_IDS
    assert tuple(cell.cell_id for cell in register.child_cells) == CHILD_CELL_IDS
    assert {cell.status for cell in register.protocol_cells} <= {"target", "diagnostic"}
    assert {cell.status for cell in register.child_cells} == {"diagnostic"}
    assert sum(len(theme.cells) for theme in register.themes) == 10


def test_primary_cell_requires_six_coordinates() -> None:
    register = load_protocol(REGISTER)
    cell = register.protocol_cells[0].model_copy(deep=True)
    data = cell.model_dump()
    data["budget_spec"] = None
    with pytest.raises(ValidationError):
        ProtocolCell.model_validate(data)


def test_child_cell_requires_parent_and_delta() -> None:
    register = load_protocol(REGISTER)
    cell = register.child_cells[0]
    data = cell.model_dump()
    data["parent_cell_ids"] = []
    with pytest.raises(ValidationError):
        ProtocolCell.model_validate(data)
    data = cell.model_dump()
    data["delta_axis"] = None
    with pytest.raises(ValidationError):
        ProtocolCell.model_validate(data)


def test_rankable_requires_verified_audit() -> None:
    register = load_protocol(REGISTER)
    cell = register.protocol_cells[0]
    data = cell.model_dump()
    data["status"] = "rankable"
    data["audit_record"] = AuditRecord(
        executed=True,
        R1="pass",
        R2="pass",
        R3="pass",
        R4="pass",
        R5="pass",
        R6="pass",
        evidence="verified",
    ).model_dump()
    ProtocolCell.model_validate(data)
    data["audit_record"]["R2"] = "fail"
    with pytest.raises(ValidationError):
        ProtocolCell.model_validate(data)


def test_cross_cell_pooling_is_forbidden() -> None:
    register = load_protocol(REGISTER)
    assert_same_cell(["C1-obs", "C1-obs"], register)
    with pytest.raises(ValueError, match="cross-cell pooling"):
        assert_same_cell(["C1-obs", "C1-hid"], register)


def test_statistical_regimes_are_assigned() -> None:
    register = load_protocol(REGISTER)
    by_id = register.by_id
    for cell_id in ("C4", "C8"):
        assert by_id[cell_id].statistical_regime == "tier_b_low_suite"
        assert by_id[cell_id].seed_schedule == "20 seeds per suite"
    for cell_id in ("C2", "C5", "C6", "C7-graph"):
        assert by_id[cell_id].statistical_regime == "tier_b_low_suite"
    for cell_id in ("C1-obs", "C1-hid", "C3", "C7-obs"):
        assert by_id[cell_id].statistical_regime == "tier_a_multi_suite"
    
    for cell_id in ("C7-obs", "C7-graph", "C8"):
        assert by_id[cell_id].equivalence_metrics == [
            "CF_MBE",
            "reconstruction_fidelity",
            "reversibility",
        ]
        assert by_id[cell_id].equivalence_bounds["CF_MBE"] == 0.05
