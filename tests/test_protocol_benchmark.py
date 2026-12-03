"""Protocol-native benchmark tests: registry, suites, methods, runner and gate."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from gcmts.benchmark.cells import load_cell_plans
from gcmts.benchmark.hpo import run_hpo
from gcmts.benchmark.registry import METHODS, registry_rows
from gcmts.benchmark.runner import plan_tasks, run_cell
from gcmts.benchmark.suites import SUITES, make_suite
from gcmts.core.trainer import training_view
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

ROOT = Path(__file__).resolve().parents[1]


def test_protocol_instances_are_registered() -> None:
    from gcmts.protocol import load_protocol

    register = load_protocol(ROOT.parent / "BENCHMARK_PROTOCOL.yaml")
    # The pydantic register keeps the instance table in an extra field.
    instance_register = (register.model_extra or {}).get("instance_register", [])
    names = {entry["name"] for entry in instance_register}
    assert len(names) == 36
    missing = {name for name in names if name not in SUITES}
    # The visual releases are registered under their official release names.
    visual = {
        "Causal3DIdent_video",
        "Interventional_Pong",
        "Causal_Pinball",
        "Ball_in_Boxes",
    }
    assert missing <= visual, missing
    assert len(SUITES) >= 35


def test_every_planned_method_is_registered_and_has_provenance() -> None:
    plans = load_cell_plans()
    for cell_id, plan in plans.items():
        assert plan.methods, cell_id
        for record in plan.methods:
            assert record.name in METHODS
            assert record.declared_provenance in {"off", "ad", "sur", "base"}
            assert record.implementation_provenance in {"off", "ad", "sur", "base"}
            assert record.interface
            assert record.ambiguity_class
            assert record.native_metrics
    rows = registry_rows()
    assert len(rows) == len(METHODS)
    assert all(row["role"] for row in rows)


def test_cells_are_not_pooled() -> None:
    plans = load_cell_plans()
    assert plans["C2"].status == "diagnostic"
    assert plans["C8"].status == "diagnostic"
    assert plans["C7-obs"].suites != plans["C7-graph"].suites
    assert {spec.name for spec in plans["C7-graph"].suites} == {
        "pfst_dscm_spatiotemporal",
        "eeg_semi_synthetic_multidose",
    }
    c4 = plans["C4"]
    assert {block.name for block in c4.subblocks} == {"C4-obs", "C4-latent"}
    observed = {
        method.name for block in c4.subblocks if block.name == "C4-obs" for method in block.methods
    }
    latent = {
        method.name for block in c4.subblocks if block.name == "C4-latent" for method in block.methods
    }
    assert "APPEX" in observed and "APPEX" not in latent
    assert "Hasan SDE" in latent and "Hasan SDE" not in observed


@pytest.mark.parametrize(
    "generator",
    [
        NonlinearMixingGenerator(seed=0),
        SwitchingLinearDSGenerator(seed=0),
        RankDeficientMixingGenerator(seed=0),
        GradientFlowSDEGenerator(seed=0),
        LatentSDEGenerator(seed=0),
        AR1OUSCMGenerator(seed=0),
        MIMICIIIVSemiSyntheticGenerator(seed=0),
        NonlinearPhysiologicalGenerator(seed=0),
        PFSTDSCMGenerator(seed=0),
        EEGMultidoseGenerator(seed=0),
        SyntheticVisualReleaseGenerator(seed=0),
    ],
)
def test_protocol_suites_have_finite_ground_truth(generator: object) -> None:
    batch = generator.sample(4)
    assert torch.isfinite(batch.x).all()
    assert batch.z is not None and torch.isfinite(batch.z).all()
    assert batch.z.shape[:2] == batch.x.shape[:2]
    if batch.counterfactual is not None:
        assert batch.counterfactual.shape == batch.x.shape
        assert torch.isfinite(batch.counterfactual).all()


def test_c2_and_c4_tasks_respect_availability() -> None:
    tasks = plan_tasks(["C4"], seed_limit=1)
    pairs = {(subblock, record.name, spec.name) for _, subblock, record, spec, _ in tasks}
    assert ("C4-obs", "APPEX", "gradient_flow_transient") not in pairs
    assert ("C4-latent", "Hasan SDE", "hasan_latent_sde") in pairs
    c2 = plan_tasks(["C2"], seed_limit=1)
    c2_pairs = {(record.name, spec.name) for _, _, record, spec, _ in c2}
    assert ("CaRiNG", "caring_rank_deficient") in c2_pairs
    assert ("CaRiNG", "nonlinear_mixing_suite") not in c2_pairs


def test_hpo_is_deterministic_and_uses_disjoint_tuning_seeds() -> None:
    record = METHODS["APPEX"]
    spec = SUITES["linear_gaussian_sde_suite"]
    first = run_hpo(record, spec, "C4", trials=2, updates=8, device="cpu")
    second = run_hpo(record, spec, "C4", trials=2, updates=8, device="cpu")
    assert first.params == second.params
    assert first.tuning_seeds == (1000, 1001, 1002)
    assert all(seed >= 1000 for seed in first.tuning_seeds)
    assert len(first.trials) == 2


def test_runner_smoke_one_task(tmp_path: Path) -> None:
    rows = run_cell(
        "C2",
        methods=["DCL"],
        suites=["nonlinear_mixing_suite"],
        seeds=1,
        device="cpu",
        out_dir=tmp_path,
        epochs_scale=0.01,
        smoke=True,
        hpo_mode="none",
        max_tasks=1,
    )
    assert len(rows) == 1
    row = rows[0]
    assert row.status == "complete"
    assert row.cell_id == "C2"
    assert row.provenance_declared == "ad"
    for key in ("mcc", "r2_diag", "dci"):
        assert key in row.metrics
        assert math.isfinite(row.metrics[key])
    assert (tmp_path / "protocol_rows.jsonl").exists()


def test_stage1_gate_on_representative_methods() -> None:
    from gcmts.benchmark.calibration import run_stage1

    checks = run_stage1(methods=["LEAP", "GANITE", "APPEX", "CITRIS"])
    assert checks
    failures = [check for check in checks if not check.passed]
    assert not failures, failures


def test_new_methods_forward_loss_smoke() -> None:
    from gcmts.causal_representation_learning.methods import (
        APPEX,
        CDHM,
        CtrlNS,
        DAGVAE,
        DCL,
        GCIM,
        GradientFlowSDE,
        HasanSDE,
        IDOL,
        LatentSDEWang,
        RegimeSSM,
        SNICA,
        UDA,
    )
    from gcmts.data.synthetic import LinearSDEGenerator, TemporalNonlinearGenerator

    temporal = TemporalNonlinearGenerator(observed_dim=6, latent_dim=3, horizon=12, n_regimes=3, seed=0)
    batch = training_view(temporal.sample(4))
    cases = [
        CtrlNS(observed_dim=6, latent_dim=3, n_regimes=3),
        UDA(observed_dim=6, latent_dim=3, n_domains=3),
        CDHM(observed_dim=6, latent_dim=3, n_regimes=3, n_labels=3),
        RegimeSSM(observed_dim=6, latent_dim=3, n_regimes=3),
        GCIM(observed_dim=6, latent_dim=3, n_domains=3),
        DAGVAE(observed_dim=6, latent_dim=3),
        DCL(observed_dim=6, latent_dim=3),
        SNICA(observed_dim=6, latent_dim=3),
        IDOL(observed_dim=6, latent_dim=3),
    ]
    for model in cases:
        losses = model.loss(model.forward(batch), batch)
        assert torch.isfinite(losses["loss"]), type(model).__name__
        losses["loss"].backward()
    sde_batch = training_view(LinearSDEGenerator(observed_dim=4, horizon=20, seed=0).sample(4))
    for model in (
        APPEX(observed_dim=4),
        GradientFlowSDE(observed_dim=4),
        HasanSDE(observed_dim=4, latent_dim=4),
        LatentSDEWang(observed_dim=4, latent_dim=4),
    ):
        losses = model.loss(model.forward(sde_batch), sde_batch)
        assert torch.isfinite(losses["loss"]), type(model).__name__
        losses["loss"].backward()


def test_hpo_choice_json_roundtrip() -> None:
    from gcmts.benchmark.hpo import HPOChoice, TrialRecord

    record = METHODS["APPEX"]
    spec = SUITES["linear_gaussian_sde_suite"]
    choice = run_hpo(record, spec, "C4", trials=1, updates=100, device="cpu")
    payload = choice.to_dict()
    trials = tuple(TrialRecord(**trial) for trial in payload["trials"])
    loaded = HPOChoice(**{**payload, "trials": trials})
    assert loaded.params == choice.params
    assert loaded.to_dict()["params"] == choice.params


def test_instance_register_counts_include_c4b_subblock() -> None:
    from gcmts.protocol import load_protocol

    register = load_protocol(ROOT.parent / "BENCHMARK_PROTOCOL.yaml")
    instance_register = (register.model_extra or {}).get("instance_register", [])
    assert len(instance_register) == 36
    core = [
        entry
        for entry in instance_register
        if entry.get("role") != "diagnostic_subblock"
    ]
    assert len(core) == 35
    c4b = [entry for entry in instance_register if entry.get("id") == "I39"]
    assert len(c4b) == 1
    assert c4b[0]["cells"] == "C4/C4b"
    assert c4b[0]["name"] == "hasan_latent_sde"
