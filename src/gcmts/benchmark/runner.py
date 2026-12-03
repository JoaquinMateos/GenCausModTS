"""Deterministic protocol-cell runner.

The runner is the executable contract of the benchmark: one task = one
``(cell, suite, method, seed)`` tuple, one fixed data split, one pre-registered
budget, one provenance record.  Cells and suites are never pooled.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable

import torch

from gcmts.benchmark.cells import CellPlan, load_cell_plans
from gcmts.benchmark.hpo import (
    HPOChoice,
    TrialRecord,
    convergence_certificate,
    count_flops,
    device_minutes,
    hpo_updates_for_cell,
    run_hpo,
)
from gcmts.benchmark.metrics import (
    evaluate_crl,
    evaluate_ctee,
    evaluate_observational,
    evaluate_structure,
)
from gcmts.benchmark.registry import MethodRecord
from gcmts.benchmark.suites import SuiteSpec
from gcmts.core.trainer import SimpleTrainer, move_batch

logger = logging.getLogger("gcmts.protocol")

__all__ = ["TaskResult", "run_cell", "run_task", "plan_tasks", "write_rows"]


@dataclass(frozen=True)
class Budget:
    max_epochs: int
    steps_per_epoch: int
    patience: int
    lr: float = 1e-3
    batch_size: int = 64
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    scheduler: str = "cosine"

    @property
    def updates(self) -> int:
        return self.max_epochs * self.steps_per_epoch


@dataclass
class TaskResult:
    cell_id: str
    subblock: str
    task_id: str
    suite: str
    method: str
    family: str
    seed: int
    information_regime: str
    budget: dict[str, Any]
    checkpoint: str
    provenance_declared: str
    provenance_implementation: str
    role: str
    interface: str
    ambiguity_class: str
    metrics: dict[str, float]
    updates: int
    epochs: int
    steps_per_epoch: int
    seconds: float
    device_minutes: float
    build_seconds: float
    train_seconds: float
    eval_seconds: float
    flops_per_step: int | None
    convergence: dict[str, Any]
    hpo: dict[str, Any]
    status: str = "complete"
    notes: str = ""

    def to_row(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["metrics"] = json.dumps(self.metrics, sort_keys=True)
        payload["budget"] = json.dumps(self.budget, sort_keys=True)
        payload["convergence"] = json.dumps(self.convergence, sort_keys=True)
        payload["hpo"] = json.dumps(self.hpo, sort_keys=True)
        return payload


def _budget(plan: CellPlan, family: str, epochs_scale: float, smoke: bool) -> Budget:
    if plan.cell_id == "C4":
        updates = 10000
        steps = 100
        patience = 1000
    elif plan.cell_id == "C8":
        updates = 10000
        steps = 100
        patience = 1000
    elif plan.cell_id in {"C7-obs", "C7-graph"}:
        updates = 100 * 20
        steps = 20
        patience = 20
    else:
        updates = 200 * 20
        steps = 20
        patience = 50
    max_epochs = max(1, int(round(updates / steps * epochs_scale)))
    if smoke:
        max_epochs = max(1, min(max_epochs, 2))
        steps = max(2, min(steps, 8))
        patience = min(patience, 2)
    return Budget(
        max_epochs=max_epochs,
        steps_per_epoch=steps,
        patience=patience,
        batch_size=64 if not smoke else 16,
    )


def _information_regime(plan: CellPlan) -> str:
    return {
        "C1-obs": "u observed",
        "C1-hid": "u hidden/inferred",
        "C2": "suite-specific mixing/noise",
        "C3": "native graph/support",
        "C4": "marginal-observation protocol",
        "C5": "I_t observed",
        "C6": "I_t withheld",
        "C7-obs": "factual trajectory only",
        "C7-graph": "factual trajectory + known skeleton/backdoor set",
        "C8": "known mechanism",
    }.get(plan.cell_id, "native")


def _metrics_for_cell(
    plan: CellPlan,
    record: MethodRecord,
    model: Any,
    eval_batch: Any,
    ood_batch: Any,
    spec: SuiteSpec,
) -> dict[str, float]:
    if record.family == "observational":
        return evaluate_observational(model, ood_batch or eval_batch, spec)
    if plan.cell_id in {"C7-obs", "C7-graph", "C8"}:
        return evaluate_ctee(model, eval_batch, spec)
    if plan.cell_id in {"C3", "C4"}:
        metrics = evaluate_structure(model, eval_batch, spec)
        if not metrics:
            # MOSAIC's native object is an observation-by-latent support; when
            # that diagnostic is unavailable, retain the latent-recovery
            # metrics rather than emitting an empty row.
            metrics = evaluate_crl(model, eval_batch, spec)
        return metrics
    return evaluate_crl(model, eval_batch, spec)


def _apply_hpo(model: Any, choice: HPOChoice | None) -> dict[str, Any]:
    if choice is None:
        return {}
    params = dict(choice.params)
    for key, value in params.items():
        if key in {"lr", "batch_size", "weight_decay", "grad_clip"}:
            continue
        if hasattr(model, key):
            try:
                setattr(model, key, value)
            except (AttributeError, TypeError):
                pass
    return params


def _hpo_cache_path(out_dir: Path, cell: str, method: str, suite: str) -> Path:
    safe = method.replace(" ", "_").replace("/", "_")
    return out_dir / "hpo" / cell / f"{safe}__{suite}.json"


def _run_task(
    plan: CellPlan,
    subblock: str,
    record: MethodRecord,
    spec: SuiteSpec,
    seed: int,
    *,
    device: str,
    out_dir: Path,
    epochs_scale: float,
    smoke: bool,
    hpo_mode: str,
    hpo_trials: int,
) -> TaskResult | None:
    if not record.available_now:
        logger.warning("Skipping unavailable method %s", record.name)
        return None
    if spec.name not in {item.name for item in plan.available_suites(record)}:
        logger.info("Method %s is not declared for suite %s", record.name, spec.name)
        return None
    torch.manual_seed(seed)
    train_generator = spec.build(seed)
    validation_generator = spec.build(seed + 100003)
    evaluation_generator = spec.build(seed + 200003)
    ood_generator = spec.build(seed + 300007)

    budget = _budget(plan, record.family, epochs_scale, smoke)
    choice: HPOChoice | None = None
    if hpo_mode != "none":
        cache = _hpo_cache_path(out_dir, plan.cell_id, record.name, spec.name)
        if cache.is_file():
            payload = json.loads(cache.read_text())
            trials = tuple(
                TrialRecord(**trial) for trial in payload.get("trials", ())
            )
            choice = HPOChoice(**{**payload, "trials": trials})
        else:
            trials = hpo_trials if hpo_mode == "full" else min(hpo_trials, 2)
            choice = run_hpo(
                record,
                spec,
                plan.cell_id,
                device=device,
                trials=max(1, trials),
                updates=hpo_updates_for_cell(plan.cell_id) if hpo_mode == "full" else 100,
                one_se=plan.cell_id == "C5",
            )
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(choice.to_dict(), indent=2))

    build_start = time.perf_counter()
    model = record.factory(spec, plan.cell_id)
    build_seconds = time.perf_counter() - build_start
    params = _apply_hpo(model, choice)
    lr = float(params.get("lr", budget.lr))
    batch_size = int(params.get("batch_size", budget.batch_size))
    weight_decay = float(params.get("weight_decay", budget.weight_decay))
    grad_clip = float(params.get("grad_clip", budget.grad_clip))

    trainer = SimpleTrainer(
        max_epochs=budget.max_epochs,
        lr=lr,
        batch_size=batch_size,
        steps_per_epoch=budget.steps_per_epoch,
        device=device,
        grad_clip=grad_clip,
        weight_decay=weight_decay,
        seed=seed,
        scheduler=budget.scheduler,
        val_size=256,
        val_every=max(1, budget.max_epochs // 10),
        early_stopping_patience=budget.patience,
        restore_best_weights=True,
        log_every=0,
        kl_warmup_epochs=max(1, budget.max_epochs // 20) if record.family == "crl" else 0,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_start = time.perf_counter()
    try:
        history = trainer.fit(model, train_generator, validation_generator)
    except Exception as error:  # a failed row is recorded, never imputed
        train_seconds = time.perf_counter() - train_start
        logger.exception("Task failed: %s %s seed=%d", record.name, spec.name, seed)
        return TaskResult(
            cell_id=plan.cell_id,
            subblock=subblock,
            task_id=f"{spec.name}:{seed}",
            suite=spec.name,
            method=record.name,
            family=record.family,
            seed=seed,
            information_regime=_information_regime(plan),
            budget=asdict(budget),
            checkpoint=plan.checkpoint_rule,
            provenance_declared=record.declared_provenance,
            provenance_implementation=record.implementation_provenance,
            role=record.role,
            interface=record.interface,
            ambiguity_class=record.ambiguity_class,
            metrics={},
            updates=0,
            epochs=budget.max_epochs,
            steps_per_epoch=budget.steps_per_epoch,
            seconds=float(build_seconds + train_seconds),
            device_minutes=0.0,
            build_seconds=float(build_seconds),
            train_seconds=float(train_seconds),
            eval_seconds=0.0,
            flops_per_step=None,
            convergence={"certified": False, "reasons": [str(error)]},
            hpo=choice.to_dict() if choice else {},
            status="failed",
            notes=str(error),
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - train_start
    resolved = trainer.resolve_device(model)
    model.eval()
    certificate = convergence_certificate(history, updates=budget.updates)
    eval_start = time.perf_counter()
    evaluation_batch = move_batch(evaluation_generator.sample(256), resolved)
    ood_batch = move_batch(ood_generator.sample(256), resolved)
    flops = count_flops(model, replace(evaluation_batch, counterfactual=None))
    metrics = _metrics_for_cell(plan, record, model, evaluation_batch, ood_batch, spec)
    eval_seconds = time.perf_counter() - eval_start
    seconds = build_seconds + train_seconds + eval_seconds
    logger.info(
        "RESULT %s %s %s seed=%d | %s",
        plan.cell_id,
        record.name,
        spec.name,
        seed,
        " ".join(f"{key}={value:.4g}" for key, value in sorted(metrics.items())),
    )
    return TaskResult(
        cell_id=plan.cell_id,
        subblock=subblock,
        task_id=f"{spec.name}:{seed}",
        suite=spec.name,
        method=record.name,
        family=record.family,
        seed=seed,
        information_regime=_information_regime(plan),
        budget=asdict(budget),
        checkpoint=plan.checkpoint_rule,
        provenance_declared=record.declared_provenance,
        provenance_implementation=record.implementation_provenance,
        role=record.role,
        interface=record.interface,
        ambiguity_class=record.ambiguity_class,
        metrics={key: float(value) for key, value in metrics.items()},
        updates=budget.updates,
        epochs=budget.max_epochs,
        steps_per_epoch=budget.steps_per_epoch,
        seconds=float(seconds),
        device_minutes=device_minutes(seconds, resolved),
        build_seconds=float(build_seconds),
        train_seconds=float(train_seconds),
        eval_seconds=float(eval_seconds),
        flops_per_step=flops,
        convergence=certificate.to_dict(),
        hpo=choice.to_dict() if choice else {},
    )


def run_task(
    plan: CellPlan,
    subblock: str,
    record: MethodRecord,
    spec: SuiteSpec,
    seed: int,
    **kwargs: Any,
) -> TaskResult | None:
    """Public single-task entry point used by the parallel shard runner."""

    return _run_task(plan, subblock, record, spec, seed, **kwargs)


def plan_tasks(
    cells: Iterable[str] | None = None,
    methods: Iterable[str] | None = None,
    suites: Iterable[str] | None = None,
    *,
    seed_limit: int | None = None,
    include_controls: bool = True,
) -> list[tuple[CellPlan, str, MethodRecord, SuiteSpec, int]]:
    plans = load_cell_plans()
    selected_cells = list(cells) if cells else list(plans)
    tasks: list[tuple[CellPlan, str, MethodRecord, SuiteSpec, int]] = []
    for cell_id in selected_cells:
        plan = plans[cell_id]
        blocks = plan.subblocks or ()
        if blocks:
            blocks = tuple(
                block
                for block in blocks
                if not methods or any(record.name in set(methods) for record in block.methods)
            )
            for block in blocks:
                for record in block.methods:
                    if methods and record.name not in set(methods):
                        continue
                    for spec in block.suites:
                        if suites and spec.name not in set(suites):
                            continue
                        if spec.name not in {
                            item.name for item in plan.available_suites(record)
                        }:
                            continue
                        seeds = plan.seeds if seed_limit is None else min(plan.seeds, seed_limit)
                        for seed in range(seeds):
                            tasks.append((plan, block.name, record, spec, seed))
            continue
        records = list(plan.methods)
        if include_controls:
            records.extend(plan.controls)
        for record in records:
            if methods and record.name not in set(methods):
                continue
            for spec in plan.suites:
                if suites and spec.name not in set(suites):
                    continue
                if spec.name not in {item.name for item in plan.available_suites(record)}:
                    continue
                seeds = plan.seeds if seed_limit is None else min(plan.seeds, seed_limit)
                for seed in range(seeds):
                    tasks.append((plan, plan.cell_id, record, spec, seed))
    return tasks


def write_rows(rows: list[TaskResult], out_dir: Path, *, append: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "protocol_rows.jsonl"
    mode = "a" if append else "w"
    with jsonl.open(mode, encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_row(), sort_keys=True) + "\n")
    csv_path = out_dir / "protocol_rows.csv"
    if rows:
        header_needed = not (append and csv_path.is_file())
        with csv_path.open("a" if append and csv_path.is_file() else "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].to_row()))
            if header_needed:
                writer.writeheader()
            for row in rows:
                writer.writerow(row.to_row())


def run_cell(
    cell_id: str,
    *,
    methods: Iterable[str] | None = None,
    suites: Iterable[str] | None = None,
    seeds: int | None = None,
    device: str = "cpu",
    out_dir: str | Path = "outputs/protocol",
    epochs_scale: float = 1.0,
    smoke: bool = False,
    hpo_mode: str = "small",
    hpo_trials: int = 20,
    max_tasks: int | None = None,
) -> list[TaskResult]:
    plan = load_cell_plans()[cell_id]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = plan_tasks(
        [cell_id], methods, suites, seed_limit=seeds, include_controls=True
    )
    if max_tasks is not None:
        tasks = tasks[:max_tasks]
    rows: list[TaskResult] = []
    done: set[tuple[str, str, str, str, int]] = set()
    existing = out / "protocol_rows.jsonl"
    if existing.is_file():
        for line in existing.read_text().splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            done.add(
                (
                    payload.get("cell_id", ""),
                    payload.get("subblock", ""),
                    payload.get("method", ""),
                    payload.get("suite", ""),
                    int(payload.get("seed", -1)),
                )
            )
    for index, (cell_plan, subblock, record, spec, seed) in enumerate(tasks, start=1):
        key = (cell_plan.cell_id, subblock, record.name, spec.name, seed)
        if key in done:
            continue
        logger.info(
            "[%d/%d] %s/%s | %s | %s | seed=%d",
            index,
            len(tasks),
            cell_plan.cell_id,
            subblock,
            record.name,
            spec.name,
            seed,
        )
        result = _run_task(
            cell_plan,
            subblock,
            record,
            spec,
            seed,
            device=device,
            out_dir=out,
            epochs_scale=epochs_scale,
            smoke=smoke,
            hpo_mode=hpo_mode,
            hpo_trials=hpo_trials,
        )
        if result is not None:
            rows.append(result)
            write_rows([result], out, append=True)
    return rows
