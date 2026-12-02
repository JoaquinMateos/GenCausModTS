"""Protocol-native benchmark harness for the review.

The package exposes the canonical suite registry, the method/provenance
registry, the cell planner, the deterministic HPO/checkpoint layer and the
cell runner.  The legacy per-family runners remain in ``scripts/`` for
archaeology; the protocol cells are executed through this package.
"""

from gcmts.benchmark.cells import CellPlan, cell_plan, load_cell_plans
from gcmts.benchmark.hpo import HPOChoice, TrialRecord, run_hpo
from gcmts.benchmark.registry import METHODS, MethodRecord, registry_rows
from gcmts.benchmark.runner import TaskResult, plan_tasks, run_cell, run_task
from gcmts.benchmark.suites import SUITES, SuiteSpec, make_suite, suite_names

__all__ = [
    "CellPlan",
    "HPOChoice",
    "METHODS",
    "MethodRecord",
    "SUITES",
    "SuiteSpec",
    "TaskResult",
    "TrialRecord",
    "cell_plan",
    "load_cell_plans",
    "make_suite",
    "plan_tasks",
    "registry_rows",
    "run_cell",
    "run_hpo",
    "run_task",
    "suite_names",
]
