"""Render complete per-suite result tables for the website's S6 section.

Source data are the frozen archive artifacts ``per_suite_stats.json`` and
``median_ci.json`` (read-only), plus the captions parsed from the archived
LaTeX table file ``per_suite_results.tex``.  The rendered HTML mirrors the
archived per-suite tables: each suite is a block, each row is a method, each
cell is the per-seed median [IQR], the best median per metric/suite is bold,
other methods with an overlapping 95% bootstrap CI are underlined, and finite
counts appear when some seeds are non-finite.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Callable


# Clickable headline labels for the per-suite table selector.
TAB_LABELS = {
    "tab:ps_c1obs": "C1-obs",
    "tab:ps_c1hid": "C1-hid",
    "tab:ps_c2": "C2",
    "tab:ps_c3_graph": "C3 graph",
    "tab:ps_c3_rep": "C3 probes",
    "tab:ps_c4a": "C4a",
    "tab:ps_c4b": "C4b",
    "tab:ps_c5": "C5",
    "tab:ps_c6": "C6",
    "tab:ps_c7obs_effect": "C7-obs effect",
    "tab:ps_c7obs_traj": "C7-obs trajectory",
    "tab:ps_c7obs_axioms": "C7-obs axioms",
    "tab:ps_c7graph_effect": "C7-graph effect",
    "tab:ps_c7graph_traj": "C7-graph trajectory",
    "tab:ps_c7graph_axioms": "C7-graph axioms",
    "tab:ps_c8_effect": "C8 effect",
    "tab:ps_c8_traj": "C8 trajectory",
    "tab:ps_c8_axioms": "C8 axioms",
}

# C8 per-suite tables are generated from the archive JSON; these captions are
# the web-only counterparts of the archived per-suite table captions.
SYNTHETIC_CAPTIONS = {
    "tab:ps_c8_effect": "Per-suite results for C8 temporal AR(1)/OU SCM: effect endpoints (20 paired seeds). TNCM-VAE is the native method; LCD is diagnostic. No cross-suite rank is defined.",
    "tab:ps_c8_traj": "Per-suite results for C8 temporal AR(1)/OU SCM: trajectory and distributional endpoints (20 paired seeds). Short and long horizons are separate endpoints and are never averaged.",
    "tab:ps_c8_axioms": "Per-suite results for C8 temporal AR(1)/OU SCM: axioms and secondary endpoints (20 paired seeds). Rec., Rev. and NRMSE are error diagnostics; Sign acc. is the fraction of units whose estimated and true ITE signs agree; ATE bias is the estimated minus true ATE. Derived duplicate columns are omitted.",
}

# Caption cross-reference display text (only three cross-references appear in
# the archived per-suite captions).
AUTOREF_TEXT = {
    "tab:ps_c3_graph": "the C3 graph-metric per-suite table",
    "tab:ps_c3_rep": "the C3 representation-probe per-suite table",
    "tab:ps_c7obs_effect": "the C7-obs effect-endpoints per-suite table",
}

# ---------------------------------------------------------------------------
# Table specifications (mirror gcmts/scripts/make_per_suite_final.py)
# ---------------------------------------------------------------------------
C1SUITES = ["npvar", "npvar_linear", "npvar_hard", "causal3d", "cartpole", "voronoi", "child", "lorenz", "lorenz96", "pcl", "kuramoto", "lotka_volterra", "duffing", "fitzhugh_nagumo", "chua", "pendulum", "van_der_pol", "mountain_car"]
C2SUITES = ["caring_rank_deficient", "rank_deficient_hetero", "rank_deficient_linear", "rank_deficient_masked", "rank_deficient_nonlinear", "rank_deficient_overcomplete", "square_nonstationary_ar1", "square_nonstationary_heavy", "square_nonstationary_hetero", "square_nonstationary_sparse", "square_nonstationary_switch", "dcl_slds", "nonlinear_mixing_suite"]
GRAPH_SUITES = ["causal3d", "fhn_ring6", "lorenz96_ring6", "npvar", "npvar_hard", "npvar_linear", "square_scm_d4", "square_scm_d5", "square_scm_d6", "voronoi"]
REP_SUITES = ["cartpole", "child", "chua", "duffing", "fitzhugh_nagumo", "kuramoto", "lorenz", "lorenz96", "lotka_volterra", "mountain_car", "pcl", "pendulum", "van_der_pol"]
C4A_SUITES = ["linear_gaussian_sde_rotated", "linear_gaussian_sde_sparse", "linear_gaussian_sde_suite", "gradient_flow_double_well_2d", "gradient_flow_mexican_hat", "gradient_flow_transient"]
C4B_SUITES = ["duffing_latent_sde", "fitzhugh_nagumo_latent_sde", "hasan_latent_sde", "lorenz_latent_sde", "lotka_volterra_latent_sde", "van_der_pol_latent_sde"]
VIS_SUITES = ["Ball_in_Boxes", "Causal3DIdent_surrogate", "Causal3DIdent_video", "Causal_Pinball", "Interventional_Pong", "interventional_visual_proxy"]
CTEE_SUITES = ["harmonic", "linear_SEM", "tumour_growth", "MIMIC_III_IV_semi_synthetic", "nonlinear_coupled_physiological", "pfst_dscm_spatiotemporal", "eeg_semi_synthetic_multidose"]
GRAPH_CTEE_SUITES = ["pfst_dscm_spatiotemporal", "eeg_semi_synthetic_multidose", "cardiovascular_graph_proxy", "metapopulation_sir_graph", "structural_graph_proxy", "tumour_graph_proxy"]

C7_METHODS = [
    ("GANITE", "GANITE"), ("Wu-IPTW", r"Wu-IPTW$^{\dagger}$"), ("CRN", "CRN"),
    ("Causal Transformer", "Causal Transformer"), ("EDTS", "EDTS"), ("CEPAE", "CEPAE"),
    ("CITE-VAE", "CITE-VAE"), ("CTVN", "CTVN"), ("CaTSG", "CaTSG"),
    ("Fed-CausalDiff", r"Fed-CausalDiff$^{\mathrm{ad}}$"),
]
C7G_METHODS = [
    ("PFD-BDCM", "PFD-BDCM"), ("CaTSG (graph-conditioned)", "CaTSG"),
    ("CTVN (graph-conditioned)", "CTVN"), ("VGAN-CHG", "VGAN-CHG"),
]
C3_METHODS = [
    ("MOSAIC", "MOSAIC"), ("CaDRe", "CaDRe"), ("IDOL", "IDOL"),
    ("Diff. causal discovery", "Diff. causal discovery"),
]

SPECS = [
    ("C1-obs", "tab:ps_c1obs", [("LEAP", "LEAP"), ("TDRL", "TDRL"), ("iVAE", "iVAE"), ("CDHM", "CDHM")],
     [("mcc", True), ("r2_diag", True), ("r2_sep", True), ("dci", True), ("mcc_spearman", False), ("r2_linear", False)], C1SUITES),
    ("C1-hid", "tab:ps_c1hid", [("NCTRL", "NCTRL"), ("CtrlNS", "CtrlNS"), ("UDA", "UDA"), ("LEAP", "LEAP (u hidden)"), ("TDRL", "TDRL (u hidden)"), ("Regime-SSM", "Regime-SSM"), ("GCIM", "GCIM"), ("DAG-VAE", "DAG-VAE")],
     [("mcc", True), ("r2_diag", True), ("r2_sep", True), ("dci", True), ("mcc_spearman", False), ("r2_linear", False)], C1SUITES),
    ("C2", "tab:ps_c2", [("DCL", "DCL"), ("SNICA", "SNICA"), ("CaRiNG", "CaRiNG")],
     [("mcc", True), ("r2_diag", True), ("dci", True), ("mcc_spearman", False), ("r2_linear", False)], C2SUITES),
    ("C3", "tab:ps_c3_graph", C3_METHODS,
     [("shd", True), ("auprc", True), ("edge_f1", True), ("support_at_k", True), ("support_density", False), ("coefficient_error", False)], GRAPH_SUITES),
    ("C3", "tab:ps_c3_rep", C3_METHODS,
     [("mcc", False), ("mcc_spearman", False), ("r2_diag", False), ("r2_sep", False), ("r2_linear", False), ("dci", False)], REP_SUITES),
    ("C4a", "tab:ps_c4a", [("APPEX", "APPEX"), ("Gradient-flow SDE", "Gradient-flow SDE"), ("CEGEN", "CEGEN")],
     [("shd", True), ("auprc", True), ("edge_f1", True), ("coefficient_error", True), ("w2", False)], C4A_SUITES),
    ("C4b", "tab:ps_c4b", [("Hasan SDE", "Hasan SDE"), ("Latent SDE (Wang)", "Latent SDE (Wang)")],
     [("shd", True), ("auprc", True), ("edge_f1", True), ("coefficient_error", True)], C4B_SUITES),
    ("C5", "tab:ps_c5", [("CITRIS", "CITRIS"), ("iCITRIS", "iCITRIS"), ("CITRIS-NF", "CITRIS-NF"), ("iSSM", "iSSM")],
     [("mcc", True), ("r2_diag", True), ("r2_sep", True), ("dci", True), ("isolation", True)], VIS_SUITES),
    ("C6", "tab:ps_c6", [("iVAE", "iVAE"), ("LEAP", "LEAP"), ("TDRL", "TDRL"), ("NCTRL", "NCTRL"), ("SlowVAE", "SlowVAE")],
     [("mcc", True), ("r2_diag", True), ("r2_sep", True), ("dci", True)], VIS_SUITES),
    ("C7-obs", "tab:ps_c7obs_effect", C7_METHODS,
     [("pehe", True), ("skill", True), ("epsilon_ate", True)], CTEE_SUITES),
    ("C7-obs", "tab:ps_c7obs_traj", C7_METHODS,
     [("cf_mae_short", True), ("cf_mae_long", True), ("cf_mbe_short", True), ("cf_mbe_long", True), ("mmd2_short", True), ("mmd2_long", True)], CTEE_SUITES),
    ("C7-obs", "tab:ps_c7obs_axioms", C7_METHODS,
     [("reconstruction_fidelity", True), ("effectiveness", True), ("effectiveness_ok", False), ("reversibility", True), ("nrmse", False)], CTEE_SUITES),
    ("C7-graph", "tab:ps_c7graph_effect", C7G_METHODS,
     [("pehe", True), ("skill", True), ("epsilon_ate", True)], GRAPH_CTEE_SUITES),
    ("C7-graph", "tab:ps_c7graph_traj", C7G_METHODS,
     [("cf_mae_short", True), ("cf_mae_long", True), ("cf_mbe_short", True), ("cf_mbe_long", True), ("mmd2_short", True), ("mmd2_long", True)], GRAPH_CTEE_SUITES),
    ("C7-graph", "tab:ps_c7graph_axioms", C7G_METHODS,
     [("reconstruction_fidelity", True), ("effectiveness", True), ("effectiveness_ok", False), ("reversibility", True), ("nrmse", False)], GRAPH_CTEE_SUITES),
    ("C8", "tab:ps_c8_effect", [("TNCM-VAE", "TNCM-VAE"), ("LCD", "LCD")],
     [("pehe", True), ("skill", True), ("epsilon_ate", True)], ["temporal_AR1_OU_SCM"]),
    ("C8", "tab:ps_c8_traj", [("TNCM-VAE", "TNCM-VAE"), ("LCD", "LCD")],
     [("cf_mae_short", True), ("cf_mae_long", True), ("cf_mbe_short", True), ("cf_mbe_long", True), ("mmd2_short", True), ("mmd2_long", True)], ["temporal_AR1_OU_SCM"]),
    ("C8", "tab:ps_c8_axioms", [("TNCM-VAE", "TNCM-VAE"), ("LCD", "LCD")],
     [("reconstruction_fidelity", True), ("effectiveness", True), ("effectiveness_ok", False), ("reversibility", True), ("nrmse", False)], ["temporal_AR1_OU_SCM"]),
]

STAT_LABEL = {
    "mcc": "MCC", "r2_diag": "R2_d", "r2_sep": "R2_s", "dci": "DCI",
    "mcc_spearman": "MCC_Sp", "r2_linear": "R2_lin",
    "shd": "SHD", "auprc": "AUPRC", "edge_f1": "F1", "support_at_k": "Support@k",
    "support_density": "Support_density", "coefficient_error": "Coeff_error",
    "w2": "W2", "isolation": "Isolation",
    "pehe": "PEHE", "skill": "Skill", "epsilon_ate": "epsilon_ATE", "eate": "EATE",
    "cf_mae_short": "CF_MAE_s", "cf_mae_long": "CF_MAE_l",
    "cf_mbe_short": "CF_MBE_s", "cf_mbe_long": "CF_MBE_l",
    "mmd2_short": "MMD2_s", "mmd2_long": "MMD2_l",
    "reconstruction_fidelity": "Rec", "effectiveness": "Effect",
    "effectiveness_ok": "Effect_ok", "reversibility": "Rev", "nrmse": "NRMSE",
}

# Display labels for the web tables (TeX wrapped in KaTeX spans where useful).
M = lambda tex: f'<span class="math-inline" data-display="false">{html.escape(tex)}</span>'
DISPLAY_HTML = {
    "MCC": "MCC", "R2_d": M("R^2_d"), "R2_s": M("R^2_s"), "DCI": "DCI-D",
    "MCC_Sp": M("\\mathrm{MCC}_{\\mathrm{Sp}}"), "R2_lin": M("R^2_{\\mathrm{lin}}"),
    "SHD": "SHD", "AUPRC": "AUPRC", "F1": "F1", "Support@k": M("\\mathrm{Support}@k"),
    "Support_density": "Sup. dens.", "Coeff_error": M("\\mathrm{Coeff.\\ Error}"),
    "W2": M("W_2"), "Isolation": "Isolation",
    "PEHE": "PEHE", "Skill": "Skill", "epsilon_ATE": M("\\epsilon_{\\mathrm{ATE}}"),
    "CF_MAE_s": M("\\mathrm{CF\\ MAE}_s"), "CF_MAE_l": M("\\mathrm{CF\\ MAE}_l"),
    "CF_MBE_s": M("\\mathrm{CF\\ MBE}_s"), "CF_MBE_l": M("\\mathrm{CF\\ MBE}_l"),
    "MMD2_s": M("\\mathrm{MMD}^2_s"), "MMD2_l": M("\\mathrm{MMD}^2_l"),
    "Rec": "Rec.", "Effect": "ATE bias", "Effect_ok": "Sign acc.",
    "Rev": "Rev.", "NRMSE": "NRMSE",
}

PLAIN_LABELS = {
    "MCC": "MCC", "R2_d": "R²_d", "R2_s": "R²_s", "DCI": "DCI-D",
    "MCC_Sp": "MCC_Sp", "R2_lin": "R²_lin",
    "SHD": "SHD", "AUPRC": "AUPRC", "F1": "F1", "Support@k": "Support@k",
    "Support_density": "Sup. dens.", "Coeff_error": "Coeff. Error",
    "W2": "W₂", "Isolation": "Isolation",
    "PEHE": "PEHE", "Skill": "Skill", "epsilon_ATE": "ε_ATE",
    "CF_MAE_s": "CF MAE_s", "CF_MAE_l": "CF MAE_l",
    "CF_MBE_s": "CF MBE_s", "CF_MBE_l": "CF MBE_l",
    "MMD2_s": "MMD²_s", "MMD2_l": "MMD²_l",
    "Rec": "Rec.", "Effect": "ATE bias", "Effect_ok": "Sign acc.",
    "Rev": "Rev.", "NRMSE": "NRMSE",
}

BEST_DIR = {
    "mcc": "higher", "r2_diag": "higher", "r2_sep": "lower", "dci": "higher",
    "mcc_spearman": "higher", "r2_linear": "higher",
    "shd": "lower", "auprc": "higher", "edge_f1": "higher", "support_at_k": "higher",
    "support_density": "higher", "coefficient_error": "lower", "w2": "lower",
    "isolation": "lower", "pehe": "lower", "skill": "higher", "epsilon_ate": "lower",
    "cf_mae_short": "lower", "cf_mae_long": "lower",
    "cf_mbe_short": "zero", "cf_mbe_long": "zero",
    "mmd2_short": "lower", "mmd2_long": "lower",
    "reconstruction_fidelity": "lower", "effectiveness": "zero",
    "effectiveness_ok": "higher", "reversibility": "lower", "nrmse": "lower",
}

DECIMALS = {"SHD": 2, "Support@k": 2, "CF_MBE_s": 4, "CF_MBE_l": 4, "Effect": 4}
SCIENTIFIC = {"MMD2_s", "MMD2_l", "W2"}


def fmt_stat(x: float, metric: str | None = None) -> str:
    value = float(x)
    if not math.isfinite(value):
        return "—"
    if metric in SCIENTIFIC:
        if value == 0.0:
            return "0.00e+00"
        return f"{value:.2e}".replace("e-0", "e-").replace("e+0", "e+")
    decimals = DECIMALS.get(metric or "", 3)
    return f"{value:.{decimals}f}"


def _plain_method_label(raw: str) -> str:
    """Convert the six simple method-label LaTeX fragments to HTML/KaTeX."""
    text = raw
    replacements = [
        (r"$^{\dagger}$", "<sup>†</sup>"),
        (r"$^{\mathrm{ad}}$", "<sup>ad</sup>"),
        (r"($u$ hidden)", "(" + M("u") + " hidden)"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    return html.escape(text) if "<span" not in text and "<" not in text else text


def _entry(per: dict, ci: dict, cell_key: str, suite: str, method: str, data_key: str) -> dict | None:
    label = STAT_LABEL[data_key]
    entry = per.get(cell_key, {}).get("suites", {}).get(suite, {}).get(label, {}).get(method)
    if entry is None:
        return None
    c = ci.get("per_suite", {}).get(cell_key, {}).get(suite, {}).get(label, {}).get(method)
    if c is None:
        return None
    out = dict(entry)
    out["ci"] = (float(c["ci95_low"]), float(c["ci95_high"]))
    return out


def _method_in_suite(per: dict, cell_key: str, suite: str, method: str) -> bool:
    suite_map = per.get(cell_key, {}).get("suites", {}).get(suite, {})
    for label, method_map in suite_map.items():
        if label != "_mcs" and method in method_map:
            return True
    return False


def _best_marks(entries: dict[str, dict], direction: str) -> dict[str, str]:
    if not entries:
        return {}
    if direction == "zero":
        best = min(entries, key=lambda m: abs(float(entries[m]["median"])))
    elif direction == "higher":
        best = max(entries, key=lambda m: float(entries[m]["median"]))
    else:
        best = min(entries, key=lambda m: float(entries[m]["median"]))
    b_lo, b_hi = entries[best]["ci"]
    marks = {best: "bold"}
    for method in entries:
        if method == best:
            continue
        lo, hi = entries[method]["ci"]
        marks[method] = "ci-overlap" if (lo <= b_hi and hi >= b_lo) else ""
    return marks


def _cell_html(entry: dict | None, mark: str, metric_label: str, annotate_zero: bool, n_total: int | None, cls: str, data_key: str) -> str:
    metric_attr = f' data-metric-key="{html.escape(data_key, quote=True)}"'
    if entry is None:
        if annotate_zero and n_total:
            return f'<td class="{cls}"{metric_attr}>— <span class="finite-count">(0/{n_total})</span></td>'
        return f'<td class="{cls}"{metric_attr}>—</td>'
    med = fmt_stat(float(entry["median"]), metric_label)
    lo = fmt_stat(float(entry["iqr_low"]), metric_label)
    hi = fmt_stat(float(entry["iqr_high"]), metric_label)
    if mark == "bold":
        value_html = f"<strong>{med}</strong>"
    elif mark == "ci-overlap":
        value_html = f'<span class="ci-overlap">{med}</span>'
    else:
        value_html = med
    suffix = ""
    if entry.get("n_valid") is not None and entry.get("n_total") is not None and entry["n_valid"] < entry["n_total"]:
        suffix = f' <span class="finite-count">({entry["n_valid"]}/{entry["n_total"]})</span>'
    raw_attrs = (
        f' data-median="{entry["median"]}"'
        f' data-iqr-low="{entry["iqr_low"]}"'
        f' data-iqr-high="{entry["iqr_high"]}"'
        f' data-n-valid="{entry.get("n_valid", "")}"'
        f' data-n-total="{entry.get("n_total", "")}"'
    )
    return (
        f'<td class="{cls}"{metric_attr}{raw_attrs}>{value_html} '
        f'<span class="stat-iqr">[{lo}, {hi}]</span>{suffix}</td>'
    )


def _anchor(label: str) -> str:
    return "ps-" + label.removeprefix("tab:ps_").replace("_", "-")


def build_per_suite_results(
    *,
    per_suite_path: Path,
    median_ci_path: Path,
    archive_tables_by_label: dict[str, dict],
    render_caption: Callable[[dict], str],
) -> dict[str, Any]:
    per = json.loads(per_suite_path.read_text(encoding="utf-8"))
    ci = json.loads(median_ci_path.read_text(encoding="utf-8"))
    rendered_tables: list[dict[str, Any]] = []
    total_rows = 0
    total_suites = 0
    for spec in SPECS:
        cell_key, label, methods, metrics, suites = spec
        meta = archive_tables_by_label.get(label)
        if meta is not None:
            caption_html = render_caption(meta)
            caption_raw = meta.get("caption_raw", "")
        else:
            caption_raw = SYNTHETIC_CAPTIONS.get(label)
            if caption_raw is None:
                raise RuntimeError(f"Missing archived per-suite table metadata for {label}")
            caption_html = render_caption({
                "caption_raw": caption_raw,
                "source_path": str(per_suite_path),
                "caption_line": 1,
                "labels": [label],
            })
        native_count = sum(1 for _, native in metrics if native)
        secondary_count = len(metrics) - native_count
        has_rule = 0 < native_count < len(metrics)
        ncols = 1 + len(metrics)
        # Header row.
        header_cells = ['<th scope="col" class="method-head">Method</th>']
        metric_cols: list[str] = []
        for idx, (data_key, _native) in enumerate(metrics):
            is_secondary_start = has_rule and idx == native_count
            classes = "num"
            if is_secondary_start:
                classes += " secondary-start"
            metric_cols.append(classes)
            plain_label = PLAIN_LABELS[STAT_LABEL[data_key]]
            header_cells.append(
                f'<th scope="col" class="{classes}" data-metric-key="{html.escape(data_key, quote=True)}" '
                f'data-metric-label="{html.escape(plain_label, quote=True)}">{DISPLAY_HTML[STAT_LABEL[data_key]]}</th>'
            )
        body: list[str] = []
        for suite in suites:
            total_suites += 1
            body.append(
                f'<tr class="group-row suite-row" data-suite="{html.escape(suite, quote=True)}">'
                f'<td colspan="{ncols}">Suite: {html.escape(suite)}</td></tr>'
            )
            marks: dict[str, dict[str, str]] = {}
            for data_key, _native in metrics:
                entries: dict[str, dict] = {}
                for method_key, _method_label in methods:
                    entry = _entry(per, ci, cell_key, suite, method_key, data_key)
                    if entry is not None:
                        entries[method_key] = entry
                marks[data_key] = _best_marks(entries, BEST_DIR[data_key])
            for method_key, method_label in methods:
                total_rows += 1
                row_cells = [f'<th scope="row" class="method-cell">{_plain_method_label(method_label)}</th>']
                for (data_key, _native), col_cls in zip(metrics, metric_cols):
                    entry = _entry(per, ci, cell_key, suite, method_key, data_key)
                    n_total = 20 if cell_key == "C4a" else None
                    m_has = any(_entry(per, ci, cell_key, ss, method_key, data_key) is not None for ss in suites)
                    annotate_zero = bool(cell_key == "C4a" and _method_in_suite(per, cell_key, suite, method_key) and m_has)
                    row_cells.append(
                        _cell_html(
                            entry,
                            marks[data_key].get(method_key, ""),
                            STAT_LABEL[data_key],
                            annotate_zero,
                            n_total,
                            col_cls,
                            data_key,
                        )
                    )
                body.append(
                    f'<tr data-suite="{html.escape(suite, quote=True)}" '
                    f'data-method="{html.escape(method_key, quote=True)}">' + "".join(row_cells) + "</tr>"
                )
        column_note = ""
        if has_rule and "vertical rule" not in caption_raw:
            column_note = '<p class="per-suite-column-note">Columns to the right of the vertical rule are secondary metrics.</p>'
        table_html = (
            f'<div class="table-card per-suite-card" id="{_anchor(label)}">'
            f'<div class="table-caption per-suite-caption"><span class="caption-text">{caption_html}</span></div>'
            f'{column_note}'
            f'<div class="table-scroll tall per-suite-scroll">'
            f'<table class="data-table per-suite-table" data-ps-anchor="{_anchor(label)}" data-ps-label="{html.escape(label, quote=True)}">'
            f'<thead><tr>{"".join(header_cells)}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody>'
            f'</table></div></div>'
        )
        rendered_tables.append({
            "label": label,
            "anchor": _anchor(label),
            "tab_label": TAB_LABELS.get(label, label),
            "html": table_html,
        })
    return {
        "total_tables": len(rendered_tables),
        "total_suites": total_suites,
        "total_rows": total_rows,
        "tables": rendered_tables,
    }
