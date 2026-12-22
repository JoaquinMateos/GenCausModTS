"""Extract structured website data directly from the existing LaTeX archive.

No source data are duplicated in the repository: tables, method assumptions,
taxonomy placements, search strings, equations and metadata are parsed at
build time from the paths supplied by build_site.py.
"""
from __future__ import annotations

import csv
import html
import json
import re
from pathlib import Path
from typing import Any

from per_suite_tables import AUTOREF_TEXT as PS_AUTOREF_TEXT
from per_suite_tables import SPECS as PER_SUITE_SPECS
from per_suite_tables import SYNTHETIC_CAPTIONS as PS_SYNTHETIC_CAPTIONS
from per_suite_tables import build_per_suite_results


class ExtractionError(RuntimeError):
    """Raised when an expected source file/table/macro cannot be parsed."""


# Ordered table labels in the supplementary PDF (Tables S1--S36).
TABLE_ORDER = [
    "tab:search_outcomes",
    "tab:search_criteria",
    "tab:taxonomy_audit",
    "tab:taxonomy_placements",
    "tab:taxonomy_placements_b",
    "tab:crl_temporal",
    "tab:crl_shift",
    "tab:crl_auxiliary",
    "tab:crl_intervention",
    "tab:crl_structural",
    "tab:ctee_adjust",
    "tab:ctee_representation",
    "tab:ctee_latent",
    "tab:ctee_mechanism",
    "tab:adj_decision",
    "tab:adj_structure",
    "tab:adj_explanation",
    "tab:graphics_guidance",
    "tab:backbones",
    "tab:benchmark_protocol_full",
    "tab:instance_register",
    "tab:expansion_register",
    "tab:datasets_inventory",
    "tab:executed_dataset_accounting",
    "tab:coverage_summary",
    "tab:cell_navigation",
    "tab:exp_c4a",
    "tab:exp_c4b",
    "tab:ps_c7obs_controls",
    "tab:exp_ctee_graph",
    "tab:exp_c7_observational",
    "tab:exp_ctee_mechanism",
    "tab:archive_index",
    "tab:cell_paired_contrasts",
    "tab:ablations",
    "tab:exp_external_validity",
]
TABLE_NUMBERS = {label: f"S{i + 1}" for i, label in enumerate(TABLE_ORDER)}
SKIPPED_TABLE_FILES = {"paired_contrasts"}  # shown interactively in the results explorer

PARADIGMS = {
    "I": "Causal Representation Learning",
    "II": "Counterfactual & Treatment-Effect Estimation",
    "III": "Adjacent Branches",
}
BRANCH_LABELS = {
    "I.A": "Temporal structure",
    "I.B": "Non-stationarity & environment shift",
    "I.C": "Observed auxiliary variables",
    "I.D": "Recorded interventions",
    "I.E": "Structural & functional constraints",
    "II.A": "Observed-data adjustment",
    "II.B": "Representation-based identification",
    "II.C": "Latent-confounder & environment models",
    "II.D": "Given structural mechanisms & simulators",
    "III.A": "Decision-making",
    "III.B": "Structure discovery",
    "III.C": "Explanation & attribution",
}
BRANCH_ORDER = list(BRANCH_LABELS)

ASSUMPTION_TABLE_BRANCH = {
    "tab:crl_temporal": "I.A",
    "tab:crl_shift": "I.B",
    "tab:crl_auxiliary": "I.C",
    "tab:crl_intervention": "I.D",
    "tab:crl_structural": "I.E",
    "tab:ctee_adjust": "II.A",
    "tab:ctee_representation": "II.B",
    "tab:ctee_latent": "II.C",
    "tab:ctee_mechanism": "II.D",
    "tab:adj_decision": "III.A",
    "tab:adj_structure": "III.B",
    "tab:adj_explanation": "III.C",
}

METHOD_ALIASES = {
    "ssl / dcl": "DCL",
    "cegen / deep euler": "CEGEN",
    "hasan latent sde": "Hasan SDE",
    "latent sde (wang)": "Latent SDE (Wang)",
    "lcd / clipr": "LCD",
    "diff. causal discovery": "Diff. causal discovery",
    "kügelgen non-param.": "Kügelgen non-param.",
    "slow flows": "SlowVAE",
}
PLACEMENT_ALIASES = {
    "lachapelle (2026)": "Mechanism sparsity",
    "wang latent sde": "Latent SDE (Wang)",
}

# Display names for representative works cited in the Adjacent Branches (III) of
# the object-returned taxonomy table. These works are not in the assumption
# tables or the benchmark registry; they are review-only taxonomy members.
ADJACENT_METHOD_NAMES = {
    "xuemingyanLacaDMLatentCausal2025": "LacaDM",
    "fengAdaDiffuserLatentAwareAdaptive2026": "Ada-Diffuser",
    "gumucioAlgorithmicRecourseSequential2026": "SCARF",
    "caoCausalawareDeepReinforcement2026": "CADRL",
    "yangCausalReinforcementLearning2025a": "Yang et al. (2025)",
    "zhuGBTPLGraphConstrainedGenerative2026a": "GBTPL",
    "rahmatk.adesunkanmiRootCauseAnalysis2025": "Adesunkanmi et al. (2025)",
    "j.m.lopezalcarazExplainingTimeSeries2025": "CausalConceptTS",
    "beckerExplainableNeuralNetwork2026": "Becker et al. (2026)",
    "wangERCIExplainableExperience2025": "ERCI",
    "wangCIERExperienceReplayCausal2024": "CIER",
}
ADJACENT_EXTRA_METHODS = [
    {
        "name": "RCA-VAE",
        "branch": "III.B",
        "object": "Graph, root cause & propagation path",
    },
]

ASSUMPTION_TAG_PATTERNS = {
    "Injective/invertible mixing": r"injective|invertible|bijective|diffeomorphism",
    "Sufficient variability": r"sufficient[ -]variability|sufficient variability",
    "Independent exogenous noise": r"independent.{0,40}noise|mutually independent exogenous",
    "Causal sufficiency": r"causal sufficiency|latent causal sufficiency",
    "Mechanism sparsity": r"mechanism sparsity|sparse latent transition|structural sparsity",
    "Functional faithfulness": r"functional faithfulness|faithfulness",
    "Sequential ignorability": r"sequential ignorability|ignorability|unconfoundedness",
    "Positivity/overlap": r"positivity|overlap",
    "Treatment-version consistency": r"treatment-version consistency",
    "No interference": r"no interference",
    "Known structure/mechanism": r"known.{0,30}(graph|mechanism|dag|backdoor)|given.{0,20}(graph|mechanism)|predefined.{0,20}(dag|graph|structure)|graph (is )?known",
    "Additive/additive-noise structure": r"additive-noise|additive decoder|additive temporal|linear-gaussian|linear sde|linear drift",
}


# ---------------------------------------------------------------------------
# Low-level LaTeX helpers
# ---------------------------------------------------------------------------

def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, max(0, pos)) + 1


def _fail(path: Path, msg: str, line: int | None = None, text: str | None = None) -> None:
    if line is None and text is not None:
        line = 1
    loc = f"{path}" + (f":{line}" if line else "")
    raise ExtractionError(f"{loc}: {msg}")


def read_required(path: Path) -> str:
    if not path.is_file():
        raise ExtractionError(f"Required source file is missing: {path}")
    return path.read_text(encoding="utf-8")


def strip_comments(text: str) -> str:
    """Remove unescaped % comments while preserving line numbers."""
    out: list[str] = []
    i = 0
    in_comment = False
    while i < len(text):
        ch = text[i]
        if ch == "\n":
            in_comment = False
            out.append(ch)
            i += 1
            continue
        if in_comment:
            out.append(" ")
            i += 1
            continue
        if ch == "%":
            backslashes = 0
            j = i - 1
            while j >= 0 and text[j] == "\\":
                backslashes += 1
                j -= 1
            if backslashes % 2 == 0:
                in_comment = True
                out.append(" ")
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\r\n":
        i += 1
    return i


def _read_braced(text: str, i: int, path: Path) -> tuple[str, int]:
    i = _skip_ws(text, i)
    if i >= len(text) or text[i] != "{":
        _fail(path, "expected '{'", _line_of(text, i))
    depth = 0
    start = i + 1
    j = i
    while j < len(text):
        ch = text[j]
        if ch == "\\":
            j += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:j], j + 1
        j += 1
    _fail(path, "unbalanced braces", _line_of(text, i))


def _read_optional(text: str, i: int) -> tuple[str | None, int]:
    i = _skip_ws(text, i)
    if i >= len(text) or text[i] != "[":
        return None, i
    depth = 0
    j = i
    while j < len(text):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        elif text[j] == "]" and depth == 0:
            return text[i + 1:j], j + 1
        j += 1
    return None, i


def _find_matching_env(text: str, start: int, env: str, path: Path) -> tuple[str, int]:
    begin = f"\\begin{{{env}}}"
    end = f"\\end{{{env}}}"
    if not text.startswith(begin, start):
        _fail(path, f"expected {begin}", _line_of(text, start))
    depth = 0
    i = start
    while i < len(text):
        if text.startswith(begin, i):
            depth += 1
            i += len(begin)
        elif text.startswith(end, i):
            depth -= 1
            if depth == 0:
                return text[start + len(begin):i], i + len(end)
            i += len(end)
        else:
            i += 1
    _fail(path, f"unclosed environment {env}", _line_of(text, start))


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split text on a separator outside braces and math."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_math = False
    in_display = False
    i = 0
    while i < len(text):
        if text.startswith(sep, i) and depth == 0:
            # don't split inside $...$
            if sep == "&" and in_math:
                buf.append(text[i])
                i += 1
                continue
            parts.append("".join(buf))
            buf = []
            i += len(sep)
            continue
        ch = text[i]
        if ch == "\\":
            if i + 1 < len(text):
                nxt = text[i + 1]
                if not in_math and nxt in "%&_#${}":
                    buf.append(text[i:i + 2])
                    i += 2
                    continue
                if nxt == "(" and not in_math:
                    in_math = True
                elif nxt == ")" and in_math:
                    in_math = False
                buf.append(text[i:i + 2])
                i += 2
                continue
        if ch == "$" and not (i > 0 and text[i - 1] == "\\"):
            if text.startswith("$$", i):
                in_display = not in_display
                buf.append("$$")
                i += 2
                continue
            in_math = not in_math
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _split_rows(text: str) -> list[str]:
    """Split a LaTeX tabular body into rows on top-level \\\\."""
    rows: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    while i < len(text):
        if text.startswith("\\\\", i) and depth == 0:
            rows.append("".join(buf))
            buf = []
            i += 2
            # optional row spacing [1pt] or *
            if i < len(text) and text[i] == "*":
                i += 1
            j = _skip_ws(text, i)
            if j < len(text) and text[j] == "[":
                close = text.find("]", j)
                if close != -1:
                    i = close + 1
            continue
        ch = text[i]
        if ch == "\\":
            if i + 1 < len(text) and text[i + 1] in "{}%&_#":
                buf.append(text[i:i + 2])
                i += 2
                continue
            buf.append(ch)
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        buf.append(ch)
        i += 1
    rows.append("".join(buf))
    return rows


def _strip_row_decorations(row: str) -> str:
    s = row
    # remove rule/layout commands that carry no cell content
    patterns = [
        r"\\toprule(?:\[[^\]]*\])?",
        r"\\midrule(?:\[[^\]]*\])?",
        r"\\bottomrule(?:\[[^\]]*\])?",
        r"\\hline",
        r"\\cmidrule(?:\[[^\]]*\])?(?:\([^)]*\))?(?:\[[^\]]*\])?\{[^}]*\}",
        r"\\addlinespace(?:\[[^\]]*\])?",
        r"\\rowcolor(?:\[[^\]]*\])?\{[^}]*\}",
        r"\\endfirsthead",
        r"\\endhead",
        r"\\endfoot",
        r"\\endlastfoot",
        r"\\noalign\{[^}]*\}",
        r"\\raggedright",
        r"\\centering",
        r"\\small",
        r"\\footnotesize",
        r"\\scriptsize",
        r"\\tiny",
        r"\\normalsize",
    ]
    for pat in patterns:
        s = re.sub(pat, " ", s)
    return s.strip()


def _parse_multicolumn(cell: str) -> tuple[int, str] | None:
    cell = cell.strip()
    if not cell.startswith("\\multicolumn"):
        return None
    m = re.match(r"\\multicolumn\s*\{", cell)
    if not m:
        return None
    try:
        # parse {n}{spec}{content}
        pos = m.end() - 1
        n_raw, pos = _read_braced(cell, pos, Path("<table>"))
        spec, pos = _read_braced(cell, pos, Path("<table>"))
        content, pos = _read_braced(cell, pos, Path("<table>"))
    except ExtractionError:
        return None
    n = int(n_raw.strip()) if n_raw.strip().isdigit() else 1
    return n, content


def _count_cols(spec: str) -> int:
    s = spec
    # remove @{...}, >{...}, <{...}, !{...}
    s = re.sub(r"[@><!]\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "", s)
    s = re.sub(r"p\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "X", s)
    s = re.sub(r"m\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "X", s)
    s = re.sub(r"b\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "X", s)
    s = re.sub(r"\s+", "", s)
    s = s.replace("|", "")
    return len(re.findall(r"[lrcX]", s)) or 1


def _spec_after_begin(chunk: str, path: Path, start_line: int) -> tuple[str, int, str]:
    """Return (env, column_spec, body_start_index)."""
    m = re.search(r"\\begin\{(tabular\*?|longtable|tabularx)\}", chunk)
    if not m:
        _fail(path, "no tabular/longtable environment found", start_line)
    env = m.group(1)
    i = m.end()
    if env in {"tabular*"}:
        _, i = _read_braced(chunk, i, path)  # width
    spec, i = _read_braced(chunk, i, path)
    return env, spec, i


# ---------------------------------------------------------------------------
# Table parsing
# ---------------------------------------------------------------------------

def _find_caption(chunk: str, path: Path, line: int) -> tuple[str, int | None]:
    m = re.search(r"\\caption(\*)?(?![A-Za-z])", chunk)
    if not m:
        _fail(path, "table environment has no \\caption", line)
    i = m.end()
    i = _skip_ws(chunk, i)
    if i < len(chunk) and chunk[i] == "[":
        close = chunk.find("]", i)
        if close != -1:
            i = close + 1
    cap, _ = _read_braced(chunk, i, path)
    return cap, line + chunk[:m.start()].count("\n")


def _parse_tabular_body(
    raw_body: str,
    *,
    path: Path,
    base_line: int,
    cols: int,
    header_hint: bool = False,
) -> tuple[list[list[str]], list[dict], list[dict]]:
    """Parse a tabular body into header rows, preamble rows, and body rows."""
    # strip rules and split into rows
    rows_raw = _split_rows(raw_body)
    rows: list[tuple[str, int]] = []
    offset = 0
    for r in rows_raw:
        cleaned = _strip_row_decorations(r)
        line_no = base_line + raw_body[: max(0, offset)].count("\n")
        offset += len(r) + 2
        if cleaned.strip():
            rows.append((cleaned, line_no))

    def row_cells(row: str) -> tuple[str, list[str] | None, int]:
        whole_mc = _parse_multicolumn(row.strip())
        if whole_mc and whole_mc[0] >= max(2, cols - 1):
            return "group", [whole_mc[1]], whole_mc[0]
        cells = [c.strip() for c in _split_top_level(row, "&")]
        # A row can start with a rule/command that was stripped already; pad/truncate
        if len(cells) == 1 and cols > 1 and not cells[0]:
            return "empty", cells, 1
        return "row", cells, len(cells)

    parsed: list[dict] = []
    for row, line_no in rows:
        kind, cells, span = row_cells(row)
        parsed.append({"kind": kind, "cells": cells, "span": span, "line": line_no, "raw": row})

    # Identify header and preamble: first non-group, non-empty row whose cells are bold headers
    header_idx = None
    for idx, row in enumerate(parsed):
        if row["kind"] != "row":
            continue
        cells = [c.strip() for c in row["cells"] if c.strip()]
        if not cells:
            continue
        # header row usually all non-empty cells start with \textbf
        if len(cells) >= max(2, cols - 1) and all(re.match(r"\\textbf\s*\{", c) for c in cells):
            header_idx = idx
            break
    if header_idx is None:
        # fallback: first row with >= 2 cells (for tables whose headers are un-bolded)
        for idx, row in enumerate(parsed):
            if row["kind"] == "row" and len([c for c in row["cells"] if c.strip()]) >= max(2, cols - 1):
                header_idx = idx
                break
    if header_idx is None:
        _fail(path, "could not identify table header row", base_line)

    header_row = parsed[header_idx]
    preamble = [r for r in parsed[:header_idx] if r["kind"] != "empty"]
    body = [r for r in parsed[header_idx + 1:] if r["kind"] != "empty"]

    # Normalise cell counts; keep group rows
    def norm_cells(cells: list[str]) -> list[str]:
        out = [c.strip() for c in cells]
        if len(out) < cols:
            out += [""] * (cols - len(out))
        elif len(out) > cols:
            # keep extra columns only if they contain content; this is a parse smell
            extra = out[cols:]
            if any(x.strip() for x in extra):
                _fail(path, f"row has {len(out)} cells but table has {cols} columns: {out[:3]}", base_line)
            out = out[:cols]
        return out

    header_cells = norm_cells(header_row["cells"])
    body_rows: list[dict] = []
    for r in body:
        if r["kind"] == "group":
            body_rows.append({"type": "group", "colspan": min(cols, r["span"]), "text": r["cells"][0], "raw": r["raw"]})
        else:
            cells = [c.strip() for c in r["cells"]]
            if len(cells) < cols:
                cells += [""] * (cols - len(cells))
            elif len(cells) > cols:
                extra = cells[cols:]
                if any(x.strip() for x in extra):
                    _fail(path, f"row has {len(cells)} cells but table has {cols}: {cells[:3]}", r["line"])
                cells = cells[:cols]
            body_rows.append({"type": "row", "cells": cells, "raw": r["raw"]})
    return [header_cells], preamble, body_rows


def parse_tables_from_chunk(
    chunk: str,
    *,
    path: Path,
    page: str,
    line: int,
) -> list[dict[str, Any]]:
    """Parse all tabular/longtable environments inside a LaTeX table environment."""
    cap_raw, cap_line = _find_caption(chunk, path, line)
    labels = re.findall(r"\\label\{([^}]+)\}", chunk)
    # Remove labels/caption only for tabular body parsing? Keep chunk; row parser strips rules.
    tables: list[dict[str, Any]] = []
    env_matches = list(re.finditer(r"\\begin\{(tabular\*?|longtable|tabularx)\}", chunk))
    if not env_matches:
        _fail(path, "table environment contains no tabular/longtable", line)
    for m in env_matches:
        env = m.group(1)
        pos = m.end()
        if env == "tabular*":
            _, pos = _read_braced(chunk, pos, path)
        spec, pos = _read_braced(chunk, pos, path)
        end_tag = f"\\end{{{env}}}"
        end_pos = chunk.find(end_tag, pos)
        if end_pos == -1:
            _fail(path, f"unclosed {env}", _line_of(chunk, m.start()) + line - 1)
        raw_body = chunk[pos:end_pos]
        cols = _count_cols(spec)
        if env == "longtable":
            # longtable: header before firsthead/head, body after endlastfoot
            if "\\endlastfoot" in raw_body:
                head_part, body_part = raw_body.split("\\endlastfoot", 1)
            elif "\\endhead" in raw_body:
                head_part, body_part = raw_body.split("\\endhead", 1)
            else:
                head_part, body_part = raw_body, raw_body
            if "\\endfirsthead" in head_part:
                first_head = head_part.split("\\endfirsthead", 1)[0]
            else:
                first_head = head_part
            header, preamble, body = _parse_tabular_body(
                first_head, path=path, base_line=line + chunk[:m.start()].count("\n"), cols=cols
            )
            _h, _p, body2 = _parse_tabular_body(
                body_part, path=path, base_line=line + chunk[:pos].count("\n"), cols=cols
            )
            # Longtables have no separate header in body_part (it starts directly with rules/rows)
            if body2 and any(r.get("type") == "row" for r in body2[:2]):
                # _parse_tabular_body treats first row as header; recover it as body if it was data
                pass
            # Instead parse body_part by prepending a synthetic header so all rows are body
            synthetic = "\\textbf{" + "} & \\textbf{".join(["x"] * cols) + "} \\\\ " + body_part
            _hh, _pp, body2 = _parse_tabular_body(
                synthetic, path=path, base_line=line + chunk[:pos].count("\n"), cols=cols
            )
            body = body2
        else:
            header, preamble, body = _parse_tabular_body(
                raw_body, path=path, base_line=line + chunk[:pos].count("\n"), cols=cols
            )
        main_label = next((lb for lb in labels if lb in TABLE_ORDER), None)
        if main_label is None:
            # unnumbered specification table (e.g. HPO search space) or known main-text table
            special = "tab:full_classification" if "tab:full_classification" in labels else None
            if special is None:
                # choose a deterministic synthetic id from caption/page
                special = f"{page}:unnumbered:{len(tables)}"
        else:
            special = main_label
        tables.append({
            "id": special,
            "labels": labels,
            "number": TABLE_NUMBERS.get(main_label) if main_label else None,
            "caption_raw": cap_raw,
            "caption_line": cap_line,
            "header": header[0],
            "preamble": preamble,
            "body": body,
            "cols": cols,
            "page": page,
            "source_path": str(path),
        })
        if len(env_matches) > 1:
            # multiple panels: keep each; avoid duplicate labels by suffixing id
            tables[-1]["id"] = f"{special}:{len(tables)}" if special else f"{page}:panel:{len(tables)}"
    return tables


# ---------------------------------------------------------------------------
# Inline LaTeX -> semantic HTML
# ---------------------------------------------------------------------------

SIMPLE_MACROS = {
    r"\%": "%", r"\&": "&amp;", r"\_": "_", r"\#": "#", r"\$": "$",
    r"\{": "{", r"\}": "}", r"\ ": " ", r"\,": "\u2009", r"\;": "\u2005",
    r"\:": "\u2005", r"\!": "", r"\quad": " ", r"\qquad": "  ",
    r"\ldots": "…", r"\dots": "…", r"\S": "§", r"a": "a",
    r"\textbackslash": "\\", r"\textasciitilde": "~", r"\textdegree": "°",
    r"\LaTeX": "LaTeX", r"\TeX": "TeX", r"\slash": "/", r"\textendash": "–",
    r"\textemdash": "—", r"\textquoteright": "’", r"\textquoteleft": "‘",
    r"\/": "", r"\allowbreak": "", r"\relax": "", r"\protect": "",
    r"\nolinkurl": "", r"\hfill": " ", r"\vfill": " ",
}
ACCENTS = {
    "'": {"a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú", "A": "Á", "E": "É", "I": "Í", "O": "Ó", "U": "Ú", "y": "ý", "Y": "Ý", "c": "ć", "C": "Ć", "n": "ń", "N": "Ń", "s": "ś", "S": "Ś", "z": "ź", "Z": "Ź"},
    "`": {"a": "à", "e": "è", "i": "ì", "o": "ò", "u": "ù", "A": "À", "E": "È", "I": "Ì", "O": "Ò", "U": "Ù"},
    "^": {"a": "â", "e": "ê", "i": "î", "o": "ô", "u": "û", "A": "Â", "E": "Ê", "I": "Î", "O": "Ô", "U": "Û"},
    '"': {"a": "ä", "e": "ë", "i": "ï", "o": "ö", "u": "ü", "y": "ÿ", "A": "Ä", "E": "Ë", "I": "Ï", "O": "Ö", "U": "Ü", "Y": "Ÿ"},
    "~": {"a": "ã", "n": "ñ", "o": "õ", "A": "Ã", "N": "Ñ", "O": "Õ"},
    "c": {"c": "ç", "C": "Ç", "s": "ş", "S": "Ş", "t": "ţ", "T": "Ţ"},
    "v": {"a": "ǎ", "c": "č", "C": "Č", "e": "ě", "s": "š", "S": "Š", "z": "ž", "Z": "Ž", "r": "ř", "R": "Ř"},
    "=": {"a": "ā", "e": "ē", "i": "ī", "o": "ō", "u": "ū"},
    ".": {"z": "ż", "Z": "Ż", "e": "ė", "E": "Ė"},
    "u": {"a": "ă", "g": "ğ", "G": "Ğ"},
    "H": {"o": "ő", "u": "ű"},
}
LAYOUT_COMMANDS = {
    "noindent", "indent", "small", "footnotesize", "scriptsize", "tiny", "large",
    "Large", "LARGE", "huge", "Huge", "normalsize", "centering", "raggedright",
    "raggedleft", "sloppy", "frenchspacing", "clearpage", "newpage", "pagebreak",
    "FloatBarrier", "phantomsection", "toprule", "midrule", "bottomrule", "hline",
    "addlinespace", "rowcolor", "cmidrule", "captionsetup", "vspace", "hspace",
    "bigskip", "medskip", "smallskip", "par", "item", "label", "index",
    "setlength", "renewcommand", "arraystretch", "tabcolsep", "fnsymbol",
    "selectfont", "fontsize", "textwidth", "linewidth", "columnwidth", "ttfamily",
    "baselineskip", "emergencystretch", "setcounter", "addtocounter",
}


# ---------------------------------------------------------------------------
# Public-web sanitisation: the website is the self-contained supplementary
# material, so raw internal file names/paths are replaced with readable names.
# ---------------------------------------------------------------------------
WEB_CODE_PHRASES = {
    "supplementary_archive/PROVENANCE.md": "the supplementary provenance record",
    "supplementary_archive/outputs/validation_gate.json": "the validation-gate record",
    "supplementary_archive/BENCHMARK_PROTOCOL.yaml": "the benchmark protocol register",
    "supplementary_archive/analysis/final_stats/": "the final statistics records",
    "supplementary_archive/analysis/final_stats/pairwise.csv": "the within-suite paired-contrast records",
    "supplementary_archive/analysis/final_stats/paired_suite_contrasts.json": "the across-suite paired-contrast results",
    "supplementary_archive/analysis/final_stats/timing_summary.json": "the timing record",
    "supplementary_archive/analysis/final_stats/wu_iptw_sensitivity.json": "the Wu-IPTW sensitivity audit",
    "supplementary_archive/analysis/final_stats/mde_power.json": "the MDE power audit",
    "supplementary_archive/analysis/final_stats/per_suite_stats.json": "the per-suite summaries",
    "supplementary_archive/tables/": "the supplementary data archive",
    "supplementary_archive/tables/per_suite_results.tex": "the archived per-suite tables",
    "supplementary_archive/": "the supplementary archive",
    "archive/analysis/final_stats/paired_suite_contrasts.json": "the across-suite paired-contrast results",
    "per_suite_stats.json": "the per-suite summaries",
    "paired_suite_contrasts.json": "the across-suite paired-contrast results",
    "pairwise.csv": "the within-suite paired-contrast records",
    "median_ci.json": "the bootstrap median-CI records",
    "tier_a_summary.json": "the separation audit summaries",
    "reference_baselines.json": "the reference-baseline summaries",
    "c7_controls_summary.json": "the C7 observation-control summaries",
    "mde_power.json": "the MDE power audit",
    "performance_profiles.json": "the performance-profile summaries",
    "cost_robustness_pareto.json": "the cost–soundness Pareto data",
    "cost_normalization_pareto.json": "the cost-normalization Pareto data",
    "h1_soundness_utility_contrasts.json": "the H1 soundness–utility diagnostics",
    "ab6_rescoring_audit.json": "the AB6 re-scoring audit",
    "audit.json": "the coverage and consistency audit",
    "coverage.csv": "the coverage verification record",
    "per_suite_results.tex": "the archived per-suite tables",
    "c7obs_aux.tex": "the C7-obs worst-case auxiliary endpoints",
    "parallel_summary.json": "the parallel-run timing summary",
    "src/gcmts/benchmark/mde.py": "the pre-registered power calculation",
    "scripts/make_final_tables.py": "the main-table generator",
    "scripts/make_lean_appendix.py": "the appendix summary generator",
    "scripts/make_median_ci.py": "the median-CI audit",
    "scripts/make_per_suite_final.py": "the per-suite table generator",
    "scripts/extended_stats.py": "the extended-statistics analysis",
    "scripts/make_extended_figures.py": "the diagnostic figure generator",
    "analysis/": "the final statistics records",
    "final_stats/": "the final statistics records",
    "tables/": "the supplementary data archive",
    "simulate_power": "the power simulation",
    "CELL_FULL_UPDATES": "the implementation",
    "hpo_design.search_space": "the HPO search-space specification",
    "hpo_design.update_horizon.full_update_budgets": "the update-horizon specification",
}

ARCHIVE_INDEX_ROW_LABELS = {
    "supplementary_archive/tables/per_suite_results.tex": "Complete per-suite tables",
    "supplementary_archive/tables/c7obs_aux.tex": "C7-obs worst-case auxiliary endpoints",
    "supplementary_archive/analysis/final_stats/per_suite_stats.json": "Per-suite summaries",
    "supplementary_archive/analysis/final_stats/pairwise.csv": "Within-suite paired contrasts",
    "supplementary_archive/analysis/final_stats/paired_suite_contrasts.json": "Across-suite paired contrasts",
    "supplementary_archive/analysis/final_stats/h1_soundness_utility_contrasts.json": "H1 soundness–utility diagnostics",
    "supplementary_archive/analysis/final_stats/performance_profiles.json": "Performance profiles",
    "supplementary_archive/analysis/final_stats/cost_robustness_pareto.json": "Cost–soundness Pareto data",
    "supplementary_archive/analysis/final_stats/cost_normalization_pareto.json": "Cost-normalization Pareto data",
    "supplementary_archive/analysis/final_stats/ab6_rescoring_audit.json": "AB6 re-scoring audit",
    "supplementary_archive/analysis/final_stats/mde_power.json": "MDE power audit",
    "supplementary_archive/analysis/final_stats/median_ci.json, supplementary_archive/analysis/final_stats/tier_a_summary.json": "Bootstrap median CIs and separation audit",
    "supplementary_archive/analysis/final_stats/audit.json, supplementary_archive/analysis/final_stats/coverage.csv": "Coverage verification record",
}
# The archive index renders each path piece as a separate inline code token; these
# are the same row keys after token sanitisation has run.
ARCHIVE_INDEX_ROW_LABELS.update({
    "the supplementary archivethe supplementary data archivethe archived per-suite tables": "Complete per-suite tables",
    "the supplementary archivethe supplementary data archivethe C7-obs worst-case auxiliary endpoints": "C7-obs worst-case auxiliary endpoints",
    "the supplementary archivethe final statistics recordsthe final statistics recordsthe per-suite summaries": "Per-suite summaries",
    "the supplementary archivethe final statistics recordsthe final statistics recordsthe within-suite paired-contrast records": "Within-suite paired contrasts",
    "the supplementary archivethe final statistics recordsthe final statistics recordsthe across-suite paired-contrast results": "Across-suite paired contrasts",
    "the supplementary archivethe final statistics recordsthe final statistics recordsthe H1 soundness–utility diagnostics": "H1 soundness–utility diagnostics",
    "the supplementary archivethe final statistics recordsthe final statistics recordsthe performance-profile summaries": "Performance profiles",
    "the supplementary archivethe final statistics recordsthe final statistics recordsthe cost–soundness Pareto data": "Cost–soundness Pareto data",
    "the supplementary archivethe final statistics recordsthe final statistics recordsthe cost-normalization Pareto data": "Cost-normalization Pareto data",
    "the supplementary archivethe final statistics recordsthe final statistics recordsthe AB6 re-scoring audit": "AB6 re-scoring audit",
    "the supplementary archivethe final statistics recordsthe final statistics recordsthe MDE power audit": "MDE power audit",
    "the supplementary archivethe final statistics recordsthe final statistics recordsthe bootstrap median-CI records, the supplementary archivethe final statistics recordsthe final statistics recordsthe separation audit summaries": "Bootstrap median CIs and separation audit",
    "the supplementary archivethe final statistics recordsthe final statistics recordsthe coverage and consistency audit, the supplementary archivethe final statistics recordsthe final statistics recordsthe coverage verification record": "Coverage verification record",
})


def sanitize_web_fragment(fragment: str) -> str:
    """Replace internal file names/paths in rendered public HTML text."""
    if not fragment:
        return fragment
    # Phrase-level rewrites that would read awkwardly after token replacement.
    fragment = fragment.replace(
        "presented in the S6 section of the Supplementary Material website "
        '(<a href="https://joaquinmateos.github.io/GenCausModTS/results.html">'
        "https://joaquinmateos.github.io/GenCausModTS/results.html</a>)",
        "presented in the S6 section of this Supplementary Material website",
    )
    fragment = fragment.replace(
        "and retained in the digital archive under <code>supplementary_archive/tables/</code> "
        "together with the machine-readable <code>per_suite_stats.json</code> and <code>pairwise.csv</code>",
        "and retained in the supplementary archive together with machine-readable per-suite summaries "
        "and within-suite paired-contrast records",
    )
    fragment = fragment.replace(
        "mirrored in <code>hpo_design.search_space</code> of "
        "<code>supplementary_archive/BENCHMARK_PROTOCOL.yaml</code>",
        "mirrored in the benchmark protocol register",
    )
    fragment = fragment.replace(
        "mirrored in <code>hpo_design.update_horizon.full_update_budgets</code> of "
        "<code>supplementary_archive/BENCHMARK_PROTOCOL.yaml</code> and in the runner "
        "(<code>CELL_FULL_UPDATES</code>)",
        "mirrored in the benchmark protocol register and in the implementation",
    )
    fragment = fragment.replace(
        "stored under <code>supplementary_archive/analysis/final_stats/</code>",
        "stored in the final statistics records",
    )
    fragment = fragment.replace("supporting JSON/CSV artifacts", "supporting result records")
    fragment = fragment.replace("the final statistics artifacts", "the final statistics records")

    def replace_code(match: re.Match) -> str:
        text = html.unescape(re.sub(r"<[^>]+>", "", match.group(1)))
        key = re.sub(r"\s+", " ", text).strip()
        return WEB_CODE_PHRASES.get(key, match.group(0))

    fragment = re.sub(r"<code>(.*?)</code>", replace_code, fragment, flags=re.S)
    # Readable replacements for two dense methods paragraphs.
    fragment = fragment.replace(
        "the provenance manifest is the supplementary provenance record and the final statistics "
        "records are stored in the final statistics records.",
        "the provenance record and the final statistics are retained with the supplementary data.",
    )
    if fragment.startswith("The main result tables, the C5/C6 summary,"):
        # The dense technical methods paragraph maps to one clean web paragraph.
        fragment = (
            "The main result tables, the C5/C6 summary, the C7-obs summaries and control record, and "
            "the C2/C4 summaries are generated from the final statistics records (the per-suite summaries, "
            "the separation audit summaries, the within-suite paired-contrast records, the across-suite "
            "paired-contrast results, the bootstrap median-CI records, the reference-baseline summaries, "
            "and the C7 observation-control summaries). The C7-graph Skill table, archive index and "
            "per-suite tables are generated from the per-suite summaries. The paired-contrast table is "
            "backed by the complete multi-suite contrast results and by the 10,805 within-suite seed-level "
            "rows with BCa intervals; the extended contrasts, H1 diagnostics, performance profiles, "
            "cost/Pareto data and power audit are generated by the extended-statistics and diagnostic-figure "
            "analyses. Protocol and audit records are retained in the benchmark protocol register, the "
            "coverage and consistency audit and the coverage verification record."
        )
    return fragment


def sanitize_archive_index_table(table_html: str) -> str:
    """Replace archive file paths in the rendered archive-index resource column."""
    def replace_row(match: re.Match) -> str:
        row = match.group(0)
        first = re.search(r"<tr><td>(.*?)</td>", row, flags=re.S)
        if not first:
            return row
        key = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", first.group(1)))).strip()
        label = ARCHIVE_INDEX_ROW_LABELS.get(key)
        if not label:
            return row
        return row[:first.start()] + "<tr><td>" + html.escape(label) + "</td>" + row[first.end():]

    return re.sub(r"<tr><td>.*?</tr>", replace_row, table_html, flags=re.S)


class LatexRenderer:
    def __init__(self, *, label_map: dict[str, dict], bib: dict[str, dict], macros: dict[str, str],
                 main_ref_numbers: dict[str, str] | None = None,
                 supplement_figures: dict[str, str] | None = None):
        self.label_map = label_map
        self.bib = bib
        self.macros = macros
        self.main_ref_numbers = main_ref_numbers or {}
        self.supplement_figures = supplement_figures or {}

    # -- references / citations ------------------------------------------------
    def _ref(self, kind: str, label: str) -> str:
        entry = self.label_map.get(label)
        if entry:
            if kind == "eqref":
                text = f"({entry.get('text', '')})"
            elif kind == "autoref":
                text = entry.get("autoref_text") or entry.get("text") or label
            else:
                text = entry.get("text") or label
            url = entry.get("url") or "#"
            return f'<a class="xref" href="{html.escape(url, quote=True)}" data-label="{html.escape(label)}">{html.escape(text)}</a>'
        # Supplement figures are rendered on the website results page.
        if label in self.supplement_figures:
            num = self.supplement_figures[label]
            anchor = "fig-" + label.split(":", 1)[-1].replace("_", "-")
            text = f"Figure {num}"
            return (
                f'<a class="xref" href="results.html#{anchor}" data-label="{html.escape(label, quote=True)}" '
                f'title="S6 figure {html.escape(num, quote=True)}">{html.escape(text)}</a>'
            )
        # External references into the main article: include the numbered location.
        prefix = label.split(":", 1)[0]
        kind_name = {"tab": "Table", "sec": "Section", "fig": "Figure", "eq": "Equation", "app": "Appendix"}.get(prefix, "Reference")
        number = self.main_ref_numbers.get(label)
        if number:
            text = f"{kind_name} {number} (main text)"
            return (
                f'<span class="xref xref-external" data-label="{html.escape(label, quote=True)}" '
                f'title="Main manuscript {html.escape(kind_name)} {html.escape(number)}">{html.escape(text)}</span>'
            )
        return f'<span class="xref xref-external" title="Reference to main manuscript ({html.escape(label)})">{html.escape(kind_name)} (main text)</span>'

    def _cite_key(self, key: str, *, textual: bool = False) -> str:
        key = key.strip()
        entry = self.bib.get(key)
        if entry:
            author = entry.get("author_short", "")
            year = entry.get("year", "")
            if textual:
                return f"{author} ({year})" if author else key
            return f"{author}, {year}" if author else key
        return key

    def _cite(self, arg: str, *, textual: bool = False) -> str:
        keys = [k.strip() for k in arg.split(",") if k.strip()]
        rendered = [self._cite_key(k, textual=textual) for k in keys]
        if textual:
            return html.escape("; ".join(rendered))
        return html.escape("[" + "; ".join(rendered) + "]")

    # -- math protection ------------------------------------------------------
    def _protect_math(self, s: str) -> tuple[str, list[dict]]:
        out: list[str] = []
        tokens: list[dict] = []
        i = 0
        while i < len(s):
            # escaped dollar?
            if s[i] == "$" and not (i > 0 and s[i - 1] == "\\"):
                if s.startswith("$$", i):
                    end = s.find("$$", i + 2)
                    if end != -1:
                        tokens.append({"display": True, "tex": s[i + 2:end]})
                        out.append(f"\x01MATH{len(tokens)-1}\x01")
                        i = end + 2
                        continue
                end = i + 1
                while end < len(s):
                    if s[end] == "$" and s[end - 1] != "\\":
                        break
                    end += 1
                if end < len(s):
                    tokens.append({"display": False, "tex": s[i + 1:end]})
                    out.append(f"\x01MATH{len(tokens)-1}\x01")
                    i = end + 1
                    continue
            if s.startswith("\\(", i):
                end = s.find("\\)", i + 2)
                if end != -1:
                    tokens.append({"display": False, "tex": s[i + 2:end]})
                    out.append(f"\x01MATH{len(tokens)-1}\x01")
                    i = end + 2
                    continue
            if s.startswith("\\[", i):
                end = s.find("\\]", i + 2)
                if end != -1:
                    tokens.append({"display": True, "tex": s[i + 2:end]})
                    out.append(f"\x01MATH{len(tokens)-1}\x01")
                    i = end + 2
                    continue
            out.append(s[i])
            i += 1
        return "".join(out), tokens

    def _restore_math(self, text: str, tokens: list[dict]) -> str:
        def repl(m: re.Match) -> str:
            idx = int(m.group(1))
            tok = tokens[idx]
            cls = "math-display" if tok["display"] else "math-inline"
            disp = "true" if tok["display"] else "false"
            return (
                f'<span class="{cls}" data-display="{disp}">'
                f'{html.escape(tok["tex"])}</span>'
            )
        return re.sub(r"\x01MATH(\d+)\x01", repl, text)

    # -- inline conversion ----------------------------------------------------
    def render_inline(self, raw: str, *, path: Path | None = None, line: int | None = None) -> str:
        s = raw
        protected, tokens = self._protect_math(s)
        out = self._convert_text(protected, path=path, line=line)
        return sanitize_web_fragment(self._restore_math(out, tokens))

    def _convert_text(self, s: str, *, path: Path | None = None, line: int | None = None) -> str:
        res: list[str] = []
        i = 0
        while i < len(s):
            ch = s[i]
            if ch in "{}":
                # Bare grouping braces are TeX scoping only; literal braces are escaped as \{ \}.
                i += 1; continue
            if ch != "\\":
                # TeX typography
                if s.startswith("---", i):
                    res.append("—"); i += 3; continue
                if s.startswith("--", i):
                    res.append("–"); i += 2; continue
                if s.startswith("``", i):
                    res.append("“"); i += 2; continue
                if s.startswith("''", i):
                    res.append("”"); i += 2; continue
                if ch == "~":
                    res.append("&nbsp;"); i += 1; continue
                res.append(html.escape(ch)); i += 1; continue

            # backslash commands
            if i + 1 >= len(s):
                res.append("\\"); i += 1; continue
            nxt = s[i + 1]
            # escaped special chars / spacing / line break
            if s.startswith("\\\\", i):
                res.append("<br>")
                i += 2
                # optional [..]
                j = _skip_ws(s, i)
                if j < len(s) and s[j] == "[":
                    close = s.find("]", j)
                    if close != -1:
                        i = close + 1
                continue
            if nxt in "%&_#${}":
                res.append(SIMPLE_MACROS.get("\\" + nxt, html.escape(nxt)))
                i += 2; continue
            if nxt in " ,;:!":
                res.append(SIMPLE_MACROS.get("\\" + nxt, " "))
                i += 2; continue
            # accents like \'e, \"o, \^o, \c{c}, \v{s}, \=a, \.z, \H{o}, \u{g}
            is_accent = nxt in "\"'`^~=." or (
                nxt in "cvuH" and i + 2 < len(s) and (s[i + 2] == "{" or s[i + 2].isspace())
            )
            if nxt in ACCENTS and is_accent:
                acc = nxt
                j = i + 2
                if j < len(s) and s[j] == "{":
                    grp, j2 = _read_braced(s, j, path or Path("<inline>"))
                    base = grp[0] if len(grp) == 1 else grp
                    j = j2
                elif j < len(s):
                    base = s[j]; j += 1
                else:
                    base = ""
                if base in ACCENTS[acc]:
                    res.append(ACCENTS[acc][base]); i = j; continue
                res.append(html.escape(base)); i = j; continue
            if not nxt.isalpha():
                # unknown one-char control sequence
                if nxt == "\\":
                    res.append("<br>"); i += 2; continue
                res.append(html.escape(nxt)); i += 2; continue

            # multi-letter command
            m = re.match(r"\\([A-Za-z@]+)\*?", s[i:])
            assert m
            cmd = m.group(1)
            i += len(m.group(0))
            j = _skip_ws(s, i)

            # zero-argument commands/macros
            if cmd in {"newline", "linebreak"}:
                res.append("<br>"); continue
            if cmd in {"quad", "qquad", "space", "hfill", "vfill", "allowbreak", "relax", "protect"}:
                res.append(SIMPLE_MACROS.get("\\" + cmd, " " if cmd in {"quad", "qquad"} else ""))
                if cmd == "allowbreak":
                    i = j  # TeX swallows whitespace after \allowbreak
                continue
            if cmd in {"ldots", "dots", "textbackslash", "textasciitilde", "textdegree", "LaTeX", "TeX", "S", "slash", "textendash", "textemdash"}:
                res.append(SIMPLE_MACROS.get("\\" + cmd, ""))
                continue
            if cmd in LAYOUT_COMMANDS:
                # consume arguments for layout commands
                if cmd in {"label", "index", "vspace", "hspace", "renewcommand", "setlength", "captionsetup", "fontsize", "setcounter", "addtocounter"}:
                    # consume up to 2 brace args
                    for _ in range(2 if cmd in {"renewcommand", "setlength", "fontsize", "setcounter", "addtocounter"} else 1):
                        jj = _skip_ws(s, i)
                        if jj < len(s) and s[jj] == "{":
                            _, i = _read_braced(s, jj, path or Path("<inline>"))
                    continue
                if cmd in {"toprule", "midrule", "bottomrule"}:
                    opt, i2 = _read_optional(s, i)
                    if opt is not None:
                        i = i2
                    continue
                if cmd == "cmidrule":
                    # consume (..) and {..}
                    mm = re.match(r"\s*(\([^)]*\))?(?:\[[^\]]*\])?\{[^}]*\}", s[i:])
                    if mm:
                        i += mm.end()
                    continue
                if cmd == "addlinespace":
                    mm = re.match(r"\s*(?:\[[^\]]*\])?", s[i:])
                    if mm:
                        i += mm.end()
                    continue
                continue

            # commands with arguments
            def maybe_opt() -> str | None:
                nonlocal i
                opt, i2 = _read_optional(s, i)
                if opt is not None:
                    i = i2
                return opt

            def arg() -> str:
                nonlocal i
                jj = _skip_ws(s, i)
                val, i2 = _read_braced(s, jj, path or Path("<inline>"))
                i = i2
                return val

            if cmd in {"emph", "textit"}:
                res.append("<em>" + self._convert_text(arg(), path=path, line=line) + "</em>")
            elif cmd == "textbf":
                res.append("<strong>" + self._convert_text(arg(), path=path, line=line) + "</strong>")
            elif cmd == "texttt":
                res.append("<code>" + self._convert_text(arg(), path=path, line=line) + "</code>")
            elif cmd == "textsc":
                res.append('<span class="smallcaps">' + self._convert_text(arg(), path=path, line=line) + "</span>")
            elif cmd == "underline":
                res.append("<u>" + self._convert_text(arg(), path=path, line=line) + "</u>")
            elif cmd in {"textsuperscript", "textsubscript"}:
                tag = "sup" if cmd == "textsuperscript" else "sub"
                res.append(f"<{tag}>" + self._convert_text(arg(), path=path, line=line) + f"</{tag}>")
            elif cmd in {"mbox", "text", "textrm", "textsf", "textnormal", "ensuremath", "makecell", "shortstack"}:
                if cmd == "makecell":
                    maybe_opt()
                res.append(self._convert_text(arg(), path=path, line=line))
            elif cmd in {"assumption", "guarantee", "ambiguity"}:
                cls = "assumption" if cmd == "assumption" else ("guarantee" if cmd == "guarantee" else "ambiguity")
                res.append(f'<span class="{cls}">' + self._convert_text(arg(), path=path, line=line) + "</span>")
            elif cmd == "textcolor":
                color = arg()
                content = arg()
                safe = re.sub(r"[^a-zA-Z0-9_-]", "", color)
                res.append(f'<span class="textcolor-{safe}">' + self._convert_text(content, path=path, line=line) + "</span>")
            elif cmd == "footnote":
                content = self._convert_text(arg(), path=path, line=line)
                res.append(f'<span class="footnote"> ({content})</span>')
            elif cmd in {"cite", "citep", "parencite", "citet", "textcite"}:
                maybe_opt()
                content = arg()
                res.append(self._cite(content, textual=cmd in {"citet", "textcite"}))
            elif cmd in {"ref", "autoref", "eqref", "pageref", "nameref"}:
                label = arg().strip()
                if cmd == "pageref":
                    res.append(html.escape(self._ref("ref", label)))
                else:
                    res.append(self._ref(cmd if cmd in {"eqref", "autoref"} else "ref", label))
            elif cmd in {"url", "nolinkurl"}:
                u = arg().strip()
                if cmd == "url":
                    res.append(f'<a href="{html.escape(u, quote=True)}">{html.escape(u)}</a>')
                else:
                    res.append(html.escape(u))
            elif cmd == "href":
                u = arg().strip()
                txt = arg()
                res.append(f'<a href="{html.escape(u, quote=True)}">{self._convert_text(txt, path=path, line=line)}</a>')
            elif cmd in {"multicolumn", "multirow"}:
                if cmd == "multirow":
                    # \multirow{n}{width}{text}
                    _n = arg(); _w = arg(); txt = arg()
                    res.append(self._convert_text(txt, path=path, line=line))
                else:
                    _n = arg(); _spec = arg(); txt = arg()
                    res.append(self._convert_text(txt, path=path, line=line))
            elif cmd in {"begin", "end"}:
                env = arg().strip()
                # inline wrapper environments are ignored; block envs should have been parsed
                continue
            elif cmd == "texorpdfstring":
                a = arg(); _b = arg()
                res.append(self._convert_text(a, path=path, line=line))
            elif cmd in {"textcircled", "raisebox"}:
                if cmd == "raisebox":
                    arg()
                res.append(self._convert_text(arg(), path=path, line=line))
            elif cmd in {"color", "colorbox", "hspace", "vspace"}:
                arg(); continue
            elif cmd == "caption":
                # should be handled by table parser; skip safely
                maybe_opt(); arg(); continue
            elif cmd == "input":
                continue
            else:
                # unknown semantic command: leave readable content if it has one group arg,
                # otherwise fail loudly to avoid silently dropping content.
                jj = _skip_ws(s, i)
                if jj < len(s) and s[jj] == "{":
                    content = arg()
                    res.append(self._convert_text(content, path=path, line=line))
                else:
                    if path is not None:
                        _fail(path, f"unsupported LaTeX command \\{cmd}", line)
                    res.append(html.escape(cmd))
        return "".join(res)

    def render_block_text(self, raw: str, *, path: Path | None = None, line: int | None = None) -> str:
        return self.render_inline(raw, path=path, line=line)


# ---------------------------------------------------------------------------
# Bibliography / macros
# ---------------------------------------------------------------------------


def _clean_latex_author(raw: str) -> str:
    s = raw
    # Common TeX accents in bibliography author fields
    def repl(m):
        acc, base = m.group(1), m.group(2)
        return ACCENTS.get(acc, {}).get(base, base)
    s = re.sub(r"\\[\"\'`^~=\.](?:\{\s*([A-Za-z])\s*\}|([A-Za-z]))",
               lambda m: (lambda base: ACCENTS.get(m.group(0)[1], {}).get(base, base))(m.group(1) or m.group(2)), s)
    s = re.sub(r"\\[Hvcu](?:\{\s*([A-Za-z])\s*\}|([A-Za-z]))",
               lambda m: (lambda base: ACCENTS.get(m.group(0)[1], {}).get(base, base))(m.group(1) or m.group(2)), s)
    s = s.replace("\\&", "&").replace("~", " ")
    s = re.sub(r"[{}\\]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_bibliography(path: Path) -> dict[str, dict]:
    text = read_required(path)
    entries: dict[str, dict] = {}
    i = 0
    while True:
        m = re.search(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text[i:])
        if not m:
            break
        entry_type = m.group(1).lower()
        key = m.group(2).strip()
        start = i + m.end()
        depth = 1
        j = start
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        body = text[start:j - 1]
        i = j
        if entry_type in {"comment", "string", "preamble"}:
            continue
        fields: dict[str, str] = {}
        for fm in re.finditer(r"(\w+)\s*=\s*", body):
            fname = fm.group(1).lower()
            pos = fm.end()
            if pos < len(body) and body[pos] == "{":
                try:
                    val, _ = _read_braced(body, pos, path)
                except ExtractionError:
                    continue
            elif pos < len(body) and body[pos] == '"':
                endq = body.find('"', pos + 1)
                val = body[pos + 1:endq]
            else:
                mm = re.match(r"[^,\n]+", body[pos:])
                val = mm.group(0).strip() if mm else ""
            fields[fname] = val.strip()
        author = fields.get("author", "")
        first = author.split(" and ")[0].strip() if author else ""
        first = _clean_latex_author(first)
        if "," in first:
            last = first.split(",", 1)[0].strip()
        else:
            last = first.split()[-1] if first.split() else ""
        last = last.strip()
        year = fields.get("year") or fields.get("date", "")[:4]
        entries[key] = {
            "key": key,
            "type": entry_type,
            "title": re.sub(r"[{}]", "", fields.get("title", "")),
            "author_short": last,
            "year": year,
        }
    return entries


def parse_macros(paths: list[Path]) -> dict[str, str]:
    macros: dict[str, str] = {}
    for path in paths:
        text = strip_comments(read_required(path))
        i = 0
        while True:
            m = re.search(r"\\(newcommand|renewcommand|providecommand|DeclareMathOperator)\b", text[i:])
            if not m:
                break
            cmd = m.group(1)
            pos = i + m.end()
            opt_star, pos = _read_optional(text, pos)
            j = _skip_ws(text, pos)
            if j >= len(text):
                break
            if text[j] == "{":
                name_raw, j = _read_braced(text, j, path)
                name = name_raw.strip()
            elif text[j] == "\\":
                mm = re.match(r"\\[A-Za-z@]+", text[j:])
                if not mm:
                    i = j + 1
                    continue
                name = mm.group(0)
                j += len(mm.group(0))
            else:
                i = j + 1
                continue
            nargs = "0"
            k = _skip_ws(text, j)
            if k < len(text) and text[k] == "[":
                close = text.find("]", k)
                if close != -1:
                    nargs = text[k + 1:close].strip()
                    j = close + 1
            if cmd == "DeclareMathOperator":
                j = _skip_ws(text, j)
                if j < len(text) and text[j] == "*":
                    j += 1
                body, j = _read_braced(text, j, path)
                macros[name] = f"\\operatorname{{{body}}}"
            else:
                j = _skip_ws(text, j)
                if j >= len(text) or text[j] != "{":
                    i = j + 1
                    continue
                body, j = _read_braced(text, j, path)
                if name.startswith("\\") and re.match(r"^\\[A-Za-z]+$", name):
                    if "\\@" not in body and "@" not in name:
                        macros[name] = body
            i = j
    for required in ("\\assumption", "\\guarantee", "\\ambiguity"):
        if required not in macros:
            raise ExtractionError(
                "Preamble macro extraction failed: expected custom macro "
                f"{required} was not found in {[str(p) for p in paths]}"
            )
    return macros


# ---------------------------------------------------------------------------
# Document block parser
# ---------------------------------------------------------------------------

def _resolve_input(name: str, path_roots: list[Path], *, referencing_file: Path) -> Path:
    rel = name.strip()
    if rel.startswith("./"):
        rel = rel[2:]
    candidates = []
    if rel.startswith("supplement/") or rel.startswith("pic/"):
        for root in path_roots:
            candidates.append(root / (rel if rel.endswith(".tex") else rel + ".tex"))
    elif rel.startswith("supplement"):
        pass
    else:
        # relative to current file's directory (e.g. S_navigation.tex from supplement/)
        candidates.append(referencing_file.parent / (rel if rel.endswith(".tex") else rel + ".tex"))
        for root in path_roots:
            candidates.append(root / (rel if rel.endswith(".tex") else rel + ".tex"))
    for cand in candidates:
        if cand.is_file():
            return cand
    raise ExtractionError(
        f"{referencing_file}: could not resolve \\input{{{name}}}; tried {[str(c) for c in candidates]}"
    )


def parse_document(
    path: Path,
    *,
    page: str,
    input_roots: list[Path],
    skip_envs: set[str] | None = None,
    skip_inputs: set[str] | None = None,
) -> list[dict]:
    skip_envs = set(skip_envs or set()) | {"figure", "figure*", "landscape", "table*", "longtable*"}
    skip_inputs = set(skip_inputs or set())
    raw = strip_comments(read_required(path))
    blocks, _ = _parse_document_fragment(
        raw, path=path, page=page, input_roots=input_roots,
        skip_envs=skip_envs, skip_inputs=skip_inputs,
    )
    return blocks


def _parse_document_fragment(
    text: str,
    *,
    path: Path,
    page: str,
    input_roots: list[Path],
    skip_envs: set[str],
    skip_inputs: set[str],
) -> tuple[list[dict], list[dict]]:
    blocks: list[dict] = []
    tables: list[dict] = []
    i = 0
    para_start = 0
    para_buf: list[str] = []
    last_heading: dict | None = None

    def flush_para() -> None:
        nonlocal para_buf, last_heading
        if para_buf:
            raw_para = re.sub(r"\s+", " ", "".join(para_buf)).strip()
            if raw_para.strip():
                blocks.append({
                    "type": "paragraph",
                    "raw": raw_para,
                    "path": str(path),
                    "line": _line_of(text, para_start),
                    "labels": [],
                })
            para_buf = []

    def at_line_start(pos: int) -> bool:
        return pos == 0 or text[pos - 1] == "\n"

    while i < len(text):
        ch = text[i]
        # blank line ends paragraph
        if ch == "\n":
            j = i + 1
            while j < len(text) and text[j] in " \t\r":
                j += 1
            if j < len(text) and text[j] == "\n":
                flush_para()
                i = j + 1
                while i < len(text) and text[i] in " \t\r\n":
                    i += 1
                continue
            para_buf.append("\n")
            i += 1
            continue

        # block commands need to occur at line start (allowing leading spaces)
        k = i
        while k < len(text) and text[k] in " \t":
            k += 1
        if at_line_start(k) and text.startswith("\\", k):
            cmd_pos = k

            # headings
            hm = re.match(r"\\(section|subsection|subsubsection|paragraph)\*?\s*", text[cmd_pos:])
            if hm:
                flush_para()
                level = hm.group(1)
                pos = cmd_pos + hm.end()
                title, pos = _read_braced(text, pos, path)
                # collect immediately following \label commands
                labels: list[str] = []
                while True:
                    jj = _skip_ws(text, pos)
                    lm = re.match(r"\\label\{([^}]+)\}", text[jj:])
                    if not lm:
                        break
                    labels.append(lm.group(1))
                    pos = jj + lm.end()
                # skip layout commands immediately after heading
                while True:
                    jj = _skip_ws(text, pos)
                    mm = re.match(r"\\(?:label\{[^}]+\}|noindent|FloatBarrier|phantomsection|clearpage|small|footnotesize|scriptsize|centering)\s*", text[jj:])
                    if not mm:
                        break
                    pos = jj + mm.end()
                block = {
                    "type": "heading",
                    "level": level,
                    "title_raw": title,
                    "labels": labels,
                    "path": str(path),
                    "line": _line_of(text, cmd_pos),
                }
                blocks.append(block)
                last_heading = block
                i = pos
                continue

            # standalone label: attach to last heading/block
            lm = re.match(r"\\label\{([^}]+)\}\s*", text[cmd_pos:])
            if lm:
                label = lm.group(1)
                if last_heading is not None:
                    last_heading.setdefault("labels", []).append(label)
                else:
                    blocks.append({"type": "label", "label": label, "path": str(path), "line": _line_of(text, cmd_pos)})
                i = cmd_pos + lm.end()
                continue

            # input
            im = re.match(r"\\input\{([^}]+)\}\s*", text[cmd_pos:])
            if im:
                flush_para()
                name = im.group(1).strip()
                stem = Path(name).name
                if stem not in skip_inputs and name not in skip_inputs:
                    child = _resolve_input(name, input_roots, referencing_file=path)
                    child_blocks, child_tables = _parse_document_fragment(
                        strip_comments(read_required(child)),
                        path=child, page=page, input_roots=input_roots,
                        skip_envs=skip_envs, skip_inputs=skip_inputs,
                    )
                    blocks.extend(child_blocks)
                    tables.extend(child_tables)
                i = cmd_pos + im.end()
                continue

            # environments
            bm = re.match(r"\\begin\{([^}]+)\}", text[cmd_pos:])
            if bm:
                env = bm.group(1)
                if env in skip_envs:
                    _, end_pos = _find_matching_env(text, cmd_pos, env, path)
                    i = end_pos
                    continue
                if env in {"table", "table*", "longtable", "longtable*"}:
                    flush_para()
                    content, end_pos = _find_matching_env(text, cmd_pos, env, path)
                    chunk = text[cmd_pos:end_pos]
                    parsed_tables = parse_tables_from_chunk(
                        chunk, path=path, page=page, line=_line_of(text, cmd_pos)
                    )
                    for tb in parsed_tables:
                        tables.append(tb)
                        blocks.append({
                            "type": "table",
                            "table_id": tb["id"],
                            "path": str(path),
                            "line": _line_of(text, cmd_pos),
                        })
                    i = end_pos
                    continue
                if env in {"equation", "equation*", "align", "align*", "gather", "gather*", "multline", "multline*", "displaymath"}:
                    flush_para()
                    content, end_pos = _find_matching_env(text, cmd_pos, env, path)
                    labels = re.findall(r"\\label\{([^}]+)\}", content)
                    tex = re.sub(r"\\label\{[^}]+\}", "", content).strip()
                    if env.startswith("align") or env.startswith("gather"):
                        tex = f"\\begin{{aligned}}{tex}\\end{{aligned}}"
                    blocks.append({
                        "type": "equation",
                        "raw": tex,
                        "env": env,
                        "labels": labels,
                        "path": str(path),
                        "line": _line_of(text, cmd_pos),
                    })
                    i = end_pos
                    continue
                if env in {"itemize", "enumerate", "description"}:
                    flush_para()
                    content, end_pos = _find_matching_env(text, cmd_pos, env, path)
                    # split on \item at top-level (ignoring nested envs is fine for our docs)
                    parts = re.split(r"\\item(?:\s*\[[^\]]*\])?", content)
                    items = [p.strip() for p in parts if p.strip()]
                    blocks.append({
                        "type": "list",
                        "ordered": env == "enumerate",
                        "items_raw": items,
                        "path": str(path),
                        "line": _line_of(text, cmd_pos),
                    })
                    i = end_pos
                    continue
                if env == "quote":
                    flush_para()
                    content, end_pos = _find_matching_env(text, cmd_pos, env, path)
                    qm = re.match(r"\s*(?:\\[A-Za-z]+\s*)*(SRCH-\d+)\s*\(([^)]+)\):\s*(.*)", content, re.S)
                    if qm:
                        query = qm.group(3).strip()
                        query = re.sub(r"\\small|\\ttfamily|\\raggedright", "", query).strip()
                        blocks.append({
                            "type": "query",
                            "code": qm.group(1),
                            "database": qm.group(2).strip(),
                            "query": query,
                            "path": str(path),
                            "line": _line_of(text, cmd_pos),
                        })
                    else:
                        blocks.append({
                            "type": "quote",
                            "raw": content.strip(),
                            "path": str(path),
                            "line": _line_of(text, cmd_pos),
                        })
                    i = end_pos
                    continue
                if env in {"center", "flushleft", "flushright", "small", "footnotesize", "scriptsize", "minipage"}:
                    # transparent wrapper: skip begin tag, continue parsing content, skip end tag later
                    # consume optional width arg for minipage
                    pos = cmd_pos + bm.end()
                    if env == "minipage":
                        _, pos = _read_braced(text, pos, path)
                    i = pos
                    continue
                # generic block env: skip safely if known layout, else parse inner
                if env in {"tabular", "tabular*", "tabularx", "thebibliography", "verbatim", "lstlisting"}:
                    _, end_pos = _find_matching_env(text, cmd_pos, env, path)
                    i = end_pos
                    continue
                # unknown environment: fail loudly
                _fail(path, f"unsupported LaTeX environment {env}", _line_of(text, cmd_pos))

            # end of a transparent wrapper
            em = re.match(r"\\end\{([^}]+)\}\s*", text[cmd_pos:])
            if em:
                flush_para()
                i = cmd_pos + em.end()
                continue

            # layout commands at top level
            layout_m = re.match(
                r"\\(?:clearpage|FloatBarrier|phantomsection|noindent|centering|sloppy|small|footnotesize|scriptsize|tiny|normalsize|"
                r"setlength\{[^}]+\}\{[^}]*\}|renewcommand\{[^}]+\}(?:\[[^\]]*\])?\{[^}]*\}|"
                r"captionsetup\{[^}]*\}|setcounter\{[^}]+\}\{[^}]+\}|"
                r"fontsize\{[^}]+\}\{[^}]+\}\s*\\selectfont|addlinespace(?:\[[^\]]*\])?|vspace\{[^}]*\}|hspace\{[^}]*\})\s*",
                text[cmd_pos:],
            )
            if layout_m:
                flush_para()
                i = cmd_pos + layout_m.end()
                continue

            # \\ in text (e.g. caption line before tabular) -> ignore at top-level
            if text.startswith("\\\\", cmd_pos):
                flush_para()
                i = cmd_pos + 2
                continue

        # normal text into paragraph buffer
        if not para_buf:
            para_start = i
        para_buf.append(ch)
        i += 1

    flush_para()
    return blocks, tables


# ---------------------------------------------------------------------------
# Methods / taxonomy extraction
# ---------------------------------------------------------------------------

def _clean_text_spacing(text: str) -> str:
    """Normalise production whitespace in plain text fragments."""
    t = re.sub(r"\s+", " ", text)
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    t = re.sub(r"(?<=[A-Za-z0-9])/\s+(?=[A-Za-z0-9])", "/", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    return t.strip()


def _plain_inline(raw: str, renderer: LatexRenderer) -> str:
    h = renderer.render_inline(raw)
    h = re.sub(r"<br\s*/?>", " ", h, flags=re.IGNORECASE)
    h = re.sub(r"<[^>]+>", "", h)
    h = html.unescape(h).replace("\xa0", " ")
    return _clean_text_spacing(h)


def _capitalize_first_plain(text: str) -> str:
    m = re.match(r"(\s*)([a-z])", text)
    if not m:
        return text
    return m.group(1) + m.group(2).upper() + text[m.end():]


def _clean_html_fragment(fragment: str) -> str:
    """Normalise spacing in text nodes of a rendered inline HTML fragment."""
    parts = re.split(r"(<[^>]+>)", fragment)
    for idx in range(0, len(parts), 2):
        part = parts[idx]
        if not part:
            continue
        if part.strip() == "":
            parts[idx] = " "
            continue
        core = re.sub(r"\s+", " ", part.strip())
        core = re.sub(r"\(\s+", "(", core)
        core = re.sub(r"\s+\)", ")", core)
        core = re.sub(r"(?<=[A-Za-z0-9])/\s+(?=[A-Za-z0-9])", "/", core)
        core = re.sub(r"\s+([,.;:!?])", r"\1", core)
        lead = " " if re.match(r"\s", part) and core[0] not in ",.;:!?)]" else ""
        trail = " " if re.search(r"\s$", part) and core[-1] not in "([/" else ""
        parts[idx] = lead + core + trail
    joined = "".join(parts)
    joined = re.sub(r"[ \t]{2,}", " ", joined)
    joined = re.sub(r"\s+([,.;:!?])(?=\s|<|$)", r"\1", joined)
    return joined.strip()


def _capitalize_first_html(fragment: str) -> str:
    return re.sub(
        r"^(\s*(?:<[^>]+>\s*)*)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        fragment,
    )


def _normalize_method_plain(text: str) -> str:
    t = text or ""
    # Drop parenthetical references into the main manuscript that have no web target.
    t = re.sub(r"\(\s*Equation \(main text\)\s*\)\s*", "", t)
    # CT support is conveyed by the dedicated CT column/tag.
    t = re.sub(r"\s*\bCT\.", "", t)
    t = _clean_text_spacing(t)
    return _capitalize_first_plain(t)


def _normalize_method_html(fragment: str) -> str:
    h = fragment or ""
    h = re.sub(
        r"\(\s*<span class=\"xref xref-external\"[^>]*>.*?</span>\s*\)\s*",
        "",
        h,
        flags=re.S,
    )
    h = re.sub(r"\s*\bCT\.", "", h)
    h = _clean_html_fragment(h)
    return _capitalize_first_html(h)


def _slug(text: str) -> str:
    import unicodedata
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    s = re.sub(r"[^A-Za-z0-9]+", "-", ascii_text).strip("-").lower()
    return s or "item"


def _strip_citations(raw: str) -> str:
    return re.sub(r"\\cite\{[^}]*\}", "", raw)


def _extract_cite_keys(raw: str) -> list[str]:
    keys: list[str] = []
    for m in re.finditer(r"\\cite\{([^}]*)\}", raw):
        keys.extend(k.strip() for k in m.group(1).split(",") if k.strip())
    return keys


def _parse_levels(text: str) -> list[str]:
    levels: set[int] = set()
    for m in re.finditer(r"L([123])(?:\s*--\s*L([123]))?", text):
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        for x in range(min(a, b), max(a, b) + 1):
            levels.add(x)
    return [f"L{i}" for i in sorted(levels)]


def _load_method_registry(path: Path) -> list[dict]:
    if not path.is_file():
        raise ExtractionError(f"Required method registry CSV is missing: {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _registry_lookup(reg: list[dict]) -> dict[str, dict]:
    out = {}
    for row in reg:
        out[row["method"].strip().lower()] = row
    return out


def _match_registry(name: str, reg_lookup: dict[str, dict]) -> dict | None:
    key = name.strip().lower()
    if key in reg_lookup:
        return reg_lookup[key]
    alias = METHOD_ALIASES.get(key)
    if alias and alias.lower() in reg_lookup:
        return reg_lookup[alias.lower()]
    # relaxed matching for "Favero et al." etc.
    for rname, row in reg_lookup.items():
        if key.startswith(rname) or rname.startswith(key):
            return row
    return None


def _parse_taxonomy_table(table: dict, renderer: LatexRenderer) -> dict:
    """Extract branch/subbranch rows and citation lists from the main taxonomy table."""
    header = table["header"]
    branches: dict[str, dict] = {}
    current_branch_code = None
    current_paradigm = None
    for row in table["body"]:
        if row["type"] == "group":
            txt = _plain_inline(row["text"], renderer)
            m = re.match(r"(I{1,3})\.", txt)
            if m:
                current_paradigm = m.group(1)
            continue
        cells = row["cells"]
        if len(cells) < 4:
            continue
        branch_raw, sub_raw, obj_raw, cites_raw = cells[:4]
        # detect paradigm heading text embedded in row (rare fallback)
        branch_plain = _plain_inline(branch_raw, renderer) if branch_raw.strip() else ""
        sub_plain = _plain_inline(sub_raw, renderer) if sub_raw.strip() else ""
        if branch_plain:
            bm = re.match(r"(I{1,3}\.[A-E])\s+(.*)", branch_plain)
            if bm:
                current_branch_code = bm.group(1)
                if current_branch_code not in branches:
                    branches[current_branch_code] = {
                        "code": current_branch_code,
                        "label": bm.group(2).strip(),
                        "paradigm": PARADIGMS.get(current_branch_code.split(".")[0], "Other"),
                        "subbranches": [],
                    }
        if current_branch_code is None:
            continue
        sm = re.match(r"(I{1,3}\.[A-E]\.\d+)\s+(.*)", sub_plain) if sub_plain else None
        if sm:
            sub_code = sm.group(1)
            sub_label = sm.group(2).strip()
            synthetic_sub = False
        elif sub_plain and sub_plain not in {"---", "--", "—"}:
            sub_code = f"{current_branch_code}.1"
            sub_label = sub_plain
            synthetic_sub = False
        else:
            # No sub-branch exists in the source taxonomy for this branch; keep
            # the row's citations/object under a marked placeholder only, never
            # as a rendered sub-family node.
            sub_code = f"{current_branch_code}.1"
            sub_label = BRANCH_LABELS.get(current_branch_code, current_branch_code)
            synthetic_sub = True
        cites = _extract_cite_keys(cites_raw)
        subs = branches[current_branch_code]["subbranches"]
        found = next((s for s in subs if s["code"] == sub_code), None)
        if not found:
            found = {
                "code": sub_code,
                "label": sub_label,
                "object": _plain_inline(obj_raw, renderer),
                "citations": [],
                "synthetic": synthetic_sub,
            }
            subs.append(found)
        for c in cites:
            if c not in found["citations"]:
                found["citations"].append(c)
    return {
        "branches": list(branches.values()),
        "paradigms": PARADIGMS,
        "raw_table_id": table["id"],
    }


def _iter_assumption_rows(table: dict):
    for row in table["body"]:
        if row["type"] != "row":
            continue
        cells = row["cells"]
        if len(cells) < 4:
            continue
        if not cells[0].strip():
            continue
        yield cells


def extract_methods(
    *,
    tables_by_label: dict[str, dict],
    renderer: LatexRenderer,
    bib: dict[str, dict],
    registry: list[dict],
    taxonomy: dict,
    validation_gate: dict,
    placements_tables: list[dict],
) -> list[dict]:
    methods: dict[str, dict] = {}
    cite_to_method: dict[str, list[str]] = {}
    reg_lookup = _registry_lookup(registry)

    for label, branch in ASSUMPTION_TABLE_BRANCH.items():
        table = tables_by_label.get(label)
        if not table:
            raise ExtractionError(f"Assumption table {label} was not extracted")
        table_num = table.get("number") or "S?"
        for cells in _iter_assumption_rows(table):
            method_raw, assumptions_raw, guarantee_raw, ambiguity_raw = cells[:4]
            name = _plain_inline(_strip_citations(method_raw), renderer)
            if not name:
                continue
            # normalise display name
            name = name.strip()
            key = name.lower()
            for disp, reg_name in METHOD_ALIASES.items():
                if key == disp:
                    # keep display name for reviewed methods, but map registry later
                    break
            entry = methods.get(name)
            if entry is None:
                entry = {
                    "id": _slug(name),
                    "name": name,
                    "paradigm": PARADIGMS.get(branch.split(".")[0], ""),
                    "branch": branch,
                    "branch_label": BRANCH_LABELS.get(branch, branch),
                    "subbranch": None,
                    "subbranch_label": None,
                    "object_returned": None,
                    "assumptions": _plain_inline(assumptions_raw, renderer),
                    "guarantee": _plain_inline(guarantee_raw, renderer),
                    "ambiguity": _plain_inline(ambiguity_raw, renderer),
                    "assumptions_raw": assumptions_raw,
                    "guarantee_raw": guarantee_raw,
                    "ambiguity_raw": ambiguity_raw,
                    "assumptions_html": renderer.render_inline(assumptions_raw),
                    "guarantee_html": renderer.render_inline(guarantee_raw),
                    "ambiguity_html": renderer.render_inline(ambiguity_raw),
                    "assumption_table_label": label,
                    "assumption_table_number": table_num,
                    "citations": _extract_cite_keys(method_raw) + _extract_cite_keys(assumptions_raw),
                    "ct": bool(re.search(r"\bCT\b", assumptions_raw + " " + guarantee_raw + " " + ambiguity_raw)),
                    "pearl_levels": _parse_levels(guarantee_raw + " " + assumptions_raw + " " + ambiguity_raw),
                    "placements": [],
                    "registry": None,
                    "in_benchmark": not branch.startswith("III."),
                    "notes": ("Representative work in the Adjacent Branches; not instantiated as a benchmark cell."
                              if branch.startswith("III.") else ""),
                }
                methods[name] = entry
            for cite in _extract_cite_keys(method_raw):
                cite_to_method.setdefault(cite, []).append(name)

    # Resolve subbranch from the main taxonomy table citation lists. A branch
    # left undivided in the source taxonomy has no sub-family node: its methods
    # attach directly to the branch.
    for branch in taxonomy["branches"]:
        for sub in branch["subbranches"]:
            if sub.get("synthetic"):
                continue
            for cite in sub["citations"]:
                for name in cite_to_method.get(cite, []):
                    m = methods.get(name)
                    if m and m["branch"] == branch["code"] and not m.get("subbranch"):
                        m["subbranch"] = sub["code"]
                        m["subbranch_label"] = sub["label"]
                        m["object_returned"] = m["object_returned"] or sub.get("object")
    branch_subs: dict[str, list[dict]] = {}
    for branch in taxonomy["branches"]:
        branch_subs[branch["code"]] = branch["subbranches"]
    # Undivided branches still carry the row's object description under a
    # synthetic placeholder; copy it to their methods without creating a level.
    for branch in taxonomy["branches"]:
        synth = next((sub for sub in branch["subbranches"] if sub.get("synthetic")), None)
        if synth:
            for m in methods.values():
                if m["branch"] == branch["code"] and not m.get("object_returned"):
                    m["object_returned"] = synth.get("object")
    for m in methods.values():
        if m.get("subbranch"):
            continue
        subs = [sub for sub in branch_subs.get(m["branch"], []) if not sub.get("synthetic")]
        if subs:
            m["subbranch"] = subs[0]["code"]
            m["subbranch_label"] = subs[0]["label"]
            m["object_returned"] = m["object_returned"] or subs[0].get("object")
        else:
            m["subbranch"] = None
            m["subbranch_label"] = None

    # Attach registry metadata, matching by method name/aliases.
    for m in methods.values():
        row = _match_registry(m["name"], reg_lookup)
        if row:
            m["registry"] = dict(row)
            m["registry_name"] = row["method"]
            m["cells"] = [c.strip() for c in row.get("cells", "").split(",") if c.strip()]
            m["provenance"] = {
                "declared": row.get("declared_provenance", ""),
                "implementation": row.get("implementation_provenance", ""),
            }
            m["role"] = row.get("role", "")
            m["interface"] = row.get("interface", "")
            m["native_metrics"] = row.get("native_metrics", "")
            m["source"] = row.get("source", "")
            m["available"] = row.get("available", "True").lower() == "true"
            m["notes"] = row.get("notes", "")
            if row.get("ambiguity_class") and (not m["ambiguity"] or m["ambiguity"] == "—"):
                m["ambiguity"] = row["ambiguity_class"]

    # Also add registry methods not present in assumption tables (e.g., observational controls).
    for row in registry:
        name = row["method"].strip()
        if _match_registry(name, {m["name"].lower(): m for m in methods.values()}):
            continue
        # find an existing method matched by this registry row
        found = None
        for m in methods.values():
            if m.get("registry_name") == name:
                found = m
                break
        if found:
            continue
        fam = row.get("family", "")
        if fam == "observational":
            # Observational forecast controls are benchmark baselines, not part
            # of the object-returned taxonomy.
            continue
        # Add any non-observational registry-only method under its review branch.
        cells = [c.strip() for c in row.get("cells", "").split(",") if c.strip()]
        paradigm = "Causal Representation Learning" if fam == "crl" else "Counterfactual & Treatment-Effect Estimation"
        branch = "I.E" if fam == "crl" else "II.D"
        branch_label = BRANCH_LABELS[branch]
        subbranch = None
        subbranch_label = None
        entry = {
            "id": _slug(name),
            "name": name,
            "paradigm": paradigm,
            "branch": branch,
            "branch_label": branch_label,
            "subbranch": subbranch,
            "subbranch_label": subbranch_label,
            "object_returned": "",
            "assumptions": "No separate assumptions table; see protocol register and registry notes.",
            "guarantee": "",
            "ambiguity": row.get("ambiguity_class", ""),
            "assumptions_html": "No separate assumptions table; see protocol register and registry notes.",
            "guarantee_html": "",
            "ambiguity_html": html.escape(row.get("ambiguity_class", "")),
            "assumptions_raw": "",
            "guarantee_raw": "",
            "ambiguity_raw": "",
            "assumption_table_label": None,
            "assumption_table_number": None,
            "citations": [],
            "ct": False,
            "pearl_levels": [],
            "placements": [],
            "registry": dict(row),
            "registry_name": name,
            "cells": cells,
            "provenance": {
                "declared": row.get("declared_provenance", ""),
                "implementation": row.get("implementation_provenance", ""),
            },
            "role": row.get("role", ""),
            "interface": row.get("interface", ""),
            "native_metrics": row.get("native_metrics", ""),
            "source": row.get("source", ""),
            "available": row.get("available", "True").lower() == "true",
            "notes": row.get("notes", ""),
            "in_benchmark": True,
        }
        methods[name] = entry

    # Add the Adjacent Branches members listed in the object-returned taxonomy
    # table. They are review-only taxonomy representatives (no assumption-table
    # row and no benchmark protocol cell) and populate III.A--III.C directly.
    def _unique_id(base: str) -> str:
        candidate = base
        n = 2
        existing = {m["id"] for m in methods.values()}
        while candidate in existing:
            candidate = f"{base}-{n}"
            n += 1
        return candidate

    def _add_adjacent_method(name: str, branch_code: str, object_text: str, cite_key: str | None = None) -> None:
        if not name or name in methods:
            return
        branch_meta = next((b for b in taxonomy["branches"] if b["code"] == branch_code), None)
        if not branch_meta:
            branch_meta = {"label": BRANCH_LABELS.get(branch_code, branch_code)}
        assumption_note = (
            "Representative work in the Adjacent Branches; no extended-assumptions table "
            "or benchmark protocol cell is defined for this branch."
        )
        methods[name] = {
            "id": _unique_id(_slug(name)),
            "name": name,
            "paradigm": PARADIGMS.get(branch_code.split(".")[0], "Adjacent Branches"),
            "branch": branch_code,
            "branch_label": BRANCH_LABELS.get(branch_code, branch_meta.get("label", branch_code)),
            "subbranch": None,
            "subbranch_label": None,
            "object_returned": object_text,
            "assumptions": assumption_note,
            "guarantee": "",
            "ambiguity": "",
            "assumptions_raw": "",
            "guarantee_raw": "",
            "ambiguity_raw": "",
            "assumptions_html": html.escape(assumption_note),
            "guarantee_html": "",
            "ambiguity_html": "",
            "assumption_table_label": None,
            "assumption_table_number": None,
            "citations": [cite_key] if cite_key else [],
            "ct": False,
            "pearl_levels": [],
            "placements": [],
            "registry": None,
            "in_benchmark": False,
            "notes": "Representative work in the Adjacent Branches; not instantiated as a benchmark cell.",
        }

    for branch in taxonomy["branches"]:
        if branch["code"].split(".")[0] != "III":
            continue
        branch_cites: list[str] = []
        for sub in branch["subbranches"]:
            for cite in sub.get("citations", []):
                if cite not in branch_cites:
                    branch_cites.append(cite)
        obj = next((sub.get("object") for sub in branch["subbranches"] if sub.get("object")), "")
        for cite in branch_cites:
            display = ADJACENT_METHOD_NAMES.get(cite)
            if not display:
                b = bib.get(cite) or {}
                author = b.get("author_short") or b.get("key") or cite
                year = b.get("year") or "n.d."
                display = f"{author} ({year})"
            _add_adjacent_method(display, branch["code"], obj, cite_key=cite)
    for extra in ADJACENT_EXTRA_METHODS:
        _add_adjacent_method(extra["name"], extra["branch"], extra["object"], cite_key=None)

    for m in methods.values():
        m.setdefault("in_benchmark", True)

    # Attach placements (S4/S5 non-obvious placement tables).
    for table in placements_tables:
        for row in table["body"]:
            if row["type"] != "row":
                continue
            cells = row["cells"]
            if len(cells) < 5:
                continue
            paradigm, method_cell, home, alternative, reason = cells[:5]
            mname = _plain_inline(_strip_citations(method_cell), renderer)
            mname = PLACEMENT_ALIASES.get(mname.lower(), mname)
            # match to existing method by cleaned name prefix
            target = None
            for m in methods.values():
                if m["name"].lower() == mname.lower() or mname.lower().startswith(m["name"].lower()) or m["name"].lower() in mname.lower():
                    target = m
                    break
            if target is None:
                # create a lightweight method entry for placement-only reviewed works
                key = mname or _plain_inline(method_cell, renderer)
                target = methods.get(key)
                if target is None:
                    target = {
                        "id": _slug(key),
                        "name": key,
                        "paradigm": "Causal Representation Learning" if _plain_inline(paradigm, renderer).upper().startswith("CRL") else "Counterfactual & Treatment-Effect Estimation",
                        "branch": "",
                        "branch_label": "",
                        "subbranch": None,
                        "subbranch_label": "",
                        "object_returned": "",
                        "assumptions": "See S2 non-obvious placement notes and S3 assumptions tables.",
                        "guarantee": "",
                        "ambiguity": "",
                        "assumptions_raw": "",
                        "guarantee_raw": "",
                        "ambiguity_raw": "",
                        "assumptions_html": "See S2 non-obvious placement notes and S3 assumptions tables.",
                        "guarantee_html": "",
                        "ambiguity_html": "",
                        "assumption_table_label": None,
                        "assumption_table_number": None,
                        "citations": _extract_cite_keys(method_cell),
                        "ct": False,
                        "pearl_levels": [],
                        "placements": [],
                        "registry": None,
                        "placement_only": True,
                    }
                    methods[key] = target
            target["placements"].append({
                "paradigm": _plain_inline(paradigm, renderer),
                "home": _plain_inline(home, renderer),
                "alternative": _plain_inline(alternative, renderer),
                "reason": _plain_inline(reason, renderer),
                "reason_html": renderer.render_inline(reason),
                "home_html": renderer.render_inline(home),
                "alternative_html": renderer.render_inline(alternative),
                "table_label": table.get("id"),
                "table_number": table.get("number"),
                "anchor": f"method-{target['id']}",
            })

    # Normalise display text (spacing, CT flag, external placeholders, casing).
    for m in methods.values():
        for field in ("assumptions", "guarantee", "ambiguity"):
            m[field] = _normalize_method_plain(m.get(field, ""))
            m[field + "_html"] = _normalize_method_html(m.get(field + "_html", ""))
        if m.get("notes"):
            m["notes"] = _capitalize_first_plain(_clean_text_spacing(m["notes"]))
        if m.get("object_returned"):
            m["object_returned"] = _capitalize_first_plain(_clean_text_spacing(m["object_returned"]))
        if m.get("name"):
            m["name"] = _capitalize_first_plain(_clean_text_spacing(m["name"]))
            if m["name"] == 'K"ugelgen non-param.':
                m["name"] = "Kügelgen non-param."

    # assumptions tags + validation gate status
    stage1_passed = bool(validation_gate.get("stage1_passed"))
    stage1_failures = validation_gate.get("stage1_failures", [])
    stage2_status = validation_gate.get("stage2_status", "")
    stage2_count = len(validation_gate.get("stage2", []))
    for m in methods.values():
        combined = " ".join([m.get("assumptions", ""), m.get("guarantee", ""), m.get("ambiguity", "")])
        tags = []
        for tag, pat in ASSUMPTION_TAG_PATTERNS.items():
            if re.search(pat, combined, re.IGNORECASE):
                tags.append(tag)
        m["assumption_tags"] = tags
        # method-specific gate rows when available (match base names)
        gate_name_variants = {m["name"], m.get("registry_name") or "", (m.get("registry_name") or "") + "Official"}
        s1_rows = [r for r in validation_gate.get("stage1", []) if r.get("method") in gate_name_variants]
        s2_rows = [r for r in validation_gate.get("stage2", []) if r.get("method") in gate_name_variants]
        m["validation_gate"] = {
            "overall_stage1_passed": stage1_passed,
            "overall_stage1_checks": len(validation_gate.get("stage1", [])),
            "overall_stage1_failures": len(stage1_failures),
            "overall_stage2_status": stage2_status,
            "overall_stage2_records": stage2_count,
            "method_stage1_checks": len(s1_rows),
            "method_stage1_passed": all(bool(r.get("passed")) for r in s1_rows) if s1_rows else None,
            "method_stage2_records": len(s2_rows),
            "validation_gate_artifact": "archive/outputs/validation_gate.json",
        }
        # links
        results_name = m.get("registry_name") or m["name"]
        m["links"] = {
            "results": f"results.html?method={html.escape(results_name, quote=True)}",
            "s2": ("s2.html#method-" + html.escape(m["id"])) if m.get("placements") else "s2.html",
            "s3": ("s3.html#method-" + html.escape(m["id"])) if m.get("assumption_table_label") else "s3.html",
        }
    # deterministic ordering: paradigm, branch order, subbranch, name
    paradigm_order = {label: i for i, label in enumerate(PARADIGMS.values())}

    def sort_key(m: dict):
        br = m.get("branch", "")
        bi = BRANCH_ORDER.index(br) if br in BRANCH_ORDER else 99
        return (paradigm_order.get(m.get("paradigm", ""), 99), bi, m.get("subbranch") or "", m["name"].lower())
    ordered = sorted(methods.values(), key=sort_key)
    return ordered


# ---------------------------------------------------------------------------
# Division questions (S2 taxonomy construction)
# ---------------------------------------------------------------------------

def extract_division_questions(raw_docs: dict[str, list[dict]], tables_by_id: dict[str, dict], renderer: "LatexRenderer") -> dict[str, Any]:
    """Extract the single question that generates each division of the taxonomy.

    Top-level and paradigm questions are stated in the construction-principle
    paragraphs of S2; branch refinement questions are the second column of the
    sub-branch retention audit (Table S3 / tab:taxonomy_audit).
    """
    s2_paragraphs = [b.get("raw", "") for b in raw_docs.get("s2", []) if b.get("type") == "paragraph"]
    s2_text = "\n\n".join(s2_paragraphs)

    top_m = re.search(r"At the top level,\s+the question is\s+(.+?)\.\s+Its answers", s2_text, flags=re.S)
    if not top_m:
        raise ExtractionError(
            "S2 taxonomy audit: could not locate the top-level division question "
            "(expected 'At the top level, the question is ... Its answers ...')"
        )
    top_phrase = _plain_inline(top_m.group(1), renderer)
    if top_phrase.startswith("the object "):
        top_question = "What is " + top_phrase + "?"
    else:
        top_question = top_phrase.rstrip("?") + "?"

    paradigm_patterns = {
        "I": r"Causal Representation Learning asks\s+\\emph\{([^}]+)\}",
        "II": r"Counterfactual \\& Treatment-Effect Estimation asks\s+\\emph\{([^}]+)\}",
        "III": r"The Adjacent Branches ask\s+\\emph\{([^}]+)\}",
    }
    paradigm_questions: dict[str, str] = {}
    for code, pat in paradigm_patterns.items():
        pm = re.search(pat, s2_text, flags=re.S)
        if not pm:
            raise ExtractionError(
                f"S2 taxonomy audit: could not locate the paradigm question for {code} "
                f"(pattern {pat!r})"
            )
        q = _plain_inline(pm.group(1), renderer)
        q = q[:1].upper() + q[1:]
        if not q.endswith("?"):
            q += "?"
        paradigm_questions[code] = q
    audit = tables_by_id.get("tab:taxonomy_audit")
    if not audit:
        raise ExtractionError(
            "S2 taxonomy audit: expected Table S3 (tab:taxonomy_audit) with the refinement questions"
        )
    branch_questions: dict[str, str] = {}
    for row in audit.get("body", []):
        if row.get("type") == "group":
            continue
        cells = row.get("cells", [])
        if len(cells) < 2:
            continue
        first = _plain_inline(_strip_citations(cells[0]), renderer)
        bm = re.match(r"^((?:I|II|III)\.[A-Z])(?:\s|$)", first)
        if not bm:
            continue
        q = _plain_inline(_strip_citations(cells[1]), renderer)
        if not q:
            continue
        if not q.endswith("?"):
            q += "?"
        branch_questions[bm.group(1)] = q

    required = {"I.A", "I.B", "I.C", "I.D", "I.E", "II.A", "II.B", "II.C", "II.D"}
    missing = sorted(required - set(branch_questions))
    if missing:
        raise ExtractionError(
            "S2 taxonomy audit table: missing refinement question(s) for branches " + ", ".join(missing)
        )

    return {
        "top": top_question,
        "paradigms": paradigm_questions,
        "branches": branch_questions,
    }


def extract_results_figures(
    s6_web_path: Path,
    renderer: LatexRenderer,
    supplement_figures: dict[str, str],
    assets_dir: Path,
) -> dict[str, Any]:
    """Parse the S6 web figure environments and map them to local PNG assets."""
    text = strip_comments(read_required(s6_web_path))
    groups: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for match in re.finditer(r"\\begin\{figure\}(?:\[[^\]]*\])?(.*?)\\end\{figure\}", text, flags=re.S):
        block = match.group(1)
        line = _line_of(text, match.start())
        caption_raw, _ = _find_caption(block, s6_web_path, line)
        label_m = re.search(r"\\label\{(fig:[^}]+)\}", block)
        image_m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", block)
        if not image_m:
            raise ExtractionError(f"{s6_web_path}:{line}: figure has no \\includegraphics")
        pdf_path = Path(image_m.group(1).strip())
        png_name = pdf_path.stem + ".png"
        asset_file = assets_dir / "figures" / png_name
        if not asset_file.is_file():
            raise ExtractionError(f"Missing rendered figure asset: {asset_file}")
        caption_html = renderer.render_inline(caption_raw, path=s6_web_path, line=line)
        alt_text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", caption_html))).strip()
        page = {
            "image": f"assets/figures/{png_name}",
            "caption_html": caption_html,
            "alt": alt_text[:240],
        }
        if label_m:
            label = label_m.group(1)
            if label in supplement_figures:
                number = supplement_figures[label]
            else:
                number = label
            anchor = "fig-" + label.split(":", 1)[-1].replace("_", "-")
            current = {
                "label": label,
                "anchor": anchor,
                "number": number,
                "caption_html": caption_html,
                "pages": [],
            }
            groups.append(current)
        if current is None:
            raise ExtractionError(f"{s6_web_path}:{line}: figure continuation before any labelled figure")
        current["pages"].append(page)

    expected = set(supplement_figures)
    found = {g["label"] for g in groups}
    if expected and found != expected:
        raise ExtractionError(
            f"{s6_web_path}: S6 figure labels mismatch; missing {sorted(expected - found)}, "
            f"unexpected {sorted(found - expected)}"
        )
    return {
        "figures": groups,
        "total": len(groups),
        "pages": sum(len(g["pages"]) for g in groups),
    }


# ---------------------------------------------------------------------------
# Main extraction entry point
# ---------------------------------------------------------------------------

def extract_all(paths: dict[str, Any]) -> dict[str, Any]:
    """Extract all website content from configured source paths."""
    supp_root: Path = paths["supp_tex_root"]
    archive_dir: Path = paths["archive_dir"]

    # Bibliography and preamble macros
    bib = parse_bibliography(paths["bibliography"])
    macros = parse_macros(paths["preamble_paths"])

    # Documents: S1..S6 (inputs resolved from legacy supplement root and latex root)
    input_roots = [supp_root, paths["latex_dir"]]
    doc_files: dict[str, Path] = paths["section_files"]
    skip_by_page = {
        "s6": {"S_navigation"} if False else set(),
    }
    # We parse S6 but skip the huge static paired-contrasts table; the explorer renders it.
    skip_inputs_s6 = {"paired_contrasts"}

    raw_docs: dict[str, list[dict]] = {}
    all_tables: list[dict] = []
    all_tables_by_id: dict[str, dict] = {}
    table_page_by_label: dict[str, str] = {}

    for page_key, path in doc_files.items():
        blocks, page_tables = _parse_document_fragment(
            strip_comments(read_required(path)), path=path, page=page_key,
            input_roots=input_roots,
            skip_envs={"figure", "figure*", "landscape", "table*", "longtable*"},
            skip_inputs=skip_inputs_s6 if page_key == "s6" else set(),
        )
        raw_docs[page_key] = blocks
        for tb in page_tables:
            all_tables.append(tb)
            all_tables_by_id[tb["id"]] = tb
            for lb in tb.get("labels", []):
                table_page_by_label[lb] = tb["page"]

    # Fail loudly if an equation environment was not captured as a block.
    for page_key, path in doc_files.items():
        raw_text = strip_comments(read_required(path))
        expected_eqs = len(re.findall(r"\\begin\{(?:equation|align|gather|multline|displaymath)\*?\}", raw_text))
        parsed_eqs = sum(1 for b in raw_docs.get(page_key, []) if b.get("type") == "equation")
        if expected_eqs != parsed_eqs:
            raise ExtractionError(
                f"{path}: found {expected_eqs} equation environment(s) in source but parsed {parsed_eqs}; "
                "check equation/align environments before rebuilding the site"
            )

    # Main taxonomy classification table (shared with main text; kept in latex/pic/taxonomy/table.tex)
    tax_table_path = paths["taxonomy_table_tex"]
    tax_chunk = strip_comments(read_required(tax_table_path))
    tax_tables = parse_tables_from_chunk(tax_chunk, path=tax_table_path, page="taxonomy", line=1)
    if len(tax_tables) != 1:
        raise ExtractionError(f"{tax_table_path}: expected one taxonomy table, found {len(tax_tables)}")
    taxonomy_table = tax_tables[0]
    taxonomy_table["id"] = "tab:full_classification"
    all_tables_by_id["tab:full_classification"] = taxonomy_table
    all_tables.append(taxonomy_table)
    for lb in taxonomy_table.get("labels", []):
        table_page_by_label[lb] = "taxonomy"

    # Complete per-suite tables (web-only in S6; archived LaTeX provides captions).
    per_suite_tex = Path(paths.get("per_suite_tables_tex") or (archive_dir / "tables" / "per_suite_results.tex"))
    ps_chunk = strip_comments(read_required(per_suite_tex))
    _ps_blocks, ps_tables = _parse_document_fragment(
        ps_chunk, path=per_suite_tex, page="ps", input_roots=input_roots,
        skip_envs={"figure", "figure*", "landscape", "table*", "longtable*"},
        skip_inputs=set(),
    )
    expected_archive_ps_labels = {
        spec[1] for spec in PER_SUITE_SPECS if spec[1] not in PS_SYNTHETIC_CAPTIONS
    }
    if len(ps_tables) != len(expected_archive_ps_labels):
        raise ExtractionError(
            f"{per_suite_tex}: expected {len(expected_archive_ps_labels)} per-suite tables, found {len(ps_tables)}"
        )
    archive_ps_by_label: dict[str, dict] = {}
    for tb in ps_tables:
        labels = tb.get("labels", [])
        if len(labels) != 1 or not labels[0].startswith("tab:ps_"):
            raise ExtractionError(f"{per_suite_tex}: per-suite table has unexpected labels {labels!r}")
        tb["id"] = labels[0]
        archive_ps_by_label[labels[0]] = tb
    if set(archive_ps_by_label) != expected_archive_ps_labels:
        raise ExtractionError(
            f"{per_suite_tex}: per-suite labels mismatch; missing "
            f"{sorted(expected_archive_ps_labels - set(archive_ps_by_label))}, "
            f"unexpected {sorted(set(archive_ps_by_label) - expected_archive_ps_labels)}"
        )

    # Validate table labels/order and assign page contexts for label registry
    seen_labels = set()
    for tb in all_tables:
        for lb in tb.get("labels", []):
            seen_labels.add(lb)
    missing_expected = [lb for lb in TABLE_ORDER if lb not in seen_labels and lb != "tab:cell_paired_contrasts"]
    # tab:cell_paired_contrasts is skipped from static parsing, but still has an interactive target
    if missing_expected:
        raise ExtractionError(
            "Expected supplementary tables were not found while parsing LaTeX sources: "
            + ", ".join(missing_expected)
        )
    unknown_table_labels = []
    for tb in all_tables:
        labels = tb.get("labels", [])
        if any(lb in TABLE_NUMBERS for lb in labels) or tb.get("id") == "tab:full_classification":
            continue
        if not labels and ":unnumbered:" in str(tb.get("id", "")):
            continue
        unknown_table_labels.extend(labels or [tb.get("id", "<unnamed>")])
    if unknown_table_labels:
        raise ExtractionError(
            "Unrecognized table labels in LaTeX sources (update TABLE_ORDER in extract_site_data.py): "
            + ", ".join(sorted(set(unknown_table_labels)))
        )

    # Label registry for cross-references (tables, headings, equations).
    label_map: dict[str, dict] = {}

    def add_label(label: str, *, text: str, autoref_text: str, url: str, kind: str) -> None:
        if label in label_map and label != "tab:full_classification":
            return
        label_map[label] = {
            "label": label,
            "text": text,
            "autoref_text": autoref_text,
            "url": url,
            "kind": kind,
        }

    for tb in all_tables:
        page = tb["page"]
        anchor = "tbl-" + _slug(tb["id"].replace(":", "-"))
        num = tb.get("number")
        text = num or ("Main table" if tb["id"] == "tab:full_classification" else "Table")
        auto = f"Table {text}" if num else "Table"
        for lb in tb.get("labels", []):
            add_label(lb, text=text, autoref_text=auto, url=f"{page}.html#{anchor}", kind="table")
    for spec in PER_SUITE_SPECS:
        label = spec[1]
        anchor = "ps-" + label.removeprefix("tab:ps_").replace("_", "-")
        add_label(label, text="per-suite table",
                  autoref_text=PS_AUTOREF_TEXT.get(label, "the per-suite table"),
                  url=f"results.html#{anchor}", kind="table")
    add_label("tab:cell_paired_contrasts", text=TABLE_NUMBERS["tab:cell_paired_contrasts"],
              autoref_text=f"Table {TABLE_NUMBERS['tab:cell_paired_contrasts']}",
              url="results.html#contrasts", kind="table")

    # headings labels across docs
    for page_key, blocks in raw_docs.items():
        for blk in blocks:
            if blk.get("type") == "heading":
                for lb in blk.get("labels", []):
                    anchor = "sec-" + _slug(lb.replace(":", "-"))
                    prefix = lb.split(":", 1)[0]
                    if prefix == "app":
                        auto = "Supplementary Section"
                    elif prefix == "sec":
                        auto = "Section"
                    else:
                        auto = "Section"
                    add_label(lb, text=blk.get("title_raw", "Section"), autoref_text=auto,
                              url=f"{page_key}.html#{anchor}", kind="section")
                    blk["anchor"] = anchor
            elif blk.get("type") == "label":
                lb = blk["label"]
                add_label(lb, text="Section", autoref_text="Section",
                          url=f"{page_key}.html#sec-{_slug(lb.replace(':','-'))}", kind="section")

    # equations in S4 (and any other docs), numbered globally in page order
    eq_no = 0
    for page_key in ["s1", "s2", "s3", "s4", "s5", "s6"]:
        for blk in raw_docs.get(page_key, []):
            if blk.get("type") == "equation":
                eq_no += 1
                num = f"S{eq_no}"
                blk["number"] = num
                blk["anchor"] = "eq-" + _slug(num)
                for lb in blk.get("labels", []):
                    add_label(lb, text=num, autoref_text=f"Equation ({num})",
                              url=f"{page_key}.html#{blk['anchor']}", kind="equation")

    ref_numbers_path = paths.get("reference_numbers")
    main_ref_numbers: dict[str, str] = {}
    supplement_figures: dict[str, str] = {}
    if ref_numbers_path:
        ref_path = Path(ref_numbers_path)
        if not ref_path.is_file():
            raise ExtractionError(f"Reference-number map is missing: {ref_path}")
        try:
            ref_numbers = json.loads(ref_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ExtractionError(f"Could not parse reference-number map {ref_path}: {exc}") from exc
        main_ref_numbers = ref_numbers.get("main", {})
        supplement_figures = ref_numbers.get("supplement_figures", {})
    renderer = LatexRenderer(label_map=label_map, bib=bib, macros=macros,
                             main_ref_numbers=main_ref_numbers,
                             supplement_figures=supplement_figures)
    results_figures = extract_results_figures(
        Path(doc_files["s6"]),
        renderer,
        supplement_figures,
        Path(paths.get("assets_dir") or (Path(__file__).resolve().parent / "assets")),
    )

    # Parse taxonomy table before rendering method metadata
    taxonomy = _parse_taxonomy_table(taxonomy_table, renderer)

    # Placement tables (S4/S5)
    placements_tables = [tb for tb in all_tables if tb["id"] in {"tab:taxonomy_placements", "tab:taxonomy_placements_b"}]

    registry = _load_method_registry(paths["method_registry_csv"])
    validation_gate = json.loads(Path(paths["validation_gate_json"]).read_text(encoding="utf-8"))
    methods = extract_methods(
        tables_by_label=all_tables_by_id,
        renderer=renderer,
        bib=bib,
        registry=registry,
        taxonomy=taxonomy,
        validation_gate=validation_gate,
        placements_tables=placements_tables,
    )

    # Taxonomy graph elements (with the question generating each division)
    division_questions = extract_division_questions(raw_docs, all_tables_by_id, renderer)
    taxonomy_graph = build_taxonomy_graph(taxonomy, methods, division_questions)

    # Render documents & tables to HTML
    rendered_tables: dict[str, str] = {}
    for tb in all_tables:
        rendered_tables[tb["id"]] = render_table_html(tb, renderer, methods=methods)
    if "tab:archive_index" in rendered_tables:
        rendered_tables["tab:archive_index"] = sanitize_archive_index_table(rendered_tables["tab:archive_index"])

    def render_blocks(blocks: list[dict], page_key: str, *, include_tables: bool = True) -> str:
        out: list[str] = []
        # map eq id
        for blk in blocks:
            btype = blk["type"]
            if btype == "heading":
                level = {"section": 2, "subsection": 3, "subsubsection": 4, "paragraph": 5}[blk["level"]]
                anchor = blk.get("anchor")
                title_html = renderer.render_inline(blk["title_raw"], path=Path(blk["path"]), line=blk["line"])
                id_attr = f' id="{html.escape(anchor, quote=True)}"' if anchor else ""
                cls = f"heading-level-{level}"
                out.append(f'<h{level}{id_attr} class="{cls}">{title_html}</h{level}>')
            elif btype == "paragraph":
                txt = renderer.render_inline(blk["raw"], path=Path(blk["path"]), line=blk["line"])
                out.append(f"<p>{txt}</p>")
            elif btype == "equation":
                num = blk.get("number", "")
                anchor = blk.get("anchor", "")
                tex = blk["raw"]
                out.append(
                    f'<div class="equation-block" id="{html.escape(anchor, quote=True)}">'
                    f'<div class="equation-math math-display" data-display="true">{html.escape(tex)}</div>'
                    f'<span class="equation-number">({html.escape(num)})</span></div>'
                )
            elif btype == "list":
                tag = "ol" if blk.get("ordered") else "ul"
                items = []
                for item in blk.get("items_raw", []):
                    items.append("<li>" + renderer.render_inline(item, path=Path(blk["path"]), line=blk["line"]) + "</li>")
                out.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
            elif btype == "quote":
                txt = renderer.render_inline(blk["raw"], path=Path(blk["path"]), line=blk["line"])
                out.append(f"<blockquote>{txt}</blockquote>")
            elif btype == "query":
                out.append(
                    f'<div class="query-card" data-query="{html.escape(blk["query"], quote=True)}">'
                    f'<div class="query-head"><span class="query-code">{html.escape(blk["code"])}</span>'
                    f'<span class="query-db">{html.escape(blk["database"])}</span>'
                    f'<button type="button" class="copy-btn" data-copy="{html.escape(blk["query"], quote=True)}">Copy query</button></div>'
                    f'<pre class="query-text">{html.escape(blk["query"])}</pre></div>'
                )
            elif btype == "table" and include_tables:
                tid = blk["table_id"]
                if tid in rendered_tables:
                    out.append(f'<div class="table-block">{rendered_tables[tid]}</div>')
            # labels ignored
        return "\n".join(out)

    pages_html = {
        "s1": render_blocks(raw_docs["s1"], "s1"),
        "s2": render_blocks(raw_docs["s2"], "s2"),
        "s3": render_blocks(raw_docs["s3"], "s3"),
        "s4": render_blocks(raw_docs["s4"], "s4"),
        "s5": render_blocks(raw_docs["s5"], "s5", include_tables=False),
        "s5_narrative": render_blocks(raw_docs["s5"], "s5", include_tables=False),
        "s6": render_blocks(raw_docs["s6"], "s6"),
        "s6_narrative": render_blocks(raw_docs["s6"], "s6", include_tables=False),
    }

    # Special curated collections for S5 tabs / S6 page
    def tables_for_label(label: str) -> list[dict]:
        tbs = [tb for tb in all_tables if label in tb.get("labels", []) or tb.get("id") == label]
        if not tbs:
            raise ExtractionError(f"Expected table {label} missing from parsed table registry")
        return tbs

    def table_html_by_label(label: str) -> str:
        return "\n".join(rendered_tables[tb["id"]] for tb in tables_for_label(label))

    s5_tables = {
        "protocol": table_html_by_label("tab:benchmark_protocol_full"),
        "instances": table_html_by_label("tab:instance_register"),
        "expansion": table_html_by_label("tab:expansion_register"),
        "inventory": table_html_by_label("tab:datasets_inventory"),
        "accounting": table_html_by_label("tab:executed_dataset_accounting"),
        "coverage": table_html_by_label("tab:coverage_summary"),
        "backbones": table_html_by_label("tab:backbones"),
        "analysis_views": table_html_by_label("tab:graphics_guidance"),
    }
    # HPO search-space table is the unnumbered table inside S5
    hpo_table = next((tb for tb in all_tables if str(tb["id"]).startswith("s5:unnumbered")), None)
    if hpo_table is None:
        raise ExtractionError("Expected unnumbered HPO search-space table in S5 was not found")
    s5_tables["hpo"] = rendered_tables[hpo_table["id"]]

    # Navigation matrix (Table S26) rendered separately with cell links
    nav_table = all_tables_by_id.get("tab:cell_navigation")
    if not nav_table:
        raise ExtractionError("Expected Table S26 (tab:cell_navigation) was not found")
    nav_table_html = render_navigation_matrix(nav_table, renderer)

    # S6 supporting tables
    s6_support = {}
    for key, label in [
        ("c4a", "tab:exp_c4a"), ("c4b", "tab:exp_c4b"), ("c7_controls", "tab:ps_c7obs_controls"),
        ("c7_graph", "tab:exp_ctee_graph"), ("c7_observational", "tab:exp_c7_observational"),
        ("c8", "tab:exp_ctee_mechanism"), ("archive_index", "tab:archive_index"),
        ("ablations", "tab:ablations"), ("external_validity", "tab:exp_external_validity"),
    ]:
        s6_support[key] = table_html_by_label(label)

    per_suite_results = build_per_suite_results(
        per_suite_path=Path(paths.get("per_suite_stats_json") or (archive_dir / "analysis" / "final_stats" / "per_suite_stats.json")),
        median_ci_path=Path(paths.get("median_ci_json") or (archive_dir / "analysis" / "final_stats" / "median_ci.json")),
        archive_tables_by_label=archive_ps_by_label,
        render_caption=lambda tb: renderer.render_inline(
            tb["caption_raw"], path=Path(tb["source_path"]), line=tb.get("caption_line", 1)
        ),
    )
    # search query blocks (S1)
    queries = [b for b in raw_docs["s1"] if b.get("type") == "query"]
    if len(queries) != 4:
        raise ExtractionError(f"Expected four SRCH query strings in S1, found {len(queries)}")

    # article front-matter/title info extracted from main.tex (no hard-coded author duplication)
    title, authors, affiliations = extract_front_matter(paths["main_tex"])

    s4_caveats = []
    caveat_re = re.compile(
        r"\bnot defined\b|\brequires?\b|\bonly (?:where|for|when|defined|reported)\b|"
        r"\bmay be negative\b|\bshould not\b|\bcannot\b|\bfuture work\b|"
        r"\bnot included\b|\bnot reported\b|\bnever\b|\bapplies only\b|"
        r"\bnot a\b|\bundefined\b|\bnecessar(?:y|ily)\b",
        re.IGNORECASE,
    )
    for blk in raw_docs.get("s4", []):
        if blk.get("type") == "paragraph" and caveat_re.search(blk.get("raw", "")):
            s4_caveats.append(renderer.render_inline(blk["raw"], path=Path(blk["path"]), line=blk["line"]))

    summary = {
        "table_count": len([t for t in all_tables if t.get("number")]),
        "method_count": len(methods),
        "methods_with_assumptions": sum(1 for m in methods if m.get("assumption_table_label")),
        "methods_with_placements": sum(1 for m in methods if m.get("placements")),
        "equation_count": eq_no,
        "query_count": len(queries),
    }
    return {
        "title": title,
        "authors": authors,
        "affiliations": affiliations,
        "macros": macros,
        "bibliography": bib,
        "label_map": label_map,
        "pages": pages_html,
        "s4_caveats": s4_caveats,
        "s5_tables": s5_tables,
        "nav_matrix": nav_table_html,
        "s6_support": s6_support,
        "per_suite_results": per_suite_results,
        "results_figures": results_figures,
        "queries": [
            {"code": q["code"], "database": q["database"], "query": q["query"]} for q in queries
        ],
        "methods": methods,
        "taxonomy": {
            "branches": taxonomy["branches"],
            "paradigms": taxonomies_paradigms(taxonomy),
            "graph": taxonomy_graph,
            "classification_html": rendered_tables.get("tab:full_classification", ""),
        },
        "tables": {
            "by_label": {
                tb["id"]: {
                    "number": tb.get("number"),
                    "caption_html": renderer.render_inline(tb["caption_raw"]),
                    "html": rendered_tables[tb["id"]],
                }
                for tb in all_tables
            }
        },
        "summary": summary,
    }


def taxonomies_paradigms(taxonomy: dict) -> list[dict]:
    out = []
    for code, name in PARADIGMS.items():
        out.append({"code": code, "label": name})
    # observational pseudo-branch paradigm already in branches list
    return out


def build_taxonomy_graph(taxonomy: dict, methods: list[dict], division_questions: dict[str, Any] | None = None) -> dict:
    division_questions = division_questions or {"top": "", "paradigms": {}, "branches": {}}
    paradigm_questions = division_questions.get("paradigms", {})
    branch_questions = division_questions.get("branches", {})
    elements: list[dict] = []
    seen_nodes: set[str] = set()

    def add_node(node_id: str, label: str, node_type: str, **extra: Any) -> None:
        if node_id in seen_nodes:
            return
        seen_nodes.add(node_id)
        data = {"id": node_id, "label": label, "type": node_type}
        data.update({k: v for k, v in extra.items() if v is not None})
        elements.append({"data": data})

    def add_edge(source: str, target: str) -> None:
        elements.append({"data": {"id": f"e:{source}->{target}", "source": source, "target": target}})

    # Paradigms (the three branches of the object-returned taxonomy)
    for pcode, plabel in PARADIGMS.items():
        add_node(f"par:{pcode}", plabel, "paradigm", paradigm_code=pcode,
                 question=paradigm_questions.get(pcode))

    # Branches and real sub-branches. Branches left undivided in the source
    # taxonomy have no synthetic sub-family node; their methods attach directly.
    branch_meta = {b["code"]: b for b in taxonomy["branches"]}
    for code, b in branch_meta.items():
        pcode = code.split(".")[0]
        parad_id = f"par:{pcode}"
        if parad_id not in seen_nodes:
            raise ExtractionError(
                f"Taxonomy branch {code} refers to unknown paradigm {pcode!r}"
            )
        branch_id = f"branch:{code}"
        add_node(branch_id, f"{code} {b['label']}", "branch", branch_code=code,
                 paradigm=b.get("paradigm", ""), parent=parad_id,
                 question=branch_questions.get(code))
        add_edge(parad_id, branch_id)
        real_subs = [sub for sub in (b.get("subbranches") or []) if not sub.get("synthetic")]
        for sub in real_subs:
            sid = f"sub:{sub['code']}"
            add_node(sid, f"{sub['code']} {sub['label']}", "subbranch",
                     branch_code=code, subbranch_code=sub["code"], paradigm=b.get("paradigm", ""))
            add_edge(branch_id, sid)

    # Methods; attach to their real sub-family when the branch has one, otherwise
    # directly to the branch node.
    for m in methods:
        mid = f"method:{m['id']}"
        branch_id = f"branch:{m.get('branch', '')}"
        if branch_id not in seen_nodes:
            raise ExtractionError(
                f"Method {m.get('name', m.get('id'))!r} refers to unknown taxonomy branch "
                f"{m.get('branch', '')!r}"
            )
        sub_code = m.get("subbranch")
        sid = f"sub:{sub_code}" if sub_code else None
        add_node(mid, m["name"], "method",
                 method_id=m["id"], paradigm=m.get("paradigm", ""),
                 branch=m.get("branch", ""), branch_label=m.get("branch_label", ""),
                 subbranch=sub_code or "", subbranch_label=m.get("subbranch_label") or "",
                 ct=bool(m.get("ct")), pearl_levels=",".join(m.get("pearl_levels", [])),
                 assumption_tags="|".join(m.get("assumption_tags", [])),
                 in_benchmark=bool(m.get("in_benchmark", True)),
                 search_text=" ".join([m.get("name", ""), m.get("branch_label", ""),
                                       m.get("assumptions", ""), m.get("guarantee", ""),
                                       m.get("ambiguity", ""), m.get("notes", "")]).lower())
        if sid and sid in seen_nodes:
            add_edge(sid, mid)
        else:
            add_edge(branch_id, mid)

    return {"elements": elements, "nodes": sum(1 for e in elements if "source" not in e["data"]),
            "edges": sum(1 for e in elements if "source" in e["data"]),
            "questions": division_questions}


def render_table_html(table: dict, renderer: LatexRenderer, *, methods: list[dict] | None = None) -> str:
    tid = table["id"]
    anchor = "tbl-" + _slug(tid.replace(":", "-"))
    source_path = Path(table["source_path"])
    caption_line = table.get("caption_line", 1)
    caption = renderer.render_inline(table["caption_raw"], path=source_path, line=caption_line)
    num = table.get("number")
    num_badge = f'<span class="table-number">Table {html.escape(num)}</span>' if num else ""
    # method row anchors for assumption tables
    method_anchor_by_name = {}
    if methods:
        for m in methods:
            method_anchor_by_name[m["name"].lower()] = m["id"]
    rows_html: list[str] = []
    # preamble rows (status/description lines) render as group rows
    for r in table.get("preamble", []):
        if r.get("kind") == "row":
            cells = r.get("cells", [])
            txt = " ".join(c for c in cells if c.strip()) or r.get("raw", "")
            rows_html.append(f'<tr class="group-row"><td colspan="{table["cols"]}">{renderer.render_inline(txt, path=source_path, line=r.get("line", caption_line))}</td></tr>')
        elif r.get("kind") == "group":
            txt = " ".join(r.get("cells", []))
            rows_html.append(f'<tr class="group-row"><td colspan="{table["cols"]}">{renderer.render_inline(txt, path=source_path, line=r.get("line", caption_line))}</td></tr>')
    header_cells = "".join(f"<th>{renderer.render_inline(c, path=source_path, line=caption_line)}</th>" for c in table["header"])
    for row in table["body"]:
        if row.get("type") == "group":
            span = min(table["cols"], max(1, int(row.get("colspan", table["cols"]))))
            txt = renderer.render_inline(row["text"], path=source_path, line=caption_line)
            rows_html.append(f'<tr class="group-row"><td colspan="{span}">{txt}</td></tr>')
            continue
        cells = row["cells"]
        row_attrs = ""
        rendered_cells: list[str] = []
        first_cell_html = None
        placement_table = tid in {"tab:taxonomy_placements", "tab:taxonomy_placements_b"}
        for idx, cell in enumerate(cells):
            cell_html = renderer.render_inline(cell, path=source_path, line=caption_line)
            if idx == 0:
                plain = _plain_inline(_strip_citations(cell), renderer)
                mid = method_anchor_by_name.get(plain.lower()) if method_anchor_by_name else None
                if mid and table.get("id") in ASSUMPTION_TABLE_BRANCH:
                    row_attrs = f' id="method-{html.escape(mid, quote=True)}" class="method-row"'
                    cell_html = f'<a class="method-link" href="taxonomy.html?method={html.escape(mid, quote=True)}" data-method-id="{html.escape(mid, quote=True)}">{cell_html}</a>'
                if tid == "tab:cell_navigation":
                    cell_id = plain.strip()
                    if re.match(r"^C\d", cell_id):
                        cell_html = f'<a class="nav-cell-link" href="results.html?cell={html.escape(cell_id, quote=True)}">{html.escape(cell_id)}</a>'
                first_cell_html = cell_html
            if placement_table and idx == 1 and method_anchor_by_name:
                pname = _plain_inline(_strip_citations(cell), renderer)
                matched = None
                low = pname.lower()
                for nm, mid0 in method_anchor_by_name.items():
                    if nm == low or low.startswith(nm) or nm in low:
                        matched = mid0
                        break
                if matched:
                    row_attrs = f' id="method-{html.escape(matched, quote=True)}" class="method-row"'
                    cell_html = f'<a class="method-link" href="taxonomy.html?method={html.escape(matched, quote=True)}" data-method-id="{html.escape(matched, quote=True)}">{cell_html}</a>'
            rendered_cells.append(f"<td>{cell_html}</td>")
        rows_html.append(f"<tr{row_attrs}>" + "".join(rendered_cells) + "</tr>")
    return (
        f'<div class="table-card" id="{html.escape(anchor, quote=True)}">'
        f'<div class="table-caption">{num_badge}<span class="caption-text">{caption}</span></div>'
        f'<div class="table-scroll"><table class="data-table">'
        f'<thead><tr>{header_cells}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div></div>'
    )


def render_navigation_matrix(table: dict, renderer: LatexRenderer) -> str:
    # render via generic table renderer; cell ids are linked there
    out = render_table_html(table, renderer, methods=None).replace(
        'class="table-card"', 'class="table-card nav-matrix-card"', 1
    )
    # On the website the Raw per-suite data column links directly to the
    # complete per-suite tables in S6 instead of only the archive index.
    def ps_link(anchor: str, text: str) -> str:
        return f'<a class="xref" href="results.html#{anchor}">{html.escape(text)}</a>'
    raw_links = {
        "C1-obs": ps_link("ps-c1obs", "C1-obs per-suite"),
        "C1-hid": ps_link("ps-c1hid", "C1-hid per-suite"),
        "C2": ps_link("ps-c2", "C2 per-suite"),
        "C3": ps_link("ps-c3-graph", "C3 graph") + ", " + ps_link("ps-c3-rep", "C3 probes"),
        "C4a": ps_link("ps-c4a", "C4a per-suite"),
        "C4b": ps_link("ps-c4b", "C4b per-suite"),
        "C5": ps_link("ps-c5", "C5 per-suite"),
        "C6": ps_link("ps-c6", "C6 per-suite"),
        "C7-obs": (ps_link("ps-c7obs-effect", "Effect") + ", " +
                   ps_link("ps-c7obs-traj", "Trajectory") + ", " +
                   ps_link("ps-c7obs-axioms", "Axioms")),
        "C7-graph": (ps_link("ps-c7graph-effect", "Effect") + ", " +
                     ps_link("ps-c7graph-traj", "Trajectory") + ", " +
                     ps_link("ps-c7graph-axioms", "Axioms")),
        "C8": ps_link("ps-c8-effect", "C8 per-suite"),
    }
    archive_cell = '<td><a class="xref" href="s6.html#tbl-tab-archive-index" data-label="tab:archive_index">Table S33</a></td></tr>'
    for cell, replacement in raw_links.items():
        row_re = re.compile(
            r'(<tr><td><a class="nav-cell-link"[^>]*>' + re.escape(cell) + r'</a></td>.*?)'
            + re.escape(archive_cell)
        )
        out = row_re.sub(lambda m: m.group(1) + "<td>" + replacement + "</td></tr>", out, count=1)
    return out


def extract_front_matter(main_tex: Path) -> tuple[str, list[dict], list[str]]:
    text = strip_comments(read_required(main_tex))
    tm = re.search(r"\\title\{", text)
    if not tm:
        raise ExtractionError(f"{main_tex}: \\title{{...}} not found")
    title, _ = _read_braced(text, tm.end() - 1, main_tex)
    # authors with affiliation blocks
    authors: list[dict] = []
    block_start = text.find("\\author{", tm.end())
    pos = 0
    while True:
        am = re.search(r"\\author\{", text[pos:])
        if not am:
            break
        start = pos + am.end() - 1
        name, end = _read_braced(text, start, main_tex)
        # find email and affiliation before next \author or \renewcommand
        chunk_end_candidates = [x for x in [text.find("\\author{", end), text.find("\\renewcommand{\\shortauthors}", end)] if x != -1]
        chunk = text[end:min(chunk_end_candidates)] if chunk_end_candidates else text[end:end + 1500]
        em = re.search(r"\\email\{([^}]*)\}", chunk)
        affs = re.findall(r"\\affiliation\{", chunk)
        aff_texts: list[str] = []
        for af in affs:
            a_start = chunk.find("\\affiliation{", 0)
            # naive parse each affiliation block
        # parse affiliation(s) properly
        apos = 0
        chunks = []
        while True:
            am2 = re.search(r"\\affiliation\{", chunk[apos:])
            if not am2:
                break
            st = apos + am2.end() - 1
            try:
                block, apos = _read_braced(chunk, st, main_tex)
            except ExtractionError:
                break
            parts = []
            for key in ("institution", "city", "country"):
                mkey = re.search(r"\\" + key + r"\s*\{", block)
                if mkey:
                    val, _ = _read_braced(block, mkey.end() - 1, main_tex)
                    val = re.sub(r"[{}]", "", val).strip()
                    if val:
                        parts.append(val)
            clean = ", ".join(parts) if parts else re.sub(r"[{}]", " ", block.replace("\\", " "))
            clean = re.sub(r"\s+", " ", clean).strip()
            if clean:
                aff_texts.append(clean)
            chunks.append(clean)
        if name.strip():
            authors.append({
                "name": name.strip(),
                "email": em.group(1).strip() if em else "",
                "affiliations": aff_texts,
            })
        pos = end
    # remove trailing author block duplicates? loop sees \author commands only; stop if pos not advancing
    affiliations: list[str] = []
    for a in authors:
        for af in a["affiliations"]:
            if af not in affiliations:
                affiliations.append(af)
    if not authors:
        raise ExtractionError(f"{main_tex}: no \\author entries found")
    return title.strip(), authors, affiliations
