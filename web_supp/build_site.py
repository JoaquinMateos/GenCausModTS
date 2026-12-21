#!/usr/bin/env python3
"""Build the static GitHub Pages supplement for GenCausModTS.

Reads all result and archive content read-only from supplementary_archive/ and
extracts the supplementary LaTeX tables/text at build time. All source paths
are centralized in the CONFIG block below.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

from extract_site_data import ExtractionError, extract_all

# ---------------------------------------------------------------------------
# CENTRALIZED SOURCE / OUTPUT PATHS (edit here only when the tree moves)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = Path(__file__).resolve().parent

ARCHIVE_DIR = REPO_ROOT / "supplementary_archive"
LATEX_DIR = REPO_ROOT / "latex"

# Supplementary .tex + PDF location: the website is the canonical supplement,
# while the structured .tex sources and historical PDF are retained under legacy/.
SUPP_TEX_ROOT = REPO_ROOT / "legacy" / "supplement_tex"
SUPP_PDF = SUPP_TEX_ROOT / "supplementary.pdf"
SECTION_FILES = {
    "s1": SUPP_TEX_ROOT / "supplement" / "S1_search_screening.tex",
    "s2": SUPP_TEX_ROOT / "supplement" / "S2_taxonomy_audit.tex",
    "s3": SUPP_TEX_ROOT / "supplement" / "S3_method_assumptions.tex",
    "s4": SUPP_TEX_ROOT / "supplement" / "S4_evaluation_metrics.tex",
    "s5": SUPP_TEX_ROOT / "supplement" / "S5_benchmark_protocol.tex",
    "s6": SUPP_TEX_ROOT / "supplement" / "S6_empirical_results.tex",
}
# Shared with the main paper, so this remains under latex/.
TAXONOMY_TABLE_TEX = LATEX_DIR / "pic" / "taxonomy" / "table.tex"
MAIN_TEX = LATEX_DIR / "main.tex"
BIBLIOGRAPHY = LATEX_DIR / "bibliography.bib"
PREAMBLE_FILES = [LATEX_DIR / "main.tex", SUPP_TEX_ROOT / "supplementary.tex"]

MANIFEST_PATH = ARCHIVE_DIR / "MANIFEST.json"
VALIDATION_GATE_JSON = ARCHIVE_DIR / "outputs" / "validation_gate.json"
RESULTS_JSON = ARCHIVE_DIR / "analysis" / "final_stats" / "paired_suite_contrasts.json"
# The paper workspace keeps the package under gcmts/; the GenCausModTS
# repository itself has the package (and analysis/) at its root.
METHOD_REGISTRY_CSV = (
    REPO_ROOT / "gcmts" / "analysis" / "method_registry.csv"
    if (REPO_ROOT / "gcmts" / "analysis" / "method_registry.csv").is_file()
    else REPO_ROOT / "analysis" / "method_registry.csv"
)
PROTOCOL_YAML = ARCHIVE_DIR / "BENCHMARK_PROTOCOL.yaml"

TEMPLATES_DIR = WEB_DIR / "templates"
ASSETS_DIR = WEB_DIR / "assets"
OUTPUT_DIR = REPO_ROOT / "_site"

SITE_TITLE = "Generative Causal Modelling in Time Series: An Experimental Review and Benchmark"
SITE_SHORT_TITLE = "GenCausModTS · Supplementary Material"
REPO_URL = "https://github.com/JoaquinMateos/GenCausModTS"
SITE_URL = "https://joaquinmateos.github.io/GenCausModTS/"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def human_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def verify_manifest(archive_dir: Path) -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        raise SystemExit(f"Manifest missing: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    verified = 0
    mismatches: list[str] = []
    missing: list[str] = []
    entries: list[dict] = []
    for rel, expected in manifest.items():
        target = archive_dir / rel
        if not target.is_file():
            missing.append(rel)
            entries.append({"path": rel, "status": "missing", "expected": expected, "actual": None})
            continue
        actual = sha256_file(target)
        ok = actual == expected
        if ok:
            verified += 1
        else:
            mismatches.append(rel)
        entries.append({
            "path": rel,
            "status": "verified" if ok else "mismatch",
            "expected": expected,
            "actual": actual,
        })
    if missing or mismatches:
        lines = ["Archive manifest verification FAILED."]
        for rel in missing:
            lines.append(f"  MISSING: {rel}")
        for rel in mismatches:
            lines.append(f"  HASH MISMATCH: {rel}")
        raise SystemExit("\n".join(lines))
    return {
        "total": len(manifest),
        "verified": verified,
        "verified_all": True,
        "manifest_path": "archive/MANIFEST.json",
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "entries": entries,
    }


def load_protocol_yaml() -> dict[str, Any]:
    if not PROTOCOL_YAML.is_file():
        raise SystemExit(f"Protocol YAML missing: {PROTOCOL_YAML}")
    try:
        return yaml.safe_load(PROTOCOL_YAML.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"Could not parse {PROTOCOL_YAML}: {exc}") from exc


def build_site() -> int:
    if not SUPP_PDF.is_file():
        raise SystemExit(f"Supplementary PDF missing: {SUPP_PDF}")

    manifest_summary = verify_manifest(ARCHIVE_DIR)
    pdf_stat = SUPP_PDF.stat()
    pdf_info = {
        "filename": SUPP_PDF.name,
        "size_bytes": pdf_stat.st_size,
        "size_human": human_size(pdf_stat.st_size),
        "sha256": sha256_file(SUPP_PDF),
        "source_label": str(SUPP_PDF.relative_to(REPO_ROOT)),
    }

    paths = {
        "supp_tex_root": SUPP_TEX_ROOT,
        "latex_dir": LATEX_DIR,
        "archive_dir": ARCHIVE_DIR,
        "section_files": SECTION_FILES,
        "taxonomy_table_tex": TAXONOMY_TABLE_TEX,
        "main_tex": MAIN_TEX,
        "bibliography": BIBLIOGRAPHY,
        "preamble_paths": PREAMBLE_FILES,
        "method_registry_csv": METHOD_REGISTRY_CSV,
        "validation_gate_json": VALIDATION_GATE_JSON,
    }
    try:
        data = extract_all(paths)
    except ExtractionError as exc:
        raise SystemExit(f"Site extraction failed:\n{exc}") from exc

    protocol = load_protocol_yaml()
    try:
        contrasts = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"Could not read {RESULTS_JSON}: {exc}") from exc
    multi = contrasts.get("multi_suite", [])
    c8 = contrasts.get("C8", [])
    contrast_summary = {
        "multi_suite": len(multi),
        "c8": len(c8),
        "total": len(multi) + len(c8),
        "significant_all": sum(1 for r in multi if r.get("significant_all")),
        "significant_primary": sum(1 for r in multi if r.get("significant_primary")),
        "underpowered": sum(1 for r in multi if str(r.get("power_mde_flag", "")).startswith("underpowered")),
        "source_path": "archive/analysis/final_stats/paired_suite_contrasts.json",
    }
    cells = sorted({r.get("cell", "") for r in multi + c8 if r.get("cell")})
    protocol_cells = protocol.get("protocol_cells", [])
    post_freeze = protocol.get("post_freeze_audits", {})
    archive_meta = {
        "manifest": manifest_summary,
        "pdf": pdf_info,
        "protocol_updated": protocol.get("updated"),
        "protocol_current_state": protocol.get("current_state"),
        "post_freeze": post_freeze,
        "cells": cells,
    }
    common = {
        "site_title": SITE_TITLE,
        "site_short_title": SITE_SHORT_TITLE,
        "repo_url": REPO_URL,
        "site_url": SITE_URL,
        "data": data,
        "archive": archive_meta,
        "summary": data["summary"],
    }

    # Prepare output directory from scratch
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)
    shutil.copytree(ASSETS_DIR, OUTPUT_DIR / "assets")
    shutil.copy2(SUPP_PDF, OUTPUT_DIR / "assets" / "supplementary.pdf")
    # archive is read-only at source; copy exact tree for browsable/downloadable access
    shutil.copytree(ARCHIVE_DIR, OUTPUT_DIR / "archive")
    (OUTPUT_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # HTML-escaped KaTeX macros JS
    macros_js = "window.KATEX_MACROS = " + json.dumps(data["macros"], ensure_ascii=False) + ";\n"
    (OUTPUT_DIR / "assets" / "katex_macros.js").write_text(macros_js, encoding="utf-8")

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )

    def render(template_name: str, context: dict[str, Any], out_name: str) -> None:
        tpl = env.get_template(template_name)
        html_out = tpl.render(**common, **context)
        (OUTPUT_DIR / out_name).write_text(html_out, encoding="utf-8")
        print(f"wrote {OUTPUT_DIR / out_name}")

    # Pages
    render("index.html", {"active": "home", "nav_matrix": data["nav_matrix"],
                          "contrast_summary": contrast_summary}, "index.html")

    taxonomy_context = {
        "active": "taxonomy",
        "methods_json": json.dumps(data["methods"], ensure_ascii=False),
        "taxonomy_graph_json": json.dumps(data["taxonomy"]["graph"], ensure_ascii=False),
        "classification_html": data["taxonomy"]["classification_html"],
    }
    render("taxonomy.html", taxonomy_context, "taxonomy.html")

    render("s1.html", {"active": "s1", "page_html": data["pages"]["s1"]}, "s1.html")
    render("s2.html", {"active": "s2", "page_html": data["pages"]["s2"]}, "s2.html")
    render("s3.html", {"active": "s3", "page_html": data["pages"]["s3"]}, "s3.html")
    render("s4.html", {"active": "s4", "page_html": data["pages"]["s4"]}, "s4.html")
    render("s5.html", {"active": "s5", "page_html": data["pages"]["s5_narrative"],
                       "tables": data["s5_tables"]}, "s5.html")
    render("results.html", {
        "active": "results",
        "contrast_summary": contrast_summary,
        "s6_html": data["pages"]["s6_narrative"],
        "support_tables": data["s6_support"],
        "protocol_yaml": protocol,
    }, "results.html")

    # s6.html alias for direct S1–S6 URL mapping
    shutil.copy2(OUTPUT_DIR / "results.html", OUTPUT_DIR / "s6.html")
    print(f"wrote {OUTPUT_DIR / 's6.html'}")

    # Machine-readable build metadata for auditing (not used as a source of truth)
    meta = {
        "site_title": SITE_TITLE,
        "repo_url": REPO_URL,
        "site_url": SITE_URL,
        "manifest": {k: v for k, v in manifest_summary.items() if k != "entries"},
        "pdf": pdf_info,
        "summary": data["summary"],
        "contrast_summary": contrast_summary,
    }
    (OUTPUT_DIR / "build_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"manifest verified: {manifest_summary['verified']}/{manifest_summary['total']} files")
    print(f"pdf sha256: {pdf_info['sha256']}")
    print("site build complete")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(build_site())
    except ExtractionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
