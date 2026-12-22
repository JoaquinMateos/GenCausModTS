# Supplementary Material Website (`GenCausModTS`)

This repository builds a 100% static, self-contained GitHub Pages site for the
Supplementary Material of:

**Generative Causal Modelling in Time Series: An Experimental Review and Benchmark**  
Joaquín Mateos, Antonio R. Moya, Sebastián Ventura · University of Córdoba

Live site: <https://joaquinmateos.github.io/GenCausModTS/>  
Repository: <https://github.com/JoaquinMateos/GenCausModTS>

The GitHub Pages site is the canonical browsable Supplementary Material. The
structured supplementary `.tex` sources and the rebuilt PDF live under
[`legacy/supplement_tex/`](legacy/supplement_tex/) as read-only inputs to the
site generator. In the full paper workspace, rebuild the PDF with
`bash build_supplement_pdf.sh` (or `cd latex && bash build_supplement.sh`).

## What is where

- `web_supp/build_site.py` — single entry point; contains all centralized source
  paths in the `CONFIG` block at the top and writes `_site/`.
- `web_supp/extract_site_data.py` — build-time LaTeX extractor (tables,
  equations, search strings, taxonomy graph and method metadata). It fails
  loudly with file/line context on missing files/tables/macros.
- `web_supp/per_suite_tables.py` — renders the complete per-suite result tables
  for the S6 page (web-only detailed tables) from the frozen archive's
  `per_suite_stats.json`, `median_ci.json` and archived table captions; the
  PDF remains lean and points to the S6 section for these tables.
- `web_supp/templates/` — Jinja2 page templates for Home, S1–S6, the Taxonomy
  Explorer (`taxonomy.html`) and Results Explorer (`results.html` / `s6.html`).
- `web_supp/assets/` — local styles, site JS, rendered S6 result figure images
  under `assets/figures/`, and pinned vendored dependencies:
  - Cytoscape.js 3.30.2 (kept available locally; the current map is rendered
    directly as SVG connectors and HTML nodes for crisp typography and
    keyboard-accessible controls)
  - Tabulator 6.3.0
  - KaTeX 0.16.11 (including `fonts/`)
  - Versions and licenses are in `assets/vendor/`.
- `legacy/supplement_tex/` — moved `supplementary.tex`, `supplement/S1–S6.tex`
  and `supplementary.pdf`; parsed at build time from this new location. The PDF
  source `S6_empirical_results.tex` contains only the website pointer and
  planned specifications; `S6_web_results.tex` is the full S6 source used to
  build the website's per-suite tables, supporting tables, statistical tests
  and results figures.
- `latex/main.tex`, `latex/bibliography.bib` and the required shared LaTeX
  table fragments under `latex/pic/` (taxonomy classification, assumption
  tables, experiment tables) are kept as read-only build inputs; the full
  paper workspace shares these paths with the main manuscript build.
- `supplementary_archive/` — stays untouched at its original path; the site
  build verifies every file against `MANIFEST.json` and fails cleanly on any
  hash mismatch. It is copied read-only to `_site/archive/` for browsing and
  downloads.

## Local build & preview

From the repository root:

```bash
python3 -m pip install -r web_supp/requirements.txt
python3 web_supp/build_site.py
python3 -m http.server 8000 --directory _site
# open http://localhost:8000/
```

Alternatively, from `web_supp/`:

```bash
cd web_supp
python build_site.py
cd ..
python3 -m http.server 8000 --directory _site
```

The build verifies `supplementary_archive/MANIFEST.json` (22/22 files currently)
internally and fails cleanly on any mismatch. It extracts the LaTeX content,
copies the archive read-only to `_site/archive/`, writes `.nojekyll` and
finishes in a few seconds. Checksums, file sizes and build metadata are not
shown on the public pages.

## Deploy / redeploy (Git-based, GitHub Pages)

Deployment is triggered automatically by pushes to `main` that touch the site
generator, `.tex` sources, or the frozen supplementary archive/PDF:

- Workflow: [`.github/workflows/deploy-site.yml`](.github/workflows/deploy-site.yml)
- Trigger: push to `main`, or manual run from the GitHub **Actions** tab via
  `workflow_dispatch` (`Deploy supplementary site to GitHub Pages`).
- Published output: `_site/` (including `.nojekyll`, `assets/vendor/` and
  `archive/`) at <https://joaquinmateos.github.io/GenCausModTS/>.

Exact redeploy commands:

```bash
git add -A
git commit -m "Update supplementary site"
git push origin main
# manual redeploy alternative (GitHub CLI):
gh workflow run deploy-site.yml --ref main
```

**One-time GitHub setting:** in the repository, go to
**Settings → Pages → Build and deployment → Source: GitHub Actions**.

If you ever serve `_site/` from Apache/Nginx rather than GitHub Pages, add the
correct MIME types for YAML and Markdown (plus `.nojekyll` harmless dotfile):

```apache
AddType application/yaml .yaml .yml
AddType text/markdown .md
```

```nginx
types {
  application/yaml yaml yml;
  text/markdown md;
}
```

## When the paper changes

1. **`.tex` sources change:** edit the supplementary sources under
   `legacy/supplement_tex/` (or shared table fragments under `latex/pic/` and
   `analysis/method_registry.csv`). The extractor re-parses tables,
   equations, macros and the taxonomy graph on every build; if a table
   environment, label or macro is missing/unparseable, the build fails with the
   file and line.
   The S3 page includes the three Adjacent-Branch assumption tables
   (`tab:adj_decision`, `tab:adj_structure`, `tab:adj_explanation`) parsed
   from `latex/pic/adjacent/table_full.tex` alongside the CRL and CTEE tables.
2. **Archived results / metadata change:** update the frozen
   `supplementary_archive/` (including `MANIFEST.json`, final statistics and
   metadata). The build refuses to publish if any manifest SHA-256 does not
   match; it never modifies the archive.
3. **PDF changes:** edit the supplementary `.tex` sources under
   `legacy/supplement_tex/` and rebuild with
   `cd latex && bash build_supplement.sh` (or `bash build.sh` for both PDFs),
   which writes `legacy/supplement_tex/supplementary.pdf`. Then commit and push
   to `main` (or run the workflow manually from the Actions tab) to rebuild and
   redeploy the site with the new PDF.

## How the taxonomy graph JSON is auto-extracted

No duplicated taxonomy JSON is stored in the repository. On every run,
`extract_site_data.py`:

1. parses `latex/pic/taxonomy/table.tex` for the Paradigm → Branch → Sub-family
   hierarchy and citation lists;
2. parses the nine assumption tables (`latex/pic/CRL/table_full.tex`,
   `latex/pic/CTEE/table_full.tex`) for per-method assumptions, guarantees,
   ambiguity classes, continuous-time markers and Pearl levels;
3. parses `latex/pic/taxonomy/placements.tex` and
   `legacy/supplement_tex/supplement/S2_taxonomy_audit.tex` for non-obvious
   placement notes;
4. reads `analysis/method_registry.csv` (in the paper workspace:
   `gcmts/analysis/method_registry.csv`) and
   `supplementary_archive/outputs/validation_gate.json` for provenance, cells,
   roles, implementation notes and validation-gate status;

and emits the hierarchy graph elements plus the method table/drawer payload
directly into `taxonomy.html` at build time. `assets/taxonomy.js` lays out the
paradigm → branch → sub-family → method tree as a deterministic map with
expandable method branches, search/filter support and a method details drawer.
The S2 construction questions are extracted as well: the root question sits
above the map, each paradigm shows the question that generates its branches,
and each split branch shows the refinement question behind its sub-families.
Changing the LaTeX tables or registry and rebuilding automatically updates the
map, filters, drawer and S2/S3 reference links.

## Notes on equations and metadata choices

- Math totals are preserved verbatim (`$...$`, `\[...\]`, equation/align
  environments) and rendered by vendored KaTeX with the custom `\newcommand` /
  `\DeclareMathOperator` macros extracted from the LaTeX preamble
  (`latex/main.tex`, `legacy/supplement_tex/supplementary.tex`).
- Equation numbering `(S1)`, `(S2)`, … is preserved in document order; internal
  `\ref`/`\eqref`/`\autoref` links are resolved to page anchors.
- Results Explorer loads `archive/analysis/final_stats/paired_suite_contrasts.json`
  in the browser with Tabulator; filters cover Cell, Metric, Method A/B,
  significance (`p_Holm < 0.05`) and underpowered MDE flags, with filtered CSV
  export.
- The supplementary PDF under `legacy/supplement_tex/` is rebuilt with
  `latex/build_supplement.sh` (wrapper: `build_supplement_pdf.sh`) from the
  same `.tex` sources that feed the website.
