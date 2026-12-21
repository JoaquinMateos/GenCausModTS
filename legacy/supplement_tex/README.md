# Legacy / structured supplementary TeX sources

This folder retains the former Supplementary Material LaTeX document
(`supplementary.tex`), its `supplement/` S1–S6 sections and the historical
`supplementary.pdf`.

They are **read-only structured source inputs** for the static site generator
(`web_supp/build_site.py` + `web_supp/extract_site_data.py`) and historical
archive. The canonical Supplementary Material is now the GitHub Pages site
built from these sources and the frozen `supplementary_archive/`:

<https://joaquinmateos.github.io/GenCausModTS/>

Shared LaTeX table fragments (taxonomy classification, full assumption tables
and experiment tables) remain under `latex/pic/` because the main manuscript
and existing table-generation scripts also use them; the extractor reads them
read-only at build time. See `README_SITE.md` at the repository root.
