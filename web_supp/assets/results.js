/* S6 Empirical Results Explorer: loads frozen archive JSON with Tabulator. */
(function () {
  "use strict";

  document.addEventListener("DOMContentLoaded", function () {
    var cfgEl = document.getElementById("contrasts-config");
    var cfg = { dataUrl: "archive/analysis/final_stats/paired_suite_contrasts.json", significanceThreshold: 0.05 };
    if (cfgEl) {
      try { cfg = Object.assign(cfg, JSON.parse(cfgEl.textContent)); } catch (e) { console.error(e); }
    }
    var tableEl = document.getElementById("contrasts-table");
    if (!tableEl) return;

    var allRows = [];
    var filteredRows = [];
    var table = null;
    var threshold = Number(cfg.significanceThreshold || 0.05);

    function numOrNull(v) {
      var n = Number(v);
      return (v === null || v === undefined || v === "" || isNaN(n)) ? null : n;
    }
    function fmtNum(v, digits) {
      var n = numOrNull(v);
      if (n === null) return "—";
      if (n === 0) return "0";
      var a = Math.abs(n);
      if (a < 1e-3) return n.toExponential(3);
      var s = n.toFixed(digits == null ? 4 : digits);
      return s.replace(/\.?0+$/, "");
    }
    function fmtP(v) {
      var n = numOrNull(v);
      if (n === null) return "—";
      if (n < 0.001) return "<0.001";
      return n.toFixed(3);
    }
    function formatContrastCell(cell) {
      if (!cell || !cell.getValue) return "";
      var d = cell.getData();
      var el = document.createElement("span");
      var a = document.createElement("span");
      a.textContent = d.method_a;
      var vs = document.createElement("span");
      vs.className = "muted";
      vs.textContent = " vs ";
      var b = document.createElement("span");
      b.textContent = d.method_b;
      el.appendChild(a); el.appendChild(vs); el.appendChild(b);
      return el;
    }
    function escapeHtml(s) {
      return String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;")
        .replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
    }
    function sigFormatter(cell) {
      var value = cell && cell.getValue ? cell.getValue() : cell;
      var n = numOrNull(value);
      var el = document.createElement("span");
      if (n === null) { el.textContent = "—"; return el; }
      el.textContent = fmtP(n);
      if (n < threshold) el.className = "p-val-sig";
      return el;
    }

    function normalizeRows(payload) {
      var rows = [];
      var multi = payload.multi_suite || [];
      var c8 = payload.C8 || [];
      function push(r, blockName) {
        var hl_shift = numOrNull(r.hl_shift);
        var hl_lo = numOrNull(r.hl_ci_low);
        var hl_hi = numOrNull(r.hl_ci_high);
        var pRaw = numOrNull(r.p_raw);
        var pAll = r.p_holm_all !== undefined && r.p_holm_all !== null ? numOrNull(r.p_holm_all) : pRaw;
        var pPrim = r.p_holm_primary !== undefined && r.p_holm_primary !== null ? numOrNull(r.p_holm_primary) : null;
        var row = {
          cell: r.cell || "",
          metric: r.metric || "",
          method_a: r.method_a || "",
          method_b: r.method_b || "",
          contrast: (r.method_a || "") + " vs " + (r.method_b || ""),
          n: numOrNull(r.n),
          hl_shift: hl_shift,
          hl_ci_low: hl_lo,
          hl_ci_high: hl_hi,
          hl_ci: hl_shift === null ? "—" : fmtNum(hl_shift) + " [" + fmtNum(hl_lo) + ", " + fmtNum(hl_hi) + "]",
          delta: numOrNull(r.delta),
          p_raw: pRaw,
          p_holm_all: pAll,
          p_holm_primary: pPrim,
          power_mde_flag: r.power_mde_flag || "",
          underpowered: String(r.power_mde_flag || "").indexOf("underpowered") === 0,
          practical_equivalent: r.practical_equivalent === true ? "yes" : (r.practical_equivalent === false ? "no" : "—"),
          significant_all: pAll !== null && pAll < threshold,
          significant_primary: pPrim !== null && pPrim < threshold,
          primary_only_significant: !!r.primary_only_significant,
          block: blockName
        };
        rows.push(row);
      }
      multi.forEach(function (r) { push(r, "Multi-suite"); });
      c8.forEach(function (r) { push(r, "C8 diagnostic"); });
      return rows;
    }

    function populateSelect(id, values) {
      var sel = document.getElementById(id);
      if (!sel) return;
      values.forEach(function (v) {
        var opt = document.createElement("option");
        opt.value = v; opt.textContent = v;
        sel.appendChild(opt);
      });
    }

    function readQueryParams() {
      var p = new URLSearchParams(window.location.search);
      ["cell", "metric"].forEach(function (k) {
        var v = p.get(k);
        if (v && document.getElementById("filter-" + k)) document.getElementById("filter-" + k).value = v;
      });
      var method = p.get("method");
      if (method) {
        var sel = document.getElementById("filter-method-any");
        if (sel) {
          var found = Array.from(sel.options).some(function (o) { return o.value === method; });
          if (!found) {
            var opt = document.createElement("option");
            opt.value = method; opt.textContent = method;
            sel.appendChild(opt);
          }
          sel.value = method;
        }
      }
    }

    function applyFilters() {
      var cell = (document.getElementById("filter-cell") || {}).value || "";
      var metric = (document.getElementById("filter-metric") || {}).value || "";
      var any = (document.getElementById("filter-method-any") || {}).value || "";
      var a = (document.getElementById("filter-method-a") || {}).value || "";
      var b = (document.getElementById("filter-method-b") || {}).value || "";
      var sig = !!(document.getElementById("filter-significant") || {}).checked;
      var under = !!(document.getElementById("filter-underpowered") || {}).checked;
      filteredRows = allRows.filter(function (r) {
        if (cell && r.cell !== cell) return false;
        if (metric && r.metric !== metric) return false;
        if (a && r.method_a !== a) return false;
        if (b && r.method_b !== b) return false;
        if (any && r.method_a !== any && r.method_b !== any) return false;
        if (sig && !r.significant_all) return false;
        if (under && !r.underpowered) return false;
        return true;
      });
      if (table) table.setData(filteredRows);
      var count = document.getElementById("results-count");
      if (count) count.textContent = filteredRows.length + " of " + allRows.length + " contrasts shown";
    }

    function resetFilters() {
      ["filter-cell", "filter-metric", "filter-method-any", "filter-method-a", "filter-method-b"].forEach(function (id) {
        var el = document.getElementById(id);
        if (el) el.value = "";
      });
      ["filter-significant", "filter-underpowered"].forEach(function (id) {
        var el = document.getElementById(id);
        if (el) el.checked = false;
      });
      if (window.history && window.history.replaceState) {
        window.history.replaceState({}, "", window.location.pathname);
      }
      applyFilters();
    }

    function exportCsv() {
      var headers = ["cell", "metric", "method_a", "method_b", "n", "hl_shift", "hl_ci_low", "hl_ci_high",
        "p_raw", "p_holm_all", "p_holm_primary", "power_mde_flag", "practical_equivalent", "block"];
      function cellVal(r, h) {
        if (h === "practical_equivalent") return r.practical_equivalent === "yes" ? "true" : (r.practical_equivalent === "no" ? "false" : "");
        var v = r[h];
        return v === null || v === undefined ? "" : v;
      }
      function csvEscape(v) {
        var s = String(v);
        if (/[",\n\r]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
        return s;
      }
      var lines = [headers.join(",")];
      filteredRows.forEach(function (r) {
        lines.push(headers.map(function (h) { return csvEscape(cellVal(r, h)); }).join(","));
      });
      var blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8;" });
      var url = URL.createObjectURL(blob);
      var link = document.createElement("a");
      link.href = url;
      link.download = "gencausmodts_filtered_contrasts.csv";
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(url);
    }

    var sigThresholdEl = document.getElementById("sig-threshold");
    if (sigThresholdEl) sigThresholdEl.textContent = String(threshold);

    fetch(cfg.dataUrl, { cache: "no-store" })
      .then(function (resp) {
        if (!resp.ok) throw new Error("HTTP " + resp.status + " loading " + cfg.dataUrl);
        return resp.json();
      })
      .then(function (payload) {
        allRows = normalizeRows(payload);
        var cells = Array.from(new Set(allRows.map(function (r) { return r.cell; }))).filter(Boolean);
        var cellOrder = ["C1-obs", "C1-hid", "C2", "C3", "C4a", "C4b", "C5", "C6", "C7-obs", "C7-graph", "C8"];
        cells.sort(function (x, y) {
          var ix = cellOrder.indexOf(x), iy = cellOrder.indexOf(y);
          return (ix === -1 ? 99 : ix) - (iy === -1 ? 99 : iy);
        });
        var metrics = Array.from(new Set(allRows.map(function (r) { return r.metric; }))).filter(Boolean).sort();
        var methods = Array.from(new Set(allRows.flatMap(function (r) { return [r.method_a, r.method_b]; }))).filter(Boolean).sort();
        populateSelect("filter-cell", cells);
        populateSelect("filter-metric", metrics);
        populateSelect("filter-method-any", methods);
        populateSelect("filter-method-a", methods);
        populateSelect("filter-method-b", methods);
        readQueryParams();

        if (!window.Tabulator) {
          tableEl.innerHTML = "<p>Error: local Tabulator failed to load.</p>";
          return;
        }
        table = new window.Tabulator(tableEl, {
          data: allRows,
          layout: "fitDataStretch",
          height: "640px",
          placeholder: "No contrasts match the current filters.",
          pagination: false,
          movableColumns: true,
          headerWordWrap: true,
          columnDefaults: { headerHozAlign: "left", resizable: true, headerSort: false },
          columns: [
            { title: "Cell", field: "cell", width: 64, frozen: true },
            { title: "Metric", field: "metric", width: 68, frozen: true },
            { title: "Contrast (A vs B)", field: "contrast", width: 130, formatter: formatContrastCell },
            { title: "n", field: "n", width: 44, hozAlign: "right" },
            { title: "HL Δ [95% CI]", field: "hl_ci", width: 170 },
            { title: "p_raw", field: "p_raw", width: 64, formatter: sigFormatter, hozAlign: "right" },
            { title: "p_Holm (all pairs)", field: "p_holm_all", width: 120, formatter: sigFormatter, hozAlign: "right" },
            { title: "p_Holm (primary)", field: "p_holm_primary", width: 120, formatter: sigFormatter, hozAlign: "right" },
            { title: "MDE flag", field: "power_mde_flag", width: 92 },
            { title: "Primary", field: "primary_only_significant", width: 70, formatter: function (c) { return c.getValue() ? "yes" : "—"; } },
            { title: "PE", field: "practical_equivalent", width: 44 },
            { title: "Block", field: "block", width: 76 }
          ],
          rowFormatter: function (row) {
            if (row.getData().significant_all) row.getElement().classList.add("sig-row");
          }
        });
        ["filter-cell", "filter-metric", "filter-method-any", "filter-method-a", "filter-method-b"].forEach(function (id) {
          var el = document.getElementById(id);
          if (el) el.addEventListener("change", applyFilters);
        });
        ["filter-significant", "filter-underpowered"].forEach(function (id) {
          var el = document.getElementById(id);
          if (el) el.addEventListener("change", applyFilters);
        });
        document.getElementById("filter-reset").addEventListener("click", resetFilters);
        document.getElementById("export-csv").addEventListener("click", exportCsv);
        applyFilters();
      })
      .catch(function (err) {
        console.error(err);
        tableEl.innerHTML = '<div class="error-box">Could not load contrast data from <code>' + escapeHtml(cfg.dataUrl) + '</code>: ' + escapeHtml(err.message) + "</div>";
        var count = document.getElementById("results-count");
        if (count) count.textContent = "Data load failed";
      });
  });
})();
