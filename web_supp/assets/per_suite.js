/* S6 per-suite results: clickable benchmark tabs + suite/method/metric filters. */
(function () {
  "use strict";

  document.addEventListener("DOMContentLoaded", function () {
    var root = document.getElementById("per-suite-results");
    if (!root) return;
    var tabs = Array.from(root.querySelectorAll(".per-suite-tab"));
    var panels = Array.from(root.querySelectorAll(".per-suite-panel"));
    if (!tabs.length || !panels.length) return;

    var suiteSel = document.getElementById("ps-filter-suite");
    var methodSel = document.getElementById("ps-filter-method");
    var metricSel = document.getElementById("ps-filter-metric");
    var resetBtn = document.getElementById("ps-filter-reset");
    var exportBtn = document.getElementById("ps-export-csv");
    var countEl = document.getElementById("ps-results-count");
    var activeAnchor = null;

    function panelFor(anchor) {
      return panels.find(function (p) { return p.getAttribute("data-ps-panel") === anchor; }) || null;
    }
    function tableFor(panel) {
      return panel ? panel.querySelector("table.per-suite-table") : null;
    }
    function tabLabel(anchor) {
      var tab = tabs.find(function (t) { return t.getAttribute("data-ps-tab") === anchor; });
      return tab ? tab.textContent.trim() : anchor;
    }
    function fillSelect(sel, items, placeholder) {
      if (!sel) return;
      sel.innerHTML = "";
      var opt = document.createElement("option");
      opt.value = "";
      opt.textContent = placeholder;
      sel.appendChild(opt);
      items.forEach(function (item) {
        var o = document.createElement("option");
        o.value = item.value;
        o.textContent = item.label;
        sel.appendChild(o);
      });
      sel.value = "";
    }
    function initializeFilters(panel) {
      var table = tableFor(panel);
      if (!table) return;
      var suiteSet = {};
      var methodMap = {};
      var metricMap = {};
      table.querySelectorAll("tbody tr[data-method]").forEach(function (row) {
        var s = row.getAttribute("data-suite") || "";
        if (s) suiteSet[s] = true;
        var m = row.getAttribute("data-method") || "";
        if (m && !methodMap[m]) {
          var cell = row.querySelector(".method-cell");
          methodMap[m] = cell ? cell.textContent.trim() || m : m;
        }
      });
      table.querySelectorAll("thead th[data-metric-key]").forEach(function (th) {
        var key = th.getAttribute("data-metric-key");
        if (key && !metricMap[key]) {
          metricMap[key] = th.getAttribute("data-metric-label") || th.textContent.trim() || key;
        }
      });
      var suites = Object.keys(suiteSet).sort(function (a, b) { return a.localeCompare(b); });
      var methods = Object.keys(methodMap).sort(function (a, b) { return methodMap[a].localeCompare(methodMap[b]); });
      var metrics = Object.keys(metricMap);
      fillSelect(suiteSel, suites.map(function (s) { return { value: s, label: s }; }), "All suites");
      fillSelect(methodSel, methods.map(function (m) { return { value: m, label: methodMap[m] }; }), "All methods");
      fillSelect(metricSel, metrics.map(function (m) { return { value: m, label: metricMap[m] }; }), "All metrics");
    }
    function applyFilters() {
      var panel = panelFor(activeAnchor);
      var table = tableFor(panel);
      if (!table) return;
      var suiteVal = suiteSel ? suiteSel.value : "";
      var methodVal = methodSel ? methodSel.value : "";
      var metricVal = metricSel ? metricSel.value : "";

      // Column visibility for metric filter.
      table.querySelectorAll("thead th[data-metric-key], tbody tr[data-method] td[data-metric-key]").forEach(function (el) {
        var key = el.getAttribute("data-metric-key");
        var hide = !!metricVal && key !== metricVal;
        el.classList.toggle("ps-col-hidden", hide);
      });
      var visibleCols = 1 + table.querySelectorAll("thead th[data-metric-key]:not(.ps-col-hidden)").length;
      table.querySelectorAll("tbody tr.suite-row td").forEach(function (td) { td.colSpan = visibleCols; });

      // Row visibility for suite/method filters.
      var rows = Array.from(table.querySelectorAll("tbody tr[data-method]"));
      var shown = 0;
      rows.forEach(function (row) {
        var ok = (!suiteVal || row.getAttribute("data-suite") === suiteVal) &&
                 (!methodVal || row.getAttribute("data-method") === methodVal);
        row.classList.toggle("ps-row-hidden", !ok);
        if (ok) shown += 1;
      });
      table.querySelectorAll("tbody tr.suite-row").forEach(function (suiteRow) {
        var s = suiteRow.getAttribute("data-suite");
        var hasVisible = rows.some(function (row) {
          return row.getAttribute("data-suite") === s && !row.classList.contains("ps-row-hidden");
        });
        suiteRow.classList.toggle("ps-row-hidden", !hasVisible);
      });
      var empty = panel.querySelector(".per-suite-empty");
      if (empty) empty.hidden = shown > 0;
      if (countEl) {
        countEl.textContent = shown + " of " + rows.length + " method–suite rows shown";
      }
    }
    function resetFilters() {
      if (suiteSel) suiteSel.value = "";
      if (methodSel) methodSel.value = "";
      if (metricSel) metricSel.value = "";
      applyFilters();
    }
    function activate(anchor, opts) {
      opts = opts || {};
      var panel = panelFor(anchor);
      if (!panel) return;
      activeAnchor = anchor;
      tabs.forEach(function (tab) {
        var on = tab.getAttribute("data-ps-tab") === anchor;
        tab.classList.toggle("active", on);
        tab.setAttribute("aria-selected", on ? "true" : "false");
        tab.tabIndex = on ? 0 : -1;
      });
      panels.forEach(function (p) {
        var on = p.getAttribute("data-ps-panel") === anchor;
        p.hidden = !on;
        p.classList.toggle("active", on);
      });
      initializeFilters(panel);
      applyFilters();
      if (opts.scroll) {
        var target = panel.querySelector(".per-suite-card") || panel;
        target.scrollIntoView({ block: "start" });
      }
      if (opts.updateHash && window.history && window.history.replaceState) {
        window.history.replaceState(null, "", "#" + anchor);
      }
    }
    function hashAnchor() {
      var raw = decodeURIComponent(window.location.hash || "").replace(/^#/, "");
      if (!raw) return null;
      if (panelFor(raw)) return raw;
      var alias = {
        "ps-c1-obs": "ps-c1obs",
        "ps-c1-hid": "ps-c1hid",
        "ps-c2": "ps-c2",
        "ps-c3": "ps-c3-graph",
        "ps-c4a": "ps-c4a",
        "ps-c4b": "ps-c4b",
        "ps-c5": "ps-c5",
        "ps-c6": "ps-c6",
        "ps-c7-obs": "ps-c7obs-effect",
        "ps-c7-graph": "ps-c7graph-effect",
        "ps-c8": "ps-c8-effect"
      };
      return alias[raw] || null;
    }
    function exportCsv() {
      var panel = panelFor(activeAnchor);
      var table = tableFor(panel);
      if (!table) return;
      var metricHeaders = Array.from(table.querySelectorAll("thead th[data-metric-key]")).filter(function (th) {
        return !th.classList.contains("ps-col-hidden");
      });
      var lines = [["benchmark", "suite", "method", "metric", "median", "iqr_low", "iqr_high", "n_valid", "n_total"]];
      function csvEscape(v) {
        var s = String(v == null ? "" : v);
        if (/[",\n\r]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
        return s;
      }
      var bench = tabLabel(activeAnchor);
      table.querySelectorAll("tbody tr[data-method]").forEach(function (row) {
        if (row.classList.contains("ps-row-hidden")) return;
        var methodCell = row.querySelector(".method-cell");
        var method = methodCell ? methodCell.textContent.trim() : row.getAttribute("data-method");
        var suite = row.getAttribute("data-suite") || "";
        metricHeaders.forEach(function (th) {
          var key = th.getAttribute("data-metric-key");
          var cell = row.querySelector('td[data-metric-key="' + key + '"]');
          if (!cell) return;
          lines.push([
            bench, suite, method, th.getAttribute("data-metric-label") || key,
            cell.getAttribute("data-median") || "",
            cell.getAttribute("data-iqr-low") || "",
            cell.getAttribute("data-iqr-high") || "",
            cell.getAttribute("data-n-valid") || "",
            cell.getAttribute("data-n-total") || ""
          ]);
        });
      });
      var csv = lines.map(function (row) { return row.map(csvEscape).join(","); }).join("\n") + "\n";
      var blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
      var url = URL.createObjectURL(blob);
      var link = document.createElement("a");
      link.href = url;
      link.download = "gencausmodts_" + activeAnchor + "_filtered.csv";
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(url);
    }

    tabs.forEach(function (tab, idx) {
      tab.addEventListener("click", function () {
        activate(tab.getAttribute("data-ps-tab"), { updateHash: true });
      });
      tab.addEventListener("keydown", function (ev) {
        var nextIdx = null;
        if (ev.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
        else if (ev.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (ev.key === "Home") nextIdx = 0;
        else if (ev.key === "End") nextIdx = tabs.length - 1;
        if (nextIdx === null) return;
        ev.preventDefault();
        tabs[nextIdx].focus();
        activate(tabs[nextIdx].getAttribute("data-ps-tab"), { updateHash: true });
      });
    });
    [suiteSel, methodSel, metricSel].forEach(function (sel) {
      if (sel) sel.addEventListener("change", applyFilters);
    });
    if (resetBtn) resetBtn.addEventListener("click", resetFilters);
    if (exportBtn) exportBtn.addEventListener("click", exportCsv);
    window.addEventListener("hashchange", function () {
      var anchor = hashAnchor();
      if (anchor) activate(anchor, { scroll: true });
    });

    var initial = hashAnchor() || (tabs.find(function (t) { return t.classList.contains("active"); }) || tabs[0]).getAttribute("data-ps-tab");
    activate(initial, { scroll: !!hashAnchor() });
  });
})();
