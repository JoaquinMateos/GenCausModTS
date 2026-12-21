/* Shared site behaviour: direct KaTeX rendering, copy buttons, tabs, table filters. */
(function () {
  "use strict";

  function renderMath(root) {
    if (!window.katex) return;
    var macros = window.KATEX_MACROS || {};
    var nodes = (root || document).querySelectorAll(".math-inline, .math-display");
    nodes.forEach(function (el) {
      if (el.dataset.rendered === "true") return;
      var tex = el.textContent || "";
      if (!tex.trim()) return;
      try {
        window.katex.render(tex, el, {
          displayMode: el.dataset.display === "true" || el.classList.contains("math-display"),
          throwOnError: false,
          strict: "ignore",
          macros: macros
        });
        el.dataset.rendered = "true";
      } catch (err) {
        el.dataset.rendered = "error";
        el.classList.add("math-error");
        el.title = String(err);
      }
    });
  }

  window.renderSiteMath = renderMath;
  document.addEventListener("DOMContentLoaded", function () {
    renderMath(document);

    // Copy buttons (S1 search queries and generic [data-copy])
    document.querySelectorAll(".copy-btn, [data-copy]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var text = btn.getAttribute("data-copy");
        if (!text) return;
        var done = function () {
          var old = btn.textContent;
          btn.textContent = "Copied";
          btn.classList.add("copied");
          setTimeout(function () { btn.textContent = old; btn.classList.remove("copied"); }, 1600);
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(done).catch(function () {
            fallbackCopy(text); done();
          });
        } else {
          fallbackCopy(text); done();
        }
      });
    });

    // Generic tab widgets (S5)
    document.querySelectorAll(".tabs").forEach(function (tabList) {
      var tabs = Array.from(tabList.querySelectorAll("[data-tab]"));
      tabs.forEach(function (tab) {
        tab.addEventListener("click", function () {
          var targetId = tab.getAttribute("data-tab");
          var container = tabList.parentElement;
          container.querySelectorAll(".tab-panel").forEach(function (p) {
            p.classList.toggle("active", p.id === targetId);
          });
          tabs.forEach(function (t) {
            var active = t === tab;
            t.classList.toggle("active", active);
            t.setAttribute("aria-selected", active ? "true" : "false");
          });
          filterActiveS5Table();
        });
      });
    });

    // S5 table search
    var s5Search = document.getElementById("s5-table-search");
    if (s5Search) {
      s5Search.addEventListener("input", filterActiveS5Table);
      filterActiveS5Table();
    }
    function filterActiveS5Table() {
      var panel = document.querySelector(".tab-panel.active");
      if (!panel) return;
      var term = (s5Search && s5Search.value || "").trim().toLowerCase();
      var rows = Array.from(panel.querySelectorAll("table.data-table tbody tr"));
      var shown = 0;
      rows.forEach(function (row) {
        var match = !term || row.textContent.toLowerCase().indexOf(term) !== -1;
        row.style.display = match ? "" : "none";
        if (match) shown += 1;
      });
      var count = document.getElementById("s5-row-count");
      if (count) count.textContent = term ? (shown + " matching rows") : "";
    }
  });
})();
