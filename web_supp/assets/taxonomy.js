/* Interactive taxonomy graph + method details drawer (Cytoscape.js, local). */
(function () {
  "use strict";

  function parseJsonScript(id, fallback) {
    var el = document.getElementById(id);
    if (!el) return fallback;
    try { return JSON.parse(el.textContent); }
    catch (err) { console.error("Could not parse " + id, err); return fallback; }
  }

  document.addEventListener("DOMContentLoaded", function () {
    var graphData = parseJsonScript("taxonomy-graph-data", { elements: [] });
    var methods = parseJsonScript("methods-data", []);
    var methodById = {};
    methods.forEach(function (m) { methodById[m.id] = m; });

    var cyContainer = document.getElementById("cy");
    if (!cyContainer || !window.cytoscape) return;

    var cy = window.cytoscape({
      container: cyContainer,
      elements: graphData.elements,
      minZoom: 0.15,
      maxZoom: 2.5,
      wheelSensitivity: 0.22,
      style: [
        {
          selector: "node",
          style: {
            "font-family": "system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif",
            "font-size": 10,
            "color": "#1c1b18",
            "text-valign": "center",
            "text-halign": "center",
            "text-wrap": "wrap",
            "text-max-width": 135,
            "padding": 3,
            "border-width": 1.2,
            "border-color": "rgba(0,0,0,0.28)",
            "background-color": "#2e7d4f",
            "width": "label",
            "height": "label"
          }
        },
        {
          selector: 'node[type="paradigm"]',
          style: {
            "shape": "round-rectangle",
            "background-color": "#244b6b",
            "color": "#ffffff",
            "font-size": 11,
            "font-weight": 700,
            "text-max-width": 150,
            "padding": 7
          }
        },
        {
          selector: 'node[type="branch"]',
          style: {
            "shape": "round-rectangle",
            "background-color": "#7c9cb5",
            "color": "#111111",
            "font-size": 10,
            "font-weight": 600,
            "text-max-width": 155,
            "padding": 5
          }
        },
        {
          selector: 'node[type="subbranch"]',
          style: {
            "shape": "round-diamond",
            "background-color": "#d7c596",
            "color": "#27231a",
            "font-size": 8.6,
            "text-max-width": 145,
            "padding": 4
          }
        },
        {
          selector: 'node[type="method"]',
          style: {
            "shape": "ellipse",
            "background-color": "#2e7d4f",
            "color": "#ffffff",
            "font-size": 8.6,
            "text-max-width": 112,
            "padding": 3.5
          }
        },
        {
          selector: 'node[type="method"][?ct]',
          style: { "border-color": "#1d4d8a", "border-width": 2.4 }
        },
        {
          selector: "edge",
          style: {
            "width": 0.9,
            "line-color": "#b9b09f",
            "target-arrow-color": "#b9b09f",
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
            "arrow-scale": 0.55,
            "opacity": 0.72
          }
        },
        { selector: "node:selected", style: { "border-color": "#a46b17", "border-width": 3, "overlay-opacity": 0 } },
        { selector: "node.hidden, edge.hidden", style: { "display": "none" } },
        { selector: "node.dimmed", style: { "opacity": 0.16 } },
        { selector: "edge.dimmed", style: { "opacity": 0.12 } }
      ]
    });

    // Breadth-first hierarchy layout from paradigm roots.
    cy.layout({
      name: "breadthfirst",
      directed: true,
      roots: cy.nodes('[type="paradigm"]'),
      padding: 26,
      spacingFactor: 1.05,
      avoidOverlap: true,
      animate: false
    }).run();

    function fitVisible() {
      var visible = cy.elements().filter(function (ele) { return !ele.hasClass("hidden"); });
      if (visible.length) cy.fit(visible, 36);
    }
    document.getElementById("tax-fit").addEventListener("click", fitVisible);

    var filterIds = {
      search: "tax-search", branch: "tax-branch", assumption: "tax-assumption",
      level: "tax-level", ct: "tax-ct"
    };
    function val(id) { var el = document.getElementById(id); return el ? el.value.trim() : ""; }
    function checkedValues(sel) {
      return Array.from(document.querySelectorAll(sel)).filter(function (c) { return c.checked; }).map(function (c) { return c.value; });
    }

    var countEl = document.getElementById("tax-count");

    function methodMatches(m, state) {
      if (state.paradigms.length && state.paradigms.indexOf(m.paradigm) === -1) return false;
      if (state.branch && m.branch !== state.branch) return false;
      if (state.assumption && (m.assumption_tags || []).indexOf(state.assumption) === -1) return false;
      if (state.level && (m.pearl_levels || []).indexOf(state.level) === -1) return false;
      if (state.ct && !m.ct) return false;
      if (state.search) {
        var hay = [m.name, m.paradigm, m.branch_label, m.subbranch_label,
          m.assumptions, m.guarantee, m.ambiguity, m.notes, (m.assumption_tags || []).join(" "),
          m.placements ? m.placements.map(function (p) { return p.reason; }).join(" ") : ""]
          .join(" ").toLowerCase();
        if (hay.indexOf(state.search) === -1) return false;
      }
      return true;
    }

    function applyFilters() {
      var state = {
        search: val(filterIds.search).toLowerCase(),
        branch: val(filterIds.branch),
        assumption: val(filterIds.assumption),
        level: val(filterIds.level),
        ct: document.getElementById(filterIds.ct).checked,
        paradigms: checkedValues(".tax-paradigm")
      };
      var visibleMethodIds = {};
      var visibleParadigms = {};
      var visibleBranches = {};
      var visibleSubs = {};
      var visibleCount = 0;
      methods.forEach(function (m) {
        if (!methodMatches(m, state)) return;
        visibleCount += 1;
        visibleMethodIds["method:" + m.id] = true;
        visibleParadigms["par:" + (m.branch === "OBS" ? "OBS" : (m.branch || "").split(".")[0])] = true;
        if (m.branch) visibleBranches["branch:" + m.branch] = true;
        if (m.subbranch) visibleSubs["sub:" + m.subbranch] = true;
      });
      // If no method filters are active, show all structure nodes.
      var structuralAlways = !state.search && !state.branch && !state.assumption && !state.level && !state.ct && state.paradigms.length > 0;
      cy.batch(function () {
        cy.nodes().forEach(function (node) {
          var id = node.id();
          var type = node.data("type");
          var show = true;
          if (type === "method") show = !!visibleMethodIds[id];
          else if (type === "subbranch") show = structuralAlways || !!visibleSubs[id] || (visibleCount === 0 && false);
          else if (type === "branch") show = structuralAlways || !!visibleBranches[id];
          else if (type === "paradigm") show = structuralAlways || !!visibleParadigms[id];
          node.toggleClass("hidden", !show);
        });
        cy.edges().forEach(function (edge) {
          var show = !edge.source().hasClass("hidden") && !edge.target().hasClass("hidden");
          edge.toggleClass("hidden", !show);
        });
      });
      if (countEl) countEl.textContent = visibleCount + " of " + methods.length + " methods shown";
      if (state.search || state.branch || state.assumption || state.level || state.ct || state.paradigms.length < 3) {
        fitVisible();
      } else {
        cy.fit(undefined, 32);
      }
      // Sync fallback table visibility too
      filterMethodTable();
    }

    function filterMethodTable() {
      var input = document.getElementById("method-table-search");
      var term = (input && input.value || "").trim().toLowerCase();
      var rows = document.querySelectorAll("#method-table tbody tr");
      rows.forEach(function (row) {
        var text = row.getAttribute("data-search") || row.textContent.toLowerCase();
        row.style.display = (!term || text.indexOf(term) !== -1) ? "" : "none";
      });
    }

    Object.keys(filterIds).forEach(function (key) {
      var el = document.getElementById(filterIds[key]);
      if (!el) return;
      el.addEventListener("input", applyFilters);
      el.addEventListener("change", applyFilters);
    });
    document.querySelectorAll(".tax-paradigm").forEach(function (cb) { cb.addEventListener("change", applyFilters); });
    var reset = document.getElementById("tax-reset");
    if (reset) reset.addEventListener("click", function () {
      document.getElementById("tax-search").value = "";
      document.getElementById("tax-branch").value = "";
      document.getElementById("tax-assumption").value = "";
      document.getElementById("tax-level").value = "";
      document.getElementById("tax-ct").checked = false;
      document.querySelectorAll(".tax-paradigm").forEach(function (cb) { cb.checked = true; });
      applyFilters();
    });

    // Drawer
    var drawer = document.getElementById("method-drawer");
    var drawerTitle = document.getElementById("drawer-title");
    var drawerKicker = document.getElementById("drawer-kicker");
    var drawerBody = document.getElementById("drawer-body");

    function esc(v) {
      return String(v == null ? "" : v)
        .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
    }
    function tag(text, cls) { return '<span class="tag ' + (cls || "") + '">' + esc(text) + "</span>"; }

    function renderDrawer(m) {
      drawerKicker.textContent = (m.paradigm || "Method") + (m.branch ? " · " + m.branch : "");
      drawerTitle.textContent = m.name;
      var html = [];
      html.push('<div class="drawer-actions">');
      html.push('<a class="button small primary" href="' + esc(m.links.results) + '">Filter this method in Results Explorer</a>');
      if (m.assumption_table_label) html.push('<a class="button small" href="' + esc(m.links.s3) + '">S3 assumptions table</a>');
      if (m.placements && m.placements.length) html.push('<a class="button small" href="' + esc(m.links.s2) + '">S2 placement note</a>');
      html.push('</div>');

      html.push('<dl class="kv">');
      html.push('<dt>Paradigm</dt><dd>' + esc(m.paradigm || "—") + '</dd>');
      html.push('<dt>Branch</dt><dd>' + esc((m.branch ? m.branch + " " : "") + (m.branch_label || "—")) + '</dd>');
      html.push('<dt>Sub-family / property</dt><dd>' + esc((m.subbranch ? m.subbranch + " " : "") + (m.subbranch_label || "—")) + '</dd>');
      if (m.object_returned) html.push('<dt>Object returned</dt><dd>' + esc(m.object_returned) + '</dd>');
      html.push('<dt>Pearl causal level</dt><dd>' + ((m.pearl_levels && m.pearl_levels.length) ? m.pearl_levels.map(function (l) { return tag(l); }).join("") : "—") + '</dd>');
      html.push('<dt>Continuous time</dt><dd>' + (m.ct ? tag("CT support", "ct") : "No") + '</dd>');
      if (m.registry) {
        html.push('<dt>Role</dt><dd>' + esc(m.role || "—") + (m.cells && m.cells.length ? " · cells: " + m.cells.map(function (c) { return tag(c); }).join("") : "") + '</dd>');
        html.push('<dt>Provenance</dt><dd>' + esc((m.provenance && m.provenance.declared) || "—") + " declared → " + esc((m.provenance && m.provenance.implementation) || "—") + " implementation</dd>");
        if (m.interface) html.push('<dt>Interface</dt><dd>' + esc(m.interface) + '</dd>');
        if (m.native_metrics) html.push('<dt>Native metrics</dt><dd>' + esc(m.native_metrics) + '</dd>');
        if (m.source) html.push('<dt>Source</dt><dd>' + esc(m.source) + '</dd>');
      }
      if (m.assumption_tags && m.assumption_tags.length) {
        html.push('<dt>Assumption tags</dt><dd>' + m.assumption_tags.map(function (t) { return tag(t); }).join("") + '</dd>');
      }
      html.push('</dl>');

      html.push('<div class="drawer-section"><h3>Taxonomy placement &amp; rationale</h3>');
      if (m.placements && m.placements.length) {
        m.placements.forEach(function (p) {
          html.push('<p><strong>Home:</strong> ' + (p.home_html || esc(p.home)) + '<br><strong>Alternative considered:</strong> ' + (p.alternative_html || esc(p.alternative)) +
            '<br><strong>Decisive reason:</strong> ' + (p.reason_html || esc(p.reason)) +
            (p.table_number ? ' <span class="muted small">(Table ' + esc(p.table_number) + ')</span>' : '') + '</p>');
        });
      } else {
        html.push('<p class="muted">No non-obvious placement note is recorded for this method in Tables S4–S5.</p>');
      }
      html.push('</div>');

      html.push('<div class="drawer-section"><h3>Assumptions, guarantee &amp; ambiguity</h3>');
      if (m.assumption_table_number) {
        html.push('<p class="muted small">Source: Table ' + esc(m.assumption_table_number) + ' · <a href="' + esc(m.links.s3) + '">open in S3</a></p>');
      } else {
        html.push('<p class="muted small">No separate S3 assumptions-table row is present for this method.</p>');
      }
      html.push('<p><strong>Key assumptions / relaxations:</strong> ' + (m.assumptions_html || esc(m.assumptions || "—")) + '</p>');
      html.push('<p><strong>Identifiability consequence:</strong> ' + (m.guarantee_html || esc(m.guarantee || "—")) + '</p>');
      html.push('<p><strong>Residual ambiguity / limits:</strong> ' + (m.ambiguity_html || esc(m.ambiguity || "—")) + '</p>');
      if (m.notes) html.push('<p><strong>Protocol notes:</strong> ' + esc(m.notes) + '</p>');
      html.push('</div>');

      var vg = m.validation_gate || {};
      html.push('<div class="drawer-section"><h3>Validation gate</h3>');
      html.push('<p>' + (vg.overall_stage1_passed ? tag("Stage 1 passed", "ok") : tag("Stage 1 failed")) +
        ' ' + esc(vg.overall_stage1_checks || 0) + ' checks, ' + esc(vg.overall_stage1_failures || 0) + ' failures · ' +
        tag(esc(vg.overall_stage2_status || "Stage 2 diagnostic"), "ok") + ' (' + esc(vg.overall_stage2_records || 0) + ' records)</p>');
      if (vg.method_stage1_checks) {
        html.push('<p class="small muted">Method-specific Stage 1 records: ' + esc(vg.method_stage1_checks) +
          ' checks (' + (vg.method_stage1_passed ? 'all passed' : 'check details in archive') + ') · Stage 2 records: ' +
          esc(vg.method_stage2_records || 0) + '</p>');
      }
      html.push('<p class="small"><a href="' + esc(vg.validation_gate_artifact || "archive/outputs/validation_gate.json") + '">Open validation_gate.json</a></p>');
      html.push('</div>');

      drawerBody.innerHTML = html.join("");
      drawer.hidden = false;
      window.renderSiteMath(drawerBody);
    }

    function openMethod(methodId) {
      var m = methodById[methodId];
      if (!m) return;
      renderDrawer(m);
      var node = cy.$id("method:" + methodId);
      if (node && node.length) {
        cy.elements().unselect();
        node.select();
        cy.animate({ center: { eles: node }, zoom: Math.max(cy.zoom(), 0.7) }, { duration: 250 });
      }
    }
    function closeDrawer() {
      drawer.hidden = true;
      cy.elements().unselect();
    }
    document.getElementById("drawer-close").addEventListener("click", closeDrawer);
    document.addEventListener("keydown", function (ev) { if (ev.key === "Escape" && !drawer.hidden) closeDrawer(); });

    cy.on("tap", "node", function (evt) {
      if (evt.target.data("type") === "method") openMethod(evt.target.data("method_id"));
    });
    document.querySelectorAll(".method-open").forEach(function (btn) {
      btn.addEventListener("click", function () { openMethod(btn.getAttribute("data-method-id")); });
    });
    var tableSearch = document.getElementById("method-table-search");
    if (tableSearch) tableSearch.addEventListener("input", filterMethodTable);

    // initial state
    applyFilters();
    fitVisible();
    window.addEventListener("resize", function () { cy.resize(); });

    // Deep link: taxonomy.html?method=<id|name|registry name>
    try {
      var qp = new URLSearchParams(window.location.search);
      var want = qp.get("method");
      if (want) {
        var target = methods.find(function (m) {
          return m.id === want || m.name.toLowerCase() === want.toLowerCase() ||
            (m.registry_name || "").toLowerCase() === want.toLowerCase();
        });
        if (target) openMethod(target.id);
      }
    } catch (e) { /* no query params */ }
  });
})();
