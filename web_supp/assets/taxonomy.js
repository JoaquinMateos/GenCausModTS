/* Taxonomy map: deterministic SVG/DOM tree with collapsible sub-families. */
(function () {
  "use strict";

  function parseJsonScript(id, fallback) {
    var el = document.getElementById(id);
    if (!el) return fallback;
    try { return JSON.parse(el.textContent); }
    catch (err) { console.error("Could not parse " + id, err); return fallback; }
  }
  function escHtml(v) {
    return String(v == null ? "" : v)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function escAttr(v) { return escHtml(v); }

  document.addEventListener("DOMContentLoaded", function () {
    var graphData = parseJsonScript("taxonomy-graph-data", { elements: [] });
    var methods = parseJsonScript("methods-data", []);
    var mapEl = document.getElementById("taxonomy-map");
    var mapFrame = document.getElementById("taxonomy-map-frame");
    var viewport = document.getElementById("taxonomy-viewport");
    var drawer = document.getElementById("method-drawer");
    var workspace = document.getElementById("taxonomy-workspace");
    if (!mapEl || !drawer) return;

    var methodById = {};
    methods.forEach(function (m) { methodById[m.id] = m; });

    var graphNodes = (graphData.elements || []).filter(function (el) { return !el.data.source; }).map(function (el) { return el.data; });
    var graphNodeById = {};
    graphNodes.forEach(function (n) { graphNodeById[n.id] = n; });

    var paradigmOrder = [];
    var branchByParadigm = {};
    var subByBranch = {};
    var graphMethodBySub = {};
    var graphDirectMethodsByBranch = {};
    var graphMethodByMethodId = {};

    graphNodes.forEach(function (n) {
      if (n.type === "paradigm") {
        paradigmOrder.push(n);
        branchByParadigm[n.id] = [];
      }
    });
    graphNodes.forEach(function (n) {
      if (n.type === "branch") {
        var p = n.parent || "par:III";
        if (!branchByParadigm[p]) branchByParadigm[p] = [];
        branchByParadigm[p].push(n);
        subByBranch[n.id] = [];
        graphDirectMethodsByBranch[n.id] = [];
      }
    });
    graphNodes.forEach(function (n) {
      if (n.type === "subbranch") {
        var bid = "branch:" + n.branch_code;
        if (!subByBranch[bid]) subByBranch[bid] = [];
        subByBranch[bid].push(n);
        graphMethodBySub[n.id] = [];
      }
    });
    graphNodes.forEach(function (n) {
      if (n.type === "method") {
        graphMethodByMethodId[n.method_id] = n;
        var sid = n.subbranch ? "sub:" + n.subbranch : "";
        if (sid && graphMethodBySub[sid]) {
          graphMethodBySub[sid].push(n);
        } else {
          var directBranchId = "branch:" + n.branch;
          if (!graphDirectMethodsByBranch[directBranchId]) graphDirectMethodsByBranch[directBranchId] = [];
          graphDirectMethodsByBranch[directBranchId].push(n);
        }
      }
    });

    var branchSubIds = {};
    graphNodes.forEach(function (n) {
      if (n.type === "branch") branchSubIds[n.id] = (subByBranch[n.id] || []).map(function (s) { return s.id; });
    });
    var paradigmSubIds = {};
    paradigmOrder.forEach(function (p) {
      var ids = [];
      (branchByParadigm[p.id] || []).forEach(function (b) {
        ids = ids.concat(branchSubIds[b.id] || []);
      });
      paradigmSubIds[p.id] = ids;
    });

    // Layout geometry in CSS pixels (the map has a fixed 1074px canvas).
    var COLS = {
      paradigm: { x: 8, w: 200 },
      branch: { x: 232, w: 215 },
      sub: { x: 475, w: 285 },
      method: { x: 790, w: 272 }
    };
    var MAP_WIDTH = 1074;
    var H = { paradigm: 84, branch: 36, branchWithQuestion: 70, sub: 36, method: 28 };
    var GAP_SUB = 5, GAP_BRANCH = 10, GAP_PARADIGM = 20, PAD_Y = 16;
    var METHOD_ROW = 32;

    var expandedSubs = new Set();
    var collapsedSubs = new Set();
    var expandedDirectBranches = new Set();
    var collapsedDirectBranches = new Set();
    var activeMethodId = null;
    var lastFocusedElement = null;
    var savedViewportScrollLeft = 0;
    var currentMapScale = 1;
    var lastState = { narrowFilter: false };
    var mapGeometry = { edges: [] };

    function paradigmCode(branchCode) {
      if (!branchCode) return "";
      if (branchCode === "OBS") return "OBS";
      return branchCode.split(".")[0];
    }
    function subParadigmCode(subNode) {
      return paradigmCode(subNode.branch_code);
    }
    function graphMethodFor(m) {
      return graphMethodByMethodId[m.id] || null;
    }
    function methodGraphNodeId(m) {
      var g = graphMethodFor(m);
      return g ? g.id : "method:" + m.id;
    }

    function methodMatches(m, state) {
      if (state.paradigms.indexOf(m.paradigm) === -1) return false;
      if (state.branch && m.branch !== state.branch) return false;
      if (state.assumption && (m.assumption_tags || []).indexOf(state.assumption) === -1) return false;
      if (state.level && (m.pearl_levels || []).indexOf(state.level) === -1) return false;
      if (state.ct && !m.ct) return false;
      if (state.search) {
        var hay = [
          m.name, m.paradigm, m.branch_label, m.subbranch_label, m.object_returned,
          m.assumptions, m.guarantee, m.ambiguity, m.notes,
          m.role, m.registry_name, (m.cells || []).join(" "),
          (m.assumption_tags || []).join(" "),
          (m.placements || []).map(function (p) { return p.reason; }).join(" ")
        ].join(" ").toLowerCase();
        if (hay.indexOf(state.search) === -1) return false;
      }
      return true;
    }

    function readState() {
      function val(id) { var el = document.getElementById(id); return el ? el.value.trim() : ""; }
      var checkedParadigms = Array.from(document.querySelectorAll(".tax-paradigm"))
        .filter(function (c) { return c.checked; }).map(function (c) { return c.value; });
      var ctEl = document.getElementById("tax-ct");
      var state = {
        search: val("tax-search").toLowerCase(),
        branch: val("tax-branch"),
        assumption: val("tax-assumption"),
        level: val("tax-level"),
        ct: !!(ctEl && ctEl.checked),
        paradigms: checkedParadigms
      };
      state.secondaryCount = (state.branch ? 1 : 0) + (state.assumption ? 1 : 0) +
        (state.level ? 1 : 0) + (state.ct ? 1 : 0);
      state.narrowFilter = !!(state.search || state.secondaryCount);
      state.defaultParadigms = checkedParadigms.length === 3;
      state.filterActive = state.narrowFilter || !state.defaultParadigms;
      return state;
    }

    function isSubExpanded(subId, state, hasMethods) {
      if (!hasMethods) return false;
      if (state.narrowFilter) return !collapsedSubs.has(subId);
      return expandedSubs.has(subId);
    }

    function isDirectBranchExpanded(branchId, state, hasMethods) {
      if (!hasMethods) return false;
      if (state.narrowFilter) return !collapsedDirectBranches.has(branchId);
      return expandedDirectBranches.has(branchId);
    }

    function setDirectBranchExpanded(branchId, expand, state) {
      if (state.narrowFilter) {
        if (expand) collapsedDirectBranches.delete(branchId);
        else collapsedDirectBranches.add(branchId);
      } else if (expand) {
        expandedDirectBranches.add(branchId);
      } else {
        expandedDirectBranches.delete(branchId);
      }
    }

    function edgePath(x1, y1, x2, y2) {
      var dx = Math.max(26, (x2 - x1) * 0.42);
      return "M" + x1 + " " + y1 + " C" + (x1 + dx) + " " + y1 + " " + (x2 - dx) + " " + y2 + " " + x2 + " " + y2;
    }

    function activePathInfo() {
      var info = { nodes: new Set(), edges: new Set() };
      if (!activeMethodId) return info;
      var m = methodById[activeMethodId];
      var g = graphMethodFor(m || {});
      if (!m || !g) return info;
      var sub = g.subbranch ? graphNodeById["sub:" + g.subbranch] : null;
      var branch = sub ? graphNodeById["branch:" + sub.branch_code] : graphNodeById["branch:" + g.branch];
      var paradigm = branch ? graphNodeById[branch.parent] : null;
      var chain = [paradigm, branch, sub, g].filter(Boolean);
      chain.forEach(function (n) { info.nodes.add(n.id); });
      for (var i = 0; i + 1 < chain.length; i += 1) {
        info.edges.add(chain[i].id + "->" + chain[i + 1].id);
      }
      return info;
    }

    function renderMap() {
      var state = lastState;
      var matching = methods.filter(function (m) { return methodMatches(m, state); });
      var matchingById = {};
      matching.forEach(function (m) { matchingById[m.id] = m; });

      var layout = [];
      var visibleSubIds = new Set();
      var visibleSubCount = 0;
      var cursor = PAD_Y;

      paradigmOrder.forEach(function (p) {
        var pBranches = (branchByParadigm[p.id] || []).map(function (b) {
          var bSubs = (subByBranch[b.id] || []).map(function (s) {
            var subAllGraphMethods = graphMethodBySub[s.id] || [];
            var matches = subAllGraphMethods.map(function (gm) { return methodById[gm.method_id]; }).filter(Boolean)
              .filter(function (m) { return !!matchingById[m.id]; });
            var visible = matches.length > 0 || (!state.filterActive && subAllGraphMethods.length === 0);
            if (!visible) return null;
            visibleSubIds.add(s.id);
            return { node: s, matchingMethods: matches, allMethods: subAllGraphMethods };
          }).filter(Boolean);
          var directGraph = graphDirectMethodsByBranch[b.id] || [];
          var directMatches = directGraph.map(function (gm) { return methodById[gm.method_id]; }).filter(Boolean)
            .filter(function (m) { return !!matchingById[m.id]; });
          if (!bSubs.length && !directMatches.length) return null;
          return { node: b, subs: bSubs, directGraph: directGraph, directMatches: directMatches };
        }).filter(Boolean);
        if (!pBranches.length) return;
        layout.push({ paradigm: p, branches: pBranches });
      });

      // If a filter is active, hide structural nodes without matching methods.
      if (state.filterActive) {
        layout = layout.filter(function (p) {
          return p.branches.some(function (b) { return b.subs.length > 0 || b.directMatches.length > 0; });
        });
      }

      var nodesHtml = [];
      var edgesHtml = [];
      var edgeList = [];
      var active = activePathInfo();

      function pushMethodNode(gm, m, pCode, mx, my) {
        var methodTitle = m.name + (m.ct ? " (continuous-time)" : "") + " — select for assumptions and provenance";
        nodesHtml.push(
          '<button type="button" class="tax-node tax-node--method p-' + pCode +
          (activeMethodId === m.id ? " is-active" : "") + (active.nodes.has(gm.id) ? " is-path" : "") + '"' +
          ' style="left:' + mx + 'px;top:' + my + 'px;width:' + COLS.method.w + 'px;height:' + H.method + 'px"' +
          ' data-node-id="' + escAttr(gm.id) + '" data-node-type="method" data-method-id="' + escAttr(m.id) + '"' +
          ' title="' + escAttr(methodTitle) + '">' +
          '<span class="tax-node-label">' + escHtml(m.name) + '</span>' +
          '<span class="tax-node-meta">' + (m.ct ? "CT" : "") + '</span>' +
          '</button>'
        );
      }

      function placeAndDraw(paradigmLayout) {
        var p = paradigmLayout.paradigm;
        var pStart = cursor;
        var pCode = paradigmCode(p.paradigm_code);
        var branchBoxes = [];
        var pDirectToggleIds = [];

        paradigmLayout.branches.forEach(function (bLayout, bi) {
          var b = bLayout.node;
          var bStart = cursor;
          var subBoxes = [];
          var bCode = paradigmCode(b.branch_code);

          bLayout.subs.forEach(function (sLayout, si) {
            var s = sLayout.node;
            var matches = sLayout.matchingMethods;
            var hasMethods = sLayout.allMethods.length > 0;
            var expanded = isSubExpanded(s.id, state, hasMethods);
            var shownMethods = expanded ? matches : [];
            var shownGraphMethods = sLayout.allMethods.filter(function (gm) {
              return shownMethods.some(function (m) { return m.id === gm.method_id; });
            });
            // When not narrow-filtered, expanded shows all matching methods (same paradigm => all).
            if (expanded && !state.narrowFilter) {
              shownGraphMethods = sLayout.allMethods.slice();
            }
            var n = shownGraphMethods.length;
            var bodyH = n ? (n * H.method + (n - 1) * 4) : 0;
            var slotH = n ? Math.max(H.sub, bodyH + 16) : H.sub;
            var slotTop = cursor;
            var subBoxY = slotTop + Math.round((slotH - H.sub) / 2);
            var methodY = slotTop + Math.round((slotH - bodyH) / 2);

            var subX = COLS.sub.x;
            var subNode = { id: s.id, type: "subbranch", x: subX, y: subBoxY, w: COLS.sub.w, h: H.sub, paradigmCode: subParadigmCode(s) };
            subBoxes.push({ node: s, box: subNode });
            visibleSubCount += 1;

            var subTitle = s.label + (hasMethods ? (state.narrowFilter && matches.length !== sLayout.allMethods.length
              ? " — " + matches.length + " matching method" + (matches.length === 1 ? "" : "s")
              : " — " + sLayout.allMethods.length + " method" + (sLayout.allMethods.length === 1 ? "" : "s") + "; select to " + (expanded ? "collapse" : "expand"))
              : " — no benchmarked methods");
            var meta = hasMethods ? String(matches.length) + (expanded ? " ▾" : " ▸") : "0";
            var subCls = "tax-node--sub" + (expanded ? " is-expanded" : "") + (hasMethods ? "" : " is-empty") + (active.nodes.has(s.id) ? " is-path" : "");
            nodesHtml.push(
              '<button type="button" class="tax-node ' + subCls + ' p-' + subParadigmCode(s) + '"' +
              ' style="left:' + subX + 'px;top:' + subBoxY + 'px;width:' + COLS.sub.w + 'px;height:' + H.sub + 'px"' +
              ' data-node-id="' + escAttr(s.id) + '" data-node-type="subbranch" data-sub-id="' + escAttr(s.id) + '"' +
              ' data-toggle-ids="' + escAttr(s.id) + '"' +
              (hasMethods ? ' aria-expanded="' + (expanded ? "true" : "false") + '"' : ' disabled') +
              ' title="' + escAttr(subTitle) + '">' +
              '<span class="tax-node-label">' + escHtml(s.label) + '</span>' +
              '<span class="tax-node-meta">' + escHtml(meta) + '</span>' +
              '</button>'
            );

            // Method nodes and sub -> method edges
            shownGraphMethods.forEach(function (gm, mi) {
              var m = methodById[gm.method_id];
              if (!m) return;
              var my = methodY + mi * (H.method + 4);
              var mx = COLS.method.x;
              pushMethodNode(gm, m, subParadigmCode(s), mx, my);
              var edgeKey = s.id + "->" + gm.id;
              edgeList.push({
                from: s.id, to: gm.id,
                d: edgePath(subX + COLS.sub.w, subBoxY + H.sub / 2, mx, my + H.method / 2),
                active: active.edges.has(edgeKey)
              });
            });

            cursor += slotH;
            if (si < bLayout.subs.length - 1) cursor += GAP_SUB;
          });

          // Branches without sub-families attach their methods directly to the
          // branch node; they start collapsed and expand on branch selection.
          var directHasMethods = bLayout.directGraph.length > 0;
          var directExpanded = isDirectBranchExpanded(b.id, state, directHasMethods);
          var directBoxes = [];
          if (bLayout.directMatches.length && directExpanded) {
            var shownDirect = bLayout.directMatches.map(function (m) {
              return bLayout.directGraph.find(function (gm) { return gm.method_id === m.id; });
            }).filter(Boolean);
            if (shownDirect.length) {
              if (bLayout.subs.length) cursor += GAP_SUB;
              var dBodyH = shownDirect.length * H.method + (shownDirect.length - 1) * 4;
              var dSlotH = Math.max(H.sub, dBodyH + 16);
              var dSlotTop = cursor;
              var dStartY = dSlotTop + Math.round((dSlotH - dBodyH) / 2);
              var dmx = COLS.method.x;
              shownDirect.forEach(function (gm, di) {
                var m = methodById[gm.method_id];
                if (!m) return;
                var my = dStartY + di * (H.method + 4);
                pushMethodNode(gm, m, bCode, dmx, my);
                directBoxes.push({ node: gm, x: dmx, y: my });
              });
              cursor += dSlotH;
            }
          }

          var branchHasQuestion = !!(b.question && (subByBranch[b.id] || []).length > 1);
          var branchNodeH = branchHasQuestion ? H.branchWithQuestion : H.branch;
          var branchStackH = cursor - bStart;
          var branchBoxY;
          if (branchStackH < branchNodeH) {
            branchBoxY = bStart;
            cursor = bStart + branchNodeH;
          } else {
            branchBoxY = bStart + Math.round((branchStackH - branchNodeH) / 2);
          }
          var branchX = COLS.branch.x;
          var branchBox = { id: b.id, type: "branch", x: branchX, y: branchBoxY, w: COLS.branch.w, h: branchNodeH, paradigmCode: bCode };
          var branchMethodsCount = 0;
          bLayout.subs.forEach(function (sL) { branchMethodsCount += sL.matchingMethods.length; });
          branchMethodsCount += bLayout.directMatches.length;
          var branchToggleIds = bLayout.subs.filter(function (sL) { return sL.allMethods.length > 0; }).map(function (sL) { return sL.node.id; });
          var branchHasDirectToggle = directHasMethods && (bLayout.directMatches.length > 0 || !state.filterActive);
          var branchDirectExpanded = isDirectBranchExpanded(b.id, state, branchHasDirectToggle);
          var branchHasToggle = branchToggleIds.length > 0 || branchHasDirectToggle;
          var branchHasMethods = branchMethodsCount > 0;
          var branchAllExpanded = branchHasToggle &&
            branchToggleIds.every(function (id) { return isSubExpanded(id, state, true); }) &&
            (!branchHasDirectToggle || branchDirectExpanded);
          var branchTitle = b.label + (branchHasQuestion ? " — " + b.question : "") + " — " + branchMethodsCount + " matching methods";
          nodesHtml.push(
            '<button type="button" class="tax-node tax-node--branch p-' + bCode + (branchHasQuestion ? " has-question" : "") + (active.nodes.has(b.id) ? " is-path" : "") + '"' +
            ' style="left:' + branchX + 'px;top:' + branchBoxY + 'px;width:' + COLS.branch.w + 'px;height:' + branchNodeH + 'px"' +
            ' data-node-id="' + escAttr(b.id) + '" data-node-type="branch"' +
            ' data-toggle-ids="' + escAttr(branchToggleIds.join("|")) + '"' +
            (branchHasDirectToggle ? ' data-direct-toggle-id="' + escAttr(b.id) + '"' : '') +
            (branchHasMethods ? ' title="' + escAttr(branchTitle + (branchHasToggle ? "; select to expand or collapse" : "")) + '"' : ' disabled title="' + escAttr(branchTitle + "; no methods") + '"') + '>' +
            '<span class="tax-node-label">' + escHtml(b.label) + '</span>' +
            '<span class="tax-node-meta">' + branchMethodsCount + (branchHasToggle ? (branchAllExpanded ? " ▾" : " ▸") : "") + '</span>' +
            (branchHasQuestion ? '<span class="tax-node-question">' + escHtml(b.question) + '</span>' : '') +
            '</button>'
          );
          if (branchHasDirectToggle) pDirectToggleIds.push(b.id);
          branchBoxes.push({ node: b, box: branchBox, subs: subBoxes });

          // Branch → sub and Branch → direct-method edges.
          subBoxes.forEach(function (sb) {
            var edgeKey = b.id + "->" + sb.node.id;
            edgeList.push({
              from: b.id, to: sb.node.id,
              d: edgePath(branchX + COLS.branch.w, branchBoxY + branchNodeH / 2, COLS.sub.x, sb.box.y + H.sub / 2),
              active: active.edges.has(edgeKey)
            });
          });
          directBoxes.forEach(function (db) {
            var edgeKey = b.id + "->" + db.node.id;
            edgeList.push({
              from: b.id, to: db.node.id,
              d: edgePath(branchX + COLS.branch.w, branchBoxY + branchNodeH / 2, db.x, db.y + H.method / 2),
              active: active.edges.has(edgeKey)
            });
          });
          cursor += GAP_BRANCH;
        });
        // Remove trailing branch gap before computing paradigm box
        cursor -= GAP_BRANCH;
        var pStackH = cursor - pStart;
        var pBoxY;
        if (pStackH < H.paradigm) {
          pBoxY = pStart;
          cursor = pStart + H.paradigm;
        } else {
          pBoxY = pStart + Math.round((pStackH - H.paradigm) / 2);
        }
        branchBoxes.forEach(function (bb) {
          var edgeKey = p.id + "->" + bb.node.id;
          edgeList.push({
            from: p.id, to: bb.node.id,
            d: edgePath(COLS.paradigm.x + COLS.paradigm.w, pBoxY + H.paradigm / 2, COLS.branch.x, bb.box.y + bb.box.h / 2),
            active: active.edges.has(edgeKey)
          });
        });
        var pX = COLS.paradigm.x;
        var pToggleIds = paradigmSubIds[p.id] || [];
        var pMethodsCount = 0;
        paradigmLayout.branches.forEach(function (bL) {
          bL.subs.forEach(function (sL) { pMethodsCount += sL.matchingMethods.length; });
          pMethodsCount += bL.directMatches.length;
        });
        var pVisibleSubToggleIds = pToggleIds.filter(function (id) { return visibleSubIds.has(id); });
        var pHasSubToggle = pVisibleSubToggleIds.length > 0;
        var pHasDirectToggle = pDirectToggleIds.length > 0;
        var pHasToggle = pHasSubToggle || pHasDirectToggle;
        var pAllExpanded = pHasToggle &&
          pVisibleSubToggleIds.every(function (id) { return isSubExpanded(id, state, true); }) &&
          pDirectToggleIds.every(function (id) { return isDirectBranchExpanded(id, state, true); });
        nodesHtml.push(
          '<button type="button" class="tax-node tax-node--paradigm has-question p-' + pCode + (active.nodes.has(p.id) ? " is-path" : "") + '"' +
          ' style="left:' + pX + 'px;top:' + pBoxY + 'px;width:' + COLS.paradigm.w + 'px;height:' + H.paradigm + 'px"' +
          ' data-node-id="' + escAttr(p.id) + '" data-node-type="paradigm"' +
          ' data-toggle-ids="' + escAttr(pVisibleSubToggleIds.join("|")) + '"' +
          ' data-direct-toggle-ids="' + escAttr(pDirectToggleIds.join("|")) + '"' +
          ' title="' + escAttr(p.label + (p.question ? " — " + p.question : "") + " — " + pMethodsCount + " matching methods") + '">' +
          '<span class="tax-node-label">' + escHtml(p.label) + '</span>' +
          '<span class="tax-node-meta">' + pMethodsCount + (pHasToggle ? (pAllExpanded ? " ▾" : " ▸") : "") + '</span>' +
          (p.question ? '<span class="tax-node-question">' + escHtml(p.question) + '</span>' : '') +
          '</button>'
        );

        cursor += GAP_PARADIGM;
      }

      layout.forEach(placeAndDraw);
      if (layout.length) cursor -= GAP_PARADIGM;
      var mapHeight = Math.max(140, cursor + PAD_Y);

      // Update edge HTML after all boxes are positioned. (Paths were already computed above.)
      edgeList.forEach(function (e) {
        edgesHtml.push('<path class="taxonomy-edge' + (e.active ? " is-active" : "") + '" data-from="' + escAttr(e.from) + '" data-to="' + escAttr(e.to) + '" d="' + e.d + '"></path>');
      });

      var countEl = document.getElementById("tax-count");
      if (countEl) {
        countEl.textContent = matching.length === methods.length
          ? methods.length + " methods"
          : matching.length + " of " + methods.length + " methods";
      }

      if (!layout.length || (state.filterActive && !matching.length)) {
        mapEl.classList.add("is-empty");
        mapEl.style.height = "";
        mapEl.innerHTML = '<p class="taxonomy-map-empty">No methods match the current filters. Adjust the search or reset the filters to see the taxonomy.</p>';
        mapGeometry = { edges: [] };
        fitMapToViewport();
        return;
      }

      mapEl.classList.remove("is-empty");
      mapEl.style.height = mapHeight + "px";
      mapEl.innerHTML =
        '<svg class="taxonomy-edges" width="' + MAP_WIDTH + '" height="' + mapHeight + '" viewBox="0 0 ' + MAP_WIDTH + ' ' + mapHeight + '" aria-hidden="true">' +
        edgesHtml.join("") + '</svg>' + nodesHtml.join("");
      mapGeometry = { edges: edgeList };
      fitMapToViewport();
    }

    function applyFilters(opts) {
      opts = opts || {};
      if (opts.resetCollapsed) collapsedSubs.clear();
      var st = readState();
      lastState = st;
      var countBadge = document.getElementById("tax-filter-count");
      if (countBadge) {
        countBadge.hidden = st.secondaryCount === 0;
        countBadge.textContent = String(st.secondaryCount);
      }
      var scrollTop = viewport ? viewport.scrollTop : 0;
      var scrollLeft = viewport ? viewport.scrollLeft : 0;
      renderMap();
      if (viewport) {
        viewport.scrollTop = scrollTop;
        viewport.scrollLeft = scrollLeft;
      }
    }

    function fitMapToViewport() {
      if (!viewport || !mapFrame || !mapEl) return;
      var sideBySide = !!(workspace && workspace.classList.contains("drawer-open") &&
        window.matchMedia("(min-width: 1241px)").matches);
      var isEmpty = mapEl.classList.contains("is-empty");
      if (isEmpty) {
        currentMapScale = 1;
        mapEl.style.transform = "";
        mapFrame.style.width = "";
        mapFrame.style.height = "";
        return;
      }
      var available = viewport.clientWidth;
      var scale = 1;
      if (sideBySide && available > 0 && available < MAP_WIDTH) {
        scale = Math.max(0.78, available / MAP_WIDTH);
      }
      currentMapScale = scale;
      var naturalHeight = parseFloat(mapEl.style.height) || mapEl.offsetHeight || 0;
      mapEl.style.transform = scale === 1 ? "" : "scale(" + scale + ")";
      mapFrame.style.width = Math.round(MAP_WIDTH * scale) + "px";
      mapFrame.style.height = Math.round(naturalHeight * scale) + "px";
    }

    function revealActiveMethodNode() {
      if (!viewport) return;
      var activeEl = mapEl.querySelector(".tax-node--method.is-active");
      if (!activeEl) return;
      var nodeLeft = activeEl.offsetLeft * currentMapScale;
      var nodeWidth = activeEl.offsetWidth * currentMapScale;
      var pad = 14;
      var viewLeft = viewport.scrollLeft;
      var viewRight = viewLeft + viewport.clientWidth;
      if (nodeLeft >= viewLeft + pad && nodeLeft + nodeWidth <= viewRight - pad) return;
      var maxScroll = Math.max(0, MAP_WIDTH * currentMapScale - viewport.clientWidth);
      var target = nodeLeft + nodeWidth / 2 - viewport.clientWidth / 2;
      viewport.scrollLeft = Math.max(0, Math.min(maxScroll, target));
    }

    function renderDrawer(m) {
      if (!drawer || !m) return;
      var drawerKicker = document.getElementById("drawer-kicker");
      var drawerTitle = document.getElementById("drawer-title");
      var drawerBody = document.getElementById("drawer-body");
      var kickerParts = [];
      if (m.paradigm) kickerParts.push(m.paradigm);
      if (m.branch) kickerParts.push(m.branch + " " + (m.branch_label || ""));
      if (m.subbranch) kickerParts.push(m.subbranch + " " + (m.subbranch_label || ""));
      drawerKicker.textContent = kickerParts.join(" — ") || "Method details";
      drawerTitle.textContent = m.name;
      var html = [];
      html.push('<div class="drawer-actions">');
      if (m.in_benchmark !== false) html.push('<a class="text-link" href="' + escAttr(m.links.results) + '">View in S6 Results</a>');
      if (m.assumption_table_label) html.push('<a class="text-link" href="' + escAttr(m.links.s3) + '">S3 assumptions</a>');
      if (m.placements && m.placements.length) html.push('<a class="text-link" href="' + escAttr(m.links.s2) + '">S2 placement</a>');
      html.push('</div>');

      html.push('<dl class="kv">');
      html.push('<dt>Paradigm</dt><dd>' + escHtml(m.paradigm || "—") + '</dd>');
      html.push('<dt>Branch</dt><dd>' + escHtml((m.branch ? m.branch + " " : "") + (m.branch_label || "—")) + '</dd>');
      html.push('<dt>Sub-family</dt><dd>' + escHtml((m.subbranch ? m.subbranch + " " : "") + (m.subbranch_label || "—")) + '</dd>');
      if (m.object_returned) html.push('<dt>Object returned</dt><dd>' + escHtml(m.object_returned) + '</dd>');
      html.push('<dt>Pearl level</dt><dd>' + ((m.pearl_levels && m.pearl_levels.length) ? escHtml(m.pearl_levels.join(", ")) : "—") + '</dd>');
      html.push('<dt>Continuous time</dt><dd>' + (m.ct ? "Yes (CT support)" : "No") + '</dd>');
      if (m.registry) {
        var roleText = String(m.role || "—").replace(/_/g, " ").replace(/\b\w/g, function (c) { return c.toUpperCase(); });
        var cellsText = (m.cells && m.cells.length) ? "; cells: " + m.cells.join(", ") : "";
        html.push('<dt>Role</dt><dd>' + escHtml(roleText + cellsText) + '</dd>');
        html.push('<dt>Provenance</dt><dd>' + escHtml((m.provenance && m.provenance.declared) || "—") + " declared → " + escHtml((m.provenance && m.provenance.implementation) || "—") + " implementation</dd>");
        if (m.interface) html.push('<dt>Interface</dt><dd>' + escHtml(m.interface) + '</dd>');
        if (m.native_metrics) html.push('<dt>Native metrics</dt><dd>' + escHtml(m.native_metrics) + '</dd>');
        if (m.source) html.push('<dt>Source</dt><dd>' + escHtml(m.source) + '</dd>');
      }
      if (m.assumption_tags && m.assumption_tags.length) {
        html.push('<dt>Assumption tags</dt><dd>' + escHtml(m.assumption_tags.join(", ")) + '</dd>');
      }
      html.push('</dl>');

      html.push('<div class="drawer-section"><h3>Taxonomy placement &amp; rationale</h3>');
      if (m.placements && m.placements.length) {
        m.placements.forEach(function (p) {
          html.push('<p><strong>Home:</strong> ' + (p.home_html || escHtml(p.home)) + '<br><strong>Alternative considered:</strong> ' + (p.alternative_html || escHtml(p.alternative)) +
            '<br><strong>Decisive reason:</strong> ' + (p.reason_html || escHtml(p.reason)) +
            (p.table_number ? ' <span class="muted small">(Table ' + escHtml(p.table_number) + ')</span>' : '') + '</p>');
        });
      } else {
        html.push('<p class="muted">No non-obvious placement note is recorded for this method in Tables S4–S5.</p>');
      }
      html.push('</div>');

      html.push('<div class="drawer-section"><h3>Assumptions, guarantee &amp; ambiguity</h3>');
      if (m.assumption_table_number) {
        html.push('<p class="muted small">Source: Table ' + escHtml(m.assumption_table_number) + '; <a href="' + escAttr(m.links.s3) + '">open in S3</a></p>');
      } else {
        html.push('<p class="muted small">No separate S3 assumptions-table row is present for this method.</p>');
      }
      html.push('<p><strong>Key assumptions / relaxations:</strong> ' + (m.assumptions_html || escHtml(m.assumptions || "—")) + '</p>');
      html.push('<p><strong>Identifiability consequence:</strong> ' + (m.guarantee_html || escHtml(m.guarantee || "—")) + '</p>');
      html.push('<p><strong>Residual ambiguity / limits:</strong> ' + (m.ambiguity_html || escHtml(m.ambiguity || "—")) + '</p>');
      if (m.notes) html.push('<p><strong>Protocol notes:</strong> ' + escHtml(m.notes) + '</p>');
      html.push('</div>');

      var vg = m.validation_gate || {};
      html.push('<div class="drawer-section"><h3>Validation gate</h3>');
      html.push('<p>' + (vg.overall_stage1_passed ? 'Stage 1 passed' : 'Stage 1 failed') +
        ': ' + escHtml(vg.overall_stage1_checks || 0) + ' checks, ' + escHtml(vg.overall_stage1_failures || 0) + ' failures; ' +
        escHtml(vg.overall_stage2_status || "Stage 2 diagnostic") + ' (' + escHtml(vg.overall_stage2_records || 0) + ' records).</p>');
      if (vg.method_stage1_checks) {
        html.push('<p class="small muted">Method-specific Stage 1 records: ' + escHtml(vg.method_stage1_checks) +
          ' checks (' + (vg.method_stage1_passed ? 'all passed' : 'check details in archive') + ') · Stage 2 records: ' +
          escHtml(vg.method_stage2_records || 0) + '</p>');
      }
      html.push('</div>');

      drawerBody.innerHTML = html.join("");
      drawer.hidden = false;
      if (window.renderSiteMath) window.renderSiteMath(drawerBody);
    }

    function ensureMethodVisible(m) {
      var g = graphMethodFor(m);
      if (!g) return;
      if (g.subbranch) {
        var subId = "sub:" + g.subbranch;
        expandedSubs.add(subId);
        collapsedSubs.delete(subId);
      } else if (g.branch) {
        var directBranchId = "branch:" + g.branch;
        expandedDirectBranches.add(directBranchId);
        collapsedDirectBranches.delete(directBranchId);
      }
      var already = false;
      mapEl.querySelectorAll(".tax-node--method").forEach(function (el) {
        if (el.getAttribute("data-method-id") === m.id) already = true;
      });
      if (!already) applyFilters();
    }

    function openMethod(methodId, opts) {
      var m = methodById[methodId];
      if (!m) return;
      if (workspace && !workspace.classList.contains("drawer-open")) {
        savedViewportScrollLeft = viewport ? viewport.scrollLeft : 0;
        workspace.classList.add("drawer-open");
        fitMapToViewport();
      }
      activeMethodId = methodId;
      if (!opts || !opts.fromMap) {
        ensureMethodVisible(m);
        // Re-render highlight state without disturbing scroll.
        applyFilters();
      } else {
        // Update active classes and active edges on the rendered map.
        var active = activePathInfo();
        mapEl.querySelectorAll(".tax-node").forEach(function (el) {
          el.classList.toggle("is-active", el.getAttribute("data-method-id") === methodId);
          el.classList.toggle("is-path", active.nodes.has(el.getAttribute("data-node-id")));
        });
        mapEl.querySelectorAll(".taxonomy-edge").forEach(function (el) {
          el.classList.toggle("is-active", active.edges.has(el.getAttribute("data-from") + "->" + el.getAttribute("data-to")));
        });
      }
      var trigger = document.activeElement && document.activeElement !== document.body ? document.activeElement : null;
      if (trigger && trigger !== document.getElementById("drawer-close")) lastFocusedElement = trigger;
      renderDrawer(m);
      var closeBtnEl = document.getElementById("drawer-close");
      if (trigger && closeBtnEl) closeBtnEl.focus();
      var activeEl = null;
      mapEl.querySelectorAll(".tax-node--method").forEach(function (el) {
        if (el.getAttribute("data-method-id") === methodId) activeEl = el;
      });
      if (activeEl && opts && opts.scroll) {
        activeEl.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
      if (window.requestAnimationFrame) window.requestAnimationFrame(revealActiveMethodNode);
      else revealActiveMethodNode();
    }

    function closeDrawer() {
      var previous = lastFocusedElement;
      var closedId = activeMethodId;
      lastFocusedElement = null;
      drawer.hidden = true;
      if (workspace) workspace.classList.remove("drawer-open");
      activeMethodId = null;
      applyFilters();
      fitMapToViewport();
      if (viewport) viewport.scrollLeft = savedViewportScrollLeft;
      var mapEquivalent = closedId ? Array.from(mapEl.querySelectorAll(".tax-node--method")).find(function (el) {
        return el.getAttribute("data-method-id") === closedId;
      }) : null;
      if (previous && document.contains(previous)) previous.focus();
      else if (mapEquivalent) mapEquivalent.focus();
    }
    function clearActiveHighlight() {
      activeMethodId = null;
    }
    var closeBtn = document.getElementById("drawer-close");
    if (closeBtn) closeBtn.addEventListener("click", closeDrawer);
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && !drawer.hidden) closeDrawer();
    });

    // Map interactions (delegated).
    mapEl.addEventListener("click", function (ev) {
      var btn = ev.target.closest ? ev.target.closest(".tax-node") : null;
      if (!btn || btn.disabled) return;
      var type = btn.getAttribute("data-node-type");
      if (type === "method") {
        openMethod(btn.getAttribute("data-method-id"), { fromMap: true });
        return;
      }
      if (type === "subbranch") {
        var subId = btn.getAttribute("data-sub-id");
        if (lastState.narrowFilter) {
          if (collapsedSubs.has(subId)) collapsedSubs.delete(subId); else collapsedSubs.add(subId);
        } else if (expandedSubs.has(subId)) expandedSubs.delete(subId); else expandedSubs.add(subId);
        applyFilters();
        return;
      }
      if (type === "branch" || type === "paradigm") {
        var raw = btn.getAttribute("data-toggle-ids") || "";
        var ids = raw ? raw.split("|").filter(function (id) { return visibleSubIdsSet().has(id); }) : [];
        var directIds = [];
        if (type === "branch") {
          var singleDirect = btn.getAttribute("data-direct-toggle-id") || "";
          if (singleDirect) directIds = [singleDirect];
        } else {
          var rawDirect = btn.getAttribute("data-direct-toggle-ids") || "";
          if (rawDirect) directIds = rawDirect.split("|").filter(Boolean);
        }
        if (!ids.length && !directIds.length) return;
        var allOpen = ids.every(function (id) { return isSubExpanded(id, lastState, true); }) &&
          directIds.every(function (id) { return isDirectBranchExpanded(id, lastState, true); });
        ids.forEach(function (id) {
          if (lastState.narrowFilter) {
            if (allOpen) collapsedSubs.add(id); else collapsedSubs.delete(id);
          } else if (allOpen) expandedSubs.delete(id); else expandedSubs.add(id);
        });
        directIds.forEach(function (id) { setDirectBranchExpanded(id, !allOpen, lastState); });
        applyFilters();
      }
    });
    function visibleSubIdsSet() {
      var set = new Set();
      mapEl.querySelectorAll(".tax-node--sub").forEach(function (el) {
        if (!el.disabled) set.add(el.getAttribute("data-sub-id"));
      });
      return set;
    }

    // Controls
    ["tax-search", "tax-branch", "tax-assumption", "tax-level", "tax-ct"].forEach(function (id) {
      var el = document.getElementById(id);
      if (!el) return;
      el.addEventListener("input", function () { applyFilters({ resetCollapsed: true }); });
      el.addEventListener("change", function () { applyFilters({ resetCollapsed: true }); });
    });
    document.querySelectorAll(".tax-paradigm").forEach(function (cb) {
      cb.addEventListener("change", function () { applyFilters({ resetCollapsed: false }); });
    });
    var resetBtn = document.getElementById("tax-reset");
    if (resetBtn) resetBtn.addEventListener("click", function () {
      ["tax-search", "tax-branch", "tax-assumption", "tax-level"].forEach(function (id) {
        var el = document.getElementById(id); if (el) el.value = "";
      });
      var ctEl = document.getElementById("tax-ct"); if (ctEl) ctEl.checked = false;
      document.querySelectorAll(".tax-paradigm").forEach(function (cb) { cb.checked = true; });
      expandedSubs.clear();
      collapsedSubs.clear();
      expandedDirectBranches.clear();
      collapsedDirectBranches.clear();
      applyFilters();
    });
    var expandAllBtn = document.getElementById("tax-expand-all");
    if (expandAllBtn) expandAllBtn.addEventListener("click", function () {
      collapsedSubs.clear();
      expandedSubs.clear();
      collapsedDirectBranches.clear();
      expandedDirectBranches.clear();
      graphNodes.forEach(function (n) {
        if (n.type === "subbranch" && (graphMethodBySub[n.id] || []).length) expandedSubs.add(n.id);
        if (n.type === "branch" && (graphDirectMethodsByBranch[n.id] || []).length) expandedDirectBranches.add(n.id);
      });
      applyFilters();
    });
    var collapseAllBtn = document.getElementById("tax-collapse-all");
    if (collapseAllBtn) collapseAllBtn.addEventListener("click", function () {
      expandedSubs.clear();
      expandedDirectBranches.clear();
      if (lastState.narrowFilter) {
        graphNodes.forEach(function (n) {
          if (n.type === "subbranch" && (graphMethodBySub[n.id] || []).length) collapsedSubs.add(n.id);
          if (n.type === "branch" && (graphDirectMethodsByBranch[n.id] || []).length) collapsedDirectBranches.add(n.id);
        });
      } else {
        collapsedSubs.clear();
        collapsedDirectBranches.clear();
      }
      applyFilters();
    });

    // Fallback table search + buttons.
    var tableSearch = document.getElementById("method-table-search");
    function filterMethodTable() {
      var term = (tableSearch && tableSearch.value || "").trim().toLowerCase();
      document.querySelectorAll("#method-table tbody tr").forEach(function (row) {
        var hay = row.getAttribute("data-search") || row.textContent.toLowerCase();
        row.style.display = (!term || hay.indexOf(term) !== -1) ? "" : "none";
      });
    }
    if (tableSearch) tableSearch.addEventListener("input", filterMethodTable);
    document.querySelectorAll(".method-open").forEach(function (btn) {
      btn.addEventListener("click", function () { openMethod(btn.getAttribute("data-method-id"), { scroll: false }); });
    });

    window.addEventListener("resize", function () {
      fitMapToViewport();
      if (!drawer.hidden) {
        if (window.requestAnimationFrame) window.requestAnimationFrame(revealActiveMethodNode);
        else revealActiveMethodNode();
      }
    });

    // Initial render, optional deep link (?method=<id|name|registry name>).
    applyFilters();
    try {
      var qp = new URLSearchParams(window.location.search);
      var want = qp.get("method");
      if (want) {
        var target = methods.find(function (m) {
          return m.id === want || m.name.toLowerCase() === want.toLowerCase() ||
            (m.registry_name || "").toLowerCase() === want.toLowerCase();
        });
        if (target) openMethod(target.id, { scroll: true });
      }
    } catch (err) { /* no query params */ }
  });
})();
