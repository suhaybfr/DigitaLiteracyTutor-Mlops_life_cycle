"use strict";
/* Dependency-free SVG charts for the MLOps Console.
 * Rules (dataviz method): validated categorical slots 1-3, one axis per chart, thin marks
 * with rounded data ends, 2px surface ring on overlapping dots, legends for >= 2 series,
 * per-mark hover + keyboard tooltips, and text inserted via textContent only. */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  // Charts render at the container's real pixel width so text stays 1:1 at any card size
  const widthOf = c => Math.max(360, Math.round((c && c.clientWidth) || 720));
  const renders = new Map();
  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      for (const [c, fn] of renders) if (c.isConnected && c.offsetParent !== null) fn();
    }, 150);
  });
  function remember(container, fn) { renders.set(container, fn); fn(); }

  function svg(tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, String(v));
    if (text !== undefined) n.textContent = text;
    return n;
  }

  // ---------------------------------------------------------------- tooltip
  const tip = {
    el: null,
    show(evt, title, rows) {
      if (!this.el) this.el = document.getElementById("tooltip");
      if (!this.el) return;
      const t = document.createElement("div");
      t.className = "tt-title";
      t.textContent = title;
      const body = [t];
      for (const r of rows) {
        const row = document.createElement("div");
        row.className = "tt-row";
        const key = document.createElement("span");
        key.className = "tt-key";
        key.style.background = r.color || "var(--ink)";
        const val = document.createElement("b");
        val.textContent = r.value;
        const lab = document.createElement("span");
        lab.textContent = r.label;
        row.append(key, val, lab);
        body.push(row);
      }
      this.el.replaceChildren(...body);
      this.el.hidden = false;
      let x, y;
      if (evt && evt.clientX !== undefined && evt.type !== "focus") {
        x = evt.clientX; y = evt.clientY;
      } else {
        const r = evt.target.getBoundingClientRect();
        x = r.left + r.width / 2; y = r.top;
      }
      const bw = this.el.offsetWidth, bh = this.el.offsetHeight;
      this.el.style.left = Math.min(window.innerWidth - bw - 8, x + 14) + "px";
      this.el.style.top = Math.max(8, y - bh - 10) + "px";
    },
    hide() { if (this.el) this.el.hidden = true; },
  };

  function bindTip(node, title, rowsFn) {
    node.setAttribute("tabindex", "0");
    node.setAttribute("role", "img");
    const rows = rowsFn();
    node.setAttribute("aria-label", title + ": " + rows.map(r => r.label + " " + r.value).join(", "));
    const on = e => { tip.show(e, title, rowsFn()); node.classList.add("on"); };
    const off = () => { tip.hide(); node.classList.remove("on"); };
    node.addEventListener("pointermove", on);
    node.addEventListener("pointerleave", off);
    node.addEventListener("focus", on);
    node.addEventListener("blur", off);
  }

  function legend(container, series, shape) {
    if (!container) return;
    container.replaceChildren(...series.map(s => {
      const span = document.createElement("span");
      const i = document.createElement("i");
      if (shape === "square") i.className = "sq";
      i.style.background = s.color;
      span.append(i, document.createTextNode(s.label));
      return span;
    }));
  }

  function niceDomain(values, pad, clamp) {
    const v = values.filter(x => x !== null && x !== undefined && Number.isFinite(x));
    if (!v.length) return [0, 1];
    let lo = Math.min(...v), hi = Math.max(...v);
    const span = Math.max(hi - lo, 0.01);
    lo -= span * pad; hi += span * pad;
    if (clamp) { lo = Math.max(clamp[0], lo); hi = Math.min(clamp[1], hi); }
    return [lo, hi];
  }

  function hbarPath(x0, x1, y, h, r) {
    // Bar from x0 to x1 with only the data end (x1) rounded
    const dir = x1 >= x0 ? 1 : -1;
    const len = Math.abs(x1 - x0);
    const rr = Math.min(r, len, h / 2);
    if (len < 0.5) return "";
    const xe = x1 - dir * rr;
    return [
      "M", x0, y, "H", xe,
      "Q", x1, y, x1, y + rr,
      "V", y + h - rr,
      "Q", x1, y + h, xe, y + h,
      "H", x0, "Z",
    ].join(" ");
  }

  // ------------------------------------------------- dot rows (per-row zoomed scale)
  // rows: [{label, sub, points:[{series, value, err}], higherIsBetter, fmt}]
  function dotRowsDraw(W, container, { rows, series, rowHeight = 46, showErr = false }) {
    const colors = Object.fromEntries(series.map(s => [s.key, s.color]));
    const names = Object.fromEntries(series.map(s => [s.key, s.label]));
    const labelW = Math.min(190, Math.round(W * 0.3)), right = 70, x0 = labelW, x1 = W - right;
    const H = rows.length * rowHeight + 8;
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "group" });
    rows.forEach((row, i) => {
      const y = 8 + i * rowHeight + rowHeight / 2;
      const vals = row.points.flatMap(p => (showErr && p.err ? [p.value - p.err, p.value + p.err] : [p.value]));
      const [lo, hi] = niceDomain(vals, 0.35, [0, row.max ?? 1]);
      const sx = v => x0 + ((v - lo) / (hi - lo)) * (x1 - x0);
      root.append(svg("text", { x: 0, y: y - 2, class: "row-label" }, row.label));
      if (row.sub) root.append(svg("text", { x: 0, y: y + 13, class: "axis-text" }, row.sub));
      root.append(svg("line", { x1: x0, x2: x1, y1: y, y2: y, stroke: "var(--grid)", "stroke-width": 1 }));
      root.append(svg("text", { x: x0, y: y + 18, class: "axis-text", "text-anchor": "start" }, row.fmt(lo)));
      root.append(svg("text", { x: x1, y: y + 18, class: "axis-text", "text-anchor": "end" }, row.fmt(hi)));
      const valid = row.points.filter(p => p.value !== null && p.value !== undefined);
      const bestVal = valid.length
        ? (row.higherIsBetter ? Math.max(...valid.map(p => p.value)) : Math.min(...valid.map(p => p.value)))
        : null;
      row.points.forEach((p, j) => {
        if (p.value === null || p.value === undefined) return;
        const yy = showErr ? y + (j - (row.points.length - 1) / 2) * 9 : y;
        if (showErr && p.err) {
          root.append(svg("line", { x1: sx(p.value - p.err), x2: sx(p.value + p.err), y1: yy, y2: yy, stroke: colors[p.series], "stroke-width": 2, "stroke-linecap": "round" }));
        }
        root.append(svg("circle", { cx: sx(p.value), cy: yy, r: 6, fill: colors[p.series], stroke: "var(--surface)", "stroke-width": 2 }));
      });
      const best = valid.find(p => p.value === bestVal);
      if (best) {
        root.append(svg("text", { x: W, y: y + 4, "text-anchor": "end", "font-weight": 600 }, "★ " + row.fmt(best.value)));
      }
      const hit = svg("rect", { x: 0, y: y - rowHeight / 2, width: W, height: rowHeight, class: "hit" });
      bindTip(hit, row.label, () => row.points.map(p => ({
        color: colors[p.series],
        label: names[p.series] + (p.value === bestVal ? " ★" : ""),
        value: p.value === null || p.value === undefined ? "n/a" : row.fmt(p.value) + (showErr && p.err ? " ± " + row.fmt(p.err) : ""),
      })));
      root.append(hit);
    });
    container.replaceChildren(root);
  }

  // ------------------------------------------------- line chart (crosshair tooltip)
  function linesDraw(W, container, { xs, xFmt, series, yFmt }) {
    const left = 46, right = 150, top = 10, bottom = 30, H = 230;
    const all = series.flatMap(s => s.values).filter(v => v !== null && v !== undefined);
    const [lo, hi] = niceDomain(all, 0.25, [0, 1]);
    const sx = i => left + (xs.length === 1 ? 0.5 : i / (xs.length - 1)) * (W - left - right);
    const sy = v => top + (1 - (v - lo) / (hi - lo)) * (H - top - bottom);
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H });
    for (let k = 0; k <= 4; k++) {
      const v = lo + ((hi - lo) * k) / 4;
      root.append(svg("line", { x1: left, x2: W - right, y1: sy(v), y2: sy(v), stroke: "var(--grid)" }));
      root.append(svg("text", { x: left - 6, y: sy(v) + 4, "text-anchor": "end", class: "axis-text" }, yFmt(v)));
    }
    xs.forEach((x, i) => root.append(svg("text", { x: sx(i), y: H - 8, "text-anchor": "middle", class: "axis-text" }, xFmt(x))));
    const endLabels = [];
    series.forEach(s => {
      const pts = s.values.map((v, i) => (v === null || v === undefined ? null : [sx(i), sy(v)])).filter(Boolean);
      if (!pts.length) return;
      root.append(svg("polyline", { points: pts.map(p => p.join(",")).join(" "), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round" }));
      pts.forEach(p => root.append(svg("circle", { cx: p[0], cy: p[1], r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 2 })));
      endLabels.push({ y: pts[pts.length - 1][1], text: s.label, color: s.color });
    });
    // Direct labels at line ends, nudged apart so they never collide
    endLabels.sort((a, b) => a.y - b.y);
    for (let i = 1; i < endLabels.length; i++) {
      if (endLabels[i].y - endLabels[i - 1].y < 14) endLabels[i].y = endLabels[i - 1].y + 14;
    }
    endLabels.forEach(l => root.append(svg("text", { x: W - right + 8, y: l.y + 4 }, l.text)));
    const cross = svg("line", { y1: top, y2: H - bottom, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" });
    root.append(cross);
    xs.forEach((x, i) => {
      const bw = (W - left - right) / Math.max(xs.length - 1, 1);
      const hit = svg("rect", { x: sx(i) - bw / 2, y: top, width: bw, height: H - top - bottom, class: "hit" });
      bindTip(hit, xFmt(x), () => series.map(s => ({ color: s.color, label: s.label, value: s.values[i] === null || s.values[i] === undefined ? "n/a" : yFmt(s.values[i]) })));
      hit.addEventListener("pointerenter", () => { cross.setAttribute("x1", sx(i)); cross.setAttribute("x2", sx(i)); cross.setAttribute("visibility", "visible"); });
      hit.addEventListener("pointerleave", () => cross.setAttribute("visibility", "hidden"));
      root.append(hit);
    });
    container.replaceChildren(root);
  }

  // ------------------------------------------------- dumbbell (A -> B per metric)
  // rows: [{label, a, b, higherIsBetter, fmt}]
  function dumbbellDraw(W, container, { rows, aSeries, bSeries }) {
    const labelW = Math.min(190, Math.round(W * 0.3)), right = 90, x0 = labelW, x1 = W - right, rowH = 40;
    const H = rows.length * rowH + 8;
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H });
    rows.forEach((row, i) => {
      const y = 8 + i * rowH + rowH / 2;
      root.append(svg("text", { x: 0, y: y + 4, class: "row-label" }, row.label));
      if (row.a === null || row.a === undefined || row.b === null || row.b === undefined) {
        root.append(svg("text", { x: x0, y: y + 4, class: "axis-text" }, "not available"));
        return;
      }
      const [lo, hi] = niceDomain([row.a, row.b], 1.2, [0, row.max ?? 1]);
      const sx = v => x0 + ((v - lo) / (hi - lo)) * (x1 - x0);
      root.append(svg("line", { x1: x0, x2: x1, y1: y, y2: y, stroke: "var(--grid)" }));
      root.append(svg("line", { x1: sx(row.a), x2: sx(row.b), y1: y, y2: y, stroke: "var(--axis)", "stroke-width": 3, "stroke-linecap": "round" }));
      root.append(svg("circle", { cx: sx(row.a), cy: y, r: 6, fill: aSeries.color, stroke: "var(--surface)", "stroke-width": 2 }));
      root.append(svg("circle", { cx: sx(row.b), cy: y, r: 6, fill: bSeries.color, stroke: "var(--surface)", "stroke-width": 2 }));
      const delta = row.b - row.a;
      const better = Math.abs(delta) < 1e-9 ? null : (row.higherIsBetter ? delta > 0 : delta < 0);
      const sign = delta >= 0 ? "+" : "−";
      const txt = (better === null ? "= " : better ? "▲ " : "▼ ") + sign + row.fmt(Math.abs(delta));
      root.append(svg("text", { x: W, y: y + 4, "text-anchor": "end", "font-weight": 600, style: "fill: " + (better === null ? "var(--ink)" : better ? "var(--good-text)" : "var(--bad-text)") }, txt));
      const hit = svg("rect", { x: 0, y: y - rowH / 2, width: W, height: rowH, class: "hit" });
      bindTip(hit, row.label, () => [
        { color: aSeries.color, label: aSeries.label, value: row.fmt(row.a) },
        { color: bSeries.color, label: bSeries.label, value: row.fmt(row.b) },
      ]);
      root.append(hit);
    });
    container.replaceChildren(root);
  }

  // ------------------------------------------------- diverging bars from zero
  // rows: [{label, value, detail}] value in percentage points
  function divergingDraw(W, container, { rows, posColor, negColor, fmt }) {
    const labelW = Math.min(200, Math.round(W * 0.32)), right = 60, rowH = 26, x0 = labelW, x1 = W - right;
    const H = rows.length * rowH + 24;
    const maxAbs = Math.max(1, ...rows.map(r => Math.abs(r.value)));
    const mid = x0 + (x1 - x0) / 2;
    const sx = v => mid + (v / maxAbs) * ((x1 - x0) / 2);
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H });
    root.append(svg("line", { x1: mid, x2: mid, y1: 0, y2: H - 18, stroke: "var(--axis)" }));
    root.append(svg("text", { x: x0, y: H - 4, class: "axis-text" }, "← lowers P(success)"));
    root.append(svg("text", { x: x1, y: H - 4, class: "axis-text", "text-anchor": "end" }, "raises P(success) →"));
    rows.forEach((r, i) => {
      const y = 4 + i * rowH;
      root.append(svg("text", { x: 0, y: y + 13 }, r.label));
      const d = hbarPath(mid, sx(r.value), y + 4, 12, 4);
      if (d) root.append(svg("path", { d, fill: r.value >= 0 ? posColor : negColor }));
      const lx = r.value >= 0 ? Math.max(sx(r.value), mid) + 6 : Math.min(sx(r.value), mid) - 6;
      root.append(svg("text", { x: lx, y: y + 14, "text-anchor": r.value >= 0 ? "start" : "end", class: "axis-text" }, fmt(r.value)));
      const hit = svg("rect", { x: 0, y, width: W, height: rowH, class: "hit" });
      bindTip(hit, r.label, () => [{ color: r.value >= 0 ? posColor : negColor, label: r.detail || "", value: fmt(r.value) }]);
      root.append(hit);
    });
    container.replaceChildren(root);
  }

  // ------------------------------------------------- single-series horizontal bars
  function hbarsDraw(W, container, { rows, color, fmt }) {
    const labelW = Math.min(200, Math.round(W * 0.32)), right = 60, rowH = 24, x0 = labelW, x1 = W - right;
    const max = Math.max(...rows.map(r => r.value), 1e-9);
    const H = rows.length * rowH + 4;
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H });
    rows.forEach((r, i) => {
      const y = 2 + i * rowH;
      root.append(svg("text", { x: 0, y: y + 14 }, r.label));
      const d = hbarPath(x0, x0 + (r.value / max) * (x1 - x0), y + 5, 12, 4);
      if (d) root.append(svg("path", { d, fill: color }));
      root.append(svg("text", { x: x0 + (r.value / max) * (x1 - x0) + 6, y: y + 15, class: "axis-text" }, fmt(r.value)));
      const hit = svg("rect", { x: 0, y, width: W, height: rowH, class: "hit" });
      bindTip(hit, r.label, () => [{ color, label: "importance", value: fmt(r.value) }]);
      root.append(hit);
    });
    container.replaceChildren(root);
  }

  function dotRows(container, opts) { remember(container, () => dotRowsDraw(widthOf(container), container, opts)); }

  function lines(container, opts) { remember(container, () => linesDraw(widthOf(container), container, opts)); }

  function dumbbell(container, opts) { remember(container, () => dumbbellDraw(widthOf(container), container, opts)); }

  function diverging(container, opts) { remember(container, () => divergingDraw(widthOf(container), container, opts)); }

  function hbars(container, opts) { remember(container, () => hbarsDraw(widthOf(container), container, opts)); }

  // ------------------------------------------------- table view
  function table(container, headers, rows) {
    const t = document.createElement("table");
    t.className = "table";
    const thead = document.createElement("thead");
    const tr = document.createElement("tr");
    headers.forEach(h => { const th = document.createElement("th"); th.textContent = h; tr.append(th); });
    thead.append(tr);
    const tbody = document.createElement("tbody");
    rows.forEach(r => {
      const row = document.createElement("tr");
      r.forEach((c, i) => {
        const td = document.createElement("td");
        if (c && typeof c === "object") { td.textContent = c.text; if (c.cls) td.className = c.cls; }
        else { td.textContent = c === null || c === undefined ? "—" : String(c); if (i > 0) td.className = "num"; }
        row.append(td);
      });
      tbody.append(row);
    });
    t.append(thead, tbody);
    container.replaceChildren(t);
  }

  window.Charts = { dotRows, lines, dumbbell, diverging, hbars, table, legend, tip };
})();
