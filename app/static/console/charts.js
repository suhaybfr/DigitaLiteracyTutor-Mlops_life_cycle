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

  window.Charts = { diverging, hbars, table, legend, tip };
})();
