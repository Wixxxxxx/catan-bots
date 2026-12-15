/*
 * Small SVG chart kit for the almanac.
 *
 * Every chart lives in a card with a title, an optional legend and a table
 * view, and re-renders when its card changes width. Marks carry hover and
 * keyboard-focus tooltips. Text is set with textContent only.
 */
const Viz = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const COLORS = {
    accent: () => css("--accent"),
    muted: () => css("--muted"),
    reference: () => css("--reference"),
    grid: () => css("--hairline"),
    axis: () => css("--axis"),
    text: () => css("--text-primary"),
    surface: () => css("--surface-1"),
  };
  const SEA_RAMP = ["#e8f1fb", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
  const DIVERGING = { negative: "#2370cd", neutral: "#efe9dc", positive: "#a63d1f" };

  const pct = (v, digits = 0) => `${(100 * v).toFixed(digits)}%`;
  const num = (v, digits = 1) =>
    v === null || v === undefined ? "—" : Number(v).toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });
  const int = (v) => Number(v).toLocaleString();

  function el(tag, attrs = {}, parent = null) {
    const node = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (parent) parent.appendChild(node);
    return node;
  }

  function text(parent, x, y, content, attrs = {}) {
    const node = el("text", { x, y, ...attrs }, parent);
    node.textContent = content;
    return node;
  }

  function html(tag, className, content) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (content !== undefined) node.textContent = content;
    return node;
  }

  // ---------- tooltip ----------

  const tooltip = {
    node: null,
    show(event, title, rows) {
      this.node ??= document.getElementById("tooltip");
      const node = this.node;
      node.replaceChildren(html("div", "tt-title", title));
      for (const row of rows) {
        const line = html("div", "tt-row");
        if (row.color) {
          const key = html("span", "tt-key");
          key.style.background = row.color;
          line.appendChild(key);
        }
        line.appendChild(html("b", "", row.value));
        line.appendChild(html("span", "", row.label));
        node.appendChild(line);
      }
      const rect = event.target.getBoundingClientRect();
      const x = event.clientX ?? rect.left + rect.width / 2;
      const y = event.clientY ?? rect.top;
      node.classList.add("visible");
      const width = node.offsetWidth;
      node.style.left = `${Math.min(window.innerWidth - width - 8, x + 14)}px`;
      node.style.top = `${Math.max(8, y - node.offsetHeight - 10)}px`;
    },
    hide() {
      this.node?.classList.remove("visible");
    },
  };

  /** Make a group a hoverable, focusable mark with a tooltip. */
  function mark(parent, title, rows, label) {
    const group = el("g", { class: "mark", tabindex: 0, role: "img", "aria-label": label ?? `${title}: ${rows.map((r) => `${r.label} ${r.value}`).join(", ")}` }, parent);
    const show = (event) => tooltip.show(event, title, rows);
    group.addEventListener("pointerenter", show);
    group.addEventListener("pointermove", show);
    group.addEventListener("pointerleave", () => tooltip.hide());
    group.addEventListener("focus", show);
    group.addEventListener("blur", () => tooltip.hide());
    return group;
  }

  // ---------- shapes ----------

  /** A horizontal bar with a rounded right end and a square base. */
  function hbar(parent, x0, x1, y, height, color) {
    const r = Math.min(4, Math.max(0, x1 - x0), height / 2);
    const d = `M${x0},${y} H${x1 - r} Q${x1},${y} ${x1},${y + r} V${y + height - r} Q${x1},${y + height} ${x1 - r},${y + height} H${x0} Z`;
    return el("path", { d, fill: color, class: "paint" }, parent);
  }

  /** A vertical column with a rounded top and a square base. */
  function vbar(parent, x, y0, y1, width, color) {
    const r = Math.min(4, Math.max(0, y0 - y1), width / 2);
    const d = `M${x},${y0} V${y1 + r} Q${x},${y1} ${x + r},${y1} H${x + width - r} Q${x + width},${y1} ${x + width},${y1 + r} V${y0} Z`;
    return el("path", { d, fill: color, class: "paint" }, parent);
  }

  function niceMax(value, step) {
    return Math.max(step, Math.ceil(value / step) * step);
  }

  // ---------- cards ----------

  const registry = new Set();
  const observer = new ResizeObserver((entries) => {
    for (const entry of entries) entry.target.__draw?.();
  });

  /**
   * Add a chart card.
   * @param {HTMLElement} container where the card goes
   * @param {object} spec title, subtitle, legend [{label, color, line}], draw(div), table {columns, rows}
   */
  function card(container, spec) {
    const node = html("div", "card");
    const head = html("div", "card-head");
    const titles = html("div");
    titles.appendChild(html("h3", "", spec.title));
    if (spec.subtitle) titles.appendChild(html("p", "subtitle", spec.subtitle));
    head.appendChild(titles);
    const toggle = html("button", "table-toggle", "Table");
    toggle.type = "button";
    toggle.setAttribute("aria-pressed", "false");
    head.appendChild(toggle);
    node.appendChild(head);
    if (spec.legend?.length) {
      const legend = html("div", "legend");
      for (const item of spec.legend) {
        const entry = html("span");
        const key = html("i", item.line ? "line" : "");
        key.style.background = item.color;
        entry.append(key, document.createTextNode(item.label));
        legend.appendChild(entry);
      }
      node.appendChild(legend);
    }
    const chart = html("div", "chart");
    const table = spec.table ? buildTable(spec.table) : html("p", "", "No table.");
    table.hidden = true;
    node.append(chart, table);
    toggle.addEventListener("click", () => {
      const showTable = table.hidden;
      table.hidden = !showTable;
      chart.hidden = showTable;
      toggle.textContent = showTable ? "Chart" : "Table";
      toggle.setAttribute("aria-pressed", String(showTable));
    });
    container.appendChild(node);
    let lastWidth = 0;
    chart.__draw = () => {
      const width = chart.clientWidth;
      if (!width || width === lastWidth) return;
      lastWidth = width;
      chart.replaceChildren();
      spec.draw(chart, width);
    };
    observer.observe(chart);
    registry.add(chart);
    chart.__draw();
    return node;
  }

  function buildTable({ columns, rows }) {
    const table = html("table", "data");
    const head = table.createTHead().insertRow();
    for (const column of columns) head.appendChild(html("th", "", column.label));
    const body = table.createTBody();
    for (const row of rows) {
      const tr = body.insertRow();
      for (const column of columns) tr.appendChild(html("td", "", String(column.value(row))));
    }
    return table;
  }

  // ---------- horizontal win-rate bars ----------

  /**
   * Win rate per group with 95% interval whiskers and a 25% reference line.
   * rows: [{label, rate, low, high, n}]
   */
  function rateBars(div, width, rows, { labelWidth = 110, chance = 0.25 } = {}) {
    const rowH = 30, barH = 16, top = 22, bottom = 22;
    const height = top + rows.length * rowH + bottom;
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, height }, div);
    const x0 = labelWidth, x1 = width - 44;
    const step = (x1 - x0) / (Math.max(chance, ...rows.map((r) => r.high)) * 1.05 / 0.1) >= 40 ? 0.1 : 0.2;
    const max = niceMax(Math.max(chance, ...rows.map((r) => r.high)) * 1.05, step);
    const x = (v) => x0 + (v / max) * (x1 - x0);
    for (let t = 0; t <= max + 1e-9; t += step) {
      el("line", { x1: x(t), x2: x(t), y1: top - 4, y2: height - bottom, stroke: COLORS.grid(), "stroke-width": 1 }, svg);
      text(svg, x(t), height - 6, pct(t), { "text-anchor": "middle" });
    }
    rows.forEach((row, i) => {
      const y = top + i * rowH + (rowH - barH) / 2;
      text(svg, x0 - 8, y + barH / 2 + 4, row.label, { "text-anchor": "end" });
      const g = mark(svg, row.label, [
        { label: "win rate", value: pct(row.rate, 1), color: COLORS.accent() },
        { label: "95% interval", value: `${pct(row.low, 1)}–${pct(row.high, 1)}` },
        { label: "players", value: int(row.n) },
      ]);
      el("rect", { class: "hit", x: x0, y: y - 6, width: x1 - x0, height: barH + 12, fill: "transparent" }, g);
      hbar(g, x0, Math.max(x0 + 1, x(row.rate)), y, barH, COLORS.accent());
      const cy = y + barH / 2;
      el("line", { x1: x(row.low), x2: x(row.high), y1: cy, y2: cy, stroke: COLORS.text(), "stroke-width": 1.5, opacity: 0.55 }, g);
      for (const v of [row.low, row.high]) el("line", { x1: x(v), x2: x(v), y1: cy - 4, y2: cy + 4, stroke: COLORS.text(), "stroke-width": 1.5, opacity: 0.55 }, g);
      text(g, Math.max(x(row.rate), x(row.high)) + 6, cy + 4, pct(row.rate), { class: "value" });
    });
    el("line", { x1: x(chance), x2: x(chance), y1: top - 6, y2: height - bottom, stroke: COLORS.reference(), "stroke-width": 1 }, svg);
    text(svg, x(chance), top - 9, `even split ${pct(chance)}`, { "text-anchor": "middle" });
    el("line", { x1: x0, x2: x0, y1: top - 4, y2: height - bottom, stroke: COLORS.axis(), "stroke-width": 1 }, svg);
  }

  // ---------- grouped horizontal bars: two series ----------

  /**
   * Two series per row (winners vs everyone else).
   * rows: [{label, a, b}], series: [{label}, {label}]
   */
  function pairBars(div, width, rows, { labelWidth = 110, format = (v) => num(v), series = ["Winners", "Everyone else"] } = {}) {
    const barH = 11, gap = 2, rowH = 2 * barH + gap + 12, top = 6, bottom = 22;
    const height = top + rows.length * rowH + bottom;
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, height }, div);
    const raw = Math.max(...rows.flatMap((r) => [r.a, r.b]), 1e-9);
    const x0 = labelWidth, x1 = width - 44;
    const max = niceTicks(raw, Math.floor((x1 - x0) / 56));
    const x = (v) => x0 + (v / max.top) * (x1 - x0);
    for (const t of max.ticks) {
      el("line", { x1: x(t), x2: x(t), y1: top, y2: height - bottom, stroke: COLORS.grid() }, svg);
      text(svg, x(t), height - 6, format(t), { "text-anchor": "middle" });
    }
    rows.forEach((row, i) => {
      const y = top + i * rowH + 6;
      text(svg, x0 - 8, y + barH + 4, row.label, { "text-anchor": "end" });
      const g = mark(svg, row.label, [
        { label: series[0], value: format(row.a), color: COLORS.accent() },
        { label: series[1], value: format(row.b), color: COLORS.muted() },
      ]);
      el("rect", { class: "hit", x: x0, y: y - 4, width: x1 - x0, height: 2 * barH + gap + 8, fill: "transparent" }, g);
      hbar(g, x0, Math.max(x0 + 1, x(row.a)), y, barH, COLORS.accent());
      hbar(g, x0, Math.max(x0 + 1, x(row.b)), y + barH + gap, barH, COLORS.muted());
      text(g, x(row.a) + 6, y + barH - 1, format(row.a), { class: "value" });
    });
    el("line", { x1: x0, x2: x0, y1: top, y2: height - bottom, stroke: COLORS.axis() }, svg);
  }

  /** Round an axis maximum up to a clean value; at most `count` steps. */
  function niceTicks(max, count = 5) {
    const exponent = Math.pow(10, Math.floor(Math.log10(max)));
    const steps = [1, 2, 2.5, 5, 10, 20, 25, 50].map((m) => m * exponent);
    const step = steps.find((s) => max / s <= Math.max(1, count)) ?? 100 * exponent;
    const top = Math.ceil(max / step) * step;
    const ticks = [];
    for (let t = 0; t <= top + step / 1e6; t += step) ticks.push(Number(t.toFixed(10)));
    return { top, ticks };
  }

  // ---------- single-series horizontal bars ----------

  function bars(div, width, rows, { labelWidth = 130, format = (v) => int(v), name = "count" } = {}) {
    const rowH = 26, barH = 14, top = 6, bottom = 22;
    const height = top + rows.length * rowH + bottom;
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, height }, div);
    const x0 = labelWidth, x1 = width - 50;
    const ticks = niceTicks(Math.max(...rows.map((r) => r.value), 1e-9), Math.floor((x1 - x0) / 64));
    const x = (v) => x0 + (v / ticks.top) * (x1 - x0);
    for (const t of ticks.ticks) {
      el("line", { x1: x(t), x2: x(t), y1: top, y2: height - bottom, stroke: COLORS.grid() }, svg);
      text(svg, x(t), height - 6, format(t), { "text-anchor": "middle" });
    }
    rows.forEach((row, i) => {
      const y = top + i * rowH + (rowH - barH) / 2;
      text(svg, x0 - 8, y + barH / 2 + 4, row.label, { "text-anchor": "end" });
      const g = mark(svg, row.label, [{ label: name, value: format(row.value), color: COLORS.accent() }]);
      el("rect", { class: "hit", x: x0, y: y - 5, width: x1 - x0, height: barH + 10, fill: "transparent" }, g);
      hbar(g, x0, Math.max(x0 + 1, x(row.value)), y, barH, COLORS.accent());
      text(g, x(row.value) + 6, y + barH / 2 + 4, format(row.value), { class: "value" });
    });
    el("line", { x1: x0, x2: x0, y1: top, y2: height - bottom, stroke: COLORS.axis() }, svg);
  }

  // ---------- vertical columns, with optional expected markers ----------

  function columns(div, width, rows, { format = (v) => int(v), expected = null, name = "count", height = 220, yFormat = format } = {}) {
    const top = 12, bottom = 26, left = 48, right = 8;
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, height }, div);
    const ticks = niceTicks(Math.max(...rows.map((r) => Math.max(r.value, r.expected ?? 0)), 1e-9));
    const y = (v) => height - bottom - (v / ticks.top) * (height - top - bottom);
    const band = (width - left - right) / rows.length;
    const barW = Math.min(24, band - 4);
    for (const t of ticks.ticks) {
      el("line", { x1: left, x2: width - right, y1: y(t), y2: y(t), stroke: COLORS.grid() }, svg);
      text(svg, left - 6, y(t) + 4, yFormat(t), { "text-anchor": "end" });
    }
    rows.forEach((row, i) => {
      const cx = left + band * i + band / 2;
      const tipRows = [{ label: name, value: format(row.value), color: COLORS.accent() }];
      if (row.expected !== undefined) tipRows.push({ label: "expected", value: format(row.expected), color: COLORS.reference() });
      const g = mark(svg, row.label, tipRows);
      el("rect", { class: "hit", x: cx - band / 2, y: top, width: band, height: height - top - bottom, fill: "transparent" }, g);
      vbar(g, cx - barW / 2, y(0), Math.min(y(0) - 1, y(row.value)), barW, COLORS.accent());
      if (row.expected !== undefined) {
        el("line", { x1: cx - barW / 2 - 4, x2: cx + barW / 2 + 4, y1: y(row.expected), y2: y(row.expected), stroke: COLORS.reference(), "stroke-width": 2, "stroke-linecap": "round" }, g);
      }
      const every = Math.ceil(30 / band);
      if (i % every === 0) text(svg, cx, height - 8, row.label, { "text-anchor": "middle" });
    });
    el("line", { x1: left, x2: width - right, y1: y(0), y2: y(0), stroke: COLORS.axis() }, svg);
  }

  // ---------- heatmap ----------

  function luminance(hex) {
    const c = hex.replace("#", "").match(/../g).map((h) => parseInt(h, 16) / 255).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  }

  function mix(a, b, t) {
    const pa = a.replace("#", "").match(/../g).map((h) => parseInt(h, 16));
    const pb = b.replace("#", "").match(/../g).map((h) => parseInt(h, 16));
    return `#${pa.map((v, i) => Math.round(v + (pb[i] - v) * t).toString(16).padStart(2, "0")).join("")}`;
  }

  function sequential(t) {
    const scaled = Math.max(0, Math.min(1, t)) * (SEA_RAMP.length - 1);
    const i = Math.min(SEA_RAMP.length - 2, Math.floor(scaled));
    return mix(SEA_RAMP[i], SEA_RAMP[i + 1], scaled - i);
  }

  function diverging(t) {
    const v = Math.max(-1, Math.min(1, t));
    return v < 0 ? mix(DIVERGING.neutral, DIVERGING.negative, -v) : mix(DIVERGING.neutral, DIVERGING.positive, v);
  }

  /**
   * rows/cols: [{key, label}], value(rowKey, colKey) -> number
   */
  function heatmap(div, width, { rows, cols, value, format = (v) => int(v), divergingScale = false, rowTitle = "", colTitle = "", name = "value" }) {
    const left = 92, top = 40, cell = Math.min(64, (width - left - 8) / cols.length), cellH = 34;
    const height = top + rows.length * cellH + 8;
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, height }, div);
    const values = rows.flatMap((r) => cols.map((c) => value(r.key, c.key)));
    const extent = divergingScale ? Math.max(...values.map(Math.abs), 1e-9) : Math.max(...values, 1e-9);
    if (colTitle) text(svg, left + (cell * cols.length) / 2, 12, colTitle, { "text-anchor": "middle" });
    cols.forEach((c, j) => text(svg, left + j * cell + cell / 2, top - 8, c.label, { "text-anchor": "middle" }));
    rows.forEach((r, i) => {
      text(svg, left - 8, top + i * cellH + cellH / 2 + 4, r.label, { "text-anchor": "end" });
      cols.forEach((c, j) => {
        const v = value(r.key, c.key);
        const fill = divergingScale ? diverging(v / extent) : sequential(v / extent);
        const g = mark(svg, `${r.label} → ${c.label}`, [{ label: name, value: format(v) }]);
        el("rect", { x: left + j * cell + 1, y: top + i * cellH + 1, width: cell - 2, height: cellH - 2, rx: 4, fill, class: "paint" }, g);
        const ink = luminance(fill) > 0.32 ? "#0b0b0b" : "#ffffff";
        if (cell >= 40) text(g, left + j * cell + cell / 2, top + i * cellH + cellH / 2 + 4, format(v), { "text-anchor": "middle", style: `fill:${ink}` });
      });
    });
    if (rowTitle) text(svg, 4, top - 8, rowTitle, {});
  }

  // ---------- dot plot: two series on one axis ----------

  function dotPlot(div, width, rows, { labelWidth = 110, format = (v) => num(v, 0), axisLabel = "", series = ["Winners", "Everyone else"] } = {}) {
    const rowH = 30, top = 8, bottom = 34;
    const height = top + rows.length * rowH + bottom;
    const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, height }, div);
    const values = rows.flatMap((r) => [r.a, r.b]).filter((v) => v !== null);
    const x0 = labelWidth, x1 = width - 30;
    const ticks = niceTicks(Math.max(...values, 1), Math.floor((x1 - x0) / 50));
    const x = (v) => x0 + (v / ticks.top) * (x1 - x0);
    for (const t of ticks.ticks) {
      el("line", { x1: x(t), x2: x(t), y1: top, y2: height - bottom, stroke: COLORS.grid() }, svg);
      text(svg, x(t), height - bottom + 16, format(t), { "text-anchor": "middle" });
    }
    if (axisLabel) text(svg, (x0 + x1) / 2, height - 4, axisLabel, { "text-anchor": "middle" });
    rows.forEach((row, i) => {
      const cy = top + i * rowH + rowH / 2;
      text(svg, x0 - 8, cy + 4, row.label, { "text-anchor": "end" });
      if (row.a === null || row.b === null) return;
      const g = mark(svg, row.label, [
        { label: series[0], value: format(row.a), color: COLORS.accent() },
        { label: series[1], value: format(row.b), color: COLORS.muted() },
      ]);
      el("rect", { class: "hit", x: x0, y: cy - 12, width: x1 - x0, height: 24, fill: "transparent" }, g);
      el("line", { x1: x(row.a), x2: x(row.b), y1: cy, y2: cy, stroke: COLORS.axis(), "stroke-width": 2 }, g);
      el("circle", { cx: x(row.b), cy, r: 5, fill: COLORS.muted(), stroke: COLORS.surface(), "stroke-width": 2, class: "paint" }, g);
      el("circle", { cx: x(row.a), cy, r: 5, fill: COLORS.accent(), stroke: COLORS.surface(), "stroke-width": 2, class: "paint" }, g);
    });
  }

  return { card, rateBars, pairBars, bars, columns, heatmap, dotPlot, pct, num, int, html, el, text, COLORS };
})();
