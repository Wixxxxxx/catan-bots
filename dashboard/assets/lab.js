/*
 * Catan Lab: an interactive board that explains the dataset.
 *
 * One real board from the simulation is drawn. Clicking a tile, number,
 * intersection, port or resource selects that *kind* of thing, and the
 * inspector shows its statistics across every simulated game (boards are
 * shuffled each game, so a map position alone means nothing). Overlays
 * colour every intersection or tile by a statistic. All text is set with
 * textContent.
 */
(() => {
  const NS = "http://www.w3.org/2000/svg";
  const SIZE = 40;
  const CHANCE = 0.25;
  const RES = {
    WOOD: { label: "Wood", color: "#1faa6b", icon: "M8 1.5 12.5 8H10l3.5 5h-11L6 8H3.5zM7 13h2v2H7z" },
    BRICK: { label: "Brick", color: "#e8553a", icon: "M1.5 3.5h6v3.5h-6zM8.5 3.5h6v3.5h-6zM4.5 8.5h7v3.5h-7zM1.5 8.5h2v3.5h-2zM12.5 8.5h2v3.5h-2z" },
    SHEEP: { label: "Sheep", color: "#9bd33c", icon: "M4 10.5a3 3 0 0 1 .5-6 3.2 3.2 0 0 1 6 0 3 3 0 0 1 .5 6zM5.5 10.5v3M10 10.5v3" },
    WHEAT: { label: "Wheat", color: "#f2b52c", icon: "M8 15V3M8 5 5.5 3.5M8 5l2.5-1.5M8 8.5 5.5 7M8 8.5 10.5 7M8 12 5.5 10.5M8 12l2.5-1.5" },
    ORE: { label: "Ore", color: "#6e8bff", icon: "M1.5 13.5 6 5l3 4.5 2-3 3.5 7zM6 5l1.5 4.5" },
    DESERT: { label: "Desert", color: "#b9a57a", icon: "M2 12.5c2-2 4-2 6 0s4 2 6 0M5 8.5a3 3 0 0 1 6 0" },
  };
  const PLAYER = { RED: "#ff4d5e", BLUE: "#3d8bff", ORANGE: "#ff9f1c", WHITE: "#f2f4f8" };
  const PIPS = { 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1 };
  const ORDINAL = ["1st", "2nd", "3rd", "4th"];
  const OVERLAYS = [
    { key: "none", label: "Board only", kbd: "0" },
    { key: "pips", label: "Pips per spot", kbd: "1" },
    { key: "picks", label: "Bot pick rate", kbd: "2" },
    { key: "win", label: "Win rate by spot", kbd: "3" },
    { key: "robber", label: "Robber pressure", kbd: "4" },
  ];

  const state = { data: null, game: 0, overlay: "none", selection: null, focusPlayer: null, mode: "replay", index: 0, insight: null };
  const replaying = () => state.mode === "replay" && window.LabReplay?.available();
  const $ = (id) => document.getElementById(id);
  const pct = (v, d = 0) => `${(100 * v).toFixed(d)}%`;
  const num = (v, d = 1) => Number(v).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
  const int = (v) => Number(v).toLocaleString();
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  function svg(tag, attrs = {}, parent = null) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (parent) parent.appendChild(node);
    return node;
  }
  function stext(parent, x, y, content, attrs = {}) {
    const node = svg("text", { x, y, ...attrs }, parent);
    node.textContent = content;
    return node;
  }
  function h(tag, className, content) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (content !== undefined && content !== null) node.textContent = content;
    return node;
  }
  function icon(resource, size = 14, color = null) {
    const box = svg("svg", { width: size, height: size, viewBox: "0 0 16 16", "aria-hidden": "true" });
    svg("path", { d: RES[resource].icon, fill: "none", stroke: color ?? RES[resource].color, "stroke-width": 1.4, "stroke-linejoin": "round", "stroke-linecap": "round" }, box);
    return box;
  }

  // ---------- colour scales ----------

  function hex(c) {
    return c.replace("#", "").match(/../g).map((x) => parseInt(x, 16));
  }
  function mix(a, b, t) {
    const pa = hex(a), pb = hex(b);
    return `#${pa.map((v, i) => Math.round(v + (pb[i] - v) * Math.max(0, Math.min(1, t))).toString(16).padStart(2, "0")).join("")}`;
  }
  /** Sequential amber: dim ink to bright wheat. */
  const sequential = (t) => (t < 0.5 ? mix("#2a2416", "#c98a1c", t * 2) : mix("#c98a1c", "#ffd37a", (t - 0.5) * 2));
  /** Diverging around the even split: steel below, ember above, grey at 25%. */
  function diverging(rate, span = 0.15) {
    const t = Math.max(-1, Math.min(1, (rate - CHANCE) / span));
    return t < 0 ? mix(css("--neutral"), css("--cool"), -t) : mix(css("--neutral"), css("--accent"), t);
  }

  // ---------- tooltip ----------

  const tip = {
    show(event, title, lines) {
      const node = $("tooltip");
      node.replaceChildren(h("div", "t", title));
      for (const [value, label] of lines) {
        const row = h("div");
        row.append(h("b", "", value), document.createTextNode(` ${label}`));
        node.appendChild(row);
      }
      const r = event.target.getBoundingClientRect();
      const x = event.clientX ?? r.left + r.width / 2;
      const y = event.clientY ?? r.top;
      node.classList.add("visible");
      node.style.left = `${Math.min(innerWidth - node.offsetWidth - 8, x + 14)}px`;
      node.style.top = `${Math.max(8, y - node.offsetHeight - 12)}px`;
    },
    hide() {
      $("tooltip").classList.remove("visible");
    },
  };

  // ---------- board model ----------

  /** The current game's board, with each intersection's tiles, pips and port. */
  function boardModel() {
    const game = state.data.samples.games[state.game];
    const tiles = {};
    for (const t of game.board.tiles) tiles[t.coordinate.join(",")] = t;
    const portOf = {};
    for (const p of game.board.ports) for (const n of p.nodes) portOf[n] = p.resource;
    const spots = {};
    for (const [node, around] of Object.entries(state.data.map.topology)) {
      const list = around.map((c) => tiles[c]);
      const pips = list.reduce((s, t) => s + (t.number ? PIPS[t.number] : 0), 0);
      const resources = RESOURCE_ORDER.filter((r) => list.some((t) => t.resource === r));
      spots[node] = { node: Number(node), tiles: list, pips, mix: resources.join("+"), port: portOf[node] ?? null };
    }
    const owners = {};
    for (const p of game.players) {
      owners[p.opening_1] = { player: p, order: 1 };
      owners[p.opening_2] = { player: p, order: 2 };
    }
    return { game, tiles, spots, owners };
  }
  const RESOURCE_ORDER = ["WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"];
  const spotStats = (pips) => state.data.map.spot_pips.find((s) => s.pips === pips);
  const kindKey = (t) => (t.number ? `${t.resource}-${t.number}` : "DESERT");

  // ---------- map ----------

  function drawMap() {
    const { game, tiles, spots, owners } = boardModel();
    const geo = state.data.samples.geometry;
    const map = $("map");
    map.replaceChildren();
    const P = (x, y) => [x * SIZE, y * SIZE];
    const nodes = Object.fromEntries(Object.entries(geo.nodes).map(([id, [x, y]]) => [id, P(x, y)]));
    const xs = Object.values(nodes).map((p) => p[0]), ys = Object.values(nodes).map((p) => p[1]);
    const pad = SIZE * 1.45;
    const minX = Math.min(...xs) - pad, minY = Math.min(...ys) - pad;
    map.setAttribute("viewBox", `${minX} ${minY} ${Math.max(...xs) - minX + pad} ${Math.max(...ys) - minY + pad}`);
    defs(map);

    const sel = state.selection;
    const [robberMin, robberMax] = robberRange();
    const hasRobber = state.data.map.robber.moves > 0;
    const tileLayer = svg("g", {}, map);
    let dimming = false;
    for (const t of game.board.tiles) {
      const [cx, cy] = P(...geo.tiles[t.coordinate.join(",")]);
      const kind = state.data.map.tile_kinds[kindKey(t)];
      const active = tileMatches(t, sel);
      dimming ||= sel && ["tile", "number", "resource"].includes(sel.type);
      const g = svg("g", { class: `tile${active ? " active" : ""}`, tabindex: 0, role: "button", "aria-label": `${RES[t.resource].label}${t.number ? ` ${t.number}` : ""} tile` }, tileLayer);
      const color = RES[t.resource].color;
      svg("polygon", { class: "hex", points: hexPoints(cx, cy, SIZE - 2), fill: `url(#fill-${t.resource})`, stroke: color, "stroke-width": 1.4, "stroke-linejoin": "round" }, g);
      if (state.overlay === "robber" && hasRobber && kind) {
        const t2 = (kind.robber_per_tile - robberMin) / Math.max(robberMax - robberMin, 1e-9);
        svg("polygon", { points: hexPoints(cx, cy, SIZE - 5), fill: "#f6602f", opacity: (0.05 + 0.6 * t2).toFixed(2), class: "tile-ink" }, g);
        stext(g, cx, cy + SIZE * 0.62, `${num(kind.robber_per_tile, 2)}×`, { "text-anchor": "middle", "font-size": 7, "font-weight": 700, fill: "#e8edf5", class: "tile-ink" });
      }
      const ink = svg("g", { class: "tile-ink" }, g);
      const ic = icon(t.resource, 13);
      ic.setAttribute("x", cx - 6.5);
      ic.setAttribute("y", cy - SIZE * 0.78);
      ink.appendChild(ic);
      stext(ink, cx, cy - SIZE * 0.36, RES[t.resource].label.toUpperCase(), { "text-anchor": "middle", "font-size": 6.5, "letter-spacing": "1.2", fill: color, "font-weight": 600 });
      g.addEventListener("click", () => select({ type: "tile", resource: t.resource, number: t.number }));
      keyActivate(g, () => select({ type: "tile", resource: t.resource, number: t.number }));
      hoverTip(g, `${RES[t.resource].label}${t.number ? ` · ${t.number}` : ""}`, () => tileTip(t, kind));
      const robberAt = replaying() ? window.LabReplay.robberTile() : game.board.robber.join(",");
      const robbed = t.coordinate.join(",") === robberAt;
      if (t.number) token(g, cx, cy + 5, t.number, sel);
      if (robbed) robberGlyph(g, t.number ? cx + 19 : cx, t.number ? cy + 19 : cy + 6);
    }
    map.classList.toggle("dimming", Boolean(dimming));

    for (const p of game.board.ports) port(map, nodes, p, sel);
    const spotLayer = svg("g", {}, map);
    for (const [id, [x, y]] of Object.entries(nodes)) spot(spotLayer, x, y, spots[id], replaying() ? null : owners[id], sel);
    if (replaying()) window.LabReplay.drawPieces(map, nodes, (coordinate) => P(...geo.tiles[coordinate]));
    $("map-label").textContent = replaying()
      ? window.LabReplay.label()
      : `Board ${String(state.game + 1).padStart(2, "0")} / ${state.data.samples.games.length} · game #${game.game} · ${game.turns} turns`;
    $("map-overlay-label").textContent = OVERLAYS.find((o) => o.key === state.overlay).label;
  }

  /** Lowest and highest robber visits per tile per game across tile kinds. */
  function robberRange() {
    const rates = Object.values(state.data.map.tile_kinds).map((k) => k.robber_per_tile);
    return [Math.min(...rates), Math.max(...rates, 1e-9)];
  }

  function tileMatches(t, sel) {
    if (!sel) return false;
    if (sel.type === "tile") return t.resource === sel.resource && t.number === sel.number;
    if (sel.type === "number") return t.number === sel.number;
    if (sel.type === "resource") return t.resource === sel.resource;
    return false;
  }

  function defs(map) {
    const d = svg("defs", {}, map);
    for (const [key, r] of Object.entries(RES)) {
      const g = svg("radialGradient", { id: `fill-${key}`, cx: "50%", cy: "38%", r: "70%" }, d);
      svg("stop", { offset: "0%", "stop-color": r.color, "stop-opacity": key === "DESERT" ? 0.14 : 0.3 }, g);
      svg("stop", { offset: "100%", "stop-color": r.color, "stop-opacity": 0.06 }, g);
    }
    const f = svg("filter", { id: "glow", x: "-30%", y: "-30%", width: "160%", height: "160%" }, d);
    svg("feGaussianBlur", { stdDeviation: 3.5, result: "b" }, f);
    const m = svg("feMerge", {}, f);
    svg("feMergeNode", { in: "b" }, m);
    svg("feMergeNode", { in: "SourceGraphic" }, m);
  }

  function hexPoints(cx, cy, r) {
    return Array.from({ length: 6 }, (_, k) => {
      const a = ((-90 + 60 * k) * Math.PI) / 180;
      return `${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`;
    }).join(" ");
  }

  function token(parent, cx, cy, number, sel) {
    const hot = number === 6 || number === 8;
    const g = svg("g", { class: `token${sel?.type === "number" && sel.number === number ? " active" : ""}`, tabindex: 0, role: "button", "aria-label": `Number ${number}` }, parent);
    svg("circle", { class: "disc", cx, cy, r: 12.5, fill: "#0a0e15", stroke: "rgba(255,255,255,0.22)", "stroke-width": 1 }, g);
    stext(g, cx, cy + 3.6, String(number), { "text-anchor": "middle", "font-size": 11.5, "font-weight": 700, fill: hot ? "#f6602f" : "#e8edf5" });
    for (let i = 0; i < PIPS[number]; i++) svg("circle", { cx: cx + (i - (PIPS[number] - 1) / 2) * 2.8, cy: cy + 8, r: 0.95, fill: hot ? "#f6602f" : "#8b95a7" }, g);
    const go = (e) => { e.stopPropagation(); select({ type: "number", number }); };
    g.addEventListener("click", go);
    keyActivate(g, go);
    hoverTip(g, `Number ${number}`, () => {
      const n = state.data.map.numbers[number];
      return [[pct(n.touching.rate), "win rate when an opening touches it"], [pct(rollShare(number), 1), "of rolls"]];
    });
  }

  function robberGlyph(parent, cx, cy) {
    svg("circle", { cx, cy: cy - 9, r: 4, fill: "#0a0e15", stroke: "#8b95a7" }, parent);
    svg("path", { d: `M${cx - 6},${cy + 7} Q${cx},${cy - 11} ${cx + 6},${cy + 7} Z`, fill: "#0a0e15", stroke: "#8b95a7" }, parent);
  }

  function port(map, nodes, p, sel) {
    const [a, b] = p.nodes.map((n) => nodes[n]);
    const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
    const len = Math.hypot(mx, my) || 1;
    const px = mx + (mx / len) * SIZE * 0.72, py = my + (my / len) * SIZE * 0.72;
    const active = sel?.type === "port" && sel.resource === p.resource;
    const g = svg("g", { class: `port${active ? " active" : ""}`, tabindex: 0, role: "button", "aria-label": p.resource === "ANY" ? "3 to 1 port" : `2 to 1 ${RES[p.resource].label} port` }, map);
    for (const end of [a, b]) svg("line", { x1: px, y1: py, x2: end[0], y2: end[1], stroke: "rgba(255,255,255,0.18)", "stroke-width": 1.2, "stroke-dasharray": "2 3" }, g);
    const color = p.resource === "ANY" ? "#c8d0dc" : RES[p.resource].color;
    svg("polygon", { class: "badge", points: hexPoints(px, py, 14), fill: "#0a0e15", stroke: color, "stroke-width": 1.2 }, g);
    const generic = p.resource === "ANY";
    stext(g, px, py + (generic ? 3.5 : -0.5), generic ? "3:1" : "2:1", { "text-anchor": "middle", "font-size": 8.5, "font-weight": 700, fill: "#e8edf5" });
    if (!generic) {
      const ic = icon(p.resource, 9);
      ic.setAttribute("x", px - 4.5);
      ic.setAttribute("y", py + 2);
      g.appendChild(ic);
    }
    const go = () => select({ type: "port", resource: p.resource });
    g.addEventListener("click", go);
    keyActivate(g, go);
    hoverTip(g, p.resource === "ANY" ? "3:1 port" : `2:1 ${RES[p.resource].label} port`, () => {
      const s = state.data.map.ports[p.resource];
      return [[num(s.trades_per_game, 2), "trades through ports like it per game"], [int(s.picked), "openings on one, all games"]];
    });
  }

  function spot(layer, x, y, info, owner, sel) {
    const active = sel?.type === "spot" && sel.node === info.node;
    const g = svg("g", { class: `spot${active ? " active" : ""}`, tabindex: 0, role: "button", "aria-label": `Intersection, ${info.pips} pips` }, layer);
    svg("circle", { cx: x, cy: y, r: 11, fill: "transparent" }, g);
    svg("circle", { class: "ring", cx: x, cy: y, r: 9, fill: "none", stroke: "#f6602f", "stroke-width": 1.5 }, g);
    const stats = spotStats(info.pips);
    if (state.overlay === "pips" && info.pips > 0) {
      const r = 2 + info.pips * 0.42;
      svg("circle", { cx: x, cy: y, r, fill: "rgba(232,237,245,0.14)", stroke: "rgba(232,237,245,0.55)", "stroke-width": 0.8 }, g);
      if (info.pips >= 9) stext(g, x, y + 2.6, String(info.pips), { "text-anchor": "middle", "font-size": 7, "font-weight": 700, fill: "#e8edf5" });
    } else if (state.overlay === "picks" && stats) {
      const t = Math.min(1, stats.pick_rate / 0.45);
      svg("circle", { cx: x, cy: y, r: 3.2 + 4 * t, fill: sequential(t), stroke: "#05070b", "stroke-width": 1.2 }, g);
    } else if (state.overlay === "win" && stats && stats.win.n >= 100) {
      svg("circle", { cx: x, cy: y, r: 5.5, fill: diverging(stats.win.rate), stroke: "#05070b", "stroke-width": 1.2 }, g);
    } else {
      svg("circle", { cx: x, cy: y, r: 1.6, fill: "rgba(255,255,255,0.28)" }, g);
    }
    if (owner) house(g, x, y, owner);
    const go = () => select({ type: "spot", node: info.node });
    g.addEventListener("click", go);
    keyActivate(g, go);
    hoverTip(g, `Intersection · ${info.pips} pips`, () => {
      const s = spotStats(info.pips);
      const lines = [[info.tiles.map((t) => (t.number ? `${RES[t.resource].label} ${t.number}` : "Desert")).join(" · "), ""]];
      if (s) lines.push([pct(s.pick_rate), "of spots like this get an opening"], [s.win.n ? pct(s.win.rate) : "—", "win rate when opened on"]);
      return lines;
    });
  }

  function house(parent, x, y, { player, order }) {
    const faded = state.focusPlayer && state.focusPlayer !== player.color;
    const s = 7.5;
    const g = svg("g", { opacity: faded ? 0.25 : 1 }, parent);
    svg("path", { d: `M${x},${y - s} L${x + s},${y - s / 3} L${x + s},${y + s} L${x - s},${y + s} L${x - s},${y - s / 3} Z`, fill: PLAYER[player.color], stroke: "#05070b", "stroke-width": 1.6, "stroke-linejoin": "round" }, g);
    stext(g, x, y + s - 1.8, String(player.seat + 1), { "text-anchor": "middle", "font-size": 7.5, "font-weight": 800, fill: "#05070b" });
    if (player.won && order === 1) svg("circle", { cx: x + s, cy: y - s, r: 2.6, fill: "#f6602f", stroke: "#05070b", "stroke-width": 1 }, g);
  }

  function keyActivate(node, fn) {
    node.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fn(e);
      }
    });
  }
  function hoverTip(node, title, lines) {
    const show = (e) => tip.show(e, title, lines());
    node.addEventListener("pointerenter", show);
    node.addEventListener("pointermove", show);
    node.addEventListener("pointerleave", () => tip.hide());
    node.addEventListener("focus", show);
    node.addEventListener("blur", () => tip.hide());
  }
  function tileTip(t, kind) {
    if (!kind) return [];
    return [[pct(kind.touching.rate), "win rate when an opening touches it"], [pct(kind.settled.rate), "of these tiles get an opening settlement"]];
  }
  const rollShare = (number) => state.data.dice.rolls.find((r) => r.total === number)?.share ?? 0;

  // ---------- selection ----------

  function select(selection) {
    state.selection = selection;
    tip.hide();
    drawMap();
    drawInspector();
    for (const chip of document.querySelectorAll(".chip")) chip.setAttribute("aria-pressed", String(selection?.type === "resource" && chip.dataset.resource === selection.resource));
  }

  // ---------- inspector ----------

  function drawInspector() {
    const box = $("inspector");
    box.replaceChildren();
    const sel = state.selection;
    if (!sel && state.insight && window.LabInsights) return window.LabInsights.view(box);
    if (!sel && replaying()) return window.LabReplay.view(box);
    if (!sel) return boardView(box);
    if (sel.type === "tile") return sel.resource === "DESERT" ? desertView(box) : tileView(box, sel);
    if (sel.type === "number") return numberView(box, sel.number);
    if (sel.type === "spot") return spotView(box, sel.node);
    if (sel.type === "resource") return resourceView(box, sel.resource);
    if (sel.type === "port") return portView(box, sel.resource);
  }

  function header(box, label, title, sub, resource = null) {
    const sec = h("div", "panel-section");
    const top = h("div");
    top.style.display = "flex";
    top.style.justifyContent = "space-between";
    top.append(h("div", "hud", label));
    if (state.selection) {
      const clear = h("button", "clear", "Clear ✕");
      clear.type = "button";
      clear.addEventListener("click", () => select(null));
      top.appendChild(clear);
    }
    const t = h("div", "title");
    if (resource) t.appendChild(icon(resource, 26));
    t.appendChild(h("h2", "", title));
    sec.append(top, t);
    if (sub) sec.appendChild(h("div", "sub", sub));
    box.appendChild(sec);
    return sec;
  }

  function section(box, label) {
    const sec = h("div", "panel-section");
    if (label) sec.appendChild(h("div", "hud", label));
    box.appendChild(sec);
    return sec;
  }

  function stats(parent, items) {
    const grid = h("div", "big-stats");
    for (const it of items) {
      const cell = h("div");
      cell.appendChild(h("div", "label", it.label));
      const value = h("div", "value", it.value);
      if (it.unit) value.appendChild(h("small", "", it.unit));
      if (it.tone) value.classList.add(it.tone);
      cell.appendChild(value);
      if (it.note) cell.appendChild(h("div", "note", it.note));
      grid.appendChild(cell);
    }
    parent.appendChild(grid);
  }
  const tone = (rate) => (rate > CHANCE + 0.01 ? "delta-up" : rate < CHANCE - 0.01 ? "delta-down" : "");
  const vsEven = (rate) => `${rate >= CHANCE ? "+" : "−"}${num(Math.abs(rate - CHANCE) * 100, 1)} pts vs 25% even split`;

  function boardView(box) {
    const { game, spots, owners } = boardModel();
    const winner = game.players.find((p) => p.won);
    header(box, "This board", `Game #${game.game}`, winner ? `Won by ${cap(winner.color)} in ${game.turns} turns · ${ORDINAL[winner.seat]} to place` : `${game.turns} turns`);
    const sec = section(box, "Players · opening placements");
    const list = h("ul", "players");
    for (const p of game.players) {
      const li = h("li");
      const b = h("button");
      b.type = "button";
      b.setAttribute("aria-pressed", String(state.focusPlayer === p.color));
      const dot = h("span", "dot");
      dot.style.background = PLAYER[p.color];
      const name = h("span", "", `${cap(p.color)} · ${ORDINAL[p.seat]} to place`);
      const right = p.won ? h("span", "tag", "Winner") : h("span", "", `${p.victory_points} VP`);
      const detail = h("span", "detail", `${p.opening_pips} opening pips · ${p.opening_resources.split("+").map((r) => RES[r].label).join(", ")}`);
      b.append(dot, name, right, detail);
      b.addEventListener("click", () => {
        state.focusPlayer = state.focusPlayer === p.color ? null : p.color;
        drawMap();
        drawInspector();
      });
      li.appendChild(b);
      list.appendChild(li);
    }
    sec.appendChild(list);
    sec.appendChild(h("p", "explain", "Houses mark each player's two opening settlements; the number is the placement order. Select a player to isolate theirs."));

    const best = Object.values(spots).sort((a, b) => b.pips - a.pips).slice(0, 5);
    const read = section(box, "Board read · richest intersections");
    const rows = best.map((s) => ({
      label: `${s.pips} pips`,
      detail: s.tiles.map((t) => (t.number ? `${RES[t.resource].label} ${t.number}` : "Desert")).join(" · "),
      taken: owners[s.node],
      node: s.node,
    }));
    for (const r of rows) {
      const line = h("button", "chip");
      line.style.width = "100%";
      line.style.marginBottom = "6px";
      line.style.justifyContent = "space-between";
      line.type = "button";
      const left = h("span", "", `${r.label} · ${r.detail}`);
      const right = h("span", "", r.taken ? `${cap(r.taken.player.color)} #${r.taken.order}` : "open");
      right.style.color = r.taken ? PLAYER[r.taken.player.color] : css("--text-3");
      line.append(left, right);
      line.addEventListener("click", () => select({ type: "spot", node: r.node }));
      read.appendChild(line);
    }
    const scarce = scarceOn(game);
    const entry = state.data.board.scarce.find((s) => s.resource === scarce);
    if (entry) {
      const sc = section(box, `Scarce here · ${RES[scarce].label}`);
      stats(sc, [
        { label: `Openings touching ${RES[scarce].label.toLowerCase()}`, value: pct(entry.touching.rate), tone: tone(entry.touching.rate), note: `n ${int(entry.touching.n)}` },
        { label: "Openings missing it", value: pct(entry.missing.rate), tone: tone(entry.missing.rate), note: `n ${int(entry.missing.n)}` },
      ]);
      sc.appendChild(h("p", "explain", `Win rates across all ${int(entry.games)} simulated boards where ${RES[scarce].label.toLowerCase()} had the fewest pips.`));
    }
  }

  function scarceOn(game) {
    const pips = Object.fromEntries(RESOURCE_ORDER.map((r) => [r, 0]));
    for (const t of game.board.tiles) if (t.number) pips[t.resource] += PIPS[t.number];
    return RESOURCE_ORDER.reduce((a, b) => (pips[b] < pips[a] ? b : a));
  }

  function tileView(box, { resource, number }) {
    const kind = state.data.map.tile_kinds[`${resource}-${number}`];
    header(box, "Tile", `${RES[resource].label} · ${number}`, `${PIPS[number]} pips · rolled ${pct(rollShare(number), 1)} of the time`, resource);
    const sec = section(box, "Across all games");
    stats(sec, [
      { label: "Openings touching it win", value: pct(kind.touching.rate), tone: tone(kind.touching.rate), note: vsEven(kind.touching.rate) },
      { label: "Gets an opening settlement", value: pct(kind.settled.rate), note: `of ${int(kind.available)} such tiles` },
      { label: "Robber visits per game", value: kind.robber_per_tile ? num(kind.robber_per_tile, 2) : "—", note: kind.robber_per_tile ? `${pct(kind.robber_share, 1)} of all robber moves` : "needs robber data" },
      { label: "Players who opened on it", value: int(kind.touching.n), note: `95% CI ${pct(kind.touching.low, 1)}–${pct(kind.touching.high, 1)}` },
    ]);
    const chart = section(box, `${RES[resource].label} · win rate by number`);
    const rows = Object.keys(PIPS).map(Number).map((n) => {
      const k = state.data.map.tile_kinds[`${resource}-${n}`];
      return { label: String(n), value: k?.touching.rate ?? 0, n: k?.touching.n ?? 0, highlight: n === number };
    });
    miniBars(chart, rows, { ref: CHANCE, format: (v) => pct(v), name: "win rate" });
    chart.appendChild(h("p", "explain", `Players whose opening settlement touches a ${RES[resource].label.toLowerCase()} tile, by the tile's number. The line is the 25% even split.`));
  }

  function desertView(box) {
    const kind = state.data.map.tile_kinds.DESERT;
    header(box, "Tile", "Desert", "No production · the robber starts here", "DESERT");
    const sec = section(box, "Across all games");
    stats(sec, [
      { label: "Openings touching it win", value: pct(kind.touching.rate), tone: tone(kind.touching.rate), note: vsEven(kind.touching.rate) },
      { label: "Gets an opening settlement", value: pct(kind.settled.rate), note: "a corner wasted on nothing" },
    ]);
  }

  function numberView(box, number) {
    const n = state.data.map.numbers[number];
    const roll = state.data.dice.rolls.find((r) => r.total === number);
    header(box, "Number token", `${number}`, `${PIPS[number]} pips · ${pct(roll.expected, 1)} odds per roll`);
    const sec = section(box, "Across all games");
    stats(sec, [
      { label: "Openings touching it win", value: pct(n.touching.rate), tone: tone(n.touching.rate), note: vsEven(n.touching.rate) },
      { label: "Gets an opening settlement", value: pct(n.settled.rate), note: `of ${int(n.available)} tokens` },
      { label: "Observed roll share", value: pct(roll.share, 2), note: `expected ${pct(roll.expected, 2)}` },
      { label: "Players who opened on it", value: int(n.touching.n), note: `95% CI ${pct(n.touching.low, 1)}–${pct(n.touching.high, 1)}` },
    ]);
    const chart = section(box, "Win rate by number touched");
    const rows = Object.entries(state.data.map.numbers).map(([k, v]) => ({ label: k, value: v.touching.rate, n: v.touching.n, highlight: Number(k) === number }));
    miniBars(chart, rows, { ref: CHANCE, format: (v) => pct(v), name: "win rate" });
    chart.appendChild(h("p", "explain", "A player counts for every number either opening settlement touches. 6s and 8s roll five times as often as 2s and 12s."));
  }

  function spotView(box, node) {
    const { spots, owners } = boardModel();
    const s = spots[node];
    const stat = spotStats(s.pips);
    const owner = owners[node];
    header(box, "Intersection", `${s.pips} pips`, s.tiles.map((t) => (t.number ? `${RES[t.resource].label} ${t.number}` : "Desert")).join(" · ") + (s.port ? ` · ${s.port === "ANY" ? "3:1" : "2:1 " + RES[s.port].label} port` : ""));
    const sec = section(box, owner ? `On this board · ${cap(owner.player.color)}'s ${owner.order === 1 ? "first" : "second"} settlement` : "On this board · not taken at the start");
    const mixStat = state.data.map.spot_mixes[s.mix];
    stats(sec, [
      { label: `Spots with ${s.pips} pips get picked`, value: stat ? pct(stat.pick_rate) : "—", note: stat ? `${int(stat.picked)} of ${int(stat.available)} spots` : "" },
      { label: "Opening here wins", value: stat?.win.n ? pct(stat.win.rate) : "—", tone: stat?.win.n ? tone(stat.win.rate) : "", note: stat?.win.n ? `n ${int(stat.win.n)} settlements` : "never picked" },
      { label: "Same resource mix wins", value: mixStat ? pct(mixStat.win.rate) : "—", tone: mixStat ? tone(mixStat.win.rate) : "", note: mixStat ? `${s.mix.split("+").map((r) => RES[r].label).join(" + ")}` : "never picked" },
      { label: "Rank on this board", value: `#${Object.values(spots).filter((o) => o.pips > s.pips).length + 1}`, note: "by pips, of 54 intersections" },
    ]);
    const c1 = section(box, "Bot pick rate by pips");
    const rows = state.data.map.spot_pips.filter((p) => p.pips >= 3).map((p) => ({ label: String(p.pips), value: p.pick_rate, n: p.available, highlight: p.pips === s.pips }));
    miniBars(c1, rows, { format: (v) => pct(v), name: "of such spots picked" });
    const c2 = section(box, "Win rate by pips of the settlement");
    const wins = state.data.map.spot_pips.filter((p) => p.pips >= 3 && p.win.n >= 100).map((p) => ({ label: String(p.pips), value: p.win.rate, n: p.win.n, highlight: p.pips === s.pips }));
    miniBars(c2, wins, { ref: CHANCE, format: (v) => pct(v), name: "win rate" });
    c2.appendChild(h("p", "explain", "Each opening settlement counts once, credited with whether its player went on to win."));
  }

  function resourceView(box, resource) {
    const d = state.data;
    const produced = d.resources.produced.find((r) => r.name === resource);
    const opening = d.openings.resource_pips.find((r) => r.name === resource);
    const scarce = d.board.scarce.find((s) => s.resource === resource);
    header(box, "Resource", RES[resource].label, `Highlighted on the board · ${int(d.resources.stolen[resource])} cards stolen by the robber overall`, resource);
    const sec = section(box, "Winners vs everyone else");
    stats(sec, [
      { label: "Cards from dice, winners", value: num(produced.winners, 1), unit: "/game", note: `others ${num(produced.others, 1)}` },
      { label: "Opening pips, winners", value: num(opening.winners, 2), note: `others ${num(opening.others, 2)}` },
      { label: `When ${RES[resource].label.toLowerCase()} is scarce`, value: scarce ? pct(scarce.touching.rate) : "—", tone: scarce ? tone(scarce.touching.rate) : "", note: scarce ? `touching it · missing it ${pct(scarce.missing.rate)}` : "" },
      { label: "Traded away by players", value: int(Object.values(d.trades.matrix[resource]).reduce((a, b) => a + b, 0)), note: "cards in completed trades" },
    ]);
    const chart = section(box, `${RES[resource].label} · win rate by number`);
    const rows = Object.keys(PIPS).map(Number).map((n) => {
      const k = d.map.tile_kinds[`${resource}-${n}`];
      return { label: String(n), value: k?.touching.rate ?? 0, n: k?.touching.n ?? 0, highlight: n === 6 || n === 8 };
    });
    miniBars(chart, rows, { ref: CHANCE, format: (v) => pct(v), name: "win rate" });
    const flow = section(box, "Player trades · what it buys");
    const buys = RESOURCE_ORDER.filter((r) => r !== resource).map((r) => ({ label: RES[r].label, value: d.trades.matrix[resource][r], n: d.trades.matrix[resource][r], highlight: false }));
    const top = Math.max(...buys.map((b) => b.value));
    buys.forEach((b) => (b.highlight = b.value === top));
    miniBars(flow, buys, { format: (v) => int(v), name: "cards received for it" });
    flow.appendChild(h("p", "explain", `Cards a proposer received when giving ${RES[resource].label.toLowerCase()} in completed player trades.`));
  }

  function portView(box, resource) {
    const p = state.data.map.ports[resource];
    const label = resource === "ANY" ? "3:1 port" : `2:1 ${RES[resource].label} port`;
    header(box, "Port", label, resource === "ANY" ? "Trade any three of a kind for one" : `Trade two ${RES[resource].label.toLowerCase()} for any one`, resource === "ANY" ? null : resource);
    const sec = section(box, "Across all games");
    stats(sec, [
      { label: "Trades through it per game", value: num(p.trades_per_game, 2), note: `bank 4:1 trades: ${num(state.data.map.ports.BANK.trades_per_game, 1)} per game` },
      { label: "Openings placed on it", value: int(p.picked), note: `of ${int(p.spots)} port spots` },
    ]);
    const chart = section(box, "Port trades per game, by port");
    const rows = Object.entries(state.data.map.ports).filter(([k]) => k !== "BANK").map(([k, v]) => ({ label: k === "ANY" ? "3:1" : RES[k].label, value: v.trades_per_game, n: v.trades_per_game, highlight: k === resource }));
    miniBars(chart, rows, { format: (v) => num(v, 2), name: "trades per game" });
    chart.appendChild(h("p", "explain", "The bot almost never opens on a port: production first, ports later through new settlements. 2:1 trades are counted by the resource given."));
  }

  const cap = (c) => c[0] + c.slice(1).toLowerCase();

  // ---------- mini column chart ----------

  function miniBars(parent, rows, { ref = null, format, name }) {
    const wrap = h("div", "mini-chart");
    parent.appendChild(wrap);
    const width = Math.max(260, parent.clientWidth - 32 || 330);
    const height = 132, top = 16, bottom = 20, left = 4, gutter = ref === null ? 0 : 30;
    const max = Math.max(...rows.map((r) => r.value), ref ?? 0, 1e-9) * 1.1;
    const s = svg("svg", { viewBox: `0 0 ${width} ${height}`, height }, wrap);
    const band = (width - left - gutter) / rows.length;
    const barW = Math.min(18, band - 4);
    const y = (v) => height - bottom - (v / max) * (height - top - bottom);
    svg("line", { x1: left, x2: width - gutter, y1: y(0), y2: y(0), stroke: "rgba(255,255,255,0.14)" }, s);
    rows.forEach((r, i) => {
      const cx = left + band * i + band / 2;
      const g = svg("g", { class: "m", tabindex: 0, role: "img", "aria-label": `${r.label}: ${format(r.value)}` }, s);
      svg("rect", { x: cx - band / 2, y: top, width: band, height: height - top - bottom, fill: "transparent" }, g);
      const y1 = Math.min(y(0) - 1, y(r.value));
      const rr = Math.min(3, (y(0) - y1) / 2);
      svg("path", { class: "paint", d: `M${cx - barW / 2},${y(0)} V${y1 + rr} Q${cx - barW / 2},${y1} ${cx - barW / 2 + rr},${y1} H${cx + barW / 2 - rr} Q${cx + barW / 2},${y1} ${cx + barW / 2},${y1 + rr} V${y(0)} Z`, fill: r.highlight ? css("--accent") : css("--muted") }, g);
      if (r.highlight) stext(g, cx, y1 - 4, format(r.value), { "text-anchor": "middle", class: "value" });
      stext(s, cx, height - 6, r.label, { "text-anchor": "middle" });
      const show = (e) => tip.show(e, r.label, [[format(r.value), name], ...(r.n ? [[int(r.n), "sample size"]] : [])]);
      g.addEventListener("pointerenter", show);
      g.addEventListener("pointermove", show);
      g.addEventListener("pointerleave", () => tip.hide());
      g.addEventListener("focus", show);
      g.addEventListener("blur", () => tip.hide());
    });
    if (ref !== null) {
      svg("line", { x1: left, x2: width - gutter + 4, y1: y(ref), y2: y(ref), stroke: css("--reference"), "stroke-width": 1, opacity: 0.7 }, s);
      stext(s, width - 2, y(ref) + 3.5, "25%", { "text-anchor": "end" });
    }
  }

  // ---------- rail & playbook ----------

  function drawRail() {
    const box = $("overlays");
    box.replaceChildren();
    for (const o of OVERLAYS) {
      const b = h("button");
      b.type = "button";
      b.setAttribute("aria-pressed", String(state.overlay === o.key));
      b.append(h("span", "", o.label), h("kbd", "", o.kbd));
      b.addEventListener("click", () => setOverlay(o.key));
      box.appendChild(b);
    }
    drawScale();
    const chips = $("resources");
    chips.replaceChildren();
    for (const r of RESOURCE_ORDER) {
      const c = h("button", "chip");
      c.type = "button";
      c.dataset.resource = r;
      c.setAttribute("aria-pressed", "false");
      c.append(icon(r, 14), document.createTextNode(RES[r].label));
      c.addEventListener("click", () => select(state.selection?.type === "resource" && state.selection.resource === r ? null : { type: "resource", resource: r }));
      chips.appendChild(c);
    }
    const d = state.data;
    const totals = $("totals");
    totals.replaceChildren();
    const first = d.overview.seats[0];
    for (const [label, value] of [
      ["Games", int(d.meta.games)],
      ["Avg turns", num(d.meta.mean_turns, 0)],
      ["1st player wins", pct(first.rate)],
      ["Trades / game", num(d.trades.trades_per_game, 1)],
    ]) {
      const cell = h("div", "", label);
      cell.prepend(h("strong", "", value));
      totals.appendChild(cell);
    }
  }

  function drawScale() {
    const box = $("scale");
    box.replaceChildren();
    const add = (gradient, left, right, text) => {
      box.appendChild(h("div", "", text));
      const bar = h("div", "bar");
      bar.style.background = gradient;
      const ends = h("div", "ends");
      ends.append(h("span", "", left), h("span", "", right));
      box.append(bar, ends);
    };
    if (state.overlay === "picks") add(`linear-gradient(90deg, ${sequential(0)}, ${sequential(0.5)}, ${sequential(1)})`, "0%", "45%+", "Share of spots with the same pips that the bot opens on.");
    if (state.overlay === "win") add(`linear-gradient(90deg, ${diverging(0.1)}, ${diverging(0.25)}, ${diverging(0.4)})`, "10%", "40%", "Win rate of opening settlements on spots with the same pips. Grey is the 25% even split.");
    if (state.overlay === "pips") box.appendChild(h("div", "", "Dice pips around each intersection: 5 for a 6 or 8, 1 for a 2 or 12."));
    if (state.overlay === "robber") {
      if (!state.data.map.robber.moves) {
        box.appendChild(h("div", "", "This dataset has no robber data yet."));
      } else {
        const [lo, hi] = robberRange();
        add("linear-gradient(90deg, rgba(246,96,47,0.05), rgba(246,96,47,0.65))", `${num(lo, 2)}×`, `${num(hi, 2)}×`, `Robber visits per game for tiles of each resource and number (${num(state.data.map.robber.per_game, 1)} moves a game, ${pct(state.data.map.robber.causes.knight / state.data.map.robber.moves)} by knights).`);
      }
    }
  }

  function setOverlay(key) {
    state.overlay = key;
    drawRail();
    drawMap();
  }

  function drawPlaybook() {
    const box = $("playbook");
    box.replaceChildren();
    if (state.data.insights && window.LabInsights) return window.LabInsights.strip(box);
    state.data.takeaways.forEach((t, i) => {
      const b = h("button", "play");
      b.type = "button";
      b.title = t.detail;
      b.append(h("span", "num", `PLAY ${String(i + 1).padStart(2, "0")}`), h("strong", "", t.headline));
      b.addEventListener("click", () => playAction(t));
      box.appendChild(b);
    });
  }

  function playAction(t) {
    if (/pips/i.test(t.headline)) return setOverlay("win");
    if (/6 or an 8/.test(t.headline)) return select({ type: "number", number: 8 });
    if (/resources/i.test(t.headline)) return setOverlay("picks");
    if (/cities/i.test(t.headline)) return select({ type: "resource", resource: "ORE" });
    location.href = `classic.html#${t.section}`;
  }

  // ---------- loading ----------

  async function load(name) {
    const data = await (await fetch(`data/${encodeURIComponent(name)}.json`)).json();
    state.data = data;
    state.game = Math.min(state.game, data.samples.games.length - 1);
    state.selection = null;
    state.insight = null;
    window.LabReplay?.reset();
    $("meta").textContent = `${data.meta.title} · ${int(data.meta.games)} simulated games · strategy intelligence`;
    drawRail();
    drawMap();
    drawInspector();
    drawPlaybook();
    updateWhere();
    window.LabReplay?.drawChart();
    drawModes();
  }

  function setMode(mode) {
    state.mode = mode;
    state.selection = null;
    state.insight = null;
    drawModes();
    drawMap();
    drawInspector();
    window.LabReplay?.drawChart();
  }

  function drawModes() {
    for (const b of document.querySelectorAll("[data-mode]")) b.setAttribute("aria-pressed", String(b.dataset.mode === state.mode));
    document.body.dataset.mode = state.mode;
  }

  function updateWhere() {
    const g = state.data.samples.games[state.game];
    const w = g.players.find((p) => p.won);
    const where = $("where");
    where.replaceChildren(h("b", "", `${state.game + 1} / ${state.data.samples.games.length}`));
    where.appendChild(document.createTextNode(w ? ` · ${cap(w.color)} won` : ""));
  }

  function step(delta) {
    const n = state.data.samples.games.length;
    state.game = (state.game + delta + n) % n;
    state.focusPlayer = null;
    if (state.selection?.type === "spot") state.selection = null;
    window.LabReplay?.reset();
    drawMap();
    drawInspector();
    updateWhere();
    window.LabReplay?.drawChart();
  }

  async function start() {
    const datasets = await (await fetch("data/datasets.json")).json();
    const picker = $("dataset");
    for (const d of datasets) {
      const o = h("option", "", d.title);
      o.value = d.name;
      picker.appendChild(o);
    }
    const params = new URLSearchParams(location.search);
    const chosen = datasets.find((d) => d.name === params.get("model")) ?? datasets[0];
    picker.value = chosen.name;
    picker.addEventListener("change", () => {
      params.set("model", picker.value);
      history.replaceState(null, "", `?${params}`);
      load(picker.value);
    });
    for (const b of document.querySelectorAll("[data-mode]")) b.addEventListener("click", () => setMode(b.dataset.mode));
    $("prev").addEventListener("click", () => step(-1));
    $("next").addEventListener("click", () => step(1));
    $("map").addEventListener("click", (e) => {
      if (e.target === $("map")) select(null);
    });
    document.addEventListener("keydown", (e) => {
      if (e.target.closest("select")) return;
      if (e.key === "Escape") select(null);
      if (replaying() && (e.key === "ArrowRight" || e.key === "ArrowLeft")) {
        e.preventDefault();
        return window.LabReplay.move(e.key === "ArrowRight" ? 1 : -1, e.shiftKey);
      }
      if (e.key === "ArrowRight" && !e.target.closest("#map")) step(1);
      if (e.key === "ArrowLeft" && !e.target.closest("#map")) step(-1);
      const o = OVERLAYS.find((x) => x.kbd === e.key);
      if (o) setOverlay(o.key);
    });
    await load(chosen.name);
  }

  window.Lab = {
    state, $, h, svg, stext, icon, hexPoints, RES, PLAYER, PIPS, ORDINAL, RESOURCE_ORDER, CHANCE,
    pct, num, int, css, cap, mix, tip, miniBars, keyActivate, hoverTip,
    header, section, stats, tone, vsEven, boardModel, drawMap, drawInspector, select, setOverlay, setMode,
  };

  start();
})();
