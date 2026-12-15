/*
 * Replay mode: step through a simulated game with every player's win
 * probability, like an engine's evaluation bar in chess.
 *
 * The board shows the pieces as they stood after the chosen event; the
 * chart under the board shows each player's calibrated win probability
 * after every event; the inspector explains the moment, the critical path
 * for the player to move (what players in a similar position built next
 * and how it went), and the winner's path from there.
 */
(() => {
  const L = () => window.Lab;
  let timer = null;
  const KIND = {
    roll: "rolls", settlement: "builds a settlement", city: "builds a city", road: "builds a road",
    buy_dev: "buys a development card", knight: "plays a knight", monopoly: "plays Monopoly",
    year_of_plenty: "plays Year of Plenty", road_building: "plays Road Building",
    robber: "moves the robber", bank_trade: "trades with the bank", player_trade: "trades",
    discard: "discards",
  };
  const NEXT = { settlement: "Settlement", city: "City", road: "Road", buy_dev: "Dev card" };
  const DEV = { KNIGHT: "Knight", YEAR_OF_PLENTY: "Year of Plenty", MONOPOLY: "Monopoly", ROAD_BUILDING: "Road Building", VICTORY_POINT: "Victory Point" };

  function replay() {
    const { state } = L();
    const sample = state.data.samples.games[state.game];
    return state.data.dynamics?.replays.find((r) => r.game === sample.game) ?? null;
  }
  function players() {
    const { state } = L();
    return [...state.data.samples.games[state.game].players].sort((a, b) => a.seat - b.seat);
  }
  const color = (seat) => L().PLAYER[players()[seat].color];
  const name = (seat) => L().cap(players()[seat].color);
  const current = () => replay()?.events[L().state.index] ?? null;
  const cards = (s) => (s ? s.split("+").map((r) => L().RES[r]?.label ?? r) : []);
  const group = (list) => {
    const counts = {};
    for (const c of list) counts[c] = (counts[c] ?? 0) + 1;
    return Object.entries(counts).map(([c, n]) => (n > 1 ? `${n} ${c}` : c)).join(" + ");
  };

  // ---------- state ----------

  let preview = null;
  const whatifAt = (seq) => replay()?.whatif?.find((p) => p.seq === seq) ?? null;

  const R = {
    jumpTo(game, seq) {
      const { state } = L();
      const index = state.data.samples.games.findIndex((g) => g.game === game);
      if (index < 0) return;
      state.game = index;
      state.insight = null;
      state.focusSeat = undefined;
      if (state.mode !== "replay") L().setMode("replay");
      go(seq);
    },
    available() {
      return Boolean(replay());
    },
    reset() {
      stop();
      const r = replay();
      if (r) L().state.index = Math.min(r.decisive, r.events.length - 1);
    },
    move(delta, byTurn = false) {
      const r = replay();
      if (!r) return;
      const { state } = L();
      let i = state.index;
      if (byTurn) {
        const turn = r.events[i].turn;
        do i += delta;
        while (i > 0 && i < r.events.length - 1 && r.events[i].turn === turn);
      } else i += delta;
      go(Math.max(0, Math.min(r.events.length - 1, i)));
    },
    robberTile() {
      const r = replay();
      const { state } = L();
      let tile = state.data.samples.games[state.game].board.robber.join(",");
      for (const e of r.events) {
        if (e.seq > state.index) break;
        if (e.kind === "robber" && e.tile) tile = e.tile;
      }
      return tile;
    },
    label() {
      const r = replay();
      const e = current();
      return `Game #${r.game} · turn ${e.turn} · event ${L().state.index + 1} / ${r.events.length}`;
    },
    drawPieces,
    view,
    drawChart,
  };
  window.LabReplay = R;

  function go(index) {
    const r = replay();
    L().state.index = Math.max(0, Math.min((r?.events.length ?? 1) - 1, index));
    L().state.selection = null;
    L().drawMap();
    L().drawInspector();
    drawChart();
  }
  function stop() {
    if (timer) clearInterval(timer);
    timer = null;
    const b = document.getElementById("play");
    if (b) b.textContent = "▶ Play";
  }
  function play() {
    if (timer) return stop();
    const b = document.getElementById("play");
    if (b) b.textContent = "❚❚ Pause";
    timer = setInterval(() => {
      const r = replay();
      if (!r || L().state.index >= r.events.length - 1) return stop();
      go(L().state.index + 1);
    }, 260);
  }

  // ---------- board pieces ----------

  function drawPieces(map, nodes, tileCentre) {
    const { svg, state } = L();
    const r = replay();
    const settlements = {}, cities = {}, roads = [];
    for (const e of r.events) {
      if (e.seq > state.index) break;
      if (e.kind === "settlement") settlements[e.node] = e.seat;
      if (e.kind === "city") {
        cities[e.node] = e.seat;
        delete settlements[e.node];
      }
      if (e.kind === "road" && e.edge) roads.push([...e.edge.split("-").map(Number), e.seat]);
    }
    const layer = svg("g", { "pointer-events": "none" }, map);
    for (const [a, b, seat] of roads) {
      const [x1, y1] = nodes[a], [x2, y2] = nodes[b];
      const shrink = (t) => [x1 + (x2 - x1) * t, y1 + (y2 - y1) * t];
      const [sx, sy] = shrink(0.16), [ex, ey] = shrink(0.84);
      svg("line", { x1: sx, y1: sy, x2: ex, y2: ey, stroke: "#05070b", "stroke-width": 7, "stroke-linecap": "round" }, layer);
      svg("line", { x1: sx, y1: sy, x2: ex, y2: ey, stroke: color(seat), "stroke-width": 4, "stroke-linecap": "round" }, layer);
    }
    for (const [node, seat] of Object.entries(settlements)) building(layer, nodes[node], seat, false);
    for (const [node, seat] of Object.entries(cities)) building(layer, nodes[node], seat, true);
    highlight(layer, nodes, tileCentre);
    if (preview) previewMarks(layer, nodes, tileCentre, preview);
  }

  function previewMarks(layer, nodes, tileCentre, c) {
    const { svg, hexPoints, css } = L();
    const cool = css("--cool");
    if (c.node >= 0 && nodes[c.node]) {
      const [x, y] = nodes[c.node];
      svg("circle", { cx: x, cy: y, r: 13, fill: "rgba(91,140,255,0.18)", stroke: cool, "stroke-width": 2.4 }, layer);
    } else if (c.edge) {
      const [a, b] = c.edge.split("-").map(Number);
      svg("line", { x1: nodes[a][0], y1: nodes[a][1], x2: nodes[b][0], y2: nodes[b][1], stroke: cool, "stroke-width": 5, "stroke-linecap": "round", opacity: 0.85 }, layer);
    } else if (c.tile) {
      const [cx, cy] = tileCentre(c.tile);
      svg("polygon", { points: hexPoints(cx, cy, 34), fill: "rgba(91,140,255,0.15)", stroke: cool, "stroke-width": 2.4 }, layer);
    }
  }

  function building(layer, [x, y], seat, city) {
    const { svg } = L();
    const s = city ? 9.5 : 7;
    const d = city
      ? `M${x - s},${y + s} V${y - s / 4} L${x - s / 2},${y - s} L${x},${y - s / 4} H${x + s} V${y + s} Z`
      : `M${x},${y - s} L${x + s},${y - s / 3} L${x + s},${y + s} L${x - s},${y + s} L${x - s},${y - s / 3} Z`;
    svg("path", { d, fill: color(seat), stroke: "#05070b", "stroke-width": 1.8, "stroke-linejoin": "round" }, layer);
  }

  function highlight(layer, nodes, tileCentre) {
    const { svg, hexPoints, css } = L();
    const e = current();
    if (!e) return;
    const accent = css("--accent");
    if (e.node !== undefined && nodes[e.node]) {
      const [x, y] = nodes[e.node];
      svg("circle", { cx: x, cy: y, r: 15, fill: "none", stroke: accent, "stroke-width": 2.2, filter: "url(#glow)" }, layer);
    } else if (e.edge) {
      const [a, b] = e.edge.split("-").map(Number);
      svg("line", { x1: nodes[a][0], y1: nodes[a][1], x2: nodes[b][0], y2: nodes[b][1], stroke: accent, "stroke-width": 2.5, opacity: 0.9, filter: "url(#glow)" }, layer);
    } else if (e.tile) {
      const [cx, cy] = tileCentre(e.tile);
      svg("polygon", { points: hexPoints(cx, cy, 36), fill: "none", stroke: accent, "stroke-width": 2.5, filter: "url(#glow)" }, layer);
    }
  }

  // ---------- describing events ----------

  function describe(e) {
    const { RES } = L();
    const who = name(e.seat);
    let title = `${who} ${KIND[e.kind] ?? e.kind}`;
    let detail = "";
    const spot = e.node !== undefined ? spotText(e.node) : "";
    switch (e.kind) {
      case "roll":
        title = `${who} rolls ${e.dice}`;
        detail = e.dice === 7 ? "Seven: discards, then the robber moves." : "Every player on that number collects.";
        break;
      case "settlement":
      case "city":
        detail = `${e.initial ? "Opening placement · " : ""}${spot}`;
        break;
      case "road":
        detail = e.initial ? "Opening road" : e.free ? "Free road (Road Building)" : "Paid road";
        break;
      case "buy_dev":
        detail = e.resource ? `Drew ${DEV[e.resource] ?? e.resource} (hidden from opponents)` : "";
        break;
      case "monopoly":
        title = `${who} plays Monopoly on ${RES[e.resource]?.label ?? e.resource}`;
        break;
      case "robber": {
        const tile = tileName(e.tile);
        title = `${who} moves the robber to ${tile}`;
        detail = e.other !== undefined ? `Steals ${RES[e.resource]?.label ?? "a card"} from ${name(e.other)}` : "Steals nothing";
        break;
      }
      case "bank_trade":
        detail = `${group(cards(e.give))} → ${group(cards(e.get))}`;
        break;
      case "player_trade":
        title = `${who} trades with ${name(e.other)}`;
        detail = `Gives ${group(cards(e.give))} · gets ${group(cards(e.get))}`;
        break;
      case "year_of_plenty":
        detail = `Takes ${group(cards(e.get))}`;
        break;
      case "discard":
        detail = `Discards ${group(cards(e.give))}`;
        break;
    }
    const before = previous(e);
    if (before && e.road !== undefined && e.road !== (before.road ?? -1) && e.road === e.seat) detail += " · takes Longest Road";
    if (before && e.army !== undefined && e.army !== (before.army ?? -1) && e.army === e.seat) detail += " · takes Largest Army";
    return { title, detail };
  }

  function previous(e) {
    const r = replay();
    return e.seq > 0 ? r.events[e.seq - 1] : null;
  }
  function tileName(key) {
    const { state, RES } = L();
    const t = state.data.samples.games[state.game].board.tiles.find((x) => x.coordinate.join(",") === key);
    return t ? `${RES[t.resource].label}${t.number ? ` ${t.number}` : ""}` : "a tile";
  }
  function spotText(node) {
    const { boardModel, RES } = L();
    const s = boardModel().spots[node];
    return `${s.tiles.map((t) => (t.number ? `${RES[t.resource].label} ${t.number}` : "Desert")).join(" · ")} · ${s.pips} pips`;
  }
  const signed = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(100 * v).toFixed(1)}`;

  // ---------- inspector ----------

  function view(box) {
    const { header, section, h, pct, state } = L();
    const r = replay();
    const e = current();
    const { title, detail } = describe(e);
    const sec = header(box, `Moment · turn ${e.turn}${state.index === r.decisive ? " · decisive" : ""}`, title, detail);
    const controls = h("div", "replay-controls");
    for (const [label, fn] of [["⏮", () => go(0)], ["◀", () => R.move(-1)], ["▶", () => R.move(1)], ["⏭", () => go(r.events.length - 1)], ["Decisive", () => go(r.decisive)]]) {
      const b = h("button", "", label);
      b.type = "button";
      b.addEventListener("click", fn);
      controls.appendChild(b);
    }
    sec.appendChild(controls);

    const odds = section(box, "Win probability after this event");
    const before = previous(e);
    for (let seat = 0; seat < 4; seat++) {
      const row = h("button", `odds${seat === r.winner ? " winner" : ""}${state.focusSeat === seat ? " focus" : ""}`);
      row.type = "button";
      const dot = h("span", "dot");
      dot.style.background = color(seat);
      const bar = h("span", "bar");
      const fill = h("i");
      fill.style.width = `${(100 * e.p[seat]).toFixed(1)}%`;
      fill.style.background = color(seat);
      bar.appendChild(fill);
      const change = before ? e.p[seat] - before.p[seat] : 0;
      const delta = h("span", `chg ${change > 0.005 ? "up" : change < -0.005 ? "down" : ""}`, Math.abs(change) >= 0.0005 ? `${signed(change)}` : "");
      row.append(dot, h("span", "who", `${name(seat)}${seat === r.winner ? " ★" : ""}`), bar, h("span", "val", pct(e.p[seat])), delta);
      row.addEventListener("click", () => {
        state.focusSeat = state.focusSeat === seat ? undefined : seat;
        L().drawInspector();
      });
      odds.appendChild(row);
    }
    odds.appendChild(h("p", "explain", "The network's own estimate from each seat's view, calibrated on 10,000 games. Δ is this event's change in points. ★ marks the eventual winner; click a player for their critical path."));

    const position = whatifAt(e.seq);
    if (position) whatifSection(box, position);
    keyMoments(box, r);
    criticalPath(box, state.focusSeat ?? e.seat, e);
    winnerPath(box, r, e);
    swings(box, r);
  }

  function whatifSection(box, position) {
    const { section, h, pct } = L();
    const sec = section(box, `What if · ${name(position.seat)} · ${position.candidates[0].n} playouts per move`);
    const actual = position.candidates.find((c) => c.actual);
    const verdict = position.actual_best
      ? "The move played was the best of these."
      : position.clearly_better
        ? `A clearly better move existed: ${position.candidates[0].label} (+${(100 * position.gain).toFixed(1)} pts).`
        : "Other moves scored higher, but within the playouts' margin of error.";
    sec.appendChild(h("p", "explain", `From this exact position, each move was played out to the end with the bot in every seat and the same dice for every move. ${verdict}`));
    const top = Math.max(...position.candidates.map((c) => c.high), 0.01);
    for (const c of position.candidates) {
      const row = h("div", `wi${c.actual ? " played" : ""}${c === position.candidates[0] ? " best" : ""}`);
      row.tabIndex = 0;
      const label = h("span", "wi-label", c.label);
      const bar = h("span", "wi-bar");
      const fill = h("i");
      fill.style.width = `${(100 * c.win) / top}%`;
      const whisker = h("b");
      whisker.style.left = `${(100 * c.low) / top}%`;
      whisker.style.width = `${(100 * (c.high - c.low)) / top}%`;
      bar.append(fill, whisker);
      const diff = c.actual ? "played" : `${signed(c.diff)} ${Math.abs(c.diff) > 3 * c.diff_se ? "" : "~"}`;
      row.append(label, bar, h("span", "wi-val", pct(c.win)), h("span", `chg ${c.actual ? "" : c.diff > 3 * c.diff_se ? "up" : c.diff < -3 * c.diff_se ? "down" : ""}`, diff), h("span", "wi-prior", `bot ${pct(c.prior)}`));
      const show = () => {
        preview = c;
        L().drawMap();
      };
      const hide = () => {
        preview = null;
        L().drawMap();
      };
      row.addEventListener("pointerenter", show);
      row.addEventListener("pointerleave", hide);
      row.addEventListener("focus", show);
      row.addEventListener("blur", hide);
      sec.appendChild(row);
    }
    sec.appendChild(h("p", "explain", `Win rate after each move with its 95% interval; Δ is the paired difference from the move played (~ marks a difference within three standard errors, which can be chance). "bot" is how often the policy picks that move. Hover a move to see it on the board. Played: ${actual.label}.`));
  }

  function keyMoments(box, r) {
    const { section, h } = L();
    if (!r.whatif?.length) return;
    const sec = section(box, "Key moments analysed in this game");
    const list = h("ol", "path");
    for (const p of r.whatif) {
      const li = h("li");
      const b = h("button", p.seq === L().state.index ? "current" : "");
      b.type = "button";
      const verdict = p.actual_best ? "best move" : p.clearly_better ? `missed +${(100 * p.gain).toFixed(1)}` : "close call";
      b.append(h("span", "t", `T${p.turn}`), h("span", "d", `${p.reason} · ${name(p.seat)}`), h("span", `chg ${p.clearly_better ? "down" : "up"}`, verdict));
      b.addEventListener("click", () => go(p.seq));
      li.appendChild(b);
      list.appendChild(li);
    }
    sec.appendChild(list);
  }

  function criticalPath(box, seat, e) {
    const { section, h, pct, state } = L();
    const stage = stageOf(e.turn);
    const vpBin = Math.max(2, Math.min(9, e.vp[seat])) - (Math.max(2, Math.min(9, e.vp[seat])) % 2);
    const pBin = Math.min(4, Math.floor(e.p[seat] * 5));
    const rows = state.data.dynamics.next_moves.filter((m) => m.stage === stage && m.vp_bin === vpBin && m.p_bin === pBin);
    const sec = section(box, `Critical path · ${name(seat)}`);
    sec.appendChild(h("p", "explain", `Players in a position like ${name(seat)}'s (turns ${stage}, ${vpBin}-${vpBin + 1} VP, ${pBin * 20}-${pBin * 20 + 20}% to win):`));
    if (!rows.length) {
      sec.appendChild(h("p", "explain", "Too few similar positions to say."));
      return;
    }
    const winners = rows.reduce((s, m) => s + m.share * m.win, 0);
    const best = rows.reduce((a, b) => (b.gain > a.gain ? b : a));
    const table = h("table", "path-table");
    const head = table.createTHead().insertRow();
    for (const t of ["Next build", "Chosen", "Winners chose", "Won", "Next 8 turns"]) head.appendChild(h("th", "", t));
    const body = table.createTBody();
    for (const m of [...rows].sort((a, b) => b.gain - a.gain)) {
      const tr = body.insertRow();
      if (m === best) tr.className = "best";
      for (const v of [NEXT[m.kind], pct(m.share), pct((m.share * m.win) / winners), pct(m.win), `${signed(m.gain)} pts`]) tr.appendChild(h("td", "", v));
    }
    sec.appendChild(table);
    sec.appendChild(h("p", "explain", `Best next build here: ${NEXT[best.kind].toLowerCase()} (${signed(best.gain)} pts over the next 8 turns, n ${best.n.toLocaleString()}). What players could afford also shapes these numbers.`));
  }

  function winnerPath(box, r, e) {
    const { section, h } = L();
    const key = ["settlement", "city", "buy_dev", "knight", "monopoly", "road_building", "robber", "player_trade"];
    const path = r.events.filter((x) => x.seq > e.seq && x.seat === r.winner && (key.includes(x.kind) || (x.kind === "road" && x.road === r.winner && (r.events[x.seq - 1]?.road ?? -1) !== r.winner)));
    const sec = section(box, `Winner's path from here · ${name(r.winner)}`);
    if (!path.length) {
      sec.appendChild(h("p", "explain", "The game ends here."));
      return;
    }
    const list = h("ol", "path");
    for (const x of path.slice(0, 10)) {
      const li = h("li");
      const b = h("button");
      b.type = "button";
      const d = describe(x);
      b.append(h("span", "t", `T${x.turn}`), h("span", "d", d.title.replace(`${name(x.seat)} `, "")), h("span", `chg ${x.delta > 0.005 ? "up" : x.delta < -0.005 ? "down" : ""}`, signed(x.delta)));
      b.addEventListener("click", () => go(x.seq));
      li.appendChild(b);
      list.appendChild(li);
    }
    sec.appendChild(list);
    if (path.length > 10) sec.appendChild(h("p", "explain", `…and ${path.length - 10} more moves.`));
  }

  function swings(box, r) {
    const { section, h } = L();
    const sec = section(box, "Biggest swings this game");
    const list = h("ol", "path");
    for (const seq of r.swings) {
      const x = r.events[seq];
      const li = h("li");
      const b = h("button");
      b.type = "button";
      const d = describe(x);
      b.append(h("span", "t", `T${x.turn}`), h("span", "d", d.title), h("span", "chg", `${(100 * x.moved).toFixed(1)} moved`));
      b.addEventListener("click", () => go(seq));
      li.appendChild(b);
      list.appendChild(li);
    }
    sec.appendChild(list);
  }

  function stageOf(turn) {
    if (turn < 20) return "0-19";
    if (turn < 40) return "20-39";
    if (turn < 60) return "40-59";
    if (turn < 80) return "60-79";
    return "80+";
  }

  // ---------- chart ----------

  function drawChart() {
    const panel = document.getElementById("timeline");
    if (!panel) return;
    const { state, h, svg, stext, css, pct, tip } = L();
    const r = replay();
    panel.hidden = !(state.mode === "replay" && r);
    if (panel.hidden) return;
    const box = document.getElementById("timeline-chart");
    box.replaceChildren();
    const legend = document.getElementById("timeline-legend");
    legend.replaceChildren();
    for (let s = 0; s < 4; s++) {
      const item = h("span");
      const key = h("i", "line");
      key.style.background = color(s);
      item.append(key, document.createTextNode(`${name(s)}${s === r.winner ? " ★" : ""}`));
      legend.appendChild(item);
    }
    const play = document.getElementById("play");
    play.onclick = () => (timer ? stop() : playOn());
    document.getElementById("where-event").textContent = `Turn ${current().turn} · event ${state.index + 1} of ${r.events.length}`;

    const width = Math.max(300, box.clientWidth), height = 170, top = 10, bottom = 22, left = 34, right = 10;
    const s = svg("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "img", "aria-label": "Win probability through the game" }, box);
    const n = r.events.length;
    const x = (i) => left + (i / Math.max(n - 1, 1)) * (width - left - right);
    const y = (p) => top + (1 - p) * (height - top - bottom);
    for (const p of [0, 0.25, 0.5, 0.75, 1]) {
      svg("line", { x1: left, x2: width - right, y1: y(p), y2: y(p), stroke: p === 0.25 ? "rgba(200,208,220,0.35)" : "rgba(255,255,255,0.06)" }, s);
      stext(s, left - 6, y(p) + 3.5, pct(p), { "text-anchor": "end", "font-size": 10, fill: css("--text-3") });
    }
    let lastTurn = -10;
    r.events.forEach((e, i) => {
      if (e.turn >= lastTurn + 10 && e.turn % 10 === 0) {
        lastTurn = e.turn;
        stext(s, x(i), height - 6, `T${e.turn}`, { "text-anchor": "middle", "font-size": 10, fill: css("--text-3") });
      }
    });
    const dx = x(r.decisive);
    svg("line", { x1: dx, x2: dx, y1: top, y2: height - bottom, stroke: css("--accent"), "stroke-width": 1, opacity: 0.8 }, s);
    const nearEnd = dx > width - right - 60;
    stext(s, nearEnd ? dx - 4 : dx + 4, top + 9, "decided", { "font-size": 10, fill: css("--accent"), "text-anchor": nearEnd ? "end" : "start" });
    for (let seat = 0; seat < 4; seat++) {
      const d = r.events.map((e, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(e.p[seat]).toFixed(1)}`).join("");
      svg("path", { d, fill: "none", stroke: color(seat), "stroke-width": seat === r.winner ? 2.4 : 1.6, opacity: seat === r.winner ? 1 : 0.8, "stroke-linejoin": "round" }, s);
    }
    for (const seq of r.swings) {
      const e = r.events[seq];
      const g = svg("g", { class: "swing", tabindex: 0, role: "button", "aria-label": describe(e).title }, s);
      svg("circle", { cx: x(seq), cy: y(e.p[e.seat]), r: 9, fill: "transparent" }, g);
      svg("rect", { x: x(seq) - 4, y: y(e.p[e.seat]) - 4, width: 8, height: 8, transform: `rotate(45 ${x(seq)} ${y(e.p[e.seat])})`, fill: color(e.seat), stroke: "#05070b", "stroke-width": 1.5 }, g);
      g.addEventListener("click", (ev) => {
        ev.stopPropagation();
        go(seq);
      });
      L().keyActivate(g, () => go(seq));
    }
    for (const p of r.whatif ?? []) {
      const g = svg("g", { class: "swing", tabindex: 0, role: "button", "aria-label": `What-if at turn ${p.turn}` }, s);
      const px = x(p.seq), py = height - bottom + 1;
      svg("rect", { x: px - 6, y: py - 12, width: 12, height: 14, fill: "transparent" }, g);
      svg("path", { d: `M${px},${py - 9} L${px + 4.5},${py} L${px - 4.5},${py} Z`, fill: p.clearly_better ? css("--cool") : css("--accent"), stroke: "#05070b", "stroke-width": 1 }, g);
      g.addEventListener("click", (ev) => {
        ev.stopPropagation();
        go(p.seq);
      });
      L().keyActivate(g, () => go(p.seq));
    }
    const cx = x(state.index);
    svg("line", { x1: cx, x2: cx, y1: top, y2: height - bottom, stroke: "#e8edf5", "stroke-width": 1.2 }, s);
    const hit = svg("rect", { x: left, y: top, width: width - left - right, height: height - top - bottom, fill: "transparent", style: "cursor: crosshair" }, s);
    s.insertBefore(hit, s.querySelector(".swing"));
    const indexAt = (ev) => {
      const rect = s.getBoundingClientRect();
      const px = ((ev.clientX - rect.left) / rect.width) * width;
      return Math.max(0, Math.min(n - 1, Math.round(((px - left) / (width - left - right)) * (n - 1))));
    };
    let dragging = false;
    hit.addEventListener("pointerdown", (ev) => {
      dragging = true;
      hit.setPointerCapture(ev.pointerId);
      go(indexAt(ev));
    });
    hit.addEventListener("pointerup", () => (dragging = false));
    hit.addEventListener("pointermove", (ev) => {
      const i = indexAt(ev);
      if (dragging && i !== state.index) go(i);
      const e = r.events[i];
      tip.show(ev, `Turn ${e.turn} · ${describe(e).title}`, [0, 1, 2, 3].map((seat) => [pct(e.p[seat]), name(seat)]));
    });
    hit.addEventListener("pointerleave", () => tip.hide());
  }

  function playOn() {
    play();
  }
})();
