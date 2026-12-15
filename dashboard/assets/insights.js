/*
 * Insights: the dynamics findings as cards, each opening a deep dive in
 * the inspector with the charts behind it. Every number comes from the
 * dataset's `dynamics` section.
 */
(() => {
  const L = () => window.Lab;
  const STAGES = ["0-19", "20-39", "40-59", "60-79", "80+"];
  const KIND = {
    roll: "Dice roll", settlement: "Settlement", city: "City", road: "Road", buy_dev: "Dev card bought",
    knight: "Knight", monopoly: "Monopoly", year_of_plenty: "Year of Plenty", road_building: "Road Building",
    robber: "Robber move", bank_trade: "Bank trade", player_trade: "Player trade", discard: "Discard",
  };
  const pts = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(100 * v).toFixed(1)}`;
  const byStage = (rows) => STAGES.map((s) => rows.find((r) => (r.stage ?? r.group) === s)).filter(Boolean);
  const ACCENT = () => L().css("--accent");
  const MUTED = () => L().css("--muted");

  const I = {
    strip(box) {
      const { state, h } = L();
      const items = [...state.data.insights, { view: "calibration", headline: "How far to trust the win probability", detail: "The win probabilities come from the bot's own value network, calibrated on the outcomes of its games. See how well they predict." }];
      items.forEach((t, i) => {
        const b = h("button", `play${state.insight === t.view ? " active" : ""}`);
        b.type = "button";
        b.title = t.detail;
        b.setAttribute("aria-label", `Insight ${i + 1}: ${t.headline}. ${t.detail}`);
        b.append(h("span", "num", String(i + 1).padStart(2, "0")), h("strong", "", t.headline));
        b.addEventListener("click", () => {
          state.insight = state.insight === t.view ? null : t.view;
          state.selection = null;
          box.replaceChildren();
          I.strip(box);
          L().drawInspector();
          document.getElementById("inspector").scrollTop = 0;
        });
        box.appendChild(b);
      });
    },
    view(box) {
      const { state, header } = L();
      const d = state.data.dynamics;
      const t = state.data.insights.find((x) => x.view === state.insight) ?? { headline: "How far to trust the win probability", detail: "" };
      const sec = header(box, "Insight", t.headline, t.detail);
      const back = L().h("button", "clear", "Close ✕");
      back.type = "button";
      back.addEventListener("click", () => {
        state.insight = null;
        const strip = document.getElementById("playbook");
        strip.replaceChildren();
        I.strip(strip);
        L().drawInspector();
      });
      sec.firstChild.appendChild(back);
      (VIEWS[state.insight] ?? (() => {}))(box, d);
    },
  };
  window.LabInsights = I;

  // ---------- chart helpers ----------

  /** Two series per category, as side-by-side columns (bars when labels are long). */
  function pairs(parent, rows, { series, format, ref = null, colors = [ACCENT(), MUTED()] }) {
    const { svg, stext, h, tip, css } = L();
    const legend = h("div", "legend");
    series.forEach((label, i) => {
      if (!label) return;
      const item = h("span");
      const key = h("i");
      key.style.background = colors[i];
      item.append(key, document.createTextNode(label));
      legend.appendChild(item);
    });
    parent.appendChild(legend);
    if (rows.some((r) => r.label.length > 8)) return pairsHorizontal(parent, rows, { series, format, colors });
    const wrap = h("div", "mini-chart");
    parent.appendChild(wrap);
    const width = Math.max(300, parent.clientWidth - 32 || 330), height = 150, top = 18, bottom = 22, gutter = ref === null ? 0 : 30;
    const values = rows.flatMap((r) => [r.a, r.b]).filter((v) => v !== null && v !== undefined);
    const min = Math.min(0, ...values), max = Math.max(...values, ref ?? 0, 1e-9);
    const span = (max - min) * 1.15 || 1;
    const y = (v) => top + ((max + span * 0.1 - v) / span) * (height - top - bottom);
    const s = svg("svg", { viewBox: `0 0 ${width} ${height}`, height }, wrap);
    const band = (width - gutter) / rows.length, barW = Math.min(14, (band - 8) / 2);
    svg("line", { x1: 0, x2: width - gutter, y1: y(0), y2: y(0), stroke: "rgba(255,255,255,0.14)" }, s);
    rows.forEach((r, i) => {
      const cx = band * i + band / 2;
      const g = svg("g", { class: "m", tabindex: 0, role: "img", "aria-label": `${r.label}: ${series[0]} ${format(r.a)}, ${series[1]} ${format(r.b)}` }, s);
      svg("rect", { x: cx - band / 2, y: top, width: band, height: height - top - bottom, fill: "transparent" }, g);
      [r.a, r.b].forEach((v, k) => {
        if (v === null || v === undefined) return;
        const x0 = cx - barW - 1 + k * (barW + 2);
        const y1 = Math.min(y(0), y(v)), y2 = Math.max(y(0), y(v));
        svg("rect", { class: "paint", x: x0, y: y1, width: barW, height: Math.max(1, y2 - y1), rx: 2, fill: colors[k] }, g);
        if (k === 0 && band >= 64) stext(g, x0 + barW / 2, v >= 0 ? y1 - 4 : y2 + 11, format(v), { "text-anchor": "middle", class: "value", "font-size": 9.5 });
      });
      stext(s, cx, height - 6, r.label, { "text-anchor": "middle" });
      const show = (e) => tip.show(e, r.label, [[format(r.a), series[0]], [format(r.b), series[1]]]);
      g.addEventListener("pointerenter", show);
      g.addEventListener("pointermove", show);
      g.addEventListener("pointerleave", () => tip.hide());
      g.addEventListener("focus", show);
      g.addEventListener("blur", () => tip.hide());
    });
    if (ref !== null) {
      svg("line", { x1: 0, x2: width - gutter + 4, y1: y(ref), y2: y(ref), stroke: css("--reference"), opacity: 0.7 }, s);
      stext(s, width - 2, y(ref) + 3.5, L().pct(ref), { "text-anchor": "end" });
    }
  }

  /** Two series per category as horizontal bar pairs, for long labels. */
  function pairsHorizontal(parent, rows, { series, format, colors }) {
    const { svg, stext, h, tip } = L();
    const wrap = h("div", "mini-chart");
    parent.appendChild(wrap);
    const width = Math.max(300, parent.clientWidth - 32 || 330), rowH = 26, labelW = 112, barH = 8;
    const height = rows.length * rowH + 6;
    const values = rows.flatMap((r) => [r.a, r.b]).filter((v) => v !== null && v !== undefined);
    const min = Math.min(0, ...values), max = Math.max(0, ...values, 1e-9);
    const scale = (width - labelW - 70) / (max - min || 1);
    const zero = labelW + -min * scale;
    const s = svg("svg", { viewBox: `0 0 ${width} ${height}`, height }, wrap);
    svg("line", { x1: zero, x2: zero, y1: 0, y2: height, stroke: "rgba(255,255,255,0.16)" }, s);
    rows.forEach((r, i) => {
      const yy = 3 + i * rowH;
      const g = svg("g", { class: "m", tabindex: 0, role: "img", "aria-label": `${r.label}: ${series[0]} ${format(r.a)}, ${series[1]} ${format(r.b)}` }, s);
      svg("rect", { x: 0, y: yy, width, height: rowH, fill: "transparent" }, g);
      stext(g, labelW - 8, yy + 14, r.label, { "text-anchor": "end" });
      [r.a, r.b].forEach((v, k) => {
        if (v === null || v === undefined) return;
        const w = Math.abs(v) * scale;
        svg("rect", { class: "paint", x: v >= 0 ? zero : zero - w, y: yy + 3 + k * (barH + 2), width: Math.max(1, w), height: barH, rx: 2, fill: colors[k] }, g);
        if (k === 0) stext(g, v >= 0 ? zero + w + 4 : zero + 4, yy + 11, format(v), { "text-anchor": "start", class: "value", "font-size": 9.5 });
      });
      const show = (e) => tip.show(e, r.label, [[format(r.a), series[0]], [format(r.b), series[1]]]);
      g.addEventListener("pointerenter", show);
      g.addEventListener("pointermove", show);
      g.addEventListener("pointerleave", () => tip.hide());
      g.addEventListener("focus", show);
      g.addEventListener("blur", () => tip.hide());
    });
  }

  /** Horizontal bars around zero: gains in the accent, losses in steel. */
  function diverge(parent, rows, { format, name }) {
    const { svg, stext, h, tip, css } = L();
    const wrap = h("div", "mini-chart");
    parent.appendChild(wrap);
    const width = Math.max(300, parent.clientWidth - 32 || 330), rowH = 22, labelW = 150;
    const height = rows.length * rowH + 8;
    const extent = Math.max(...rows.map((r) => Math.abs(r.value)), 1e-9);
    const zero = labelW + (width - labelW - 40) / 2;
    const scale = (width - labelW - 40) / 2 / extent;
    const s = svg("svg", { viewBox: `0 0 ${width} ${height}`, height }, wrap);
    svg("line", { x1: zero, x2: zero, y1: 0, y2: height, stroke: "rgba(255,255,255,0.18)" }, s);
    rows.forEach((r, i) => {
      const yy = 4 + i * rowH;
      const g = svg("g", { class: "m", tabindex: 0, role: "img", "aria-label": `${r.label}: ${format(r.value)}` }, s);
      svg("rect", { x: 0, y: yy, width, height: rowH, fill: "transparent" }, g);
      stext(g, labelW - 8, yy + 14, r.label, { "text-anchor": "end" });
      const w = Math.abs(r.value) * scale;
      svg("rect", { class: "paint", x: r.value >= 0 ? zero : zero - w, y: yy + 5, width: Math.max(1, w), height: 12, rx: 2, fill: r.value >= 0 ? css("--accent") : css("--cool") }, g);
      stext(g, r.value >= 0 ? zero + w + 4 : zero - w - 4, yy + 14, format(r.value), { "text-anchor": r.value >= 0 ? "start" : "end", class: "value" });
      const show = (e) => tip.show(e, r.label, [[format(r.value), name], ...(r.n ? [[r.n.toLocaleString(), "cases"]] : [])]);
      g.addEventListener("pointerenter", show);
      g.addEventListener("pointermove", show);
      g.addEventListener("pointerleave", () => tip.hide());
      g.addEventListener("focus", show);
      g.addEventListener("blur", () => tip.hide());
    });
  }

  /** Lines over the stages, one per resource, labelled at their ends. */
  function resourceLines(parent, rows, { format }) {
    const { svg, stext, h, tip, RES, RESOURCE_ORDER } = L();
    const legend = h("div", "legend");
    for (const r of RESOURCE_ORDER) {
      const item = h("span");
      item.append(L().icon(r, 12), document.createTextNode(RES[r].label));
      legend.appendChild(item);
    }
    parent.appendChild(legend);
    const wrap = h("div", "mini-chart");
    parent.appendChild(wrap);
    const width = Math.max(300, parent.clientWidth - 32 || 330), height = 170, top = 12, bottom = 22, left = 36, right = 52;
    const max = Math.max(...rows.flatMap((r) => RESOURCE_ORDER.map((k) => r[k])), 1e-9) * 1.1;
    const x = (i) => left + (i / Math.max(rows.length - 1, 1)) * (width - left - right);
    const y = (v) => top + (1 - v / max) * (height - top - bottom);
    const s = svg("svg", { viewBox: `0 0 ${width} ${height}`, height }, wrap);
    for (const t of [0, max / 2, max]) {
      svg("line", { x1: left, x2: width - right, y1: y(t), y2: y(t), stroke: "rgba(255,255,255,0.06)" }, s);
      stext(s, left - 6, y(t) + 3.5, format(t), { "text-anchor": "end" });
    }
    rows.forEach((r, i) => stext(s, x(i), height - 6, r.stage, { "text-anchor": "middle" }));
    const ends = RESOURCE_ORDER.map((k) => ({ k, v: rows[rows.length - 1][k] })).sort((a, b) => b.v - a.v);
    let lastY = -99;
    for (const { k } of ends) {
      const d = rows.map((r, i) => `${i ? "L" : "M"}${x(i)},${y(r[k])}`).join("");
      svg("path", { d, fill: "none", stroke: RES[k].color, "stroke-width": 2, "stroke-linejoin": "round" }, s);
      rows.forEach((r, i) => {
        const g = svg("g", { class: "m", tabindex: 0, role: "img", "aria-label": `${RES[k].label}, turns ${r.stage}: ${format(r[k])}` }, s);
        svg("circle", { cx: x(i), cy: y(r[k]), r: 8, fill: "transparent" }, g);
        svg("circle", { cx: x(i), cy: y(r[k]), r: 3, fill: RES[k].color, stroke: "#05070b", "stroke-width": 1.5 }, g);
        const show = (e) => tip.show(e, `Turns ${r.stage}`, L().RESOURCE_ORDER.map((q) => [format(r[q]), RES[q].label]));
        g.addEventListener("pointerenter", show);
        g.addEventListener("pointerleave", () => tip.hide());
        g.addEventListener("focus", show);
        g.addEventListener("blur", () => tip.hide());
      });
      const ly = Math.max(lastY + 11, y(rows[rows.length - 1][k]) + 3.5);
      lastY = ly;
      stext(s, width - right + 6, ly, RES[k].label, { "font-size": 10.5 });
    }
  }

  function table(parent, columns, rows) {
    const { h } = L();
    const t = h("table", "path-table");
    const head = t.createTHead().insertRow();
    for (const c of columns) head.appendChild(h("th", "", c.label));
    const body = t.createTBody();
    for (const r of rows) {
      const tr = body.insertRow();
      for (const c of columns) tr.appendChild(h("td", "", c.value(r)));
    }
    parent.appendChild(t);
  }

  const note = (parent, text) => parent.appendChild(L().h("p", "explain", text));

  // ---------- views ----------

  const VIEWS = {
    whatif(box, d) {
      const { section, pct, stats, h } = L();
      const w = d.whatif;
      const s1 = section(box, `${w.positions} key moments · ${w.playouts} playouts per move`);
      stats(s1, [
        { label: "Move played was the best", value: pct(w.actual_best), note: "of the moves compared" },
        { label: "A clearly better move existed", value: pct(w.clearly_better), note: "beyond three standard errors" },
        { label: "Gain left, when clear", value: `+${(100 * w.gain_when_clear).toFixed(1)}`, unit: "pts", note: "win probability" },
        { label: "Bot's favourite was best", value: pct(w.favourite_best), note: "its most likely move" },
      ]);
      note(s1, "Each candidate (the bot's most likely moves and the move played) was played out to the end from the identical position, with the bot in every seat and the same dice across moves.");
      const s2 = section(box, "Where it goes wrong, by kind of moment");
      diverge(s2, w.by_reason.map((r) => ({ label: r.group ?? r.reason, value: r.clearly_better, n: r.n })), { format: (v) => pct(v), name: "of moments with a clearly better move" });
      const s3 = section(box, "By the move played");
      diverge(s3, w.by_kind.filter((r) => r.n >= 3).map((r) => ({ label: (r.actual_kind ?? "").replaceAll("_", " ").toLowerCase(), value: r.gain, n: r.n })), { format: (v) => `+${(100 * v).toFixed(1)}`, name: "mean gain left (pts)" });
      const s4 = section(box, "Biggest missed chances · click to replay");
      const list = h("ol", "path");
      for (const m of w.missed) {
        const li = h("li");
        const b = h("button");
        b.type = "button";
        b.append(h("span", "t", `#${m.game} T${m.turn}`), h("span", "d", `${m.actual} → ${m.best}`), h("span", "chg up", `+${(100 * m.gain).toFixed(1)}`));
        b.addEventListener("click", () => window.LabReplay.jumpTo(m.game, m.seq));
        li.appendChild(b);
        list.appendChild(li);
      }
      s4.appendChild(list);
      note(s4, "Gains are paired differences in win probability; each at least three standard errors: chance alone would flag fewer than 1 in 100 moments.");
    },
    decisive(box, d) {
      const { section, pct, miniBars } = L();
      const tp = d.turning_points;
      const s1 = section(box, "When the game is decided");
      miniBars(s1, byStage(tp.decisive.by_stage).map((r) => ({ label: r.group, value: r.share, n: r.n, highlight: r.share === Math.max(...tp.decisive.by_stage.map((x) => x.share)) })), { format: (v) => pct(v), name: "of games decided in these turns" });
      note(s1, "The decisive moment is the event after which the eventual winner stays at or above 50% to the end.");
      const s2 = section(box, "What decided it");
      diverge(s2, tp.decisive.by_who.map((r) => ({ label: r.group, value: r.share, n: r.n })), { format: (v) => pct(v), name: "of decisive moments" });
      const s3 = section(box, "How often the leader at a turn wins");
      miniBars(s3, tp.leader_wins.map((r) => ({ label: `T${r.turn}`, value: r.leader_wins, n: r.games, highlight: r.turn === 40 })), { ref: 0.25, format: (v) => pct(v), name: "leader goes on to win" });
      note(s3, `There are ${tp.lead_changes.per_game.toFixed(1)} lead changes per game on average; the leader is the seat with the highest win probability.`);
      const s4 = section(box, "What flips the lead");
      diverge(s4, tp.lead_changes.by_kind.slice(0, 7).map((r) => ({ label: KIND[r.group] ?? r.group, value: r.share, n: r.n })), { format: (v) => pct(v), name: "of lead changes" });
    },
    comebacks(box, d) {
      const { section, pct } = L();
      const cb = d.comebacks;
      const s1 = section(box, "How winners got there");
      diverge(s1, cb.paths.map((r) => ({ label: r.group, value: r.share, n: r.n })), { format: (v) => pct(v), name: "of wins" });
      note(s1, `"Comeback": the winner was at 15% or less at some point after turn 20. "Led from the setup": highest probability after the opening and never below 15%.`);
      const s2 = section(box, "Wins by placement order");
      pairs(s2, cb.paths_by_seat.map((r) => ({
        label: `${L().ORDINAL[r.seat - 1]} seat`,
        a: r.paths.find((p) => p.group === "comeback")?.share ?? 0,
        b: r.paths.find((p) => p.group === "led from the setup")?.share ?? 0,
      })), { series: ["comeback", "led from the setup"], format: (v) => pct(v) });
      note(s2, "Non-first seats almost never lead from the setup; they win by overtaking or coming back.");
      const s3 = section(box, "Where a winner's chances came from");
      const sources = ["settlement", "city", "road", "robber", "buy_dev", "dice", "bank_trade", "opponents' moves"];
      pairs(s3, sources.map((src) => ({
        label: { dice: "Dice", "opponents' moves": "Opponents' moves", buy_dev: "Dev cards" }[src] ?? KIND[src] ?? src,
        a: cb.sources.find((r) => r.path === "comeback" && r.source === src)?.gain ?? 0,
        b: cb.sources.find((r) => r.path === "led from the setup" && r.source === src)?.gain ?? 0,
      })), { series: ["comeback winners", "front-runners"], format: (v) => `${pts(v)} pts` });
      note(s3, "Summed change in the winner's probability over a game, by what caused it.");
    },
    road(box, d) {
      captureView(box, d, "road", "Longest Road");
    },
    army(box, d) {
      captureView(box, d, "army", "Largest Army");
    },
    values(box, d) {
      const { section, pct } = L();
      const rv = d.resource_values;
      const s1 = section(box, "What the bot thinks one card is worth");
      resourceLines(s1, byStage(rv.price_by_stage), { format: (v) => `${(100 * v).toFixed(1)}` });
      note(s1, "Change in the current player's win probability (points) from one more card in hand at the start of their turn, by the network's own valuation.");
      const s2 = section(box, "Outcome-based value ÷ the bot's price");
      const price = Object.fromEntries(rv.price_by_stage.map((r) => [r.stage, r]));
      table(s2, [{ label: "Turns", value: (r) => r.stage }, ...L().RESOURCE_ORDER.map((k) => ({ label: L().RES[k].label, value: (r) => `${(r[k] / Math.max(price[r.stage]?.[k] ?? 1, 1e-9)).toFixed(1)}×` }))], rv.realized_by_stage);
      note(s2, "Above 1×: each card produced in those turns went with more winning than the bot's price for it suggests: worth more than anticipated.");
      const s3 = section(box, "Price of a resource you don't produce");
      pairs(s3, L().RESOURCE_ORDER.map((k) => ({
        label: L().RES[k].label,
        a: rv.price_by_production.find((r) => r.resource === k && r.group === "none produced")?.price,
        b: rv.price_by_production.find((r) => r.resource === k && r.group === "producing")?.price,
      })), { series: ["produce none", "produce some"], format: (v) => `${(100 * v).toFixed(1)} pts` });
      note(s3, "After turn 20. The bot pays more for what it lacks, most of all wheat and ore.");
    },
    plays(box, d) {
      const { section } = L();
      const s1 = section(box, "What a move is worth, measured whole");
      diverge(s1, d.impact.plays.map((r) => ({ label: r.move.replaceAll("_", " ").replace("buy dev", "dev card"), value: r.actor, n: r.n })), { format: (v) => `${pts(v)}`, name: "points for the mover" });
      note(s1, "A knight is measured through the robber move it causes, Road Building through its free roads, and a trade through the build it pays for that turn.");
      const s2 = section(box, "Single events, all stages");
      diverge(s2, d.impact.by_kind_all.filter((r) => r.kind !== "roll").sort((a, b) => b.actor - a.actor).map((r) => ({ label: KIND[r.kind] ?? r.kind, value: r.actor, n: r.n })), { format: (v) => pts(v), name: "points for the actor" });
    },
    activity(box, d) {
      const { section, pct } = L();
      const rows = d.pivots.activity;
      const at = (stage, won, key) => rows.find((r) => r.stage === stage && r.won === won)?.[key];
      for (const [key, title] of [["build", "Turns with a build (settlement, city or dev card)"], ["bank_trade", "Turns with a bank trade"], ["player_trade", "Turns with a player trade"]]) {
        const sec = section(box, title);
        pairs(sec, STAGES.map((s) => ({ label: s, a: at(s, true, key), b: at(s, false, key) })), { series: ["winners", "everyone else"], format: (v) => pct(v) });
      }
    },
    robber(box, d) {
      const { section } = L();
      const rows = d.impact.robber;
      const at = (target, stage, key) => rows.find((r) => r.target === target && r.stage === stage)?.[key];
      const s1 = section(box, "Cost to the victim, by target");
      pairs(s1, STAGES.map((s) => ({ label: s, a: -(at("leader", s, "victim") ?? 0), b: -(at("other", s, "victim") ?? 0) })), { series: ["robbing the leader", "robbing someone else"], format: (v) => `${(100 * v).toFixed(1)} pts` });
      const s2 = section(box, "Gain to the robber");
      pairs(s2, STAGES.map((s) => ({ label: s, a: at("leader", s, "actor"), b: at("other", s, "actor") })), { series: ["robbing the leader", "robbing someone else"], format: (v) => `${(100 * v).toFixed(1)} pts` });
      note(s2, "Early, the bot gains most by robbing a rival for the cards it needs; late, hitting the leader hurts the leader more.");
    },
    calibration(box, d) {
      const { section, pct } = L();
      const c = d.calibration;
      const s1 = section(box, "Predicted vs what happened");
      pairs(s1, c.reliability.map((r) => ({ label: `${Math.round(100 * r.predicted)}%`, a: r.predicted, b: r.observed })), { series: ["predicted", "observed win rate"], format: (v) => pct(v) });
      note(s1, "Held-out games: positions grouped by predicted win probability, against how often those players actually won.");
      const s2 = section(box, "Prediction error by stage (Brier, lower is better)");
      pairs(s2, c.stages.map((r) => ({ label: r.stage, a: r.model, b: r.vp_turn })), { series: ["bot's value", "VP and turn only"], format: (v) => v.toFixed(3) });
      note(s2, `Overall ${c.brier.toFixed(3)} against ${c.brier_vp_turn.toFixed(3)} from victory points and turn alone, and ${c.brier_flat.toFixed(3)} for a flat 25%.`);
    },
  };

  function captureView(box, d, award, title) {
    const { section, pct } = L();
    const rows = d.impact.captures.filter((r) => r.award === award);
    const at = (how, stage, key) => rows.find((r) => r.how === how && r.stage === stage)?.[key];
    const s1 = section(box, `${title}: swing to the taker`);
    pairs(s1, STAGES.map((s) => ({ label: s, a: at("first claim", s, "taker"), b: at("steal", s, "taker") })), { series: ["first claim", "taking it from someone"], format: (v) => `${pts(v)} pts` });
    const s2 = section(box, "Cost to the player who loses it");
    pairs(s2, STAGES.map((s) => ({ label: s, a: -(at("steal", s, "holder") ?? 0), b: null })), { series: ["holder's loss when it is taken", ""], format: (v) => (v === null || v === undefined ? "—" : `${(100 * v).toFixed(1)} pts`) });
    const pivot = d.pivots[award];
    if (!pivot?.n) return;
    const s3 = section(box, award === "road" ? "The road push" : "The army push");
    note(s3, `${award === "road" ? "Pushes" : "Claims"} start around turn ${pivot.pivot_turn.p50.toFixed(0)} (middle half ${pivot.pivot_turn.p25.toFixed(0)}–${pivot.pivot_turn.p75.toFixed(0)}) and the award is taken around turn ${pivot.claim_turn.p50.toFixed(0)}. Win probability goes from ${pct(pivot.p_start)} at the start to ${pct(pivot.p_claim)} on taking it; ${pct(pivot.win_rate)} of these players win.`);
    table(s3, [
      { label: "At the start of the push", value: (r) => r.feature },
      { label: "Pushers", value: (r) => fmt(r.feature, r.pivoting) },
      { label: "Everyone else", value: (r) => fmt(r.feature, r.others) },
    ], pivot.position);
  }

  function fmt(feature, v) {
    if (/Share|probability/i.test(feature)) return L().pct(v);
    return v.toFixed(1);
  }
})();
