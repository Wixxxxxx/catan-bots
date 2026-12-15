/*
 * Load a dataset (one model's simulated games) and fill every section.
 * datasets.json lists the datasets; the picker switches between them and
 * the choice is kept in the URL (?model=name).
 */
(() => {
  const { card, rateBars, pairBars, bars, columns, heatmap, dotPlot, pct, num, int, html } = Viz;
  const RESOURCES = ["WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"];
  const NAME = { WOOD: "Wood", BRICK: "Brick", SHEEP: "Sheep", WHEAT: "Wheat", ORE: "Ore" };
  const FLOWS = {
    produced: "Dice production",
    starting: "Starting hand",
    bank_got: "Bank & ports",
    player_got: "Player trades",
    stolen: "Robber steals",
    monopoly_got: "Monopoly",
    plenty_got: "Year of Plenty",
  };
  const BUILDS = { road: "Roads", settlement: "Settlements", city: "Cities", dev_card: "Dev cards", bank_trade: "Bank trades" };
  const CARDS = { bought: "Bought", KNIGHT: "Knights played", YEAR_OF_PLENTY: "Year of Plenty", MONOPOLY: "Monopoly", ROAD_BUILDING: "Road Building", VICTORY_POINT: "VP cards held" };
  const PAIR = [
    { label: "Winners", color: Viz.COLORS.accent() },
    { label: "Everyone else", color: Viz.COLORS.muted() },
  ];
  const ORDINAL = ["1st", "2nd", "3rd", "4th"];

  const resourceList = (combo) => (combo ? combo.split("+").map((r) => NAME[r] ?? r).join(" · ") : "None");
  const cards = (rows) => rows.map((r) => r.replace(/[A-Z]+/g, (m) => NAME[m] ?? m));
  const rateTable = (rows, label = "Group") => ({
    columns: [
      { label, value: (r) => r.label },
      { label: "Win rate", value: (r) => pct(r.rate, 1) },
      { label: "95% interval", value: (r) => `${pct(r.low, 1)}–${pct(r.high, 1)}` },
      { label: "Players", value: (r) => int(r.n) },
    ],
    rows,
  });
  const pairTable = (rows, format, label = "", names = ["Winners", "Everyone else"]) => ({
    columns: [
      { label, value: (r) => r.label },
      { label: names[0], value: (r) => format(r.a) },
      { label: names[1], value: (r) => format(r.b) },
    ],
    rows,
  });
  const relabel = (groups, label) => groups.map((g) => ({ ...g, label: label(g.group) }));
  const MIN_PLAYERS = 100;
  /** Groups large enough to chart; smaller ones stay in the table view. */
  const charted = (rows) => rows.filter((r) => r.n >= MIN_PLAYERS);
  const smallNote = (rows) => (rows.some((r) => r.n < MIN_PLAYERS) ? ` Groups under ${MIN_PLAYERS} players are in the table only.` : "");
  const pairs = (rows, label) => rows.map((r) => ({ label: label(r.name), a: r.winners, b: r.others }));

  // ---------- sections ----------

  function summary(data) {
    const tiles = document.getElementById("tiles");
    const meta = data.meta;
    const firstSeat = data.overview.seats[0];
    const cities = data.overview.archetypes.find((a) => a.name === "cities");
    tiles.replaceChildren(
      tile("Games simulated", int(meta.games), `${int(meta.decided)} with a winner`),
      tile("Average game", `${num(meta.mean_turns, 0)} turns`, `median ${num(meta.median_turns, 0)}`),
      tile("First player wins", pct(firstSeat.rate), "even split is 25%"),
      tile("Trades per game", num(data.trades.trades_per_game, 1), `${pct(data.trades.completion)} of offers accepted`),
      tile("Winners who built cities", pct(cities?.share_of_winners ?? 0), "most points from cities"),
    );
    const list = document.getElementById("takeaways");
    list.replaceChildren(
      ...data.takeaways.map((t, i) => {
        const link = html("a", "takeaway");
        link.href = `#${t.section}`;
        link.dataset.index = String(i + 1);
        link.append(html("strong", "", t.headline), html("span", "", t.detail));
        return link;
      }),
    );
  }

  function tile(label, value, note) {
    const node = html("div", "tile");
    node.append(html("div", "label", label), html("div", "value", value), html("div", "note", note));
    return node;
  }

  function openings(data, grid) {
    const o = data.openings;
    const pips = relabel(o.pips, (g) => `${g} pips`);
    card(grid, {
      title: "Win rate by opening pips",
      subtitle: "Total pips across both opening settlements." + smallNote(pips),
      draw: (div, w) => rateBars(div, w, charted(pips)),
      table: rateTable(pips, "Opening pips"),
    });
    const diversity = relabel(o.diversity, (g) => `${g} resource${g === 1 ? "" : "s"}`);
    card(grid, {
      title: "Win rate by resources covered",
      subtitle: "Different resources the two opening settlements touch." + smallNote(diversity),
      draw: (div, w) => rateBars(div, w, charted(diversity)),
      table: rateTable(diversity, "Resources"),
    });
    const common = relabel(o.combos_common, resourceList);
    card(grid, {
      title: "Most common openings",
      subtitle: "Resource mixes the bot opens on most often, by how often they win.",
      draw: (div, w) => rateBars(div, w, charted(common), { labelWidth: 200 }),
      table: rateTable(common, "Resources touched"),
    });
    const best = relabel(o.combos_best, resourceList);
    card(grid, {
      title: "Strongest openings",
      subtitle: "Highest win rates among mixes seen often enough to measure.",
      draw: (div, w) => rateBars(div, w, charted(best), { labelWidth: 200 }),
      table: rateTable(best, "Resources touched"),
    });
    const sixEight = relabel(o.six_eight, (g) => (g ? "On a 6 or 8" : "Neither"));
    card(grid, {
      title: "Sitting on a 6 or an 8",
      subtitle: "Whether either opening settlement touches a 6 or 8.",
      draw: (div, w) => rateBars(div, w, charted(sixEight)),
      table: rateTable(sixEight, "Opening"),
    });
    const ports = relabel(o.ports, (g) => (g === "" ? "No port" : g === "ANY" ? "3:1 port" : `2:1 ${NAME[g]}`));
    card(grid, {
      title: "Opening on a port",
      subtitle: "The port at either opening settlement, if any." + smallNote(ports),
      draw: (div, w) => rateBars(div, w, charted(ports)),
      table: rateTable(ports, "Port"),
    });
    const perResource = pairs(o.resource_pips, (r) => NAME[r.replace("opening_pips_", "")] ?? r);
    card(grid, {
      title: "Opening pips by resource",
      subtitle: "Mean pips of each resource under the two opening settlements.",
      legend: PAIR,
      draw: (div, w) => pairBars(div, w, perResource),
      table: pairTable(perResource, (v) => num(v, 2), "Resource"),
    });
    const seats = o.pips_by_seat.map((s) => ({ label: `${ORDINAL[s.seat - 1]} to place`, value: s.pips }));
    card(grid, {
      title: "Who gets the best spots",
      subtitle: "Mean opening pips by placement order. The first player picks first but places its second settlement last.",
      draw: (div, w) => bars(div, w, seats, { format: (v) => num(v, 1), name: "mean pips" }),
      table: { columns: [{ label: "Seat", value: (r) => r.label }, { label: "Mean pips", value: (r) => num(r.value, 2) }], rows: seats },
    });
  }

  function board(data, grid) {
    const scarce = data.board.scarce;
    const rows = scarce.map((s) => ({ label: `${NAME[s.resource]} scarce`, a: s.touching.rate, b: s.missing.rate, s }));
    card(grid, {
      title: "Should you secure the scarce resource?",
      subtitle: "Win rate of openings that touch the board's scarcest resource, and of those that don't.",
      legend: [
        { label: "Opening touches it", color: Viz.COLORS.accent() },
        { label: "Opening misses it", color: Viz.COLORS.muted() },
      ],
      draw: (div, w) => pairBars(div, w, rows, { format: (v) => pct(v), series: ["touches it", "misses it"] }),
      table: {
        columns: [
          { label: "Scarce resource", value: (r) => NAME[r.s.resource] },
          { label: "Games", value: (r) => int(r.s.games) },
          { label: "Touches it", value: (r) => `${pct(r.s.touching.rate, 1)} (n ${int(r.s.touching.n)})` },
          { label: "Misses it", value: (r) => `${pct(r.s.missing.rate, 1)} (n ${int(r.s.missing.n)})` },
        ],
        rows,
      },
    });
    const lift = Object.fromEntries(scarce.map((s) => [s.resource, s.winner_lift]));
    const present = scarce.map((s) => ({ key: s.resource, label: `${NAME[s.resource]} scarce` }));
    const cols = RESOURCES.map((r) => ({ key: r, label: NAME[r] }));
    const signed = (v) => `${v >= 0 ? "+" : "−"}${num(Math.abs(v), 1)}`;
    card(grid, {
      title: "What winners grab, by board",
      subtitle: "Extra opening pips winners held of each resource compared with all players. Red: winners held more; blue: less.",
      draw: (div, w) => heatmap(div, w, { rows: present, cols, value: (r, c) => lift[r][c], format: signed, divergingScale: true, name: "winners vs all (pips)" }),
      table: {
        columns: [{ label: "Board", value: (r) => r.label }, ...cols.map((c) => ({ label: c.label, value: (r) => signed(lift[r.key][c.key]) }))],
        rows: present,
      },
    });
  }

  function resources(data, grid) {
    const r = data.resources;
    const produced = pairs(r.produced, (n) => NAME[n]);
    card(grid, {
      title: "Cards from dice rolls",
      subtitle: "Mean cards produced per player per game.",
      legend: PAIR,
      draw: (div, w) => pairBars(div, w, produced),
      table: pairTable(produced, (v) => num(v, 1), "Resource"),
    });
    const income = pairs(r.income, (n) => FLOWS[n] ?? n);
    card(grid, {
      title: "Where cards come from",
      subtitle: "Mean cards received per player per game, by source.",
      legend: PAIR,
      draw: (div, w) => pairBars(div, w, income, { labelWidth: 120 }),
      table: pairTable(income, (v) => num(v, 1), "Source"),
    });
    const builds = pairs(r.builds, (n) => BUILDS[n] ?? n);
    card(grid, {
      title: "What gets built",
      subtitle: "Mean builds per player per game after the opening.",
      legend: PAIR,
      draw: (div, w) => pairBars(div, w, builds),
      table: pairTable(builds, (v) => num(v, 1), "Build"),
    });
    const rank = relabel(r.production_rank, (g) => (g === 1 ? "Most cards" : g === 4 ? "Fewest" : `${ORDINAL[g - 1]} most`));
    card(grid, {
      title: "Win rate by production rank",
      subtitle: "Players ranked within each game by cards collected from dice.",
      draw: (div, w) => rateBars(div, w, charted(rank)),
      table: rateTable(rank, "Rank"),
    });
    const giveRows = RESOURCES.map((k) => ({ key: k, label: NAME[k] }));
    card(grid, {
      title: "Bank and port trades",
      subtitle: "Trades by resource given (rows) and received (columns).",
      draw: (div, w) => heatmap(div, w, { rows: giveRows, cols: giveRows, value: (g, t) => r.bank_matrix[g][t], rowTitle: "Gives", colTitle: "Receives", name: "trades" }),
      table: {
        columns: [{ label: "Gives \\ receives", value: (row) => row.label }, ...giveRows.map((c) => ({ label: c.label, value: (row) => int(r.bank_matrix[row.key][c.key]) }))],
        rows: giveRows,
      },
    });
    const stolen = RESOURCES.map((k) => ({ label: NAME[k], value: r.stolen[k] }));
    card(grid, {
      title: "What the robber takes",
      subtitle: "Cards stolen by resource, over all games.",
      draw: (div, w) => bars(div, w, stolen, { labelWidth: 70, name: "cards stolen" }),
      table: { columns: [{ label: "Resource", value: (x) => x.label }, { label: "Cards stolen", value: (x) => int(x.value) }], rows: stolen },
    });
  }

  function trades(data, grid) {
    const t = data.trades;
    document.getElementById("trade-tiles").replaceChildren(
      tile("Offers per game", num(t.offers_per_game, 0), "made by all four players"),
      tile("Trades per game", num(t.trades_per_game, 1), `${pct(t.completion, 1)} of offers`),
      tile("Proposer went on to win", pct(t.who_wins.proposer), `of ${int(t.who_wins.trades)} trades`),
      tile("Partner went on to win", pct(t.who_wins.partner), "the player who accepted"),
    );
    const common = t.common.map((c) => ({ label: `${cards([c.give])[0].replaceAll("+", " + ")} → ${cards([c.want])[0].replaceAll("+", " + ")}`, value: c.count }));
    card(grid, {
      title: "Most common trades",
      subtitle: "Completed trades: what the proposer gave → what it received.",
      draw: (div, w) => bars(div, w, common, { labelWidth: 190, name: "trades" }),
      table: { columns: [{ label: "Trade", value: (x) => x.label }, { label: "Count", value: (x) => int(x.value) }], rows: common },
    });
    const rows = RESOURCES.map((k) => ({ key: k, label: NAME[k] }));
    card(grid, {
      title: "Resources traded between players",
      subtitle: "Cards the proposer gave (rows) against cards it received (columns).",
      draw: (div, w) => heatmap(div, w, { rows, cols: rows, value: (g, x) => t.matrix[g][x], rowTitle: "Gives", colTitle: "Receives", name: "cards" }),
      table: {
        columns: [{ label: "Gives \\ receives", value: (row) => row.label }, ...rows.map((c) => ({ label: c.label, value: (row) => int(t.matrix[row.key][c.key]) }))],
        rows,
      },
    });
    const byCount = relabel(t.by_count, (g) => `${g} trades`);
    card(grid, {
      title: "Win rate by trades made",
      subtitle: "Completed trades per player per game, as proposer or partner.",
      draw: (div, w) => rateBars(div, w, charted(byCount)),
      table: rateTable(byCount, "Trades"),
    });
  }

  function timeline(data, grid) {
    const first = data.timeline.first;
    const turns = first.map((f) => ({ label: BUILDS[f.kind], a: f.winners.turn, b: f.others.turn }));
    card(grid, {
      title: "Turn of the first build",
      subtitle: "Mean turn each is first built, among players who built one.",
      legend: PAIR,
      draw: (div, w) => dotPlot(div, w, turns, { axisLabel: "turn" }),
      table: pairTable(turns, (v) => (v === null ? "—" : num(v, 1)), "Build"),
    });
    const shares = first.map((f) => ({ label: BUILDS[f.kind], a: f.winners.share, b: f.others.share }));
    card(grid, {
      title: "Who builds at all",
      subtitle: "Share of players who built at least one after the opening.",
      legend: PAIR,
      draw: (div, w) => pairBars(div, w, shares, { format: (v) => pct(v) }),
      table: pairTable(shares, (v) => pct(v, 1), "Build"),
    });
    const devCards = pairs(data.timeline.dev_cards, (n) => CARDS[n] ?? n);
    card(grid, {
      title: "Development cards",
      subtitle: "Mean per player per game.",
      legend: PAIR,
      draw: (div, w) => pairBars(div, w, devCards, { labelWidth: 120 }),
      table: pairTable(devCards, (v) => num(v, 2), "Card"),
    });
  }

  function overview(data, grid) {
    const o = data.overview;
    const turns = o.turns.map((b) => ({ label: String(b.bin), value: b.games }));
    card(grid, {
      title: "Game length",
      subtitle: "Games by length, in 10-turn bins (label is the bin's start).",
      draw: (div, w) => columns(div, w, turns, { name: "games" }),
      table: { columns: [{ label: "Turns", value: (x) => `${x.label}–${Number(x.label) + 9}` }, { label: "Games", value: (x) => int(x.value) }], rows: turns },
    });
    const seats = relabel(o.seats, (g) => `${ORDINAL[g - 1]} to place`);
    card(grid, {
      title: "Win rate by placement order",
      subtitle: "The first player places first and rolls first.",
      draw: (div, w) => rateBars(div, w, charted(seats)),
      table: rateTable(seats, "Seat"),
    });
    const sources = pairs(o.vp_sources, (n) => n);
    card(grid, {
      title: "Where victory points come from",
      subtitle: "Mean points by source at the end of the game.",
      legend: PAIR,
      draw: (div, w) => pairBars(div, w, sources, { labelWidth: 100 }),
      table: pairTable(sources, (v) => num(v, 2), "Source"),
    });
    const archetypes = o.archetypes.map((a) => ({ ...a, label: a.label }));
    card(grid, {
      title: "Strategy archetypes",
      subtitle: "Each player is labelled by their largest point source: cities, settlements and Longest Road, or VP cards and Largest Army.",
      draw: (div, w) => rateBars(div, w, charted(archetypes), { labelWidth: 130 }),
      table: {
        columns: [
          { label: "Archetype", value: (r) => r.label },
          { label: "Share of winners", value: (r) => pct(r.share_of_winners, 1) },
          { label: "Win rate", value: (r) => pct(r.rate, 1) },
          { label: "Players", value: (r) => int(r.n) },
        ],
        rows: archetypes,
      },
    });
  }

  function dice(data, grid) {
    const rolls = data.dice.rolls.map((r) => ({ label: String(r.total), value: r.share, expected: r.expected }));
    card(grid, {
      title: "Dice totals",
      subtitle: `${num(data.dice.per_game, 0)} rolls a game on average, ${num(data.dice.sevens, 1)} of them sevens.`,
      legend: [
        { label: "Observed share", color: Viz.COLORS.accent() },
        { label: "Two-dice odds", color: Viz.COLORS.reference(), line: true },
      ],
      draw: (div, w) => columns(div, w, rolls, { format: (v) => pct(v, 1), yFormat: (v) => pct(v), name: "observed" }),
      table: {
        columns: [
          { label: "Total", value: (r) => r.label },
          { label: "Observed", value: (r) => pct(r.value, 2) },
          { label: "Expected", value: (r) => pct(r.expected, 2) },
        ],
        rows: rolls,
      },
    });
  }

  function samples(data) {
    const container = document.getElementById("board-card");
    const games = data.samples.games;
    let index = 0;
    const render = () => {
      const game = games[index];
      const controls = html("div", "board-controls");
      const prev = html("button", "", "← Previous");
      const next = html("button", "", "Next →");
      prev.type = next.type = "button";
      prev.addEventListener("click", () => { index = (index + games.length - 1) % games.length; render(); });
      next.addEventListener("click", () => { index = (index + 1) % games.length; render(); });
      controls.append(prev, next, html("span", "", `Game ${index + 1} of ${games.length} · ${game.turns} turns`));
      const layout = html("div", "board-layout");
      const left = html("div");
      Board.draw(left, data.samples.geometry, game);
      const right = html("div");
      right.appendChild(html("p", "subtitle", "Houses mark each player's two opening settlements; the number is the placement order."));
      const list = html("ul", "player-list");
      for (const p of game.players) {
        const item = html("li", p.won ? "winner" : "");
        const chip = html("span", "chip");
        chip.style.background = Board.PLAYER[p.color];
        const name = html("strong", "", `${p.color[0]}${p.color.slice(1).toLowerCase()} · ${ORDINAL[p.seat]} to place`);
        const right = p.won ? html("span", "badge", "Winner") : html("span", "", `${p.victory_points} VP`);
        const detail = html("div", "detail");
        const chips = html("span", "resource-chips");
        for (const res of p.opening_resources.split("+").filter(Boolean)) {
          const c = html("span", "resource-chip");
          const swatch = html("i");
          swatch.style.background = Board.RESOURCE[res].fill;
          c.append(swatch, document.createTextNode(NAME[res]));
          chips.appendChild(c);
        }
        const extras = [];
        if (p.cities) extras.push(`${p.cities} cit${p.cities === 1 ? "y" : "ies"}`);
        if (p.largest_army) extras.push("Largest Army");
        if (p.longest_road) extras.push("Longest Road");
        if (p.vp_cards) extras.push(`${p.vp_cards} VP card${p.vp_cards === 1 ? "" : "s"}`);
        detail.append(document.createTextNode(`${p.opening_pips} opening pips: `), chips, document.createTextNode(extras.length ? ` · ${extras.join(", ")}` : ""));
        item.append(chip, name, right, detail);
        list.appendChild(item);
      }
      right.appendChild(list);
      layout.append(left, right);
      container.replaceChildren(html("h3", "", "A game from the simulation"), controls, layout);
    };
    render();
  }

  // ---------- loading ----------

  async function load(name) {
    const content = document.getElementById("content");
    content.classList.add("loading");
    const response = await fetch(`data/${encodeURIComponent(name)}.json`);
    const data = await response.json();
    for (const id of ["openings-grid", "board-grid", "resources-grid", "trades-grid", "timeline-grid", "overview-grid", "dice-grid"]) {
      document.getElementById(id).replaceChildren();
    }
    document.getElementById("intro").textContent = `What "${data.meta.title}" does when it wins, across ${int(data.meta.games)} simulated four-player games.`;
    summary(data);
    openings(data, document.getElementById("openings-grid"));
    board(data, document.getElementById("board-grid"));
    resources(data, document.getElementById("resources-grid"));
    trades(data, document.getElementById("trades-grid"));
    timeline(data, document.getElementById("timeline-grid"));
    overview(data, document.getElementById("overview-grid"));
    dice(data, document.getElementById("dice-grid"));
    samples(data);
    document.getElementById("footer").textContent = `Dataset "${data.meta.title}" · ${data.meta.agents.join(", ")} in every seat · generated ${data.meta.generated}.`;
    content.classList.remove("loading");
  }

  async function start() {
    const datasets = await (await fetch("data/datasets.json")).json();
    const picker = document.getElementById("dataset");
    for (const d of datasets) {
      const option = html("option", "", `${d.title} (${int(d.games)} games)`);
      option.value = d.name;
      picker.appendChild(option);
    }
    const params = new URLSearchParams(location.search);
    const chosen = datasets.find((d) => d.name === params.get("model")) ?? datasets[0];
    picker.value = chosen.name;
    picker.addEventListener("change", () => {
      params.set("model", picker.value);
      history.replaceState(null, "", `?${params}`);
      load(picker.value);
    });
    await load(chosen.name);
  }

  start();
})();
