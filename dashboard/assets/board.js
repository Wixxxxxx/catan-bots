/*
 * Draw one simulated game's board: tiles, number tokens, ports and each
 * player's opening settlements. Geometry comes from the dataset (tile
 * centres and node positions in hex-size units, pointy-topped).
 */
const Board = (() => {
  const { el, text } = Viz;
  const SIZE = 34;
  const RESOURCE = {
    WOOD: { fill: "#2f6b2f", label: "Wood", ink: "#ffffff" },
    BRICK: { fill: "#b44a2a", label: "Brick", ink: "#ffffff" },
    SHEEP: { fill: "#8db84a", label: "Sheep", ink: "#1b2a10" },
    WHEAT: { fill: "#e0a92b", label: "Wheat", ink: "#2b2118" },
    ORE: { fill: "#7d8796", label: "Ore", ink: "#ffffff" },
    DESERT: { fill: "#d8c38f", label: "Desert", ink: "#2b2118" },
  };
  const PLAYER = {
    RED: "#c0392b",
    BLUE: "#2e6fb7",
    ORANGE: "#e67e22",
    WHITE: "#f4f1ea",
  };
  const PIPS = { 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1 };

  function hexPoints(cx, cy) {
    return Array.from({ length: 6 }, (_, k) => {
      const a = ((-90 + 60 * k) * Math.PI) / 180;
      return `${(cx + SIZE * Math.cos(a)).toFixed(1)},${(cy + SIZE * Math.sin(a)).toFixed(1)}`;
    }).join(" ");
  }

  /** Draw a board into `container`; returns the SVG. */
  function draw(container, geometry, game) {
    const nodes = Object.fromEntries(Object.entries(geometry.nodes).map(([id, [x, y]]) => [id, [x * SIZE, y * SIZE]]));
    const xs = Object.values(nodes).map((p) => p[0]);
    const ys = Object.values(nodes).map((p) => p[1]);
    const pad = SIZE * 1.25;
    const minX = Math.min(...xs) - pad, minY = Math.min(...ys) - pad;
    const width = Math.max(...xs) - minX + pad, height = Math.max(...ys) - minY + pad;
    const svg = el("svg", { viewBox: `${minX} ${minY} ${width} ${height}`, class: "board-svg", role: "img" }, container);
    svg.setAttribute("aria-label", describe(game));

    for (const tile of game.board.tiles) {
      const [cx, cy] = geometry.tiles[tile.coordinate.join(",")].map((v) => v * SIZE);
      const style = RESOURCE[tile.resource];
      el("polygon", { points: hexPoints(cx, cy), fill: style.fill, stroke: "#f3ead4", "stroke-width": 3, "stroke-linejoin": "round" }, svg);
      text(svg, cx, cy - SIZE * 0.52, style.label, { "text-anchor": "middle", "font-size": 8.5, "font-weight": 600, fill: style.ink });
      if (tile.number) numberToken(svg, cx, cy + 3, tile.number);
      if (tile.coordinate.join(",") === game.board.robber.join(",")) robber(svg, cx, cy + 4);
    }
    for (const port of game.board.ports) drawPort(svg, nodes, port);
    for (const player of game.players) {
      for (const node of [player.opening_1, player.opening_2]) {
        if (node >= 0) settlement(svg, nodes[node], player);
      }
    }
    return svg;
  }

  function numberToken(svg, cx, cy, number) {
    const hot = number === 6 || number === 8;
    el("circle", { cx, cy, r: 12.5, fill: "#fbf6e8", stroke: "rgba(43,33,24,0.35)", "stroke-width": 1 }, svg);
    text(svg, cx, cy + 3, String(number), { "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: hot ? "#a63d1f" : "#2b2118" });
    const pips = PIPS[number];
    for (let i = 0; i < pips; i++) {
      el("circle", { cx: cx + (i - (pips - 1) / 2) * 3, cy: cy + 7.5, r: 1.1, fill: hot ? "#a63d1f" : "#2b2118" }, svg);
    }
  }

  function robber(svg, cx, cy) {
    el("circle", { cx, cy: cy - 8, r: 4.5, fill: "#3b3b3b" }, svg);
    el("path", { d: `M${cx - 6},${cy + 8} Q${cx},${cy - 10} ${cx + 6},${cy + 8} Z`, fill: "#3b3b3b" }, svg);
  }

  function drawPort(svg, nodes, port) {
    const [a, b] = port.nodes.map((n) => nodes[n]);
    const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
    const length = Math.hypot(mx, my) || 1;
    const px = mx + (mx / length) * SIZE * 0.62, py = my + (my / length) * SIZE * 0.62;
    for (const end of [a, b]) {
      el("line", { x1: px, y1: py, x2: end[0], y2: end[1], stroke: "#c9a56b", "stroke-width": 3, "stroke-linecap": "round" }, svg);
    }
    const generic = port.resource === "ANY";
    el("circle", { cx: px, cy: py, r: 13, fill: generic ? "#fbf6e8" : RESOURCE[port.resource].fill, stroke: "#7a5230", "stroke-width": 1.5 }, svg);
    const ink = generic ? "#2b2118" : RESOURCE[port.resource].ink;
    text(svg, px, py + (generic ? 4 : 0), generic ? "3:1" : "2:1", { "text-anchor": "middle", "font-size": 9, "font-weight": 700, fill: ink });
    if (!generic) text(svg, px, py + 9, RESOURCE[port.resource].label, { "text-anchor": "middle", "font-size": 6.5, fill: ink });
  }

  function settlement(svg, [x, y], player) {
    const s = 8;
    const d = `M${x},${y - s} L${x + s},${y - s / 4} L${x + s},${y + s} L${x - s},${y + s} L${x - s},${y - s / 4} Z`;
    el("path", { d, fill: PLAYER[player.color] ?? "#999", stroke: "#2b2118", "stroke-width": 1.6, "stroke-linejoin": "round" }, svg);
    text(svg, x, y + s - 2, String(player.seat + 1), { "text-anchor": "middle", "font-size": 8, "font-weight": 700, fill: player.color === "WHITE" || player.color === "ORANGE" ? "#2b2118" : "#ffffff" });
  }

  function describe(game) {
    const winner = game.players.find((p) => p.won);
    return `Board of game ${game.game}, ${game.turns} turns, won by ${winner ? winner.color.toLowerCase() : "nobody"}.`;
  }

  return { draw, RESOURCE, PLAYER };
})();
