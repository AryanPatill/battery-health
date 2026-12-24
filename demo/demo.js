"use strict";
/* Every number comes from data.js; scripts/build_demo.py stops if a headline is no longer true. */
(function () {
  const $ = (id) => document.getElementById(id),
    NS = "http://www.w3.org/2000/svg",
    reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const add = (to, tag, attrs, str) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (str != null) e.textContent = str;
    to.append(e);
    return e;
  };
  const radios = (name, opts, now) =>
    opts
      .map(
        ([v, t]) =>
          `<label><input type="radio" name="${name}" value="${v}"${v === now ? " checked" : ""}><span>${t}</span></label>`,
      )
      .join("");
  const choice = (name, title, opts, now) =>
    `<fieldset><legend>${title}</legend><div class="seg">${radios(name, opts, now)}</div></fieldset>`;
  const on = (name, f) =>
    document.querySelectorAll(`input[name="${name}"]`).forEach((i) => i.addEventListener("change", () => f(i.value)));
  const text = (n, main, small) => {
    $(`b${n}-text`).innerHTML = `<p>${main}</p><p class="catch">${small}</p>`;
  };
  const size = (s, H) => {
    const W = Math.max(270, s.parentNode.clientWidth);
    s.setAttribute("viewBox", `0 0 ${W} ${H}`);
    s.setAttribute("height", H);
    s.replaceChildren();
    return W;
  };
  const cellName = (c) => c.replace("Cell", "Cell "),
    n0 = (v) => Math.round(v).toLocaleString("en-US");

  /* The charge curve of one cell at one age, over the curve when it was new. */
  function drawCurve(b, svg, c, i, H) {
    const [V0, DV] = b.curve_V,
      v = c.dqdv[i],
      W = size(svg, H),
      l = 2,
      r = 2,
      base = H - 42,
      top = Math.max(...b.cells.flatMap((k) => k.dqdv.map((d) => Math.max(...d)))),
      V1 = V0 + DV * (v.length - 1);
    const x = (u) => l + ((u - V0) / (V1 - V0)) * (W - l - r),
      y = (q) => base - (q / top) * (base - 14),
      line = (d) => d.map((q, k) => (k ? "L" : "M") + x(V0 + k * DV).toFixed(1) + " " + y(q).toFixed(1)).join("");
    const [a, z] = b.windows[c.cell];
    add(svg, "rect", { x: x(a), y: 4, width: x(z) - x(a), height: base - 4, class: "win" });
    add(svg, "line", { x1: l, x2: W - r, y1: base, y2: base, class: "grid" });
    for (let u = 3.5; u <= V1 + 1e-9; u += 0.1)
      add(
        svg,
        "text",
        { x: x(u), y: H - 24, "text-anchor": u < 3.55 ? "start" : u > V1 - 0.05 ? "end" : "middle" },
        u.toFixed(1),
      );
    add(svg, "text", { x: W - r, y: H - 5, "text-anchor": "end" }, "Volts during the charge");
    add(svg, "path", { d: line(c.dqdv[0]), class: "new" });
    add(svg, "path", { d: line(v) + `L${x(V1)} ${base}L${x(V0)} ${base}Z`, class: "area" });
    add(svg, "path", { d: line(v), class: "est" });
  }

  function opening(b) {
    const s = { cell: b.cells[0], i: 0, on: false, last: 0, frame: 0 },
      seek = $("b-seek"),
      play = $("b-play"),
      box = $("b-cell");
    const lastCycle = Math.max(...b.cells.map((c) => c.cycle.at(-1))),
      low = 5 * Math.floor(Math.min(...b.cells.flatMap((c) => [...c.measured, ...c.estimate])) / 5),
      left = 34,
      right = 8;
    $("b-cells").innerHTML = radios(
      "cell",
      b.cells.map((c) => [c.cell, cellName(c.cell)]),
      s.cell.cell,
    );
    $("b-src").textContent = "Source: " + b.sources.soh + ".";
    function fade() {
      const c = s.cell,
        svg = $("b-fade"),
        H = 240,
        W = size(svg, H),
        l = left,
        r = right,
        x = (n) => l + (n / lastCycle) * (W - l - r),
        y = (q) => 6 + ((101 - q) / (101 - low)) * (H - 50);
      for (let q = 100; q >= low; q -= 10) {
        add(svg, "line", { x1: l, x2: W - r, y1: y(q), y2: y(q), class: "grid" });
        add(svg, "text", { x: l - 6, y: y(q) + 4, "text-anchor": "end" }, q);
      }
      add(svg, "text", { x: W - r, y: H - 5, "text-anchor": "end" }, "Charge cycles");
      for (const n of [0, 4000, 8000])
        add(svg, "text", { x: x(n), y: H - 24, "text-anchor": n === 8000 ? "end" : n ? "middle" : "start" }, n0(n));
      const line = (k, end) =>
        c.cycle
          .slice(0, end)
          .map((n, i) => (i ? "L" : "M") + x(n).toFixed(1) + " " + y(c[k][i]).toFixed(1))
          .join("");
      add(svg, "path", { d: line("baseline"), class: "base" });
      c.cycle.forEach((n, i) => add(svg, "circle", { cx: x(n), cy: y(c.measured[i]), r: 2, class: "real" }));
      add(svg, "path", { d: line("estimate", s.i + 1), class: "est" });
      add(svg, "line", { x1: x(c.cycle[s.i]), x2: x(c.cycle[s.i]), y1: 0, y2: H - 42, class: "cur" });
      add(svg, "circle", { cx: x(c.cycle[s.i]), cy: y(c.estimate[s.i]), r: 6, class: "now" });
    }
    function show() {
      const c = s.cell,
        e = c.estimate[s.i],
        m = c.measured[s.i],
        d = Math.abs(e - m);
      drawCurve(b, $("b-curve"), c, s.i, 260);
      fade();
      $("b-est").textContent = e.toFixed(1) + " %";
      $("b-real").textContent = m.toFixed(1) + " %";
      $("b-lost").textContent = (100 - m).toFixed(1) + " %";
      $("b-name").textContent = `${cellName(c.cell)}, ${b.nominal_capacity_mAh} mAh lithium-ion`;
      $("b-big").textContent = m.toFixed(1);
      $("b-big").style.setProperty("--w", Math.max(62, Math.min(125, 62 + ((m - 60) / 40) * 63)).toFixed(1) + "%");
      box.style.setProperty("--real", Math.min(100, m) + "%");
      box.style.setProperty("--est", Math.min(100, e) + "%");
      $("b-err").textContent =
        `The model is off by ${d.toFixed(1)} percentage point${d.toFixed(1) === "1.0" ? "" : "s"}`;
      $("b-err2").textContent =
        `Counting cycles alone would be off by ${Math.abs(c.baseline[s.i] - m).toFixed(1)}. Health in % of the rated capacity.`;
      seek.value = s.i;
      seek.setAttribute(
        "aria-valuetext",
        `${n0(c.cycle[s.i])} cycles, estimate ${e.toFixed(1)} percent, measured ${m.toFixed(1)} percent`,
      );
      $("b-clock").textContent = n0(c.cycle[s.i]) + " cycles";
    }
    const setOn = (v) => {
      s.on = v;
      cancelAnimationFrame(s.frame);
      play.textContent = v ? "Pause" : s.i === s.cell.cycle.length - 1 ? "Age it again" : "Age it";
      if (v) {
        s.last = performance.now();
        s.frame = requestAnimationFrame(step);
      }
    };
    function step(ms) {
      if (!s.on) return;
      if (ms - s.last > (reduced ? 400 : 90)) {
        s.last = ms;
        s.i++;
        if (s.i >= s.cell.cycle.length - 1) {
          s.i = s.cell.cycle.length - 1;
          setOn(false);
        }
        show();
      }
      if (s.on) s.frame = requestAnimationFrame(step);
    }
    const pick = (name) => {
      s.cell = b.cells.find((c) => c.cell === name);
      s.i = 0;
      seek.max = s.cell.cycle.length - 1;
      setOn(!reduced);
      show();
    };
    on("cell", pick);
    play.addEventListener("click", () => {
      if (!s.on && s.i === s.cell.cycle.length - 1) s.i = 0;
      setOn(!s.on);
      show();
    });
    seek.addEventListener("input", () => {
      s.i = +seek.value;
      setOn(false);
      show();
    });
    $("b-fade").addEventListener("click", (e) => {
      const f = $("b-fade").getBoundingClientRect(),
        n = ((e.clientX - f.left - left) / (f.width - left - right)) * lastCycle;
      s.i = s.cell.cycle.reduce((k, v, i, a) => (Math.abs(v - n) < Math.abs(a[k] - n) ? i : k), 0);
      setOn(false);
      show();
    });
    /* light moves over the foil with the pointer */
    box.addEventListener("pointermove", (e) => {
      const f = box.getBoundingClientRect();
      box.firstElementChild.style.setProperty("--mx", ((e.clientX - f.left) / f.width) * 100 + "%");
    });
    new ResizeObserver(show).observe($("b-curve").parentNode);
    pick(s.cell.cell);
  }

  function game(b) {
    const ROUNDS = 5,
      seek = $("g-seek"),
      check = $("g-check"),
      next = $("g-next"),
      mean = (k) => rounds.reduce((t, r) => t + r[k], 0) / rounds.length;
    let deck, rounds, now;
    const draw = () => drawCurve(b, $("g-curve"), now.c, now.i, 320);
    const out = () => ($("g-out").textContent = (+seek.value).toFixed(1) + " %");
    const deal = () => {
      now = deck.pop();
      seek.value = 85;
      seek.disabled = check.hidden = false;
      next.hidden = true;
      $("g-scale").replaceChildren();
      $("g-say").textContent = `Cell ${rounds.length + 1} of ${ROUNDS}.`;
      const peak = Math.round((100 * Math.max(...now.c.dqdv[now.i])) / Math.max(...now.c.dqdv[0]));
      $("g-curve").setAttribute(
        "aria-label",
        `Charge curve of an unknown cell. Its peak has ${peak} % of its first height.`,
      );
      out();
      draw();
    };
    const start = () => {
      rounds = [];
      $("g-table").hidden = true;
      /* one random age from each of five different cells */
      deck = [...b.cells]
        .map((c) => ({ c, i: 1 + Math.floor(Math.random() * (c.cycle.length - 1)), key: Math.random() }))
        .sort((p, q) => p.key - q.key)
        .slice(0, ROUNDS);
      deal();
    };
    const mark = (v, label, colour, y) => {
      const at = `left:${(100 * (Math.max(60, v) - 60)) / 40}%;--c:${colour}`,
        shift = v > 92 ? ";translate:-90%" : v < 66 ? ";translate:-10%" : "";
      return `<i style="${at}"></i><span style="${at};top:${y}px${shift}">${label}</span>`;
    };
    check.addEventListener("click", () => {
      const m = now.c.measured[now.i],
        e = now.c.estimate[now.i],
        g = +seek.value,
        r = { cell: cellName(now.c.cell), m, you: Math.abs(g - m), model: Math.abs(e - m) };
      rounds.push(r);
      seek.disabled = check.hidden = true;
      $("g-scale").innerHTML =
        mark(g, "You", "var(--gold)", -14) +
        mark(m, "Measured " + m.toFixed(1), "#fff", 62) +
        mark(e, "Model", "var(--blue-d)", 8);
      const tie = r.you.toFixed(1) === r.model.toFixed(1),
        won = r.you < r.model;
      $("g-say").textContent =
        `It was ${r.cell} after ${n0(now.c.cycle[now.i])} charges. You were off by ${r.you.toFixed(1)}, the model (blue) by ${r.model.toFixed(1)}. ` +
        (tie ? "A tie." : won ? "You win this one." : "The model wins this one.");
      const row = (h, k, c) =>
        `<tr class="${c}"><th scope="row">${h}</th>${rounds.map((q) => `<td>${q[k].toFixed(1)}</td>`).join("")}<td>${mean(k).toFixed(1)}</td></tr>`;
      $("g-table").innerHTML =
        `<tr><th scope="col">Off by</th>${rounds.map((_, i) => `<th scope="col">${i + 1}</th>`).join("")}<th scope="col">Average</th></tr>` +
        row("You", "you", "you") +
        row("Model", "model", "mod");
      $("g-table").hidden = false;
      const done = rounds.length === ROUNDS;
      if (done)
        $("g-say").textContent +=
          mean("you") < mean("model")
            ? " Over five cells, you beat the model."
            : " Over five cells, the model was closer.";
      next.textContent = done ? "Play again" : "Next cell";
      next.hidden = false;
      next.focus({ preventScroll: true });
    });
    next.addEventListener("click", () => (rounds.length === ROUNDS ? start() : deal()));
    seek.addEventListener("input", out);
    start();
    new ResizeObserver(draw).observe($("g-curve").parentNode);
  }

  function accuracy(b) {
    const cells = Object.entries(b.rmse_by_cell),
      worst = [...cells]
        .sort((p, q) => q[1].model - p[1].model)
        .slice(0, 2)
        .map(([c]) => cellName(c));
    text(
      1,
      `Counting cycles misses the true health by ${b.rmse.baseline.toFixed(2)} percentage points (RMSE). Reading part of the charge brings that to ${b.rmse.model.toFixed(2)}, on cells the model never saw.`,
      `The catch: the cells are not equal. Most of the remaining error sits in ${worst[0]} and ${worst[1]}.`,
    );
    $("b1-chart").innerHTML =
      '<p class="ct">Error per cell [percentage points, RMSE]. Hollow: counting cycles. Filled: reading the charge.</p><svg class="b" role="img"></svg>';
    const svg = $("b1-chart").querySelector("svg"),
      max = 3.5;
    svg.setAttribute(
      "aria-label",
      "Error per cell, cycle count against charge reading: " +
        cells.map(([c, v]) => `${cellName(c)} ${v.baseline.toFixed(2)} against ${v.model.toFixed(2)}`).join("; "),
    );
    const draw = () => {
      const H = 300,
        W = size(svg, H),
        l = 30,
        w = (W - l) / cells.length,
        y = (v) => H - 34 - (v / max) * (H - 60);
      for (let v = 0; v <= 3; v++) {
        add(svg, "line", { x1: l, x2: W, y1: y(v), y2: y(v), class: "grid" });
        add(svg, "text", { x: l - 8, y: y(v) + 4, "text-anchor": "end" }, v);
      }
      cells.forEach(([c, v], i) => {
        const x = l + (i + 0.5) * w;
        add(svg, "line", { x1: x, x2: x, y1: y(v.baseline) + 7, y2: y(v.model) - 7, class: "link" });
        add(svg, "circle", { cx: x, cy: y(v.baseline), r: 6, class: "ghost" });
        add(svg, "circle", { cx: x, cy: y(v.model), r: 7, class: "dot" });
        add(svg, "text", { x, y: y(v.model) + 23, "text-anchor": "middle", class: "hi" }, v.model.toFixed(1));
        add(svg, "text", { x, y: H - 6, "text-anchor": "middle" }, W < 520 ? c.replace("Cell", "") : cellName(c));
      });
    };
    new ResizeObserver(draw).observe(svg.parentNode);
  }

  function life(b) {
    const mae = (n, m = "power_law_prior", h = "estimated") =>
        b.rul_mae.find((x) => x.horizon_cycles === n && x.method === m && x.history === h).mae_cycles,
      N = [1000, 2000, 3000];
    text(
      2,
      `From the first 1,000 cycles, the forecast of when a cell drops to 80% health is off by ${n0(mae(1000))} cycles on average. A straight line through the same data is off by ${n0(mae(1000, "linear_extrapolation"))}.`,
      `The catch: seeing more of the cell's life does not help here. After 3,000 cycles the error is still ${n0(mae(3000))}. The forecast uses the model's own health estimates; with measured health it is ${n0(mae(3000, "power_law_prior", "measured"))}.`,
    );
    $("b2-chart").innerHTML = `${choice(
      "seen",
      "The forecast has seen",
      N.map((n) => [String(n), n0(n) + " cycles"]),
      "1000",
    )}<p class="ct">Cycles until 80% health. Bar: range meant to hold the truth 9 times out of 10. Blue dot: forecast. Black diamond: what really happened.</p><svg class="b" role="img"></svg><p class="ct" id="b2-out" aria-live="polite"></p>`;
    const svg = $("b2-chart").querySelector("svg"),
      max = 9500;
    let seen = 1000;
    const draw = () => {
      const rows = b.rul.filter(
          (x) => x.method === "power_law_prior" && x.history === "estimated" && x.horizon_cycles === seen,
        ),
        H = rows.length * 36 + 44,
        W = size(svg, H),
        l = 58,
        x = (v) => l + (v / max) * (W - l - 8);
      for (const v of [0, 2000, 4000, 6000, 8000]) {
        add(svg, "line", { x1: x(v), x2: x(v), y1: 4, y2: H - 34, class: "grid" });
        add(svg, "text", { x: x(v), y: H - 14, "text-anchor": "middle" }, n0(v));
      }
      let inside = 0;
      rows.forEach((q, i) => {
        const y = 22 + i * 36,
          t = x(q.actual_eol_cycle),
          ok = q.actual_eol_cycle >= q.interval_low_cycle && q.actual_eol_cycle <= q.interval_high_cycle;
        inside += ok;
        add(svg, "text", { x: 0, y: y + 4 }, cellName(q.cell));
        add(svg, "line", { x1: x(q.interval_low_cycle), x2: x(q.interval_high_cycle), y1: y, y2: y, class: "range" });
        add(svg, "circle", { cx: x(q.predicted_eol_cycle), cy: y, r: 6, class: "dot" });
        add(svg, "path", {
          d: `M${t} ${y - 8}L${t + 7} ${y}L${t} ${y + 8}L${t - 7} ${y}Z`,
          class: ok ? "true" : "miss",
        });
      });
      add(svg, "line", {
        x1: x(seen),
        x2: x(seen),
        y1: 4,
        y2: H - 34,
        stroke: "currentColor",
        "stroke-dasharray": "3 4",
      });
      svg.setAttribute(
        "aria-label",
        rows
          .map(
            (q) =>
              `${cellName(q.cell)}: forecast ${n0(q.predicted_eol_cycle)}, range ${n0(q.interval_low_cycle)} to ${n0(q.interval_high_cycle)}, real ${n0(q.actual_eol_cycle)}`,
          )
          .join("; "),
      );
      $("b2-out").textContent =
        `The dashed line is where the forecast is made. The truth falls inside the range for ${inside} of ${rows.length} cells${inside < rows.length ? "; a red diamond is a miss" : ""}.`;
    };
    on("seen", (v) => {
      seen = +v;
      draw();
    });
    new ResizeObserver(draw).observe(svg.parentNode);
  }

  function transfer(b) {
    const t = b.transfer,
      max = 1.05 * Math.max(t.from_oxford, t.rate_matched),
      bar = (cls, label, v) =>
        `<div class="${cls}"><p><span>${label}</span><b>${v.toFixed(1)}</b></p><i style="width:${(100 * v) / max}%"></i></div>`;
    text(
      3,
      `The second battery type has different chemistry and was charged about nine times faster. Trained on those cells, the same method works. Trained on the Oxford cells only, its error is ${t.ratio.value.toFixed(1)} times as large (95% range ${t.ratio.ci.map((v) => v.toFixed(1)).join(" to ")}), far past the limit of ${t.limit} set beforehand.`,
      "The catch: the reason is not known. Charging speed alone can break the model, but training at a closer speed did not repair it.",
    );
    $("b3-chart").innerHTML =
      `<p class="ct">Error on the second battery type [percentage points, RMSE]</p><div class="tb">${bar("", "Trained on this type", t.own)}${bar("grey", "Counting cycles", t.baseline)}${bar("bad", "Trained on the Oxford cells", t.from_oxford)}${bar("bad", "Oxford cells, closer charging speed", t.rate_matched)}</div><p class="note">${n0(t.n_cycles)} charges of six cells. Source: ${b.sources.transfer}.</p>`;
  }

  function uses(b) {
    const fail = b.failing_pairs,
      worst = (k) => Math.max(...b.uses.flatMap((u) => u.other.map((o) => o[k].rmse))).toFixed(1),
      sum = (k) => b.uses.reduce((t, u) => t + u[k], 0);
    const max = 1.02 * Math.max(...b.uses.flatMap((u) => [u.mixed.fixed.rmse, ...u.other.map((o) => o.fixed.rmse)]));
    text(
      4,
      `${sum("cells")} batteries of one type were charged and emptied in four different ways. Trained on batteries used the same way, the model beats counting cycles on ${sum("cells_better")} of them. Trained on another way of use, it fails in ${fail.fixed[0]} of ${fail.pairs} cases: more than ${b.transfer.limit} times that error, and no better than counting cycles. One cause is how the curve is read: the model looks at fixed voltages, and the peak had moved. When the voltages follow the peak, the largest error among these 12 cases falls from ${worst("fixed")} to ${worst("moving")} points. Between ${Math.min(...fail.moving)} and ${Math.max(...fail.moving)} of ${fail.pairs} cases still fail, depending on how health is defined and the curve is compared. Some of those are too close to call.`,
      "The catch: the groups were also charged at different speeds and temperatures, so the use is not the only possible cause. The health range here is narrower, so do not compare these errors with the charts above.",
    );
    $("b4-chart").innerHTML = `${choice(
      "use",
      "The battery being checked is used like this",
      b.uses.map((u) => [u.id, u.name]),
      "2",
    )}${choice(
      "range",
      "The model reads",
      [
        ["fixed", "Fixed voltages"],
        ["moving", "Voltages that follow the peak"],
      ],
      "fixed",
    )}<p class="ct">Error [percentage points, RMSE] by what the model was trained on. Red: over the limit set beforehand, <span id="b4-limit"></span>.</p><div class="tb" id="b4-bars" aria-live="polite"></div>`;
    const bar = (cls, label, v) =>
      `<div class="${cls}"><p><span>${label}</span><b>${v.toFixed(1)}</b></p><i style="width:${(100 * v) / max}%"></i></div>`;
    const tested = (label, r) =>
      bar(r.over_limit ? "bad" : "part", label + (r.limit_in_range ? " <em>(too close to call)</em>" : ""), r.rmse);
    let id = "2",
      range = "fixed";
    const draw = () => {
      const u = b.uses.find((x) => x.id === id);
      $("b4-limit").textContent = `${(b.transfer.limit * u.own).toFixed(1)} points`;
      $("b4-bars").innerHTML =
        bar("", "The same use (fixed voltages)", u.own) +
        bar("grey", "Nothing, only counting cycles", u.baseline) +
        u.other.map((o) => tested(`Only: ${o.from.toLowerCase()}`, o[range])).join("") +
        tested("All three other uses", u.mixed[range]) +
        `<p class="note">${n0(u.n_cycles)} charges of ${u.cells} cells. The first two bars are the same in both views. Health is measured against the first cycles of each cell. Source: ${b.sources.uses}.</p>`;
    };
    on("use", (v) => {
      id = v;
      draw();
    });
    on("range", (v) => {
      range = v;
      draw();
    });
    draw();
  }

  [opening, game, accuracy, life, transfer, uses].forEach((f) => f(window.BATTERY));
})();

/* No form on the page sends anything: Enter must not reload the page. */
document.addEventListener("submit", (e) => e.preventDefault());

/* File paths in a note sit behind a small "Source" button. */
(function () {
  const NOTE = ".note, .note span, .cap, figcaption, [data-notes] p",
    PATH = /Source: (.*?)\.(?=\s+[A-Z0-9]|\s*$)/;
  const tidy = () =>
    document.querySelectorAll(NOTE).forEach((p) => {
      for (const n of [...p.childNodes]) {
        const m = n.nodeType === 3 && PATH.exec(n.data);
        if (!m) continue;
        const rest = n.splitText(m.index),
          b = document.createElement("button"),
          s = document.createElement("span");
        rest.data = rest.data.slice(m[0].length);
        b.type = "button";
        b.className = "srcbtn";
        b.textContent = "Source";
        b.setAttribute("aria-expanded", "false");
        s.className = "srcpath";
        s.hidden = true;
        s.textContent = m[1];
        b.addEventListener("click", () => {
          s.hidden = !s.hidden;
          b.setAttribute("aria-expanded", String(!s.hidden));
        });
        rest.before(b, " ", s);
        const main = [...p.childNodes].find((c) => c.nodeType === 3 && c.data.trim());
        if (main && b.compareDocumentPosition(main) & 4) p.append(" ", b, " ", s); // the sentence first, then the button
      }
    });
  let due = 0;
  new MutationObserver(() => {
    cancelAnimationFrame(due);
    due = requestAnimationFrame(tidy);
  }).observe(document.querySelector("main"), { childList: true, subtree: true, characterData: true });
  tidy();
})();
