// Adaptive Noise Control project page. The SVG drawing and animation follow PocketRL.
(() => {
  "use strict";

  const byId = id => document.getElementById(id);
  const data = JSON.parse(byId("anc-data").textContent);
  const NS = "http://www.w3.org/2000/svg";
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const blue = "var(--accent)";
  const orange = "var(--orange)";
  const purple = "var(--purple)";
  const ink = "var(--ink-2)";
  const grey = "var(--grey)";

  const methods = {
    DWM: {name: "WM+ANC (Ours)", color: blue, square: true},
    DWM_FB: {name: "WM+ANC (Fully Binary)", color: purple},
    BP: {name: "Backprop", color: ink, dash: "6 3"},
    STE: {name: "STE Backprop", color: orange},
    WM: {name: "Plain WM", color: grey, dash: "2 4"},
    REINFORCE: {name: "Pure REINFORCE", color: purple, dash: "6 4"},
  };
  const order = ["DWM", "DWM_FB", "BP", "STE", "WM"];
  const inference = [
    {name: "Continuous", color: ink},
    {name: "Binary-activation", color: purple},
    {name: "Fully binary", color: blue},
  ];
  const games = {
    asterix: "Asterix", breakout: "Breakout", freeway: "Freeway",
    seaquest: "Seaquest", space_invaders: "Space Invaders",
  };
  const datasets = {cifar10: "CIFAR-10", fmnist: "Fashion-MNIST", mnist: "MNIST"};
  const meanMetric = "Mean (% of BP)";
  const domainNames = {
    minatar: "MinAtar", atari: "Raw-pixel Atari", residual: "Supervised (Residual)",
    no_skip: "Supervised (No-skip)",
  };
  const formatters = [0, 1, 2, 3].map(digits => new Intl.NumberFormat("en-US", {
    minimumFractionDigits: digits, maximumFractionDigits: digits,
  }));
  const format = (number, digits = 0) => formatters[digits].format(number);
  const frameCount = value => value.toFixed(3).replace(/\.?0+$/, "");
  const percent = (mean, se, digits, unit = "") => `${format(mean, digits)} ± ${format(se, digits)}${unit}`;
  const linear = (d0, d1, r0, r1) => value => r0 + (value - d0) / (d1 - d0) * (r1 - r0);
  const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));
  const ease = value => 1 - (1 - clamp(value, 0, 1)) ** 3;
  const pathOf = points => points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");

  function el(tag, attributes, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attributes)) {
      if (value == null) continue;
      if (key === "text") node.textContent = value;
      else node.setAttribute(key, value);
    }
    parent.append(node);
    return node;
  }

  function animate(duration, draw) {
    if (motion.matches) {
      draw(1);
      return () => {};
    }
    let start, id;
    function tick(now) {
      start ??= now;
      const t = Math.min(1, (now - start) / duration);
      draw(ease(t));
      if (t < 1) id = requestAnimationFrame(tick);
    }
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }

  function mount(box, render) {
    let width = 0, played = false;
    let cancel = () => {};
    function draw(animateEntrance) {
      cancel();
      width = box.clientWidth;
      if (!width) return;
      box.replaceChildren();
      const chart = render(box, width);
      if (animateEntrance) cancel = animate(chart.duration, chart.play);
      else chart.play(played ? 1 : 0);
    }
    function replay() {
      played = true;
      observer?.disconnect();
      draw(true);
    }
    const observer = "IntersectionObserver" in window ? new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) replay();
    }, {threshold: 0.12}) : null;
    if (observer) observer.observe(box);
    else played = true;
    draw(false);
    if ("ResizeObserver" in window) {
      new ResizeObserver(() => {
        if (box.clientWidth !== width) draw(false);
      }).observe(box);
    } else {
      window.addEventListener("resize", () => draw(false));
    }
    return replay;
  }

  function tooltip(box) {
    const tip = document.createElement("div");
    tip.className = "tip";
    tip.setAttribute("aria-hidden", "true");
    box.append(tip);
    return {
      show(x, y, content, announce = false) {
        tip.setAttribute("aria-hidden", String(!announce));
        tip.setAttribute("aria-live", announce ? "polite" : "off");
        tip.innerHTML = content;
        const half = tip.offsetWidth / 2 + 4;
        tip.style.left = `${clamp(x, half, box.clientWidth - half)}px`;
        tip.style.top = `${y}px`;
        tip.style.transform = y < tip.offsetHeight + 12 ? "translate(-50%,12px)" : "";
        tip.classList.add("on");
      },
      hide() {
        tip.classList.remove("on");
        tip.setAttribute("aria-hidden", "true");
      },
    };
  }

  function svgFor(box, width, height, label, keyboard = false) {
    return el("svg", {
      viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label,
      tabindex: keyboard ? "0" : null,
    }, box);
  }

  function line(parent, x1, y1, x2, y2, attributes = {}) {
    return el("line", {x1, y1, x2, y2, ...attributes}, parent);
  }

  function frame(svg, spec, w, h, m, x, y) {
    const right = w - m.r, bottom = h - m.b;
    const axis = el("g", {class: "axis"}, svg);
    el("rect", {x: m.l, y: m.t, width: right - m.l, height: bottom - m.t,
      fill: "var(--surface-2)", opacity: ".38"}, axis);
    for (const tick of spec.xTicks) {
      const tx = x(tick);
      line(axis, tx, m.t, tx, bottom, {class: "gridl"});
      line(axis, tx, bottom, tx, bottom + 4);
      el("text", {x: tx, y: bottom + 17, "text-anchor": "middle", text: tick}, axis);
    }
    for (const tick of spec.yTicks) {
      const ty = y(tick);
      line(axis, m.l, ty, right, ty, {class: "gridl"});
      line(axis, m.l - 4, ty, m.l, ty);
      el("text", {x: m.l - 7, y: ty + 4, "text-anchor": "end", text: format(tick)}, axis);
    }
    el("rect", {x: m.l, y: m.t, width: right - m.l, height: bottom - m.t,
      fill: "none", style: "stroke:var(--line-strong)"}, axis);
    el("text", {class: "lab", x: (m.l + right) / 2, y: h - 5,
      "text-anchor": "middle", text: spec.xlabel}, svg);
    el("text", {class: "ylab", transform: `translate(12 ${(m.t + bottom) / 2}) rotate(-90)`,
      "text-anchor": "middle", text: spec.ylabel}, svg);
  }

  function capWhisker(parent, a, b, position, horizontal, color) {
    const attrs = {stroke: color, "stroke-width": 1.4};
    if (horizontal) {
      line(parent, a, position, b, position, attrs);
      line(parent, a, position - 4, a, position + 4, attrs);
      line(parent, b, position - 4, b, position + 4, attrs);
    } else {
      line(parent, position, a, position, b, attrs);
      line(parent, position - 3, a, position + 3, a, attrs);
      line(parent, position - 3, b, position + 3, b, attrs);
    }
  }

  function nearest(values, position) {
    return values.reduce((best, value, i) =>
      Math.abs(value - position) < Math.abs(values[best] - position) ? i : best, 0);
  }

  function curveHover(box, svg, spec, w, h, m, x, y) {
    const tip = tooltip(box);
    const guide = el("g", {opacity: 0, "pointer-events": "none"}, svg);
    const vertical = line(guide, 0, m.t, 0, h - m.b, {
      stroke: blue, "stroke-width": 1, "stroke-dasharray": "3 3", opacity: ".8",
    });
    const horizontal = line(guide, m.l, 0, w - m.r, 0, {
      stroke: blue, "stroke-width": 1, "stroke-dasharray": "2 4", opacity: ".45",
    });
    const dots = spec.series.map(series =>
      el("circle", {r: 4, fill: series.color, stroke: "var(--surface)", "stroke-width": 1.5}, guide));
    let selected = 0;
    function show(index, announce = false) {
      selected = index;
      const step = spec.steps[index];
      const gx = x(step);
      const rows = [];
      const ys = [];
      spec.series.forEach((series, i) => {
        const point = nearest(series.steps, step);
        const actual = series.steps[point];
        const label = `<span class="tip-key" style="color:${series.color}"></span>${series.name}`;
        if (Math.abs(actual - step) > spec.tolerance) {
          dots[i].setAttribute("visibility", "hidden");
          rows.push(`${label} · no evaluation`);
          return;
        }
        const gy = y(series.mean[point]);
        ys.push(gy);
        dots[i].setAttribute("visibility", "visible");
        dots[i].setAttribute("cx", x(actual));
        dots[i].setAttribute("cy", gy);
        const time = actual === step ? "" : ` (${frameCount(actual)}M frames)`;
        rows.push(`${label} · <b>${percent(series.mean[point], series.se[point], spec.digits, spec.unit)}</b>${time}`);
      });
      vertical.setAttribute("x1", gx);
      vertical.setAttribute("x2", gx);
      horizontal.setAttribute("y1", ys[0]);
      horizontal.setAttribute("y2", ys[0]);
      guide.setAttribute("opacity", 1);
      tip.show(gx, Math.min(...ys), `<b>${spec.formatStep(step)}</b><br>${rows.join("<br>")}`, announce);
    }
    function hide() {
      guide.setAttribute("opacity", 0);
      tip.hide();
    }
    function pick(event) {
      const bounds = svg.getBoundingClientRect();
      const px = (event.clientX - bounds.left) * w / bounds.width;
      const py = (event.clientY - bounds.top) * h / bounds.height;
      if (px < m.l - 5 || px > w - m.r + 5 || py < m.t || py > h - m.b) {
        hide();
        return;
      }
      show(nearest(spec.steps.map(x), px));
    }
    svg.addEventListener("pointermove", pick);
    svg.addEventListener("pointerdown", pick);
    svg.addEventListener("pointerleave", hide);
    svg.addEventListener("blur", hide);
    svg.addEventListener("keydown", event => {
      const last = spec.steps.length - 1;
      const target = {ArrowLeft: selected - 1, ArrowRight: selected + 1, Home: 0, End: last}[event.key];
      if (event.key === "Escape") hide();
      if (target === undefined) return;
      event.preventDefault();
      show(clamp(target, 0, last), true);
    });
  }

  let clipCount = 0;
  function renderLine(box, w, spec) {
    const h = spec.whiskers ? 268 : clamp(Math.round(w * 0.55), 230, 350);
    const m = {l: spec.whiskers ? 52 : 68, r: 18, t: 12, b: 44};
    const right = w - m.r, bottom = h - m.b;
    const svg = svgFor(box, w, h, spec.label, true);
    const xScale = linear(spec.xDomain[0], spec.xDomain[1], m.l, right);
    const x = spec.logX ? value => xScale(Math.log2(value)) : xScale;
    const y = linear(spec.yDomain[0], spec.yDomain[1], bottom, m.t);
    frame(svg, spec, w, h, m, x, y);

    const clipId = `chart-clip-${++clipCount}`;
    const clip = el("clipPath", {id: clipId}, el("defs", {}, svg));
    const clipRect = el("rect", {x: m.l - 5, y: m.t, width: 0, height: bottom - m.t}, clip);
    const plot = el("g", {"clip-path": `url(#${clipId})`}, svg);
    const bandOpacity = spec.whiskers ? ".18" : ".13";
    const bandValue = value => spec.whiskers ? clamp(value, ...spec.yDomain) : value;
    for (const series of spec.series) {
      const high = series.steps.map((step, i) => [x(step), y(bandValue(series.mean[i] + series.se[i]))]);
      const low = series.steps.map((step, i) => [x(step), y(bandValue(series.mean[i] - series.se[i]))]).reverse();
      el("path", {d: pathOf(high) + "L" + pathOf(low).slice(1) + "Z",
        fill: series.color, opacity: bandOpacity}, plot);
    }
    for (const series of [...spec.series].reverse()) {
      const points = series.steps.map((step, i) => [x(step), y(series.mean[i])]);
      el("path", {d: pathOf(points), fill: "none", stroke: series.color, "stroke-width": series.square ? 2.5 : 2,
        "stroke-dasharray": series.dash, "stroke-linejoin": "round", "stroke-linecap": "round"}, plot);
      points.forEach(([px, py], i) => {
        if (spec.whiskers) {
          capWhisker(plot, y(series.mean[i] + series.se[i]), y(series.mean[i] - series.se[i]), px, false, series.color);
        }
        if (series.square) {
          el("rect", {x: px - 2.8, y: py - 2.8, width: 5.6, height: 5.6,
            fill: series.color, stroke: "var(--surface)", "stroke-width": "1.1"}, plot);
        } else {
          el("circle", {cx: px, cy: py, r: spec.whiskers ? 3 : 2.3,
            fill: "var(--surface)", stroke: series.color, "stroke-width": "1.5"}, plot);
        }
      });
    }
    curveHover(box, svg, spec, w, h, m, x, y);
    return {duration: 1300, play: progress => {
      clipRect.setAttribute("width", (right - m.l + 10) * progress);
    }};
  }

  function tickStep(maximum, count) {
    const rough = maximum / count;
    const power = 10 ** Math.floor(Math.log10(rough));
    return [1, 2, 2.5, 5, 10].find(step => step * power >= rough) * power;
  }

  function bindBarTip(hit, tip, x, y, content) {
    const show = () => tip.show(x, y, content);
    hit.addEventListener("pointerenter", show);
    hit.addEventListener("pointerdown", show);
    hit.addEventListener("pointerleave", tip.hide);
  }

  function playBars(bars, progress) {
    for (const {bar, width, detail, delay} of bars) {
      const p = ease((progress - delay) / (1 - delay));
      bar.setAttribute("width", width * p);
      detail.setAttribute("opacity", clamp((p - 0.82) / 0.18, 0, 1));
    }
  }

  function benchmarkChart(box, w, domain, metric) {
    const scores = data.benchmarks[domain][metric];
    const accuracy = domain === "residual" || domain === "no_skip";
    const ratio = metric === "mean";
    const narrow = w < 590, rowHeight = narrow ? 50 : 40;
    const m = {l: narrow ? 4 : 175, r: narrow ? 4 : 142, t: 8, b: 44};
    const h = m.t + rowHeight * order.length + m.b;
    const right = w - m.r, bottom = h - m.b, digits = accuracy ? 2 : 1;
    const label = ratio ? meanMetric : accuracy ? "Test accuracy (%)" : "Final evaluation return";
    const upper = Math.max(...Object.values(scores).map(([mean, se]) => mean + se));
    const step = accuracy ? 25 : tickStep(upper, narrow ? 4 : 6);
    const end = accuracy ? 100 : Math.ceil(upper / step) * step;
    const x = linear(0, end, m.l, right);
    const svg = svgFor(box, w, h, `${domainNames[domain]} · ${games[metric] || datasets[metric] || meanMetric}`);
    const axis = el("g", {class: "axis"}, svg);
    el("rect", {x: m.l, y: m.t, width: right - m.l, height: bottom - m.t,
      fill: "var(--surface-2)", opacity: ".38"}, axis);
    for (let tick = 0; tick <= end; tick += step) {
      const tx = x(tick);
      line(axis, tx, m.t, tx, bottom, {class: "gridl"});
      line(axis, tx, bottom, tx, bottom + 4);
      el("text", {x: tx, y: bottom + 17, text: format(tick),
        "text-anchor": tick === 0 && narrow ? "start" : tick === end && narrow ? "end" : "middle"}, axis);
    }
    line(axis, m.l, bottom, right, bottom);
    el("text", {class: "lab", x: (m.l + right) / 2, y: h - 5,
      "text-anchor": "middle", text: label}, svg);

    const rows = el("g", {}, svg);
    const reference = line(svg, x(scores.BP[0]), m.t, x(scores.BP[0]), bottom, {
      stroke: orange, "stroke-dasharray": "5 4", "stroke-width": 1.4, opacity: 0,
    });
    const labels = el("g", {}, svg);
    const tip = tooltip(box);
    const bars = order.map((key, index) => {
      const [mean, se] = scores[key];
      const method = methods[key];
      const name = domain === "atari" && key === "STE" ? "STE (LayerNorm)" : method.name;
      const top = m.t + index * rowHeight;
      const barY = top + (narrow ? 24 : 13), bh = 14;
      const textY = top + (narrow ? 14 : 23);
      const text = percent(mean, se, digits, accuracy || ratio ? "%" : "");
      if (index) line(rows, m.l, top, right, top, {stroke: "var(--line)"});
      const bar = el("rect", {x: m.l, y: barY, height: bh, width: 0, rx: 1,
        fill: method.color, opacity: key === "DWM" ? 1 : ".78"}, rows);
      const detail = el("g", {opacity: 0}, labels);
      if (se > 0) {
        const lo = x(Math.max(0, mean - se)), hi = x(Math.min(end, mean + se));
        const mid = barY + bh / 2;
        line(detail, lo, mid, hi, mid, {stroke: "var(--surface)", "stroke-width": "3.4"});
        capWhisker(detail, lo, hi, mid, true, "var(--ink)");
      }
      el("text", {class: "bar-label", x: narrow ? m.l : m.l - 10, y: textY,
        "text-anchor": narrow ? "start" : "end",
        style: key === "DWM" ? `fill:${blue}` : null, text: name}, labels);
      el("text", {class: `val${key === "DWM" ? " ours" : ""}`, x: w - 2, y: textY,
        "text-anchor": "end", text}, detail);
      const hit = el("rect", {class: "hit", x: 0, y: top + 1, width: w, height: rowHeight - 2}, labels);
      bindBarTip(hit, tip, x(mean), barY, `<b>${name}</b><br>${label} · <b>${text}</b>`);
      return {bar, detail, width: x(mean) - m.l, delay: index * 0.1};
    });
    return {duration: 1050, play: p => {
      playBars(bars, p);
      reference.setAttribute("opacity", clamp((p - 0.7) / 0.3, 0, 0.9));
    }};
  }

  function latencyChart(box, w, device, batch) {
    const settings = Object.entries(data.latency[batch][device]);
    const narrow = w < 520, groupHeight = 119, m = {l: narrow ? 3 : 138, r: 123};
    const right = w - m.r, h = settings.length * groupHeight;
    const hardware = device === "cpu" ? "CPU Xeon 8470Q" : "GPU RTX 5090";
    const svg = svgFor(box, w, h, `Median forward-pass latency on ${hardware}, batch ${batch}`);
    const tip = tooltip(box);
    const bars = [];
    settings.forEach(([name, cells], groupIndex) => {
      const top = groupIndex * groupHeight;
      const x = linear(0, Number(cells[0][0]), m.l, right);
      if (groupIndex) line(svg, 0, top, w, top, {stroke: "var(--line)"});
      el("text", {class: "ptlab", x: 3, y: top + 19, text: name}, svg);
      cells.forEach(([value, speedup], index) => {
        const method = inference[index], y = top + 30 + index * 25;
        if (!narrow) {
          el("text", {class: "bar-label", x: m.l - 10, y: y + 11, "text-anchor": "end", text: method.name}, svg);
        }
        el("rect", {x: m.l, y, height: 14, width: right - m.l, rx: 1, fill: "var(--surface-2)"}, svg);
        const bar = el("rect", {x: m.l, y, height: 14, width: 0, rx: 1, fill: method.color}, svg);
        const detail = el("g", {opacity: 0}, svg);
        el("text", {class: "val", x: w - 56, y: y + 11, "text-anchor": "end", text: `${value} ms`}, detail);
        if (speedup) {
          el("rect", {x: w - 49, y: y - 1, width: 48, height: 17, rx: 1,
            fill: "var(--accent-soft)", stroke: "var(--line)"}, detail);
          el("text", {class: "speed-label", x: w - 25, y: y + 11, "text-anchor": "middle",
            text: `${speedup}×`}, detail);
        }
        const hit = el("rect", {class: "hit", x: 0, y: y - 3, width: w, height: 20}, svg);
        bindBarTip(hit, tip, x(Number(value)), y, `<b>${name} · ${method.name}</b><br><b>${value} ms</b>`
          + (speedup ? ` · ${speedup}× vs. continuous` : ""));
        bars.push({bar, detail, width: x(Number(value)) - m.l, delay: groupIndex * 0.09 + index * 0.035});
      });
    });
    return {duration: 1150, play: p => playBars(bars, p)};
  }

  function legend(container, series) {
    container.replaceChildren(...series.map(({name, color, dash, square}) => {
      const item = document.createElement("span");
      const swatch = document.createElement("i");
      swatch.className = dash ? "dash" : square ? "sq" : "";
      if (dash) swatch.style.color = color;
      else swatch.style.background = color;
      item.append(swatch, name);
      return item;
    }));
  }

  function tabs(id, change) {
    const group = byId(id);
    group.addEventListener("click", event => {
      const button = event.target.closest("button[data-value]");
      if (!button || button.getAttribute("aria-pressed") === "true") return;
      for (const tab of group.querySelectorAll("button")) {
        tab.setAttribute("aria-pressed", String(tab === button));
      }
      change(button.dataset.value);
    });
  }

  function setBenchmarkMetrics(metrics, active) {
    byId("benchmark-metric").replaceChildren(...Object.entries(metrics).map(([key, title]) => {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.value = key;
      button.setAttribute("aria-pressed", String(key === active));
      button.textContent = title;
      return button;
    }));
  }

  const isRL = domain => domain === "minatar" || domain === "atari";
  let domain = "minatar", metric = "mean";
  const rlMetrics = {mean: meanMetric, ...games};
  setBenchmarkMetrics(rlMetrics, metric);
  const replayBenchmarks = mount(byId("chart-benchmarks"), (box, w) => benchmarkChart(box, w, domain, metric));
  tabs("benchmark-domain", value => {
    if (isRL(domain) !== isRL(value)) metric = isRL(value) ? "mean" : "cifar10";
    domain = value;
    setBenchmarkMetrics(isRL(domain) ? rlMetrics : datasets, metric);
    replayBenchmarks();
  });
  tabs("benchmark-metric", value => {
    metric = value;
    replayBenchmarks();
  });

  let curveDomain = "minatar", game = "breakout";
  function rlSpec() {
    const selected = data.curves[curveDomain][game];
    const series = order.map(key => ({
      ...methods[key], steps: selected[key].steps_m, mean: selected[key].mean, se: selected[key].se,
    }));
    const upper = Math.max(...series.flatMap(s => s.mean.map((value, i) => value + s.se[i])));
    const step = Math.max(1, tickStep(upper, 5));
    const end = Math.ceil(upper / step) * step;
    const yTicks = Array.from({length: Math.round(end / step) + 1}, (_, i) => i * step);
    return {series, steps: selected.BP.steps_m, xDomain: [0, 200], yDomain: [0, end],
      xTicks: [0, 50, 100, 150, 200], yTicks, xlabel: "Environment frames (millions)", ylabel: "Evaluation return",
      label: `${domainNames[curveDomain]} · ${games[game]} learning curves. Use arrow keys to inspect evaluation points.`,
      formatStep: value => `${frameCount(value)}M frames`, tolerance: 0.05, digits: 3, unit: ""};
  }
  legend(byId("curve-legend"), order.map(key => methods[key]));
  const replayCurves = mount(byId("chart-curves"), (box, w) => renderLine(box, w, rlSpec()));
  tabs("curve-domain", value => {
    curveDomain = value;
    replayCurves();
  });
  tabs("curve-game", value => {
    game = value;
    replayCurves();
  });

  let scalingMode = "zoom";
  const zoomMethods = ["DWM", "BP", "STE"];
  const fullMethods = [...zoomMethods, "WM", "REINFORCE"];
  function scalingSpec(dimension) {
    const width = dimension === "width", full = scalingMode === "full";
    const steps = width ? [48, 96, 192, 384] : [2, 4, 8, 16, 32];
    const series = (full ? fullMethods : zoomMethods).map(key => {
      const method = methods[key];
      const points = steps.map(value => data.scaling[width ? `D8_F${value}` : `D${value}_F96`][method.name]);
      return {...method, steps, mean: points.map(point => point[0]), se: points.map(point => point[1])};
    });
    return {series, steps, logX: true, xTicks: steps, xDomain: [Math.log2(steps[0]), Math.log2(steps.at(-1))],
      yDomain: full ? [0, 100] : width ? [86, 95.2] : [68, 96.5],
      yTicks: full ? [0, 20, 40, 60, 80, 100] : width ? [86, 88, 90, 92, 94] : [70, 75, 80, 85, 90, 95],
      xlabel: width ? "Channel width (F)" : "Hidden depth (D)", ylabel: "CIFAR-10 test accuracy (%)",
      label: `CIFAR-10 ${dimension} scaling. Use arrow keys to inspect evaluation points.`,
      formatStep: value => width ? `${value} channels` : `${value} hidden layers`,
      tolerance: 0, digits: 2, unit: "%", whiskers: true};
  }
  legend(byId("scaling-legend"), zoomMethods.map(key => methods[key]));
  const replayWidth = mount(byId("chart-width"), (box, w) => renderLine(box, w, scalingSpec("width")));
  const replayDepth = mount(byId("chart-depth"), (box, w) => renderLine(box, w, scalingSpec("depth")));
  tabs("scaling-mode", value => {
    scalingMode = value;
    legend(byId("scaling-legend"), (value === "full" ? fullMethods : zoomMethods).map(key => methods[key]));
    replayWidth();
    replayDepth();
  });

  let device = "cpu", batch = "64";
  legend(byId("speed-legend"), inference);
  const replaySpeed = mount(byId("chart-speed"), (box, w) => latencyChart(box, w, device, batch));
  tabs("speed-device", value => {
    device = value;
    replaySpeed();
  });
  tabs("speed-batch", value => {
    batch = value;
    replaySpeed();
  });

  const root = document.documentElement;
  const theme = byId("theme");
  theme.setAttribute("aria-pressed", String(root.dataset.theme === "dark"));
  theme.addEventListener("click", () => {
    const dark = root.dataset.theme !== "dark";
    root.dataset.theme = dark ? "dark" : "light";
    theme.setAttribute("aria-pressed", String(dark));
    try {
      localStorage.setItem("theme", root.dataset.theme);
    } catch {
      // The toggle still works if storage is unavailable.
    }
  });

  const copy = byId("copy-bib");
  let copyTimer;
  copy.addEventListener("click", async () => {
    const text = byId("bibtex").textContent;
    let copied = false;
    try {
      await navigator.clipboard.writeText(text);
      copied = true;
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(byId("bibtex"));
      selection.removeAllRanges();
      selection.addRange(range);
      try {
        copied = document.execCommand("copy");
      } catch {
        // The BibTeX remains selected for manual copying.
      }
      if (copied) selection.removeAllRanges();
    }
    clearTimeout(copyTimer);
    copy.textContent = copied ? "Copied" : "Selected";
    copyTimer = setTimeout(() => { copy.textContent = "Copy"; }, 1800);
  });

  if ("IntersectionObserver" in window && !motion.matches) {
    root.classList.add("js");
    const reveal = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        entry.target.classList.add("in");
        reveal.unobserve(entry.target);
      }
    });
    document.querySelectorAll("[data-in]").forEach(node => reveal.observe(node));
  }

  document.querySelectorAll("[data-count]").forEach(node => {
    const {count, suffix, digits} = node.dataset;
    animate(1100, p => { node.textContent = `${(Number(count) * p).toFixed(Number(digits))}${suffix}`; });
  });

  const nav = document.querySelector("nav.top");
  const links = nav.querySelector(".links");
  const targets = Array.from(links.querySelectorAll("a"), link => ({
    link, section: byId(link.hash.slice(1)),
  }));
  let active = null, pending = false;
  function syncNav() {
    pending = false;
    const line = nav.getBoundingClientRect().bottom + 26;
    let next = null;
    for (const {link, section} of targets) {
      if (section.getBoundingClientRect().top > line) break;
      next = link;
    }
    if (window.scrollY > 0 && window.scrollY + window.innerHeight >= root.scrollHeight - 4) {
      next = targets.at(-1).link;
    }
    if (next === active) return;
    for (const {link} of targets) {
      link.classList.toggle("active", link === next);
      if (link === next) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }
    active = next;
    if (active) {
      const span = links.getBoundingClientRect(), tab = active.getBoundingClientRect();
      if (tab.left < span.left || tab.right > span.right) {
        links.scrollLeft += tab.left < span.left ? tab.left - span.left : tab.right - span.right;
      }
    }
  }
  function requestNavSync() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(syncNav);
  }
  window.addEventListener("scroll", requestNavSync, {passive: true});
  window.addEventListener("resize", requestNavSync);
  window.addEventListener("hashchange", requestNavSync);
  syncNav();
})();
