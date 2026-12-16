"use strict";

const element = id => document.getElementById(id);
const format = value => Number(value).toFixed(2);

function svg(parent, tag, attributes, text) {
  const child = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) child.setAttribute(key, value);
  if (text !== undefined) child.textContent = text;
  parent.append(child);
  return child;
}

function showRun({manifest, windows}) {
  const {STDN, Persistence} = manifest.metrics;
  element("duration").textContent = manifest.horizon * manifest.minutes;
  element("scope").textContent = manifest.preview
    ? "预览训练 · 不作为论文复现成绩" : "完整划分训练 · 是否达到论文结果需另行核对";
  element("stdnMAE").textContent = format(STDN.mae);
  element("baseMAE").textContent = format(Persistence.mae);
  element("counts").textContent = `${manifest.test_windows} / ${windows.length}`;
  element("prov").textContent = [
    `运行 ${manifest.run_id}`, manifest.device, `STDN ${manifest.upstream_commit.slice(0, 12)}`,
    `最佳第 ${manifest.best_epoch} 轮`, `训练窗 ${manifest.train_windows_used}`,
    `验证窗 ${manifest.val_windows_used}`
  ].join(" | ");
  STDN.by_horizon.forEach((forecast, index) => {
    const baseline = Persistence.by_horizon[index];
    const row = element("rows").insertRow();
    const values = [(index + 1) * manifest.minutes, format(forecast.mae), format(baseline.mae),
      format(forecast.rmse), format(baseline.rmse)];
    for (const value of values) row.insertCell().textContent = value;
  });
}

function color(ratio, gain) {
  const stops = gain ? [[250,116,97], [27,56,80], [108,237,196]]
                     : [[34,58,101], [80,207,242], [255,240,152]];
  const part = ratio <= 0.5 ? 0 : 1;
  const rgb = stops[part].map((start, channel) =>
    Math.round(start + (stops[part + 1][channel] - start) * (ratio * 2 - part)));
  return `rgb(${rgb.join(",")})`;
}

function createGraph({positions, edges}, selectNode) {
  const graph = element("graph");
  const horizontal = positions.map(point => point[0]);
  const vertical = positions.map(point => point[1]);
  const left = Math.min(...horizontal), top = Math.min(...vertical);
  const width = Math.max(...horizontal) - left, height = Math.max(...vertical) - top;
  const scale = Math.min(544 / (width || 1), 360 / (height || 1));
  const points = positions.map(([column, row]) => ({
    cx: (column - left) * scale + (580 - width * scale) / 2,
    cy: (row - top) * scale + (400 - height * scale) / 2
  }));
  for (const [source, target] of edges) {
    svg(graph, "line", {
      x1: points[source].cx, y1: points[source].cy, x2: points[target].cx, y2: points[target].cy,
      stroke: "#446072", "stroke-width": 0.8, opacity: 0.7
    });
  }
  const dots = points.map((point, index) => {
    const dot = svg(graph, "circle", {...point, r: 3.1});
    svg(dot, "title", {}, String(index));
    dot.addEventListener("click", () => selectNode(index));
    return dot;
  });
  const ring = svg(graph, "circle", {fill: "none", stroke: "#fff", "stroke-width": 2, r: 6, "pointer-events": "none"});
  return function updateGraph(sample, node, step, layer) {
    const gain = layer === "gain";
    const flow = layer === "actual" || layer === "stdn";
    const errors = sample.stdn[step].map((value, index) => Math.abs(value - sample.actual[step][index]));
    const values = gain ? errors.map((error, index) =>
      Math.abs(sample.persistence[step][index] - sample.actual[step][index]) - error)
      : flow ? sample[layer][step] : errors;
    const bound = Math.max(1, ...values.map(Math.abs));
    const flows = flow ? [...sample.actual.flat(), ...sample.stdn.flat()] : [];
    const low = gain ? -bound : Math.min(0, ...flows);
    const high = flow ? Math.max(low + 1, ...flows) : bound;
    element("colorbar").style.background = `linear-gradient(90deg,${[0, 0.5, 1].map(level => color(level, gain))})`;
    element("scaleMin").textContent = format(low);
    element("scaleMax").textContent = format(high);
    dots.forEach((dot, index) => {
      dot.setAttribute("fill", color((values[index] - low) / (high - low), gain));
      dot.firstChild.textContent = `路口 ${index} · ${format(values[index])}`;
    });
    ring.setAttribute("cx", points[node].cx);
    ring.setAttribute("cy", points[node].cy);
  };
}

function drawSeries(sample, node, step, {history, horizon, minutes}) {
  const series = element("series");
  series.replaceChildren();
  const traces = [
    [sample.history, "#8abaff", 0], [sample.actual, "#e7f0f4", history],
    [sample.stdn, "#6be8ce", history], [sample.persistence, "#ffc070", history]
  ];
  const values = traces.flatMap(([rows]) => rows.map(row => row[node]));
  const low = Math.min(0, ...values), high = Math.max(low + 1, ...values);
  const horizontal = index => 55 + index * 500 / (history + horizon - 1);
  const vertical = value => 260 - (value - low) / (high - low) * 220;
  for (let tick = 0; tick <= 4; tick++) {
    const value = low + (high - low) * tick / 4, position = vertical(value);
    svg(series, "line", {x1: 55, x2: 555, y1: position, y2: position, stroke: "#29404e"});
    svg(series, "text", {x: 47, y: position + 4, "text-anchor": "end", fill: "#a9bfcb", "font-size": 11}, Math.round(value));
  }
  for (const index of [0, history - 1, history + horizon - 1]) {
    svg(series, "text", {x: horizontal(index), y: 281, "text-anchor": "middle", fill: "#a9bfcb", "font-size": 11},
      `${(index - history + 1) * minutes} min`);
  }
  for (const [index, stroke] of [[history - 1, "#8abaff"], [history + step, "#ffc070"]]) {
    svg(series, "line", {x1: horizontal(index), x2: horizontal(index), y1: 29, y2: 260, stroke, opacity: 0.75, "stroke-dasharray": "4 5"});
  }
  for (const [rows, stroke, start] of traces) {
    const points = rows.map((row, index) => `${horizontal(start + index)},${vertical(row[node])}`);
    if (start) points.unshift(`${horizontal(history - 1)},${vertical(sample.history[history - 1][node])}`);
    svg(series, "polyline", {points: points.join(" "), fill: "none", stroke, "stroke-width": 2.3, "stroke-linejoin": "round"});
  }
  svg(series, "text", {x: 55, y: 19, fill: "#a9bfcb", "font-size": 11}, "原始流量数值");
}

function mountReplay(bundle) {
  const {manifest, windows, node_ids: nodes} = bundle;
  const [node, picker, slider, layer, play] = ["node", "window", "horizon", "layer", "play"].map(element);
  showRun(bundle);
  windows.forEach((sample, index) => {
    const time = sample.times ? ` · ${sample.times[manifest.history - 1].slice(5, 16)}` : "";
    picker.add(new Option(`#${sample.index}${time}`, index));
  });
  node.max = nodes.length - 1;
  slider.max = manifest.horizon;
  const selectedNode = () => Math.max(0, Math.min(nodes.length - 1, Math.trunc(Number(node.value) || 0)));
  const updateGraph = createGraph(bundle, index => {
    node.value = index;
    render();
  });
  function render() {
    const sample = windows[picker.value], step = Number(slider.value) - 1, index = selectedNode();
    const lead = (step + 1) * manifest.minutes;
    const actual = sample.actual[step][index], forecast = sample.stdn[step][index];
    element("horizonText").textContent = `预测步长 +${lead} 分钟`;
    element("seriesTitle").textContent = `路口 ${nodes[index]} · 流量曲线`;
    element("clock").textContent = sample.times
      ? `起报 ${sample.times[manifest.history - 1]} → ${sample.times[manifest.history + step]}（数据时钟，时区未确认）`
      : "使用相对时间，起点为最后一条观测";
    element("selected").textContent = `+${lead} 分钟 · 真实 ${format(actual)} / STDN ${format(forecast)}`
      + ` / 持平 ${format(sample.persistence[step][index])} · STDN 绝对误差 ${format(Math.abs(forecast - actual))}`;
    updateGraph(sample, index, step, layer.value);
    drawSeries(sample, index, step, manifest);
  }
  for (const control of [node, picker, slider, layer]) control.addEventListener("input", render);
  node.addEventListener("change", () => { node.value = selectedNode(); render(); });
  let timer = null;
  play.addEventListener("click", () => {
    if (timer !== null) {
      clearInterval(timer);
      timer = null;
    } else {
      timer = setInterval(() => {
        slider.value = Number(slider.value) % manifest.horizon + 1;
        render();
      }, 700);
    }
    play.setAttribute("aria-pressed", String(timer !== null));
    play.textContent = timer === null ? "播放步长" : "暂停";
  });
  render();
}

const payload = element("payload");
const replay = JSON.parse(payload.textContent);
payload.remove();
mountReplay(replay);
