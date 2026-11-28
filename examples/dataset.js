// patina dataset loader: shared by mlp/ and kmeans/.
// Formats:
//   CSV: x1,x2,...,label  (optional header row, string labels allowed)
//        delimiter auto-detected: comma, semicolon, tab
//        lines starting with # and blank lines skipped
//   JSON: [[x1,x2,label], ...]  or  [{x1:.., x2:.., label:..}, ...]
//        or {features: [[...]], labels: [...]}
//   K-means: pass {hasLabel: false} -> every column is a feature.
// No polling, no timeouts. Pure parsing, event callers await fetch / file.text().
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function splitLine(line, delim) {
  // Minimal CSV: handles quoted cells with commas inside.
  const out = [];
  let cur = "", inQ = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (c === '"') { if (inQ && line[i + 1] === '"') { cur += '"'; i++; } else inQ = !inQ; }
    else if (c === delim && !inQ) { out.push(cur); cur = ""; }
    else cur += c;
  }
  out.push(cur);
  return out.map((s) => s.trim().replace(/^"(.*)"$/, "$1"));
}

function isNumeric(s) { return s !== "" && Number.isFinite(Number(s)); }

export function parseDataset(text, name, opts = {}) {
  const hasLabel = opts.hasLabel !== false;
  const trimmed = text.trim();
  if (!trimmed) throw new Error("Empty file: no rows found.");
  if (trimmed.startsWith("[") || trimmed.startsWith("{")) return parseJsonDataset(text, name, hasLabel);
  return parseCsvDataset(text, name, hasLabel);
}

function parseJsonDataset(text, name, hasLabel) {
  const data = JSON.parse(text);
  let rows = null, featureNames = null;
  if (Array.isArray(data)) {
    if (data.length === 0) throw new Error("JSON array is empty.");
    if (Array.isArray(data[0])) { rows = data; }
    else if (typeof data[0] === "object") {
      const keys = Object.keys(data[0]);
      const labelKey = hasLabel ? (keys.find((k) => /^(label|y|target|class)$/i.test(k)) || keys[keys.length - 1]) : null;
      featureNames = hasLabel ? keys.filter((k) => k !== labelKey) : keys;
      rows = data.map((o) => hasLabel ? [...featureNames.map((k) => o[k]), o[labelKey]] : [...featureNames.map((k) => o[k])]);
    } else throw new Error("JSON: expected array of arrays or array of objects.");
  } else if (data && Array.isArray(data.features)) {
    rows = data.features.map((f, i) => hasLabel ? [...f, (data.labels || [])[i]] : [...f]);
    if (Array.isArray(data.feature_names)) featureNames = data.feature_names;
    if (Array.isArray(data.featureNames)) featureNames = data.featureNames;
  } else throw new Error("JSON: expected [[x.., label], ...] or [{...}] or {features, labels}.");
  return buildDataset(rows, name, hasLabel, featureNames);
}

function parseCsvDataset(text, name, hasLabel) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim() !== "" && !l.trim().startsWith("#"));
  if (lines.length === 0) throw new Error("No data rows found.");
  const first = lines[0];
  const counts = [",", ";", "\t"].map((d) => splitLine(first, d).length);
  const delim = [",", ";", "\t"][counts.indexOf(Math.max(...counts))];
  const allRows = lines.map((l) => splitLine(l, delim));
  let header = null, start = 0;
  const nCols = allRows[0].length;
  // Header = first row has a non-numeric feature cell.
  const featCells = hasLabel ? allRows[0].slice(0, nCols - 1) : allRows[0];
  if (featCells.some((c) => !isNumeric(c))) { header = allRows[0]; start = 1; }
  if (lines.length - start === 0) throw new Error("Header only, no data rows.");
  const rows = [];
  let skipped = 0;
  for (let i = start; i < allRows.length; i++) {
    const r = allRows[i];
    if (r.length !== nCols) { skipped++; continue; }
    const feats = hasLabel ? r.slice(0, nCols - 1) : r;
    if (!feats.every(isNumeric)) { skipped++; continue; }
    rows.push(r.map((c) => isNumeric(c) ? Number(c) : c));
  }
  if (rows.length === 0) throw new Error("No valid rows. Expected numeric features" + (hasLabel ? " + label." : "."));
  let featureNames = null;
  if (header) featureNames = hasLabel ? header.slice(0, nCols - 1) : header;
  const ds = buildDataset(rows, name, hasLabel, featureNames);
  ds.skipped = skipped;
  return ds;
}

function buildDataset(rows, name, hasLabel, featureNames) {
  const nCols = rows[0].length;
  const inputDim = hasLabel ? nCols - 1 : nCols;
  if (inputDim < 1) throw new Error("Need at least 1 feature column.");
  const xs = [];
  const rawLabels = [];
  for (const r of rows) {
    for (let j = 0; j < inputDim; j++) {
      const v = Number(r[j]);
      if (!Number.isFinite(v)) throw new Error("Non-finite feature value: " + r[j]);
      xs.push(v);
    }
    if (hasLabel) rawLabels.push(r[inputDim]);
  }
  let ys = null, classNames = [];
  if (hasLabel) {
    const allNumeric = rawLabels.every((v) => typeof v === "number" && Number.isInteger(v));
    if (allNumeric) {
      const uniq = [...new Set(rawLabels)].sort((a, b) => a - b);
      classNames = uniq.map((v) => String(v));
      const map = new Map(uniq.map((v, i) => [v, i]));
      ys = new Uint32Array(rawLabels.map((v) => map.get(v)));
    } else {
      const uniq = [...new Set(rawLabels.map((v) => String(v)))].sort();
      classNames = uniq;
      const map = new Map(uniq.map((v, i) => [v, i]));
      ys = new Uint32Array(rawLabels.map((v) => map.get(String(v))));
    }
  }
  const n = rows.length;
  const stats = [];
  for (let j = 0; j < inputDim; j++) {
    let mn = Infinity, mx = -Infinity, sum = 0;
    for (let i = 0; i < n; i++) { const v = xs[i * inputDim + j]; if (v < mn) mn = v; if (v > mx) mx = v; sum += v; }
    stats.push({ min: mn, max: mx, mean: sum / n });
  }
  const classCounts = hasLabel ? classNames.map((_, c) => { let k = 0; for (const y of ys) if (y === c) k++; return k; }) : [];
  return {
    name, inputDim, numClasses: hasLabel ? classNames.length : 0,
    featureNames: featureNames || Array.from({ length: inputDim }, (_, j) => "x" + (j + 1)),
    classNames, xs: new Float32Array(xs), ys, rows: n, stats, classCounts, skipped: 0,
  };
}

export function splitDataset(ds, trainRatio, shuffle = true, seed = 42) {
  const n = ds.rows;
  const idx = Array.from({ length: n }, (_, i) => i);
  if (shuffle) {
    const rnd = mulberry32(seed);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  }
  const nTrain = Math.max(1, Math.min(n - 1, Math.round(n * trainRatio)));
  const take = (ids) => {
    const xs = new Float32Array(ids.length * ds.inputDim);
    ids.forEach((src, k) => { for (let j = 0; j < ds.inputDim; j++) xs[k * ds.inputDim + j] = ds.xs[src * ds.inputDim + j]; });
    const ys = ds.ys ? new Uint32Array(ids.map((i) => ds.ys[i])) : null;
    return { xs, ys, n: ids.length };
  };
  return { train: take(idx.slice(0, nTrain)), test: take(idx.slice(nTrain)) };
}

export function makeScaler(trainXs, inputDim, mode) {
  const mean = new Float64Array(inputDim), std = new Float64Array(inputDim),
        mn = new Float64Array(inputDim), mx = new Float64Array(inputDim);
  const n = trainXs.length / inputDim;
  for (let j = 0; j < inputDim; j++) {
    let s = 0, lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) { const v = trainXs[i * inputDim + j]; s += v; if (v < lo) lo = v; if (v > hi) hi = v; }
    mean[j] = s / n; mn[j] = lo; mx[j] = hi;
    let v = 0; for (let i = 0; i < n; i++) { const d = trainXs[i * inputDim + j] - mean[j]; v += d * d; }
    std[j] = Math.sqrt(v / n) || 1;
  }
  return {
    mode, mean, std, min: mn, max: mx,
    apply(xs) {
      if (mode === "none") return Float32Array.from(xs);
      const out = new Float32Array(xs.length);
      for (let i = 0; i < xs.length; i++) {
        const j = i % inputDim;
        out[i] = mode === "standardize" ? (xs[i] - mean[j]) / std[j] : (xs[i] - mn[j]) / ((mx[j] - mn[j]) || 1);
      }
      return out;
    },
  };
}

export function demoDatasets() {
  return { twoClusters: makeTwoClusters(), irisLike: makeIrisLike(), spirals: makeSpirals(), blobs3: makeBlobs3(), highDim: makeHighDim() };
}
function makeTwoClusters() {
  const rnd = mulberry32(7); const xs = [], ys = [];
  for (let c = 0; c < 2; c++) for (let i = 0; i < 40; i++) { xs.push(c * 10 + rnd() * 0.8, c * 10 + rnd() * 0.8); ys.push(c); }
  return finishSynthetic("demo: 2 clusters (2D, 2 classes)", xs, ys, 2);
}
function makeIrisLike() {
  const rnd = mulberry32(11); const centers = [[5.0, 3.4, 1.5, 0.2], [6.0, 2.8, 4.2, 1.3], [6.5, 3.0, 5.5, 2.0]];
  const xs = [], ys = []; const names = ["sepal_length", "sepal_width", "petal_length", "petal_width"];
  centers.forEach((ctr, c) => { for (let i = 0; i < 50; i++) for (let j = 0; j < 4; j++) xs.push(ctr[j] + (rnd() - 0.5) * 0.7); for (let i = 0; i < 50; i++) ys.push(c); });
  // xs was pushed class-major; rebuild row-major correctly
  const rows = []; for (let i = 0; i < 150; i++) rows.push(xs.slice(i * 4, i * 4 + 4));
  const flat = rows.flat(); const ds = finishSynthetic("demo: iris-like (4D, 3 classes)", flat, ys, 4); ds.featureNames = names; ds.classNames = ["setosa", "versicolor", "virginica"]; return ds;
}
function makeSpirals() {
  const rnd = mulberry32(23); const xs = [], ys = [];
  for (let c = 0; c < 2; c++) for (let i = 0; i < 100; i++) {
    const t = (i / 100) * Math.PI * 2 + c * Math.PI; const r = (i / 100) * 4;
    xs.push(r * Math.cos(t) + (rnd() - 0.5) * 0.4, r * Math.sin(t) + (rnd() - 0.5) * 0.4); ys.push(c);
  }
  return finishSynthetic("demo: spirals (2D, 2 classes)", xs, ys, 2);
}
function makeBlobs3() {
  const rnd = mulberry32(31); const xs = [], ys = []; const ctrs = [[0, 0], [8, 2], [4, 8]];
  ctrs.forEach((ctr, c) => { for (let i = 0; i < 40; i++) { xs.push(ctr[0] + (rnd() - 0.5) * 2, ctr[1] + (rnd() - 0.5) * 2); ys.push(c); } });
  return finishSynthetic("demo: 3 blobs (2D, 3 classes)", xs, ys, 2);
}
function makeHighDim() {
  const rnd = mulberry32(41); const xs = [], ys = [];
  for (let c = 0; c < 4; c++) for (let i = 0; i < 50; i++) { for (let j = 0; j < 8; j++) xs.push(c * 2 + (rnd() - 0.5) * 1.5 + j * 0.3); ys.push(c); }
  return finishSynthetic("demo: high-dim (8D, 4 classes)", xs, ys, 8);
}
function finishSynthetic(name, xs, ys, inputDim) {
  const n = ys.length;
  const classNames = [...new Set(ys)].sort((a, b) => a - b).map(String);
  const stats = [];
  for (let j = 0; j < inputDim; j++) {
    let mn = Infinity, mx = -Infinity, s = 0;
    for (let i = 0; i < n; i++) { const v = xs[i * inputDim + j]; if (v < mn) mn = v; if (v > mx) mx = v; s += v; }
    stats.push({ min: mn, max: mx, mean: s / n });
  }
  return { name, inputDim, numClasses: classNames.length, featureNames: Array.from({ length: inputDim }, (_, j) => "x" + (j + 1)), classNames, xs: new Float32Array(xs), ys: new Uint32Array(ys), rows: n, stats, classCounts: classNames.map((_, c) => ys.filter((y) => y === c).length), skipped: 0 };
}

export function downloadText(filename, text) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  a.download = filename;
  a.addEventListener("click", () => URL.revokeObjectURL(a.href), { once: true });
  a.click();
}
export function formatNum(v, digits = 3) { return Number.isFinite(v) ? v.toFixed(digits) : "—"; }
