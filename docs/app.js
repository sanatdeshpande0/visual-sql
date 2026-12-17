/* Visual SQL static demo: sql.js in the browser, no server.
   The .sqlite files in ./data are the real pipeline outputs. */
"use strict";

const VIDEOS = [
  { id: "P02_111", name: "P02_111 · kitchen (EPIC)" },
  { id: "P01_107", name: "P01_107 · kitchen (EPIC)" },
  { id: "P03_114", name: "P03_114 · kitchen (EPIC)" },
];

const EXTRACTORS = [
  { id: "yw_kitchen", name: "kitchen-300 (YOLO-World)" },
  { id: "yw_food",    name: "food/packaging (YOLO-World)" },
  { id: "yw_coco",    name: "generic COCO (YOLO-World)" },
  { id: "ocr",        name: "OCR (RapidOCR)" },
];

const PRESETS = [
  { rung: "rung 5", label: "how many distinct bottles?",
    sql: "SELECT COUNT(*) AS n_bottles FROM objects WHERE label = 'bottle';" },
  { rung: "rung 5", label: "top objects by sightings",
    sql: "SELECT label, COUNT(*) AS n FROM objects\nGROUP BY label ORDER BY n DESC LIMIT 10;" },
  { rung: "rung 5b", label: "when is the bottle visible?",
    sql: "SELECT t_enter, t_exit, n_frames FROM presence_windows\nWHERE label = 'bottle' ORDER BY t_enter;" },
  { rung: "rung 1", label: "what tends to be where?",
    sql: "SELECT d1.label, r.rel_type, d2.label, COUNT(*) AS n\nFROM relationships r\nJOIN detections d1 ON d1.id = r.det1_id\nJOIN detections d2 ON d2.id = r.det2_id\nWHERE d1.label != d2.label\nGROUP BY 1, 2, 3 ORDER BY n DESC LIMIT 10;" },
  { rung: "rung 3", label: "what appears alongside the bottle?",
    sql: "SELECT label_a, label_b, shared_frames FROM cooccurrence\nWHERE label_a = 'bottle' OR label_b = 'bottle'\nORDER BY shared_frames DESC LIMIT 10;" },
  { rung: "rung 3", label: "what packaging text is visible?",
    sql: "SELECT text, COUNT(*) AS seen FROM ocr\nGROUP BY text ORDER BY seen DESC LIMIT 10;" },
];

const SCHEMA_DOCS = {
  frames: "one row per sampled second (video is parsed at 1 fps)",
  images: "frame identity and dimensions",
  detections: "bounding boxes from each YOLO-World vocabulary pass (extractor column says which)",
  objects: "distinct physical objects. CLIP appearance embeddings with greedy clustering (τ=0.75) de-dupe sightings across re-entries",
  objects_x: "same clustering but per extractor. This is what the extractor toggles rebuild from",
  ocr: "in-scene text boxes (RapidOCR pass)",
  presence_windows: "Tier-1 view of label presence sessions. Gaps over 3s split",
  cooccurrence: "Tier-1 view of label pairs, kept when they share a frame at least 3 times",
  relationships: "spatial relations (left_of / right_of / above / below / near)",
  videos: "video metadata",
};

let SQL;
const state = {};   // vid -> { base, work, meta }

const $ = (s) => document.querySelector(s);
const esc = (v) => String(v).replace(/&/g, "&amp;").replace(/</g, "&lt;");
const activeExtractors = () =>
  [...document.querySelectorAll("#extractors button.active")].map((b) => b.dataset.id);

/* ---------- read-only guard (user SQL only) ---------- */
function guard(sql) {
  let s = sql.replace(/--[^\n]*/g, " ").replace(/\/\*[\s\S]*?\*\//g, " ")
             .trim().replace(/;+$/, "");
  if (!/^(select|with)\b/i.test(s)) return { ok: false, error: "only SELECT/WITH allowed" };
  if (s.includes(";")) return { ok: false, error: "one statement at a time" };
  if (/\b(insert|update|delete|drop|alter|create|attach|pragma)\b/i.test(s))
    return { ok: false, error: "statement uses a forbidden keyword" };
  return { ok: true, sql: s };
}

/* ---------- NL templates (deterministic, prose-first) ---------- */
const fmtT = (v) => (typeof v === "number" ? v.toFixed(0) + "s" : v);
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const joinAnd = (items) =>
  items.length <= 1 ? (items[0] || "")
  : items.length === 2 ? `${items[0]} and ${items[1]}`
  : items.slice(0, -1).join(", ") + ", and " + items[items.length - 1];

function summarize(question, cols, rows) {
  if (!cols.length) return "Nothing came back. The schema has nothing to say here.";
  const q = (question || "").toLowerCase();
  const col0 = cols[0].toLowerCase();
  const thing = q.match(/bottle|cup|mug|pan|knife/)?.[0] || "object";

  // --- single-cell count ----------------------------------------------
  if (cols.length === 1 && rows.length === 1) {
    const v = rows[0][0];
    if (/count|how many|n_/.test(cols[0].toLowerCase() + q) && typeof v === "number") {
      if (v === 0) return `I don't see any ${thing}s in this video.`;
      if (v === 1) return `There's just one ${thing} in this video.`;
      return `I count <b>${v}</b> distinct ${thing}s across the video.`;
    }
    return `The answer is <b>${v}</b>.`;
  }

  // --- co-occurrence -----------------------------------------------------
  if (cols.length === 3 && /label_a/.test(cols[0]) && /shared/.test(cols[2])) {
    if (!rows.length) return `${thing[0].toUpperCase()}${thing.slice(1)} is mostly on its own.`;
    const top = rows[0];
    const partner = top[0] === thing ? top[1] : top[0];
    let s = `The ${thing} shares the frame most often with the <b>${partner}</b> (<b>${top[2].toLocaleString()}</b> frames together)`;
    if (rows.length > 1) {
      const rest = rows.slice(1, 4).map((r) => {
        const o = r[0] === thing ? r[1] : r[0];
        return `the ${o} (${r[2].toLocaleString()})`;
      });
      s += ", then " + joinAnd(rest);
    }
    return s + ".";
  }

  // --- spatial arrangements ---------------------------------------------
  if (cols.length === 4 && /rel_type/.test(cols[1].toLowerCase())) {
    if (!rows.length) return "No stable spatial pattern jumps out.";
    const ph = (r) => `the ${r[0]} ${r[1].replace(/_/g, " ")} the ${r[2]} (<b>${r[3].toLocaleString()}</b> frames)`;
    if (rows.length === 1) return `The strongest pattern: ${ph(rows[0])}.`;
    return `The most stable arrangements are ${ph(rows[0])}, and ${ph(rows[1])}` +
           (rows.length > 2 ? `, with ${plural(rows.length - 2, "more pattern")} close behind` : "") + ".";
  }

  // --- OCR text -------------------------------------------------------------
  if (col0 === "text") {
    if (!rows.length) return "No readable text in the scene (OCR may be toggled off).";
    if (rows.length === 1) return `The only readable text is “${rows[0][0]}”.`;
    const items = rows.slice(0, 5).map((r) => `“${r[0]}” (${r[1]}×)`);
    return `Readable text includes ${joinAnd(items)}` +
           (rows.length > 5 ? `, among ${rows.length} distinct strings` : "") + ".";
  }

  // --- label + count listings -------------------------------------------
  if (cols.length >= 2 && /label|text/.test(col0) &&
      rows.every((r) => typeof r[1] === "number")) {
    if (!rows.length) return "Nothing here. This extractor may be toggled off.";
    const names = rows.map((r) => r[0]);
    const counts = rows.map((r) => r[1]);
    if (names.length === 1) return `Only the ${names[0]} shows up (${counts[0]} sightings).`;
    const top3 = names.slice(0, 3).map((n, i) =>
      i === 0 ? `the <b>${n}</b> (${counts[i]} sightings)` : `the ${n} (${counts[i]})`);
    let s = `The most-seen objects are ${joinAnd(top3)}`;
    if (names.length > 3)
      s += `. Others include ${joinAnd(names.slice(3, 6).map((n, i) =>
        `the ${n} (${counts[3 + i]})`))}`;
    return s + ".";
  }

  // --- time points / windows ----------------------------------------------
  const ti = cols.findIndex((c) => /^(t_enter|t_sec|t_first)$/.test(c.toLowerCase()));
  if (ti >= 0) {
    if (!rows.length) return `No sightings. Either it isn't there, or the extractor that knows it is toggled off.`;
    const spans = /t_exit/i.test(cols[ti + 1] || "")
      ? rows.map((r) => `${fmtT(r[ti])} to ${fmtT(r[ti + 1])}`)
      : rows.map((r) => fmtT(r[ti]));
    if (spans.length === 1)
      return `The ${thing} is visible once: from <b>${spans[0]}</b>.`;
    if (spans.length <= 4)
      return `The ${thing} comes and goes, visible from ${joinAnd(spans.map((x) => `<b>${x}</b>`))}.`;
    return `The ${thing} appears in <b>${spans.length}</b> separate stretches, ` +
           `first around <b>${spans[0].split(" to ")[0]}</b>.`;
  }

  return `Found <b>${rows.length}</b> matches. Open the raw rows below to browse.`;
}

function renderTable(cols, rows) {
  if (!cols.length) { $("#table").innerHTML = "<em>no rows</em>"; return; }
  let h = "<table><tr>" + cols.map((c) => `<th>${esc(c)}</th>`).join("") + "</tr>";
  for (const r of rows.slice(0, 100))
    h += "<tr>" + r.map((v) => `<td>${esc(v ?? "NULL")}</td>`).join("") + "</tr>";
  h += "</table>";
  if (rows.length > 100) h += `<p>(${rows.length} rows, showing 100)</p>`;
  $("#table").innerHTML = h;
}

/* ---------- working copy with extractor toggles ---------- */
function rebuild(v) {
  const st = state[v.id];
  st.work = new SQL.Database(st.base.export());
  const on = activeExtractors();
  if (on.length === EXTRACTORS.length) {   // all on: pristine copy
    st.workMeta = st.meta;
    return;
  }
  const w = st.work;
  const list = on.map((e) => `'${e}'`).join(",");
  const detExts = on.filter((e) => e !== "ocr");
  const dlist = detExts.map((e) => `'${e}'`).join(",");
  w.run(`DELETE FROM detections WHERE extractor NOT IN (${dlist})`);
  if (!on.includes("ocr")) w.run("DELETE FROM ocr");
  w.run(`DELETE FROM presence_windows WHERE extractor NOT IN (${dlist})`);
  w.run(`DELETE FROM relationships WHERE det1_id NOT IN (SELECT id FROM detections)
         OR det2_id NOT IN (SELECT id FROM detections)`);
  w.run(`DROP TABLE cooccurrence`);
  w.run(`CREATE TABLE cooccurrence AS
         SELECT a.label AS label_a, b.label AS label_b, COUNT(*) AS shared_frames
         FROM detections a JOIN detections b
           ON a.image_id = b.image_id AND a.label < b.label
         GROUP BY a.label, b.label HAVING COUNT(*) >= 3
         ORDER BY 3 DESC LIMIT 500`);
  w.run(`DROP TABLE objects`);
  w.run(`CREATE TABLE objects AS
         SELECT object_id, label, t_first, t_last, n_sightings
         FROM objects_x WHERE extractor IN (${dlist})`);
  const cnt = (t) => w.exec(`SELECT COUNT(*) FROM ${t}`)[0].values[0][0];
  st.workMeta = {
    detections: cnt("detections"), objects: cnt("objects"),
    ocr: on.includes("ocr") ? cnt("ocr") : 0,
    windows: cnt("presence_windows"),
  };
}

function metaLine(v, m, filtered) {
  const off = EXTRACTORS.filter((e) => !activeExtractors().includes(e.id))
    .map((e) => e.id);
  const note = filtered && off.length
    ? `\nextractors OFF: ${off.join(", ")} . Schema rebuilt without them`
    : "\nall extractors on";
  return `${v.id}.sqlite is the real pipeline output\n` +
    `${m.detections} detections · ${m.objects} distinct objects · ` +
    `${m.ocr} OCR boxes · ${m.windows} presence windows${note}`;
}

/* ---------- schema inspector ---------- */
let inspectTable = null;   // { name, offset } when browsing a table's rows
const PAGE = 50;

function showTable(name, offset) {
  const vid = document.querySelector("#picker button.active")?.dataset.id;
  const st = state[vid];
  if (!st) return;
  inspectTable = { name, offset };
  const db = st.work;
  const n = db.exec(`SELECT COUNT(*) FROM "${name}"`)[0].values[0][0];
  const res = db.exec(`SELECT * FROM "${name}" LIMIT ${PAGE} OFFSET ${offset}`)[0];
  const cols = res ? res.columns : [];
  const rows = res ? res.values : [];
  const pages = Math.max(1, Math.ceil(n / PAGE));
  const cur = Math.floor(offset / PAGE) + 1;
  let h = `<div class="browse-bar">`;
  h += `<button onclick="inspect('views')" class="mini">← all tables</button> `;
  h += `<b>${esc(name)}</b> · ${n.toLocaleString()} rows · page ${cur}/${pages} `;
  if (cur > 1) h += `<button class="mini" onclick="showTable('${name}', ${offset - PAGE})">← prev</button> `;
  if (cur < pages) h += `<button class="mini" onclick="showTable('${name}', ${offset + PAGE})">next →</button>`;
  h += `</div>`;
  h += `<p class="hint">${esc(SCHEMA_DOCS[name] || "")}</p>`;
  h += tableHtml(cols, rows);
  if (rows.length === PAGE)
    h += `<p class="hint">showing ${PAGE} rows. Use next/prev to browse all ${n.toLocaleString()}.</p>`;
  $("#schema_out").innerHTML = h;
}

function inspect(source) {
  const vid = document.querySelector("#picker button.active")?.dataset.id;
  const st = state[vid];
  if (!st) return;
  const db = st.work;
  const out = $("#schema_out");
  document.querySelectorAll("#schema-chips button").forEach((b) =>
    b.classList.toggle("active", b.dataset.src === source));
  inspectTable = null;

  if (source === "views") {
    const tables = db.exec(
      "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")[0]
      .values.map((r) => r[0]);
    let h = "<table><tr><th>table</th><th>rows</th><th>what it is</th></tr>";
    for (const t of tables) {
      const n = db.exec(`SELECT COUNT(*) FROM "${t}"`)[0].values[0][0];
      h += `<tr><td><button class="mini" onclick="showTable('${t}', 0)">${esc(t)}</button></td>` +
           `<td>${n.toLocaleString()}</td><td>${esc(SCHEMA_DOCS[t] || "")}</td></tr>`;
    }
    out.innerHTML = h + "</table>" +
      `<p class="hint">click a table name to browse its rows.</p>`;
    return;
  }
  if (source === "ocr") {
    const r = db.exec(
      "SELECT text, COUNT(*) c FROM ocr GROUP BY text ORDER BY c DESC LIMIT 15");
    out.innerHTML = r.length
      ? tableHtml(r[0].columns, r[0].values)
      : "<em>no OCR rows (extractor off?)</em>";
    return;
  }
  const r = db.exec(
    "SELECT label, COUNT(*) AS sightings, ROUND(AVG(confidence), 2) AS avg_conf " +
    "FROM detections WHERE extractor = ? GROUP BY label ORDER BY sightings DESC LIMIT 15",
    [source]);
  out.innerHTML = r.length
    ? tableHtml(r[0].columns, r[0].values)
    : "<em>no rows for this extractor (toggled off?)</em>";
}

function tableHtml(cols, rows) {
  let h = "<table><tr>" + cols.map((c) => `<th>${esc(c)}</th>`).join("") + "</tr>";
  for (const r of rows)
    h += "<tr>" + r.map((v) => `<td>${esc(v)}</td>`).join("") + "</tr>";
  return h + "</table>";
}

/* ---------- video loading + run ---------- */
async function loadVideo(v) {
  document.querySelectorAll("#picker button").forEach((b) =>
    b.classList.toggle("active", b.dataset.id === v.id));
  $("#player").src = `data/${v.id}.mp4`;
  $("#meta").textContent = "loading database…";
  $("#sql").value = PRESETS[0].sql;
  if (!state[v.id]) {
    const buf = await (await fetch(`data/${v.id}.sqlite`)).arrayBuffer();
    const base = new SQL.Database(new Uint8Array(buf));
    const cnt = (t) => base.exec(`SELECT COUNT(*) FROM ${t}`)[0].values[0][0];
    state[v.id] = {
      base,
      meta: { detections: cnt("detections"), objects: cnt("objects"),
              ocr: cnt("ocr"), windows: cnt("presence_windows") },
    };
  }
  rebuild(v);
  $("#meta").textContent = metaLine(v, state[v.id].workMeta, true);
  $("#answer").innerHTML = "Ask something, or press <b>Run</b> on the prefilled query.";
}

function run() {
  const vid = document.querySelector("#picker button.active")?.dataset.id;
  const st = state[vid];
  if (!st) return;
  const g = guard($("#sql").value);
  if (!g.ok) { $("#answer").textContent = "Blocked: " + g.error; return; }
  let res;
  try { res = st.work.exec(g.sql); }
  catch (e) { $("#answer").textContent = "SQL error: " + e.message; return; }
  const cols = res.length ? res[0].columns : [];
  const rows = res.length ? res[0].values : [];
  const preset = PRESETS.find((p) => p.sql.replace(/\s+/g, " ") === g.sql.replace(/\s+/g, " "));
  $("#answer").innerHTML = summarize(preset?.label || "", cols, rows);
  renderTable(cols, rows);
  document.querySelector(".raw").open = true;
}

/* ---------- random frame peek: what did the models see at second t? ---------- */
const EXT_COLORS = {
  yw_kitchen: "#7cc4ff", yw_food: "#ffd27c",
  yw_coco: "#8affa1", ocr: "#ff9ecb",
};

function framePeek() {
  const vid = document.querySelector("#picker button.active")?.dataset.id;
  const st = state[vid];
  if (!st) return;
  const db = st.work;
  const fr = db.exec("SELECT t_sec, image_id FROM frames ORDER BY RANDOM() LIMIT 1")[0];
  if (!fr) return;
  const t = fr.values[0][0], imageId = fr.values[0][1];
  $("#player").currentTime = t;

  const img = db.exec("SELECT width, height FROM images WHERE id = ?", [imageId])[0];
  const W = img ? img.values[0][0] : 1, H = img ? img.values[0][1] : 1;
  const dets = db.exec(
    "SELECT label, confidence, x1, y1, x2, y2, extractor FROM detections " +
    "WHERE image_id = ? ORDER BY confidence DESC", [imageId]);
  const ocrs = db.exec(
    "SELECT text, confidence, x1, y1, x2, y2 FROM ocr WHERE image_id = ?",
    [imageId]);

  let h = "";
  const addBox = (label, conf, x1, y1, x2, y2, color) => {
    h += `<div class="box" style="left:${(x1 / W * 100).toFixed(2)}%;` +
         `top:${(y1 / H * 100).toFixed(2)}%;` +
         `width:${((x2 - x1) / W * 100).toFixed(2)}%;` +
         `height:${((y2 - y1) / H * 100).toFixed(2)}%;border-color:${color}">` +
         `<span style="background:${color}">${esc(label)} ${(conf * 100).toFixed(0)}%</span></div>`;
  };
  for (const r of (dets ? dets[0].values : []))
    addBox(r[0], r[1], r[2], r[3], r[4], r[5], EXT_COLORS[r[6]] || "#fff");
  for (const r of (ocrs ? ocrs[0].values : []))
    addBox("“" + r[0] + "”", r[1], r[2], r[3], r[4], r[5], EXT_COLORS.ocr);
  $("#overlay").innerHTML = h;

  const nd = dets ? dets[0].values.length : 0;
  const no = ocrs ? ocrs[0].values.length : 0;
  const top = (dets ? dets[0].values.slice(0, 5) : [])
    .map((r) => `${r[0]} ${(r[1] * 100).toFixed(0)}%`).join(", ");
  $("#peek-info").textContent =
    `frame @ ${fmtT(t)} has ${nd} detections and ${no} OCR boxes` +
    (nd ? `\ntop hits are ${top}` : "");
}

/* ---------- init ---------- */
(async function init() {
  SQL = await initSqlJs({
    locateFile: (f) =>
      `https://cdnjs.cloudflare.com/ajax/libs/sql.js/1.12.0/${f}`,
  });
  for (const v of VIDEOS) {
    const b = document.createElement("button");
    b.textContent = v.name; b.dataset.id = v.id;
    b.onclick = () => loadVideo(v);
    $("#picker").appendChild(b);
  }
  for (const p of PRESETS) {
    const b = document.createElement("button");
    b.textContent = `${p.rung} · ${p.label}`;
    b.onclick = () => { $("#sql").value = p.sql; run(); };
    $("#presets").appendChild(b);
  }
  for (const e of EXTRACTORS) {
    const b = document.createElement("button");
    b.textContent = e.name; b.dataset.id = e.id;
    b.classList.add("active");
    b.onclick = () => {
      b.classList.toggle("active");
      const vid = document.querySelector("#picker button.active")?.dataset.id;
      const v = VIDEOS.find((x) => x.id === vid);
      rebuild(v);
      $("#meta").textContent = metaLine(v, state[vid].workMeta, true);
      if ($("#sql").value.trim()) run();
      // keep the inspector consistent with the rebuilt schema
      if (inspectTable) showTable(inspectTable.name, inspectTable.offset);
      else if (document.querySelector("#schema-chips button.active"))
        inspect(document.querySelector("#schema-chips button.active").dataset.src);
    };
    $("#extractors").appendChild(b);
  }
  for (const src of ["yw_kitchen", "yw_food", "yw_coco", "ocr", "views"]) {
    const b = document.createElement("button");
    b.textContent = src === "views" ? "views + tables" : src;
    b.dataset.src = src;
    b.onclick = () => inspect(src);
    $("#schema-chips").appendChild(b);
  }
  $("#run").onclick = run;
  $("#peek").onclick = framePeek;
  $("#sql").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") run();
  });
  await loadVideo(VIDEOS[0]);
  inspect("views");
})();
