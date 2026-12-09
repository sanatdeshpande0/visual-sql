/* Visual SQL static demo — sql.js in the browser, no server.
   The .sqlite files in ./data are the real pipeline outputs. */
"use strict";

const VIDEOS = [
  { id: "P02_111", name: "P02_111 · kitchen (EPIC)" },
  { id: "P01_107", name: "P01_107 · kitchen (EPIC)" },
  { id: "P03_114", name: "P03_114 · kitchen (EPIC)" },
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

let SQL;            // sql.js module
const dbs = {};     // id -> { db, meta }

const $ = (s) => document.querySelector(s);

function guard(sql) {
  let s = sql.replace(/--[^\n]*/g, " ").replace(/\/\*[\s\S]*?\*\//g, " ")
             .trim().replace(/;+$/, "");
  if (!/^(select|with)\b/i.test(s)) return { ok: false, error: "only SELECT/WITH allowed" };
  if (s.includes(";")) return { ok: false, error: "one statement at a time" };
  if (/\b(insert|update|delete|drop|alter|create|attach|pragma)\b/i.test(s))
    return { ok: false, error: "statement uses a forbidden keyword" };
  return { ok: true, sql: s };
}

function fmtT(v) { return (typeof v === "number" ? v.toFixed(0) + "s" : v); }

/* Minimal NL templates — same idea as visual_sql/nlg.py */
function plural(n, word) { return `${n} ${word}${n === 1 ? "" : "s"}`; }

function summarize(question, cols, rows) {
  if (!cols.length) return "Empty result.";
  const q = (question || "").toLowerCase();
  const col0 = cols[0].toLowerCase();
  const thing = q.match(/bottle|cup|mug|pan|knife/)?.[0] || "object";

  // --- single-cell count ------------------------------------------------
  if (cols.length === 1 && rows.length === 1) {
    const v = rows[0][0];
    if (/count|how many|n_/.test(cols[0].toLowerCase() + q) && typeof v === "number") {
      if (v === 0) return `No ${thing}s were detected in this video.`;
      return `<b>${v}</b> distinct ${thing}${v === 1 ? "" : "s"}.`;
    }
    return `Answer: <b>${v}</b>.`;
  }

  // --- co-occurrence (label_a, label_b, shared_frames) -------------------
  if (cols.length === 3 && /label_a/.test(cols[0]) && /shared/.test(cols[2])) {
    const partners = rows.map((r) => {
      const other = r[0] === thing ? r[1] : r[0];
      return `${other} (<b>${r[2].toLocaleString()}</b> shared frames)`;
    });
    return `${thing[0].toUpperCase()}${thing.slice(1)} appears most often with: ` +
           partners.slice(0, 6).join(", ") + (rows.length > 6 ? ", …" : "") + ".";
  }

  // --- spatial arrangements (label, rel_type, label, n) -----------------
  if (cols.length === 4 && /rel_type/.test(cols[1].toLowerCase())) {
    const arr = rows.map((r) => `${r[0]} <i>${r[1]}</i> ${r[2]} (<b>${r[3].toLocaleString()}</b>×)`);
    return "Most frequent arrangements: " + arr.slice(0, 6).join(", ") +
           (rows.length > 6 ? ", …" : "") + ".";
  }

  // --- label + count listings (top objects, breakdowns) ------------------
  if (cols.length >= 2 && /label|text/.test(col0) &&
      rows.every((r) => typeof r[1] === "number")) {
    const items = rows.slice(0, 8).map((r) => `${r[0]} (<b>${r[1]}</b>)`);
    const head = q.includes("top") || q.includes("most") ? "Top:" : "Breakdown:";
    return `${head} ${items.join(", ")}${rows.length > 8 ? ", …" : ""}.`;
  }

  // --- list of time points / windows ------------------------------------
  const ti = cols.findIndex((c) => /^(t_enter|t_sec|t_first)$/.test(c.toLowerCase()));
  if (ti >= 0 && rows.length <= 8) {
    const span = /t_exit/i.test(cols[ti + 1] || "")
      ? rows.map((r) => `${fmtT(r[ti])}–${fmtT(r[ti + 1])}`).join(", ")
      : rows.map((r) => fmtT(r[ti])).join(", ");
    return `Visible in ${plural(rows.length, "session")}: <b>${span}</b>.`;
  }
  if (ti >= 0)
    return `${thing[0].toUpperCase()}${thing.slice(1)} shows up in <b>${rows.length}</b> ` +
           `moments — first at <b>${fmtT(rows[0][ti])}</b>.`;

  // --- text list (OCR) ----------------------------------------------------
  if (col0 === "text")
    return "Text visible: " + rows.slice(0, 8).map((r) => `“${r[0]}”`).join(", ")
         + (rows.length > 8 ? ` (+${rows.length - 8} more)` : "") + ".";

  return `Found <b>${rows.length}</b> matching rows (see raw).`;
}

function renderTable(cols, rows) {
  if (!cols.length) { $("#table").innerHTML = "<em>no rows</em>"; return; }
  const esc = (v) => String(v).replace(/&/g, "&amp;").replace(/</g, "&lt;");
  let h = "<table><tr>" + cols.map((c) => `<th>${esc(c)}</th>`).join("") + "</tr>";
  for (const r of rows.slice(0, 100))
    h += "<tr>" + r.map((v) => `<td>${esc(v ?? "NULL")}</td>`).join("") + "</tr>";
  h += "</table>";
  if (rows.length > 100) h += `<p>(${rows.length} rows, showing 100)</p>`;
  $("#table").innerHTML = h;
}

async function loadVideo(v) {
  document.querySelectorAll("#picker button").forEach((b) =>
    b.classList.toggle("active", b.dataset.id === v.id));
  $("#player").src = `data/${v.id}.mp4`;
  $("#meta").textContent = "loading database…";
  $("#sql").value = PRESETS[0].sql;
  if (!dbs[v.id]) {
    const buf = await (await fetch(`data/${v.id}.sqlite`)).arrayBuffer();
    const db = new SQL.Database(new Uint8Array(buf));
    const meta = {};
    meta.objects = db.exec("SELECT COUNT(*) FROM objects")[0].values[0][0];
    meta.detections = db.exec("SELECT COUNT(*) FROM detections")[0].values[0][0];
    meta.ocr = db.exec("SELECT COUNT(*) FROM ocr")[0].values[0][0];
    meta.windows = db.exec("SELECT COUNT(*) FROM presence_windows")[0].values[0][0];
    dbs[v.id] = { db, meta };
  }
  const m = dbs[v.id].meta;
  $("#meta").textContent =
    `${v.id}.sqlite — the real pipeline output\n` +
    `${m.detections} detections · ${m.objects} distinct objects · ` +
    `${m.ocr} OCR boxes · ${m.windows} presence windows`;
  $("#answer").innerHTML = "Ask something — or press <b>Run</b> on the prefilled query.";
}

function run() {
  const active = document.querySelector("#picker button.active");
  const entry = dbs[active?.dataset.id];
  if (!entry) return;
  const g = guard($("#sql").value);
  if (!g.ok) { $("#answer").textContent = "Blocked: " + g.error; return; }
  let res;
  try { res = entry.db.exec(g.sql); }
  catch (e) { $("#answer").textContent = "SQL error: " + e.message; return; }
  const cols = res.length ? res[0].columns : [];
  const rows = res.length ? res[0].values : [];
  const preset = PRESETS.find((p) => p.sql.replace(/\s+/g, " ") === g.sql.replace(/\s+/g, " "));
  $("#answer").innerHTML = summarize(preset?.label || "", cols, rows);
  renderTable(cols, rows);
  document.querySelector(".raw").open = true;
}

(async function init() {
  SQL = await initSqlJs({
    locateFile: (f) =>
      `https://cdnjs.cloudflare.com/ajax/libs/sql.js/1.12.0/${f}`,
  });
  const picker = $("#picker");
  for (const v of VIDEOS) {
    const b = document.createElement("button");
    b.textContent = v.name; b.dataset.id = v.id;
    b.onclick = () => loadVideo(v);
    picker.appendChild(b);
  }
  const presets = $("#presets");
  for (const p of PRESETS) {
    const b = document.createElement("button");
    b.textContent = `${p.rung} · ${p.label}`;
    b.onclick = () => { $("#sql").value = p.sql; run(); };
    presets.appendChild(b);
  }
  $("#run").onclick = run;
  $("#sql").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") run();
  });
  await loadVideo(VIDEOS[0]);
})();
