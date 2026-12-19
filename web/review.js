import { clipSelector } from "./trim.js";
import { processFilm } from "./quality.js";
import { analyze, draw, sampleAt } from "./tracker.js";

const $ = (id) => document.getElementById(id);
const v = $("video"),
  modal = $("modal"),
  seek = $("seek");
const demoSrc = v.getAttribute("src");
const hint = $("hint").textContent;
let demo = [],
  plays = [],
  full = true,
  pending = null,
  reading = 0,
  busy = false,
  selected = -1,
  clip = null,
  personal = false,
  job = null;
const seconds = (n) => n.toFixed(2).padStart(5, "0");
const element = (tag, text) => {
  const e = document.createElement(tag);
  e.textContent = text;
  return e;
};
const error = (message) => {
  $("hint").textContent = message;
};

function go(t) {
  v.pause();
  $("freeze").checked = false;
  v.currentTime = t;
  update();
}
function showShot(index) {
  if (!plays[index] || index === selected) return;
  selected = index;
  const p = plays[index];
  $("shot").value = String(index);
  $("freeze").disabled = p.freeze == null;
  $("prediction").textContent = p.prediction + " ";
  if (p.prediction.includes("right")) $("prediction").append(element("span", "→"));
  if (p.prediction.includes("left")) $("prediction").append(element("span", "←"));
  $("reasons").textContent = p.cues.join(" · ");
  $("direction").textContent = p.facing.join(" → ") || "Unclear";
  $("grades").replaceChildren();
  if (!p.grades.length)
    $("grades").append(element("p", "Insufficient evidence to grade this shot."));
  for (const g of p.grades) {
    const row = document.createElement("details");
    const summary = document.createElement("summary");
    summary.append(
      element("span", g.role === "QB" ? "Quarterback" : g.role),
      element("span", g.score),
    );
    const details = [
      g.track_id + " · " + (g.low_confidence ? "Low confidence" : "Estimated grade"),
    ];
    for (const part of g.components) {
      const n = part.measurement.value;
      const value = typeof n === "number" ? n.toFixed(2) + " " + part.unit : n ? "Yes" : "No";
      const peer = part.measurement.peer_id ? " vs " + part.measurement.peer_id : "";
      details.push(part.label + peer + " · " + value + " · " + part.points.toFixed(1) + " pts");
    }
    if (g.missing.some((m) => m.includes("separation") && m.includes("catch")))
      details.push("Catch gap · unavailable");
    row.append(summary, element("p", details.join("\n")));
    $("grades").append(row);
  }
  $("events").replaceChildren();
  if (!p.events.length) $("events").append(element("p", "No reliable event times for this shot."));
  for (const event of p.events) {
    const b = document.createElement("button");
    b.classList.toggle("active", event.kind === "release");
    b.append(
      element("small", event.kind[0].toUpperCase() + event.kind.slice(1).replaceAll("_", " ")),
      element(
        "b",
        (event.since_snap == null ? "@" + event.seconds.toFixed(2) : event.since_snap.toFixed(2)) +
          " s",
      ),
    );
    b.title = (event.inferred ? "Estimated · " : "") + event.evidence;
    b.onclick = () => go(event.seconds);
    $("events").append(b);
  }
}
function update() {
  const t = v.currentTime,
    duration = v.duration;
  if (!Number.isFinite(duration) || !duration) return;
  seek.max = duration;
  seek.value = t;
  seek.style.setProperty("--at", (100 * t) / duration + "%");
  $("time").textContent = seconds(t) + " / " + seconds(duration);
  if (personal) {
    const row = sampleAt(clip.rows, t);
    $("people").textContent = row ? row.people.length : "—";
    draw($("overlay"), v, $("showTracks").checked ? row : null);
  } else if (plays.length) {
    let idx = plays.findLastIndex((p) => t >= p.start - 0.00001);
    if (idx < 0) idx = 0;
    const between =
      plays[idx].end != null && (t < plays[idx].start - 0.00001 || t >= plays[idx].end);
    if (between && selected !== -2) {
      selected = -2;
      $("shot").selectedIndex = -1;
      $("prediction").textContent = "Off play";
      $("reasons").textContent = "Select a wide shot for analysis.";
      $("direction").textContent = "—";
      $("freeze").disabled = true;
      $("grades").replaceChildren();
      $("events").replaceChildren();
    } else if (!between) showShot(idx);
  }
}
function play() {
  if (v.paused) v.play().catch(() => error("This browser could not play the video."));
  else v.pause();
}
function icon() {
  $("symbol").setAttribute("d", v.paused ? "M5 2v20l16-10Z" : "M4 3h6v18H4zm10 0h6v18h-6z");
  $("play").setAttribute("aria-label", v.paused ? "Play" : "Pause");
}
$("stage").onclick = $("play").onclick = play;
let frameCallback;
function animateTracks() {
  if (!personal || v.paused) return;
  update();
  frameCallback = v.requestVideoFrameCallback(animateTracks);
}
v.onplay = () => {
  $("freeze").checked = false;
  icon();
  if (personal && v.requestVideoFrameCallback) animateTracks();
};
v.onpause = () => {
  if (frameCallback !== undefined) v.cancelVideoFrameCallback(frameCallback);
  icon();
};
v.onloadedmetadata = v.ontimeupdate = v.onseeked = update;
v.onerror = () => error("Video unavailable. Try an MP4 with H.264 video.");
seek.oninput = () => {
  $("freeze").checked = false;
  v.currentTime = Number(seek.value);
  update();
};
$("sound").onclick = () => {
  v.muted = !v.muted;
  $("sound").setAttribute("aria-label", v.muted ? "Unmute" : "Mute");
  $("waves").setAttribute("d", v.muted ? "M16 9l6 6m0-6-6 6" : "M16 8q4 4 0 8m3-11q7 7 0 14");
};
$("expand").onclick = async () => {
  const w = $("watch");
  if (document.fullscreenElement) return document.exitFullscreen();
  try {
    await w.requestFullscreen();
  } catch {
    w.classList.toggle("expanded");
  }
};
$("shot").onchange = () => {
  const p = plays[Number($("shot").value)];
  if (p) go(Math.max(p.start, (p.events[0]?.seconds ?? p.start) - 0.62));
};
$("freeze").onchange = () => {
  if (plays[selected]?.freeze == null) return;
  if ($("freeze").checked) {
    v.pause();
    v.currentTime = plays[selected].freeze;
  } else if (v.paused) play();
};
$("showTracks").onchange = update;
function toggleExport(open) {
  $("downloads").hidden = !open;
  $("export").setAttribute("aria-expanded", String(open));
}
$("export").onclick = () => toggleExport($("downloads").hidden);
document.addEventListener("click", (e) => {
  if (!e.target.closest("#export")) toggleExport(false);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    toggleExport(false);
    $("watch").classList.remove("expanded");
  }
  if (modal.open || e.target !== document.body) return;
  if (e.code === "Space") {
    e.preventDefault();
    play();
  }
  if (e.key === "ArrowLeft" || e.key === "ArrowRight")
    go(
      Math.max(
        0,
        v.currentTime + (e.key === "ArrowRight" ? 1 : -1) * (personal ? 0.2 : 1001 / 30000),
      ),
    );
});
function openPanel(id, reset = true) {
  v.pause();
  if (id === "upload" && reset) resetSelection();
  if (id === "processing") $("excerpt").pause();
  for (const s of modal.querySelectorAll("section")) s.hidden = s.id !== id;
  if (!modal.open) modal.showModal();
}
$("library").onclick = () => openPanel("choose");
$("add").onclick = $("new").onclick = () => openPanel("upload");
$("about").onclick = () => openPanel("info");
modal.querySelector(".close").onclick = () => {
  if (!busy) modal.close();
};
modal.oncancel = (e) => {
  if (busy) e.preventDefault();
};
modal.onclose = () => {
  if (!modal.open) resetSelection();
};
$("cancel").onclick = () => {
  job?.abort();
  finish();
  modal.close();
};
function finish() {
  busy = false;
  modal.querySelector(".close").hidden = false;
}

modal.onclick = (e) => {
  if (!busy && e.target === modal) {
    const r = modal.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
      modal.close();
  }
};
const exportsList = Array.from($("downloads").querySelectorAll("a"));
const defaultLinks = exportsList.map((a) => [a.href, a.download]);
function switchClip(local) {
  modal.close();
  v.pause();
  personal = local && !clip.shots;
  plays = local ? clip.shots || [] : demo;
  selected = -1;
  $("freeze").checked = false;
  $("sample").hidden = personal;
  $("personal").hidden = !personal;
  $("overlay").hidden = !personal;
  $("name").textContent = local ? clip.name : "Cowboys vs Seahawks";
  $("hint").textContent = personal
    ? "On-device preview · Frame coordinates only"
    : local
      ? "Full analysis · Estimated times from snap. @ marks clip time."
      : hint;
  exportsList.forEach((a, i) => {
    a.hidden = personal;
    if (!personal) {
      a.href = local ? clip.results[i] : defaultLinks[i][0];
      a.download = local
        ? ["Yardframe-analysis.mp4", "Yardframe-report.json", "Yardframe-play-card.png"][i]
        : defaultLinks[i][1];
    }
  });
  $("downloadLocal").hidden = !personal;
  v.poster = local ? "" : "/poster.jpg";
  v.src = local ? clip.url : demoSrc;
  if (personal) stats();
  else {
    $("shot").replaceChildren(
      ...plays.map((p, i) => new Option(p.label || "Shot 0" + (i + 2) + "　/　Wide", String(i))),
    );
    if (local) {
      const first = plays.find((p) => p.tracks > 0) || plays[0];
      v.currentTime = first.start + 0.01;
      showShot(plays.indexOf(first));
    } else showShot(0);
  }
}
function replaceClip(next) {
  if (clip) for (const url of clip.results || [clip.url]) URL.revokeObjectURL(url);
  clip = next;
  $("recent").hidden = false;
  $("recent").textContent = next.name;
  switchClip(true);
}
$("back").onclick = $("demo").onclick = () => switchClip(false);
$("recent").onclick = () => switchClip(true);
function stats() {
  if (!personal) return;
  $("events").replaceChildren();
  const rows = clip.rows;
  const labels = [
    ["Samples", rows.length],
    ["Peak count", rows.length ? Math.max(...rows.map((r) => r.people.length)) : "—"],
    ["Sample rate", "5 fps"],
    ["Scanned", rows.length ? rows.at(-1).t.toFixed(1) + " s" : "—"],
  ];
  for (const [name, val] of labels) {
    const d = document.createElement("div");
    d.append(element("small", name), element("b", val));
    $("events").append(d);
  }
  update();
}
function stageName(label) {
  if (label.startsWith("Detect (")) return "Detecting players";
  if (label.startsWith("Football (")) return "Finding the football";
  return (
    {
      Probe: "Reading frame timing",
      Segment: "Finding camera cuts",
      Track: "Following player movement",
      "Field landmarks": "Finding yard lines",
      "Register field": "Mapping the field",
      "Ball motion": "Measuring ball movement",
      "Pose crops": "Estimating QB direction",
      Metrics: "Measuring the play",
      Grades: "Calculating grades",
      Render: "Drawing overlays",
      Verify: "Checking the export",
      "Wide flight search": "Tracing the pass",
    }[label] || label
  );
}
const notice = modal.querySelector(".notice");
const drop = document.querySelector(".drop");
function setSelection(file, message, error = false) {
  pending = file;
  $("submitFilm").disabled = !file;
  notice.textContent = message;
  notice.classList.toggle("invalid", error);
  drop.classList.toggle("ready", !!file);
  $("upload").classList.toggle("cutting", !$("trimmer").hidden);
}
const selector = clipSelector(setSelection);
function resetSelection() {
  reading++;
  selector.clear();
  $("file").value = "";
  $("fileName").textContent = "Drop a video here";
  $("fileName").removeAttribute("title");
  drop.classList.remove("over");
  setSelection(null, "");
}
function mode(server) {
  if (full === server) return;
  full = server;
  resetSelection();
  $("file").accept = server ? "video/mp4,video/quicktime,.mov,.m4v" : "video/*";
  $("consent").hidden = $("fullDescription").hidden = !full;
  $("quickDescription").hidden = full;
  $("fullMode").setAttribute("aria-pressed", String(full));
  $("quickMode").setAttribute("aria-pressed", String(!full));
}
$("fullMode").onclick = () => mode(true);
$("quickMode").onclick = () => mode(false);
$("submitFilm").onclick = async () => {
  if (!pending || busy) return;
  const file = pending;
  const started = Date.now();
  job?.abort();
  job = new AbortController();
  const { signal } = job;
  busy = true;
  modal.querySelector(".close").hidden = true;
  openPanel("processing");
  $("fileLabel").textContent = file.name;
  try {
    const result = await processFilm(file, signal, (label, progress) => {
      if (signal.aborted) return;
      const elapsed = Math.floor((Date.now() - started) / 1000);
      $("stageLabel").textContent =
        stageName(label) + (progress ? " · " + Math.round(100 * progress) + "%" : "…");
      $("elapsed").textContent =
        Math.floor(elapsed / 60) + ":" + String(elapsed % 60).padStart(2, "0") + " elapsed";
      if (progress) $("bar").value = progress;
      else $("bar").removeAttribute("value");
    });
    if (signal.aborted) return;
    const results = [result.film, result.report, result.card].map((b) => URL.createObjectURL(b));
    finish();
    replaceClip({ name: file.name, results, url: results[0], shots: result.shots });
  } catch (e) {
    if (signal.aborted) return;
    finish();
    openPanel("upload", false);
    setSelection(
      file,
      e.message === "Failed to fetch"
        ? "Could not reach the server. Check your connection and retry."
        : e.message,
      true,
    );
  }
};
async function start(file) {
  const id = ++reading;
  selector.clear();
  if (!file) {
    resetSelection();
    setSelection(null, "No video received. Use Browse to select a file on your device.", true);
    return;
  }
  $("fileName").textContent = file.name;
  $("fileName").title = file.name;
  $("file").value = "";
  if (full) return selector.select(file);
  notice.textContent = "Opening clip…";
  const probe = document.createElement("video");
  const url = URL.createObjectURL(file);
  probe.muted = true;
  probe.playsInline = true;
  probe.preload = "auto";
  try {
    await new Promise((ok, fail) => {
      const timer = setTimeout(fail, 12000);
      probe.onloadeddata = () => {
        clearTimeout(timer);
        ok();
      };
      probe.onerror = () => {
        clearTimeout(timer);
        fail();
      };
      probe.src = url;
    });
    if (!probe.videoWidth || !Number.isFinite(probe.duration) || !probe.duration) throw Error();
  } catch {
    URL.revokeObjectURL(url);
    if (id !== reading) return;
    notice.textContent = "Choose a playable video. MP4 with H.264 works best.";
    return;
  }
  if (id !== reading) {
    URL.revokeObjectURL(url);
    return;
  }
  notice.textContent = "";
  job?.abort();
  job = new AbortController();
  const { signal } = job;
  replaceClip({ name: file.name, url, rows: [] });
  $("status").textContent = "Loading the tracking model…";
  try {
    await analyze(probe, signal, (row, total) => {
      clip.rows.push(row);
      $("status").textContent = "Analyzing · " + Math.round((100 * clip.rows.length) / total) + "%";
      stats();
    });
    if (signal.aborted) return;
    $("status").textContent = clip.rows.some((r) => r.people.length)
      ? "Tracking complete · Play to review."
      : "No people detected in the sampled frames.";
  } catch (e) {
    if (!signal.aborted)
      $("status").textContent =
        "Tracking interrupted. Check your connection and try again in a recent browser.";
    console.error(e);
  } finally {
    probe.removeAttribute("src");
    probe.load();
  }
}
$("file").onchange = (e) => start(e.target.files[0]);
function draggingFile(event) {
  return (
    modal.open &&
    !$("upload").hidden &&
    !busy &&
    (event.type === "drop" || Array.from(event.dataTransfer?.types || []).includes("Files"))
  );
}
document.addEventListener("dragover", (e) => {
  if (!draggingFile(e)) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = "copy";
  drop.classList.add("over");
});
document.addEventListener("dragleave", (e) => {
  if (!e.relatedTarget || !modal.contains(e.relatedTarget)) drop.classList.remove("over");
});
document.addEventListener("drop", (e) => {
  if (!draggingFile(e)) return;
  e.preventDefault();
  drop.classList.remove("over");
  const data = e.dataTransfer;
  const file =
    data?.files?.[0] ||
    Array.from(data?.items || [])
      .find((i) => i.kind === "file")
      ?.getAsFile();
  start(file);
});
$("downloadLocal").onclick = () => {
  const a = document.createElement("a");
  a.download = "Yardframe-tracks.json";
  a.href = URL.createObjectURL(
    new Blob(
      [
        JSON.stringify({
          units: "pixels",
          width: v.videoWidth,
          height: v.videoHeight,
          secondsPerSample: 0.2,
          frames: clip.rows,
        }),
      ],
      { type: "application/json" },
    ),
  );
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
};
fetch("/plays.json")
  .then((r) => r.json())
  .then((data) => {
    demo = data;
    if (v.getAttribute("src") === demoSrc || v.src === new URL(demoSrc, location.href).href) {
      plays = demo;
      showShot(0);
      update();
    }
  })
  .catch(() => error("Play data unavailable. Reload the page to retry."));
