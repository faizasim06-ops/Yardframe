// Browser pass for private uploads. Match consecutive person detections in image space.

function associate(previous, detections, assignId) {
  const unused = new Set(previous);
  return detections
    .sort((a, b) => b.categories[0].score - a.categories[0].score)
    .map((d) => {
      const box = d.boundingBox,
        h = box.height;
      const x = box.originX + box.width / 2,
        y = box.originY + h;
      let match,
        best = 0.7;
      for (const p of unused) {
        const cost =
          Math.hypot(x - p.x, y - p.y) / Math.max(h, 1) + Math.abs(Math.log(h / p.height)) * 0.4;
        if (cost < best) {
          match = p;
          best = cost;
        }
      }
      if (match) unused.delete(match);
      return { id: match?.id ?? assignId(), x, y, height: h, score: d.categories[0].score };
    });
}
function seekTo(video, t) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Error("Seek timeout")), 10000);
    video.onseeked = () => {
      clearTimeout(timer);
      resolve();
    };
    video.currentTime = t;
  });
}
export async function analyze(video, signal, onFrame) {
  const { FilesetResolver, ObjectDetector } = await import("/vision.mjs");
  const files = await FilesetResolver.forVisionTasks("/wasm");
  const detector = await ObjectDetector.createFromOptions(files, {
    baseOptions: { modelAssetPath: "/person.tflite" },
    runningMode: "VIDEO",
    categoryAllowlist: ["person"],
    scoreThreshold: 0.32,
    maxResults: 40,
  });
  const n = Math.min(150, Math.ceil(video.duration * 5));
  let previous = [];
  let nextId = 0;
  try {
    for (let k = 0; k < n; k++) {
      if (signal.aborted) return;
      const t = k / 5;
      if (k) await seekTo(video, t);
      if (signal.aborted) return;
      const result = detector.detectForVideo(video, Math.round(1000 * t));
      previous = associate(previous, result.detections, () => ++nextId);
      onFrame({ t, people: previous }, n);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  } finally {
    detector.close();
  }
}
export function sampleAt(rows, t) {
  const row = rows[Math.round(t * 5)];
  return row && Math.abs(row.t - t) <= 0.101 ? row : null;
}
export function draw(canvas, v, row) {
  if (!v.videoWidth) return;
  if (canvas.width !== v.videoWidth || canvas.height !== v.videoHeight) {
    canvas.width = v.videoWidth;
    canvas.height = v.videoHeight;
  }
  const c = canvas.getContext("2d");
  c.clearRect(0, 0, canvas.width, canvas.height);
  if (!row) return;
  const s = Math.max(0.5, canvas.width / 1280);
  c.textAlign = "center";
  c.font = "bold " + Math.round(14 * s) + "px sans-serif";
  for (const p of row.people) {
    c.beginPath();
    c.ellipse(p.x, p.y, 16 * s, 5 * s, 0, 0, Math.PI * 2);
    c.strokeStyle = "#111";
    c.lineWidth = 4 * s;
    c.stroke();
    c.strokeStyle = "#d3ed79";
    c.lineWidth = 2 * s;
    c.stroke();
    c.fillStyle = "#141516";
    c.fillRect(p.x - 12 * s, p.y + 7 * s, 24 * s, 17 * s);
    c.fillStyle = "white";
    c.fillText(p.id, p.x, p.y + 20 * s);
  }
}
