const CHUNK = 3 * 1024 * 1024;
const pause = (ms) => new Promise((r) => setTimeout(r, ms));

async function control(body) {
  const r = await fetch("/api/quality", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    cache: "no-store",
    keepalive: body.action === "finish",
  });
  if (!r.ok)
    throw Error((await r.json().catch(() => null))?.message || "Unable to start full analysis.");
  if (r.status !== 204) return r.json();
}

export async function processFilm(file, signal, show) {
  show("Starting the analyzer", 0);
  const { endpoint, token } = await control({ action: "start", bytes: file.size });
  let closed = false;
  const stop = () => {
    if (closed) return;
    closed = true;
    control({ action: "finish", token }).catch(() => {});
  };
  addEventListener("pagehide", stop, { once: true });
  signal.addEventListener("abort", stop, { once: true });
  const request = async (path, headers = {}, body = null) => {
    for (let attempt = 0; attempt < 5; attempt++) {
      signal.throwIfAborted();
      try {
        const r = await fetch(endpoint + path, {
          method: body ? "POST" : "GET",
          body,
          signal,
          cache: "no-store",
          credentials: "omit",
          referrerPolicy: "no-referrer",
          headers: { ...headers, Authorization: "Bearer " + token },
        });
        if (r.ok) return r;
        if (r.status < 500) break;
      } catch (err) {
        if (signal.aborted || attempt === 4) throw err;
      }
      await pause(800 * (attempt + 1));
    }
    throw Error("Lost the connection to the analyzer. Please try again.");
  };
  try {
    signal.throwIfAborted();
    await request("/status");
    for (let i = 0; i < file.size; i += CHUNK) {
      const payload = file.slice(i, i + CHUNK, "application/octet-stream");
      show("Uploading to a private session", i / file.size);
      await request("/clip", { "X-Offset": String(i), "X-Total": String(file.size) }, payload);
    }
    let sizes;
    const deadline = Date.now() + 24 * 60000;
    while (Date.now() < deadline) {
      const state = await (await request("/status")).json();
      if (state.phase === "ready") {
        sizes = state.sizes;
        break;
      }
      if (state.phase === "failed") throw Error(state.message);
      show(state.stage || "Starting", state.total ? state.done / state.total : 0);
      await pause(2600);
    }
    if (!sizes) throw Error("Time limit reached. Try a shorter play.");
    let received = 0;
    const total = Object.values(sizes).reduce((a, b) => a + b, 0);
    const take = async (path, type) => {
      const parts = [];
      for (let i = 0; i < sizes[path]; i += CHUNK) {
        const blob = await (await request(path + "?offset=" + i)).blob();
        if (blob.size !== Math.min(CHUNK, sizes[path] - i))
          throw Error("Incomplete result. Please try again.");
        parts.push(blob);
        received += blob.size;
        show("Receiving analyzed film", received / total);
      }
      return new Blob(parts, { type });
    };
    const shots = JSON.parse(await (await take("/plays", "application/json")).text());
    const film = await take("/film", "video/mp4");
    const report = await take("/report", "application/json");
    const card = await take("/card", "image/png");
    signal.throwIfAborted();
    return { shots, film, report, card };
  } finally {
    removeEventListener("pagehide", stop);
    signal.removeEventListener("abort", stop);
    stop();
  }
}
