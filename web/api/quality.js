// This endpoint brokers a short-lived isolated worker. Video never passes through
// the function and project credentials never reach the browser or the worker.
import { createHash, randomBytes } from "node:crypto";
import { Sandbox } from "@vercel/sandbox";

const digest = (value) => createHash("sha256").update(value).digest("hex").slice(0, 32);
const jobName = (token) => "film-" + digest(token);
const lifetime = 25 * 60 * 1000;
const busy = "The analysis queue is full. Try again in a few minutes.";
const snapshotId = process.env.YARDFRAME_SNAPSHOT;

export default async function handler(req, res) {
  res.setHeader("Cache-Control", "private, no-store");
  const origin = req.headers.origin;
  const fail = (code, message) => res.status(code).json({ message });
  if (
    req.method !== "POST" ||
    !origin ||
    !["https://yardframe-xi.vercel.app", "https://" + process.env.VERCEL_URL].includes(origin) ||
    req.headers["content-type"] !== "application/json"
  )
    return fail(403, "Open Yardframe to start analysis.");
  if (!snapshotId) return fail(503, "Full analysis is being set up. Try again later.");
  const { action, token, bytes } = req.body || {};
  let worker;
  try {
    if (action === "finish" && typeof token === "string" && /^[0-9a-f]{64}$/.test(token)) {
      const session = await Sandbox.get({ name: jobName(token), resume: false });
      if (session.status === "running") await session.stop();
      return res.status(204).end();
    }
    if (action !== "start" || !Number.isInteger(bytes) || bytes <= 0 || bytes > 64 * 1024 * 1024)
      return fail(400, "Select a clip up to 64 MB.");
    const now = Date.now();
    const client = digest(
      snapshotId +
        ":" +
        new Date().toISOString().slice(0, 10) +
        ":" +
        req.headers["x-vercel-forwarded-for"],
    );
    const list = await Sandbox.list({
      limit: 50,
      sortBy: "createdAt",
      sortOrder: "desc",
    });
    const sandboxes = list.sandboxes.filter((s) => s.name.startsWith("film-"));
    const recent = sandboxes.filter((s) => now - s.createdAt < lifetime);
    if (recent.filter((s) => ["running", "pending"].includes(s.status)).length >= 2)
      return fail(429, busy);
    if (
      recent.filter((s) => s.tags?.client === client && now - s.createdAt < 15 * 60000).length >= 4
    )
      return fail(429, "Four starts per 15 minutes. Please try again later.");
    if (sandboxes.filter((s) => now - s.createdAt < 3600000).length >= 10)
      return fail(429, "Hourly analysis limit reached. Please try later.");
    const key = randomBytes(32).toString("hex");
    worker = await Sandbox.create({
      name: jobName(key),
      source: { type: "snapshot", snapshotId },
      timeout: lifetime,
      persistent: false,
      ports: [8080],
      networkPolicy: "deny-all",
      resources: { vcpus: 4 },
      tags: { client },
    });
    await worker.runCommand({
      cmd: "/vercel/env/bin/python",
      args: ["worker.py"],
      cwd: "/vercel",
      detached: true,
      env: {
        JOB_TOKEN: key,
        WEB_ORIGIN: origin,
        OMP_NUM_THREADS: "4",
        OPENBLAS_NUM_THREADS: "1",
        YOLO_OFFLINE: "true",
        YOLO_AUTOINSTALL: "false",
        YOLO_CONFIG_DIR: "/tmp",
      },
    });
    return res.status(200).json({ endpoint: worker.domain(8080), token: key });
  } catch (error) {
    console.error("Worker request failed", error.name, error.status, error.message?.slice(0, 150));
    if (worker) await worker.stop().catch(() => {});
    return fail(503, "Full analysis is unavailable right now. Please try again later.");
  }
}
