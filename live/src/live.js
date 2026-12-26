// Live motion capture for the character page: webcam or a recorded video drives the avatar. Everything stays on this computer.
import * as THREE from "three";
import { Avatar } from "./avatar.js";
import { solveAll } from "./offline.js";
import { Pipeline } from "./pipeline.js";
import { makeTest } from "./selftest.js";

const BASE = new URL("live/", location.origin + "/").href,
  LINKS = [[11, 13], [13, 15], [12, 14], [14, 16], [11, 12], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [27, 31], [28, 32]]; // prettier-ignore
const el = (tag, props = {}, ...kids) => {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
};

// ---- controls
const say = el("span", { className: "say", role: "status" }),
  button = (text, on, extra = {}) => el("button", { textContent: text, onclick: on, ...extra }),
  file = el("input", { type: "file", accept: "video/*", hidden: true });
const B = {
  cam: button("Use my camera", () => (mode === "live" ? stop() : camera())),
  video: button("Open a video", () => file.click()),
  mirror: button("Mirror", () => ((mirror = !mirror), paint())),
  again: button("Calibrate", () => calibrate()),
  record: button("Record", () => record()),
  play: button("Pause", () => (clip.playing = !clip.playing) || paint()),
};
const seek = el("input", { type: "range", min: 0, max: 1000, value: 0, className: "seek", ariaLabel: "Place in the video" });
seek.oninput = () => clip && ((clip.t = (seek.value / 1000) * clip.length), (clip.playing = false), paint());
const row = el("div", { className: "row live" }, el("span", { textContent: "Live" }), ...Object.values(B), seek, say, file),
  shot = el("canvas", { className: "shot", width: 320, height: 180, hidden: true }),
  countdown = el("div", { className: "count", hidden: true });
document.head.append(
  el("style", {
    textContent: `.shot{position:fixed;left:12px;top:12px;width:min(30vw,300px);border-radius:10px;border:1px solid #5d6b80;background:#1b2430;z-index:3}
.count{position:fixed;left:0;right:0;top:12%;text-align:center;font-size:clamp(20px,4vw,34px);font-weight:600;color:#16202e;z-index:4;padding:0 16px}
.row .say{min-width:0;color:#16202e}.live .seek{width:160px}`,
  }),
);
document.querySelector("nav").prepend(row);
document.body.append(shot, countdown);
// choosing a movement ends the video
document.querySelector("nav").addEventListener("click", (e) => mode === "clip" && e.target.closest("[data-m]") && stop());

let mode = null, mirror = true, avatar, pipe, worker, workerBody, busy = false, slow = false, pose = null, stream, clip = null, rec = null, warm = null, frameId = 0; // prettier-ignore
const stats = { ms: 60, rate: 0, last: 0, parts: {} },
  source = el("video", { playsInline: true, muted: true }),
  view = el("canvas"),
  waiting = new Map();

function paint() {
  B.cam.textContent = mode === "live" ? "Stop camera" : "Use my camera";
  B.cam.setAttribute("aria-pressed", mode === "live");
  B.mirror.setAttribute("aria-pressed", mirror);
  B.again.hidden = B.mirror.hidden = mode !== "live";
  B.record.hidden = !mode || mode === "reading";
  B.record.textContent = rec ? "Stop recording" : "Record";
  B.play.hidden = seek.hidden = mode !== "clip";
  if (clip) B.play.textContent = clip.playing ? "Pause" : "Play";
  shot.hidden = !mode;
}

// ---- tracker
function tracker(body, delegate = "GPU") {
  if (worker && workerBody === body) return Promise.resolve();
  worker?.terminate();
  workerBody = body;
  busy = false;
  say.textContent = "Loading the trackers…";
  return new Promise((ok, no) => {
    worker = new Worker(BASE + "worker.js");
    worker.onmessage = ({ data: m }) => {
      if (m.type === "ready") ok();
      else {
        const f = waiting.get(m.id);
        waiting.delete(m.id);
        if (m.type === "error" && !f) (delegate === "GPU" ? ((workerBody = null), tracker(body, "CPU").then(ok, no)) : no(new Error(m.text)));
        f?.(m);
      }
    };
    worker.onerror = (e) => no(new Error(e.message));
    worker.postMessage({ type: "init", base: BASE, body, delegate });
  });
}
async function look(from, t, flip) {
  const W = from.videoWidth ?? from.width, H = from.videoHeight ?? from.height, k = Math.min(1, 960 / Math.max(W, H)); // prettier-ignore
  view.width = Math.round(W * k);
  view.height = Math.round(H * k);
  const g = view.getContext("2d", { willReadFrequently: false });
  g.setTransform(flip ? -1 : 1, 0, 0, 1, flip ? view.width : 0, 0);
  g.drawImage(from, 0, 0, view.width, view.height);
  const image = await createImageBitmap(view), id = ++frameId; // prettier-ignore
  return new Promise((done) => {
    waiting.set(id, done);
    worker.postMessage({ type: "frame", id, t, image, slow, stretch: window.STRETCH }, [image]);
  });
}
function draw(r, from = view) {
  shot.height = Math.round((shot.width * from.height) / from.width);
  const g = shot.getContext("2d");
  g.drawImage(from, 0, 0, shot.width, shot.height);
  if (!r?.pose) return;
  const x = (i) => r.pose.n[3 * i] * shot.width, y = (i) => r.pose.n[3 * i + 1] * shot.height; // prettier-ignore
  g.lineWidth = 3;
  for (const [a, b] of LINKS) {
    const v = Math.min(r.pose.v[a], r.pose.v[b]);
    g.strokeStyle = v > 0.5 ? "#ffc53d" : "rgba(255,255,255,.25)";
    g.beginPath();
    g.moveTo(x(a), y(a));
    g.lineTo(x(b), y(b));
    g.stroke();
  }
  g.fillStyle = "#6fe3ff";
  for (const h of r.hands ?? []) for (let i = 0; i < 21; i++) g.fillRect(h.n[3 * i] * shot.width - 1.5, h.n[3 * i + 1] * shot.height - 1.5, 3, 3);
}

// ---- webcam
async function camera() {
  try {
    say.textContent = "Allow the camera in your browser";
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 540 }, frameRate: { ideal: 30 } }, audio: false });
    await tracker("full");
  } catch (e) {
    say.textContent = e.name === "NotAllowedError" ? "The camera was not allowed" : "Could not start: " + e.message;
    stream?.getTracks().forEach((t) => t.stop());
    return;
  }
  source.src = "";
  source.srcObject = stream;
  await source.play();
  clip = null;
  mode = "live";
  slow = false;
  pipe = new Pipeline(avatar.rest);
  calibrate();
  paint();
  loop();
}
function stop() {
  stream?.getTracks().forEach((t) => t.stop());
  source.pause();
  source.srcObject = null;
  if (rec) record();
  mode = clip = pose = stream = null;
  countdown.hidden = true;
  say.textContent = "";
  paint();
}
function calibrate() {
  say.textContent = "Calibrating…";
  warm = { until: performance.now() / 1000 + 3.6, samples: [] };
  pipe.restart();
  pipe.person = null;
}
async function loop() {
  if (mode !== "live") return;
  if (!busy && source.readyState >= 2) {
    busy = true;
    const t = performance.now() / 1000, r = await look(source, t, mirror); // prettier-ignore
    busy = false;
    if (mode === "live" && r.type === "result") live(r);
    else if (r.type === "error") say.textContent = "Tracker problem: " + r.text;
  }
  (source.requestVideoFrameCallback ? (f) => source.requestVideoFrameCallback(f) : requestAnimationFrame)(loop);
}
function live(r) {
  const now = performance.now() / 1000;
  stats.ms += (r.ms.all - stats.ms) * 0.08;
  stats.parts = r.ms;
  if (stats.last) stats.rate += (1 / Math.max(0.005, now - stats.last) - stats.rate) * 0.08;
  stats.last = now;
  slow = slow ? stats.ms > 26 : stats.ms > 48;
  draw(r);
  if (warm) {
    if (r.pose) warm.samples.push(r);
    const left = warm.until - now;
    countdown.hidden = false;
    countdown.textContent = r.pose ? `Stand relaxed, arms down, normal face… ${Math.max(1, Math.ceil(left))}` : "Step into the picture";
    if (!r.pose) warm.until = now + 3.6;
    else if (left <= 0) {
      pipe.calibrate(warm.samples.slice(-30));
      warm = null;
      countdown.hidden = true;
    }
    return;
  }
  const p = pipe.feed(r);
  if (p) {
    pose = p;
    avatar.aim(p);
  }
  const part = p ? (p.legs > 0.5 ? "whole body" : "upper body") : "nobody in view";
  say.textContent = `${part}, ${Math.round(stats.rate)} updates a second`;
}

// ---- recorded video: first look at every frame, then play the cleaned movement
file.onchange = async () => {
  const f = file.files[0];
  file.value = "";
  if (f) await openVideo(URL.createObjectURL(f));
};
export async function openVideo(url, { fps = 30, body = "heavy" } = {}) {
  if (mode) stop();
  mode = "reading";
  paint();
  try {
    await tracker(body);
    slow = false;
    source.srcObject = null;
    if (!url.startsWith("blob:")) url = URL.createObjectURL(await (await fetch(url)).blob()); // whole file, so jumping in it always works
    source.src = url;
    await new Promise((ok, no) => ((source.onloadeddata = ok), (source.onerror = () => no(new Error("this video cannot be read")))));
    const length = Math.min(source.duration, 120), n = Math.max(2, Math.floor(length * fps)), raw = []; // prettier-ignore
    for (let i = 0; i < n && mode === "reading"; i++) {
      const at = Math.min(source.duration - 0.001, i / fps + 0.001);
      if (Math.abs(source.currentTime - at) > 1e-4) {
        source.currentTime = at;
        await new Promise((ok) => (source.onseeked = ok));
      }
      const r = await look(source, i / fps, false);
      if (r.type === "error") throw new Error(r.text);
      r.t = i / fps;
      raw.push(r);
      if (i % 5 === 0) draw(r);
      say.textContent = `Reading the video: ${Math.round((100 * (i + 1)) / n)} %`;
    }
    const poses = solveAll(raw, avatar.rest, fps);
    if (!poses.some(Boolean)) throw new Error("nobody was found in this video");
    let hold = poses.find(Boolean);
    clip = { t: 0, length: n / fps, fps, playing: true, raw, poses: poses.map((p) => (hold = p ?? hold)), found: poses.filter(Boolean).length / n };
    clip.locals = clip.poses.map((p) => avatar.locals(p));
    mode = "clip";
    say.textContent = `Ready. The person was found in ${Math.round(clip.found * 100)} % of the pictures`;
  } catch (e) {
    mode = null;
    say.textContent = "Could not use this video: " + e.message;
  }
  paint();
  return clip;
}
function showClip(dt) {
  if (clip.playing) clip.t = (clip.t + dt) % clip.length;
  const x = Math.min(clip.locals.length - 1.001, clip.t * clip.fps), i = Math.floor(x), k = x - i, a = clip.locals[i], b = clip.locals[i + 1] ?? a; // prettier-ignore
  const q = {};
  for (const n in a.q) q[n] = a.q[n].clone().slerp(b.q[n] ?? a.q[n], k);
  avatar.target = { q, hip: a.hip.clone().lerp(b.hip, k) };
  pose = clip.poses[i];
  seek.value = (1000 * clip.t) / clip.length;
  if (!clip.playing || source.paused) {
    if (clip.playing) source.play().catch(() => {});
    else if (!source.paused) source.pause();
  }
  if (Math.abs(source.currentTime - clip.t) > 0.12) source.currentTime = clip.t;
  if (source.readyState >= 2) {
    view.width = source.videoWidth;
    view.height = source.videoHeight;
    view.getContext("2d").drawImage(source, 0, 0);
    draw(clip.raw[i]);
  }
}

// ---- save what the avatar does as a video
function record() {
  if (rec) {
    rec.stop();
    return;
  }
  const chunks = [], type = ["video/mp4;codecs=avc1", "video/webm;codecs=vp9", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t)); // prettier-ignore
  rec = new MediaRecorder(stage.captureStream(30), { mimeType: type, videoBitsPerSecond: 8e6 });
  rec.ondataavailable = (e) => chunks.push(e.data);
  rec.onstop = () => {
    const a = el("a", { href: URL.createObjectURL(new Blob(chunks, { type })), download: "avatar" + (type.includes("mp4") ? ".mp4" : ".webm") });
    a.click();
    rec = null;
    paint();
  };
  rec.start(500);
  paint();
}

let stage;
window.AVATAR_READY = (scene, canvas) => {
  stage = canvas;
  avatar = new Avatar(scene);
  window.LIVE = { avatar, openVideo, solveAll, tracker, look, Pipeline, stats, get clip() { return clip; }, get pose() { return pose; }, get mode() { return mode; } }; // prettier-ignore
  window.LIVE.selftest = makeTest(window.LIVE);
  paint();
};
window.DRIVER = {
  update(dt) {
    if (!avatar) return;
    if (mode === "clip") showClip(dt);
    // live: close in within about one measurement, so it stays quick but never steps
    avatar.update(dt, mode === "clip" ? 60 : Math.min(26, Math.max(13, stats.rate * 1.15)), (mode === "live" && !warm) || mode === "clip");
  },
  get face() {
    return (mode === "live" && !warm) || mode === "clip" ? pose?.face : null;
  },
};
