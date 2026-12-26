// Runs the three trackers away from the page, so drawing stays smooth while they think.
import { FaceLandmarker, FilesetResolver, HandLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";
let pose, hands, face, last = 0, lastT = 0, turn = 0; // prettier-ignore

async function init({ base, body, delegate }) {
  const files = await FilesetResolver.forVisionTasks(base + "wasm"),
    make = (T, model, extra) =>
      T.createFromOptions(files, { baseOptions: { modelAssetPath: base + "models/" + model, delegate }, runningMode: "VIDEO", ...extra });
  pose = await make(PoseLandmarker, `pose_landmarker_${body}.task`, { numPoses: 1, minPoseDetectionConfidence: 0.4, minPosePresenceConfidence: 0.4, minTrackingConfidence: 0.4 });
  face = await make(FaceLandmarker, "face_landmarker.task", { numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true });
  hands = await make(HandLandmarker, "hand_landmarker.task", { numHands: 2, minHandDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
}
// Face and hands are small when the whole body is in the picture, so each gets its own enlarged cut-out.
const faceView = new OffscreenCanvas(256, 256), handView = new OffscreenCanvas(512, 256), TILE = 256; // prettier-ignore
const near = {};
let faceAt = null;
function follow(key, x, y, size) {
  // the cut-out glides, so the tracker inside it is not shaken
  const o = near[key];
  if (!o || Math.hypot(o.x - x, o.y - y) > o.size * 0.5) return (near[key] = { x, y, size });
  o.x += (x - o.x) * 0.6;
  o.y += (y - o.y) * 0.6;
  o.size += (size - o.size) * 0.25;
  return o;
}
function cutOut(canvas, image, c, dx) {
  const g = canvas.getContext("2d");
  g.save();
  g.beginPath();
  g.rect(dx, 0, TILE, TILE);
  g.clip();
  g.fillStyle = "#777";
  g.fillRect(dx, 0, TILE, TILE);
  const k = TILE / c.size;
  g.drawImage(image, dx - (c.x - c.size / 2) * k, -(c.y - c.size / 2) * k, image.width * k, image.height * k);
  g.restore();
}
function places(P, W, H) {
  const p = (i) => [P[i].x * W, P[i].y * H], dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), // prettier-ignore
    shoulders = dist(p(11), p(12)),
    torso = Math.hypot((p(11)[0] + p(12)[0] - p(23)[0] - p(24)[0]) / 2, (p(11)[1] + p(12)[1] - p(23)[1] - p(24)[1]) / 2),
    unit = Math.max(shoulders, torso * 0.62, 12),
    head = [(p(7)[0] + p(8)[0] + p(0)[0]) / 3, (p(7)[1] + p(8)[1] + p(0)[1]) / 3];
  const out = { face: follow("face", head[0], head[1], Math.max(dist(p(7), p(8)) * 2.5, unit * 1.05)) };
  for (const [s, e, w] of [["L", 13, 15], ["R", 14, 16]]) {
    const a = p(e), b = p(w); // prettier-ignore
    out[s] = follow(s, b[0] + (b[0] - a[0]) * 0.3, b[1] + (b[1] - a[1]) * 0.3, unit * 1.0);
  }
  return out;
}
const flat = (L) => L && L.flatMap((p) => [p.x, p.y, p.z]);

onmessage = async ({ data: m }) => {
  try {
    if (m.type === "init") {
      await init(m);
      postMessage({ type: "ready" });
      return;
    }
    // The trackers smooth their own results by the time between pictures, so their clock must always run on, also when
    // a new video starts at 0 again. Stretched, that smoothing is almost off and filters.js does it instead.
    const gap = m.t > lastT && m.t - lastT < 1 ? m.t - lastT : 0.033, a = performance.now(); // prettier-ignore
    lastT = m.t;
    const ts = last + Math.max(1, Math.round(gap * 1000 * (m.stretch ?? 1000)));
    last = ts;
    const out = { type: "result", id: m.id, t: m.t, w: m.image.width, h: m.image.height, ms: {} };
    const P = pose.detectForVideo(m.image, ts);
    if (P.worldLandmarks?.[0]) out.pose = { w: flat(P.worldLandmarks[0]), n: flat(P.landmarks[0]), v: P.landmarks[0].map((p) => p.visibility ?? 1) };
    P.close?.();
    const where = P.landmarks[0] && places(P.landmarks[0], m.image.width, m.image.height);
    const b = performance.now();
    // when the laptop cannot keep up, face and fingers take turns; the body is measured every time
    turn++;
    if (!m.slow || turn % 2) {
      // where the face was a moment ago, else by the ears of the body, else search: whole picture, then its middle
      const W = m.image.width, H = m.image.height, all = Math.max(W, H); // prettier-ignore
      const spot = faceAt ?? where?.face ?? (turn & 2 ? { x: W / 2, y: H / 2, size: all } : { x: W / 2, y: H * 0.45, size: Math.min(W, H) * 0.9 });
      cutOut(faceView, m.image, spot, 0);
      const F = face.detectForVideo(faceView, ts), L = F.faceLandmarks?.[0]; // prettier-ignore
      if (L) {
        const xs = L.map((p) => p.x), ys = L.map((p) => p.y), a = Math.min(...xs), b = Math.max(...xs), c = Math.min(...ys), d = Math.max(...ys); // prettier-ignore
        faceAt = { ...follow("faceNow", spot.x + ((a + b) / 2 - 0.5) * spot.size, spot.y + ((c + d) / 2 - 0.5) * spot.size, Math.max(b - a, d - c) * spot.size * 1.9) };
      } else faceAt = near.faceNow = null;
      out.askedFace = true;
      if (F.faceBlendshapes?.[0]) out.face = { b: Object.fromEntries(F.faceBlendshapes[0].categories.map((c) => [c.categoryName, c.score])), m: Array.from(F.facialTransformationMatrixes[0].data) };
    }
    const c = performance.now();
    if (!m.slow || !(turn % 2)) {
      if (where) (cutOut(handView, m.image, where.L, 0), cutOut(handView, m.image, where.R, TILE));
      const H = hands.detectForVideo(where ? handView : m.image, ts);
      out.askedHands = true;
      out.hands = (H.worldLandmarks ?? []).map((w, i) => {
        let L = H.landmarks[i];
        if (where) {
          const right = L[0].x > 0.5, c = right ? where.R : where.L; // prettier-ignore
          L = L.map((p) => ({ x: (c.x + ((p.x * 2 - (right ? 1 : 0)) - 0.5) * c.size) / m.image.width, y: (c.y + (p.y - 0.5) * c.size) / m.image.height, z: p.z }));
        }
        return { w: flat(w), n: flat(L), tile: L && where ? (H.landmarks[i][0].x > 0.5 ? "R" : "L") : null };
      });
    }
    const d = performance.now();
    out.ms = { body: b - a, face: c - b, hands: d - c, all: d - a };
    m.image.close();
    postMessage(out);
  } catch (e) {
    m.image?.close?.();
    postMessage({ type: "error", id: m.id, text: String(e?.message ?? e) });
  }
};
