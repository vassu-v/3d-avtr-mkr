// Raw tracker results -> clean poses. Used live (filters without delay) and for recorded videos (already smoothed).
import * as THREE from "three";
import { FaceMap } from "./face.js";
import { Latch, OneEuro } from "./filters.js";
import { reach, Solver } from "./solve.js";
import { TUNE } from "./tune.js";

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z),
  clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)),
  median = (a) => a.slice().sort((x, y) => x - y)[a.length >> 1];
export const points = (f) => Array.from({ length: f.length / 3 }, (_, i) => V(f[3 * i], -f[3 * i + 1], -f[3 * i + 2]));

// Where the body stands: the size and place of the body in the picture against its real size (weak perspective)
export function placeInPicture(pose, w, h) {
  let sw = 0, mx = 0, my = 0, mu = 0, mv = 0; // prettier-ignore
  const use = [11, 12, 23, 24, 25, 26, 27, 28].map((i) => ({ x: pose.w[3 * i], y: pose.w[3 * i + 1], u: pose.n[3 * i] * w, v: pose.n[3 * i + 1] * h, k: (pose.v[i] ?? 1) ** 2 + 1e-3 }));
  for (const p of use) ((sw += p.k), (mx += p.k * p.x), (my += p.k * p.y), (mu += p.k * p.u), (mv += p.k * p.v));
  ((mx /= sw), (my /= sw), (mu /= sw), (mv /= sw));
  let c = 0, q = 0; // prettier-ignore
  for (const p of use) ((c += p.k * ((p.x - mx) * (p.u - mu) + (p.y - my) * (p.v - mv))), (q += p.k * ((p.x - mx) ** 2 + (p.y - my) ** 2)));
  const s = Math.max(20, c / Math.max(q, 1e-6));
  return { s, u: mu - s * mx, v: mv - s * my }; // pixels per metre, and where the hips are
}

// Sizes that stay the same when a person crouches or moves the arms: width of the shoulders, length of the trunk.
// Turning or leaning only makes them look shorter, so the longer one against the calibration tells the distance.
function ruler(n, w, h) {
  const p = (i) => [n[3 * i] * w, n[3 * i + 1] * h], S = [p(11), p(12), p(23), p(24)]; // prettier-ignore
  return [
    Math.hypot(S[0][0] - S[1][0], S[0][1] - S[1][1]),
    Math.hypot((S[0][0] + S[1][0] - S[2][0] - S[3][0]) / 2, (S[0][1] + S[1][1] - S[2][1] - S[3][1]) / 2),
  ];
}
// how many times larger than while calibrating the body looks
export function nearness(n, w, h, person) {
  const r = ruler(n, w, h);
  return clamp(Math.max(r[0] / person.ruler[0], r[1] / person.ruler[1], person.whole ? legs(n, w, h) / person.stand / person.s : 0), 0.35, 3);
}
// the longer leg in the picture, hip to ankle, in pixels
const legs = (n, w, h) => Math.max(...[0, 1].map((i) => Math.hypot((n[69 + 3 * i] - n[81 + 3 * i]) * w, (n[70 + 3 * i] - n[82 + 3 * i]) * h)));
// The distance is only measured while a leg is stretched. In a crouch or in the air the trunk leans towards the camera
// and looks larger, which would push the avatar forwards.
export const upright = (n, w, h, person, near) => !person.whole || legs(n, w, h) / person.stand / person.s / near > TUNE.upright;
const lowest = (n, h) => Math.max(...[27, 28, 29, 30, 31, 32].map((i) => n[3 * i + 1])) * h;

const LIMBS = [[11, 13], [12, 14], [13, 15], [14, 16], [23, 25], [24, 26], [25, 27], [26, 28]], // prettier-ignore
  ENDS = { 15: [17, 19, 21], 16: [18, 20, 22], 27: [29, 31], 28: [30, 32] }, // what hangs on a wrist or an ankle
  SIDE = V(1, 0, 0);

export class Pipeline {
  constructor(rest, { live = true } = {}) {
    this.live = live;
    this.solver = new Solver(rest);
    this.face = new FaceMap();
    this.person = null;
    this.restart();
  }
  restart() {
    this.f = {
      body: new OneEuro(99, TUNE.bodyMin, TUNE.bodyFast),
      pic: new OneEuro(99, TUNE.picMin, TUNE.picFast),
      hand: { L: new OneEuro(63, 1.6, 7), R: new OneEuro(63, 1.6, 7) },
      place: new OneEuro(3, 0.7, 0.9),
      head: new OneEuro(4, 1.4, 2.2),
      face: new OneEuro(52, 2.2, 1.6),
    };
    this.keep = { head: null, headT: -9, hands: { L: null, R: null }, handT: { L: -9, R: -9 }, face: null, faceT: -9 };
    this.arms = { L: 1, R: 1 };
    this.legsSeen = new Latch(0.6, 0.4, 0.4);
    this.legs = null;
    this.t = null;
    this.near = undefined;
    this.lastPose = null;
    this.turns = null;
    this.solver.reset();
  }
  // samples: raw results of a relaxed, standing person
  calibrate(samples) {
    const good = samples.filter((s) => s.pose);
    if (good.length < 5) return false;
    const P = good.map((s) => points(s.pose.w)),
      len = (a, b) => median(P.map((p) => p[a].distanceTo(p[b]))),
      place = good.map((s) => placeInPicture(s.pose, s.w, s.h)),
      f = 1.1 * Math.max(good[0].w, good[0].h),
      seen = median(good.map((s) => Math.min(s.pose.v[25], s.pose.v[26], s.pose.v[27], s.pose.v[28])));
    this.person = {
      leg: seen > 0.4 ? (len(23, 25) + len(25, 27) + len(24, 26) + len(26, 28)) / 2 : 0.8,
      s: median(place.map((p) => p.s)), u: median(place.map((p) => p.u)), v: median(place.map((p) => p.v)), f, // prettier-ignore
    };
    this.person.ruler = [0, 1].map((k) => median(good.map((s) => ruler(s.pose.n, s.w, s.h)[k])));
    this.person.hipU = median(good.map((s) => ((s.pose.n[69] + s.pose.n[72]) / 2) * s.w));
    this.person.floor = median(good.map((s) => lowest(s.pose.n, s.h)));
    // hips to ankle in the picture while standing, in metres
    this.person.stand = median(good.map((s) => [0, 1].map((i) => Math.hypot((s.pose.n[69 + 3 * i] - s.pose.n[81 + 3 * i]) * s.w, (s.pose.n[70 + 3 * i] - s.pose.n[82 + 3 * i]) * s.h)).reduce((x, y) => x + y) / 2)) / this.person.s;
    this.person.thigh = (len(23, 25) + len(24, 26)) / 2;
    this.person.shin = (len(25, 27) + len(26, 28)) / 2;
    this.person.whole = seen > 0.4;
    // how long every limb looks in the picture when it hangs down, in the same units as the body's size
    const n2 = (s, i, w, h) => [s.pose.n[3 * i] * w, s.pose.n[3 * i + 1] * h];
    this.person.limb = {};
    for (const [a, b] of LIMBS) {
      const seenLimb = median(good.map((s) => Math.min(s.pose.v[a], s.pose.v[b])));
      const flat = median(good.map((s, k) => { const p = n2(s, a, s.w, s.h), q = n2(s, b, s.w, s.h); return Math.hypot(p[0] - q[0], p[1] - q[1]) / place[k].s; })), full = len(a, b); // prettier-ignore
      this.person.limb[a + "-" + b] = seenLimb > 0.4 ? Math.max(flat, Math.min(full, flat * 1.015)) : full;
    }
    // left and right limbs of a person are equally long
    for (const [a, b] of LIMBS) if (a % 2) { const L = this.person.limb, k = a + "-" + b, o = a + 1 + "-" + (b + 1); L[k] = L[o] = Math.max(L[k], L[o]); } // prettier-ignore
    // the tracker leans standing legs backwards; that constant error is measured here and taken off later
    this.person.tilt = {};
    if (seen > 0.4)
      for (const [a, b] of LIMBS.slice(4)) this.person.tilt[a + "-" + b] = clamp(median(P.map((p) => Math.atan2(p[a].z - p[b].z, p[a].y - p[b].y))), -0.5, 0.5);
    // feet: the tracker turns them inwards. Standing relaxed they point a little outwards, about 7 degrees
    const yaw = (p, i) => Math.atan2(p[31 + i].x - p[29 + i].x, p[31 + i].z - p[29 + i].z);
    this.person.toes = seen > 0.4 ? [0, 1].map((i) => clamp((i ? -0.12 : 0.12) - median(P.map((p) => yaw(p, i))), -0.7, 0.7)) : [0, 0];
    this.lean = null;
    this.leanFrom = P;
    this.face.calibrate(good.filter((s) => s.face).map((s) => s.face.b));
    this.solver.reset();
    return true;
  }
  // One camera sees left-right and up-down well, but guesses depth. The picture also shows how long a limb looks, and its
  // true length is known: that gives the depth too, except for its sign. Both are mixed by how sure they are: the picture
  // is good when the limb points well towards the camera and useless when it lies flat.
  depth(P, pic, w, h, s) {
    const old = P.map((p) => p.clone()); // prettier-ignore
    for (const [a, b] of LIMBS) {
      const d = old[b].clone().sub(old[a]),
        long = d.length(),
        tilt = this.person.tilt[a + "-" + b] ?? 0;
      if (long < 1e-6) continue;
      d.divideScalar(long);
      if (tilt) d.applyAxisAngle(SIDE, -tilt);
      const L = this.person.limb[a + "-" + b] * s,
        x = ((pic.n[3 * b] - pic.n[3 * a]) * w) / L,
        y = (-(pic.n[3 * b + 1] - pic.n[3 * a + 1]) * h) / L,
        flat = Math.min(1, Math.hypot(x, y)),
        away = Math.sqrt(1 - flat * flat),
        unsure = 0.05 + (0.06 * flat) / Math.max(away, 0.1),
        k = (TUNE.depth * TUNE.model ** 2) / (TUNE.model ** 2 + unsure ** 2),
        z = clamp(d.z * (1 - k) + away * Math.tanh(d.z / 0.14) * k, -0.999, 0.999),
        u = d.x * (1 - TUNE.pic) + x * TUNE.pic,
        v = d.y * (1 - TUNE.pic) + y * TUNE.pic,
        n = Math.sqrt(1 - z * z) / Math.max(1e-6, Math.hypot(u, v));
      P[b].copy(P[a]).add(V(u * n, v * n, z).multiplyScalar(long));
      for (const e of ENDS[b] ?? []) P[e].add(P[b]).sub(old[b]);
    }
  }
  // Legs: the picture shows how much closer the hips came to the ankle, and that is what bends the knee.
  // The tracker alone hardly sees a bent knee that points at the camera.
  bendLegs(P, pic, w, h, s) {
    const C = this.person, full = C.thigh + C.shin; // prettier-ignore
    for (const i of [0, 1]) {
      const hip = P[23 + i], old = P[27 + i].clone(), ok = clamp((pic.v[27 + i] - 0.35) / 0.3) * clamp((pic.v[25 + i] - 0.35) / 0.3); // prettier-ignore
      if (!ok) continue;
      const k = full / C.stand / s, // picture -> metres of this leg
        d = V((pic.n[81 + 3 * i] - pic.n[69 + 3 * i]) * w * k, -(pic.n[82 + 3 * i] - pic.n[70 + 3 * i]) * h * k, clamp(old.z - hip.z, -0.6 * full, 0.6 * full)),
        long = Math.min(1, d.length() / full / TUNE.straight); // an almost straight leg is straight
      d.setLength(full * Math.max(0.3, long) * 0.9995);
      const front = V(P[23].z - P[24].z, 0, P[24].x - P[23].x).multiplyScalar(-1).normalize(),
        tracked = P[25 + i].clone().sub(hip).addScaledVector(d, -0.5),
        K = reach(hip, hip.clone().add(d), C.thigh, C.shin, front.multiplyScalar(0.12).addScaledVector(tracked, TUNE.knee));
      P[25 + i].lerp(K.mid, ok);
      P[27 + i].lerp(K.end, ok);
      for (const e of ENDS[27 + i]) P[e].add(P[27 + i]).sub(old);
    }
  }
  // live: the finished turns of the arms get a light filter too
  calmTurns(D, t) {
    this.turns ??= {};
    for (const n of ["upperarm", "forearm", "twist", "hand"].flatMap((x) => [x + "L", x + "R"])) {
      const o = (this.turns[n] ??= { f: new OneEuro(4, TUNE.turnMin, TUNE.turnFast), q: null }), q = D[n]; // prettier-ignore
      if (o.q && q.dot(o.q) < 0) q.set(-q.x, -q.y, -q.z, -q.w);
      o.q = q.clone();
      const v = o.f.filter([q.x, q.y, q.z, q.w], t, 1, 4);
      D[n] = new THREE.Quaternion(v[0], v[1], v[2], v[3]).normalize();
    }
  }
  distance(n, r, dt) {
    const now = nearness(n, r.w, r.h, this.person);
    this.near ??= now;
    this.near += (now - this.near) * (1 - Math.exp((-dt / TUNE.nearTime) * (upright(n, r.w, r.h, this.person, now) ? 1 : 0.06)));
    return this.near;
  }
  trunkLean() {
    if (this.lean === null) {
      const a = this.leanFrom.map((p) => Math.atan2(p[11].z + p[12].z - p[23].z - p[24].z, p[11].y + p[12].y - p[23].y - p[24].y));
      this.lean = clamp(median(a), -0.35, 0.35);
    }
    return this.lean;
  }
  // The constant error of the trunk and head, measured while the person stands straight, is taken off everywhere.
  feed(r) {
    const t = r.t, dt = this.t === null ? 1 / 30 : clamp(t - this.t, 1e-3, 0.3); // prettier-ignore
    this.t = t;
    if (!this.person && r.pose) this.calibrate(Array(6).fill(r));
    // the body is lost for a moment but the face is there: keep the body, let the arms sink, and go on with the face
    if (r.pose) this.lastPose = r.pose;
    else if (r.face && this.lastPose) r = { ...r, pose: { ...this.lastPose, v: this.lastPose.v.map((x, i) => (i > 12 && i < 23 ? 0 : x)) } };
    if (!r.pose || !this.person) return null;
    const vis = r.pose.v,
      flt = (F, v, trust, group) => (this.live ? F.filter(v, t, trust, group) : v);
    const P = points(Array.from(flt(this.f.body, r.pose.w, vis.map((x) => clamp(x)))));
    // the picture is stretched so that both directions count the same for the filter
    const wide = r.w / r.h,
      n = Array.from(flt(this.f.pic, r.pose.n.map((x, i) => (i % 3 ? x : x * wide)), vis.map((x) => clamp(x)))).map((x, i) => (i % 3 ? x : x / wide)),
      seenPic = { w: P.flatMap((p) => [p.x, -p.y, -p.z]), n, v: vis };
    const C = this.person,
      near = r.near ?? this.distance(n, r, dt),
      S = C.s * near; // pixels per metre now
    this.depth(P, seenPic, r.w, r.h, S);
    if (C.whole && TUNE.legs) this.bendLegs(P, seenPic, r.w, r.h, S);
    for (const i of [0, 1]) for (const k of [29 + i, 31 + i]) P[k].sub(P[27 + i]).applyAxisAngle(V(0, 1, 0), C.toes[i]).add(P[27 + i]); // prettier-ignore
    // a limb that is out of sight eases into a natural hanging arm instead of jumping about
    const down = P[23].clone().add(P[24]).sub(P[11]).sub(P[12]).normalize(),
      front = P[11].clone().sub(P[12]).cross(down).negate().normalize();
    if (front.z < 0 && P[0].z > 0) front.negate();
    for (const [s, i] of [["L", 0], ["R", 1]]) {
      const ok = Math.min(vis[13 + i], Math.max(vis[15 + i], vis[13 + i] * 0.8)) > 0.45;
      this.arms[s] = clamp(this.arms[s] + (ok ? dt / 0.18 : -dt / 0.55));
      const k = this.arms[s] * this.arms[s] * (3 - 2 * this.arms[s]);
      if (k < 1) {
        const el = P[11 + i].clone().addScaledVector(down, 0.27).addScaledVector(P[11 + i].clone().sub(P[12 - i]).normalize(), 0.045),
          wr = el.clone().addScaledVector(down, 0.24).addScaledVector(front, 0.05);
        P[13 + i].lerp(el, 1 - k);
        P[15 + i].lerp(wr, 1 - k);
      }
    }
    const legSeen = this.legsSeen.update((vis[25] + vis[26] + vis[27] + vis[28]) / 4, t) ? 1 : 0;
    this.legs = this.legs === null ? legSeen : clamp(this.legs + Math.sign(legSeen - this.legs) * Math.min(dt / 0.6, Math.abs(legSeen - this.legs)));
    // hands: matched to the wrists by where they are in the picture
    if (r.askedHands !== false && r.hands) {
      const wrist = (i) => [r.pose.n[3 * i] * r.w, r.pose.n[3 * i + 1] * r.h],
        size = 0.3 * placeInPicture(r.pose, r.w, r.h).s,
        far = (h, i) => Math.hypot(h.n[0] * r.w - wrist(i)[0], h.n[1] * r.h - wrist(i)[1]);
      const got = {},
        H = r.hands.slice(0, 2),
        pairs = H.flatMap((h, a) => [["L", 15], ["R", 16]].map(([s, i]) => ({ a, s, h, d: far(h, i) }))).sort((x, y) => x.d - y.d), used = new Set(); // prettier-ignore
      for (const p of pairs) if (p.d < Math.max(size, 40) && !got[p.s] && !used.has(p.a)) ((got[p.s] = p.h), used.add(p.a));
      for (const s of "LR")
        if (got[s]) {
          this.keep.hands[s] = points(Array.from(flt(this.f.hand[s], got[s].w)));
          this.keep.handT[s] = t;
        }
    }
    const hands = {};
    for (const s of "LR") hands[s] = t - this.keep.handT[s] < 0.22 ? this.keep.hands[s] : null;
    if (r.face) {
      const m = new THREE.Matrix4().fromArray(r.face.m),
        q = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().extractRotation(m));
      if (this.keep.q && q.dot(this.keep.q) < 0) q.set(-q.x, -q.y, -q.z, -q.w);
      this.keep.q = q.clone();
      const f = flt(this.f.head, [q.x, q.y, q.z, q.w], 1, 4);
      this.keep.head = new THREE.Quaternion(f[0], f[1], f[2], f[3]).normalize();
      this.keep.headT = t;
      const names = (this.names ??= Object.keys(r.face.b)),
        v = flt(this.f.face, names.map((n) => r.face.b[n] ?? 0), 1, 1);
      this.keep.face = this.face.map(Object.fromEntries(names.map((n, i) => [n, v[i]])), t);
      this.keep.faceT = t;
    }
    // where the floor is in the picture at this distance, for a camera that looks straight ahead; up: feet above it, metres
    const floor = r.h / 2 + (C.floor - r.h / 2) * near,
      up = (floor - lowest(n, r.h)) / S,
      u = ((n[69] + n[72]) / 2) * r.w;
    let place = [(u - r.w / 2) / S - (C.hipU - r.w / 2) / C.s, 0, C.f / C.s - C.f / S];
    place = Array.from(flt(this.f.place, place, clamp(vis[23] + vis[24] - 0.6), 1));
    const legLength = this.solver.legLength,
      out = this.solver.solve({
        points: P, seen: vis, hands, head: t - this.keep.headT < 0.4 ? this.keep.head : null,
        place: { x: clamp(place[0], -1.6, 1.6), up, z: clamp(place[2], -2.5, 1.5) },
        lean: this.trunkLean(), legs: C.whole ? this.legs : 0, t, scale: legLength / C.leg, person: C,
      }); // prettier-ignore
    if (this.live && TUNE.turnMin) this.calmTurns(out.D, t);
    out.face = t - this.keep.faceT < 0.5 ? this.keep.face : null;
    out.t = t;
    out.legs = this.legs;
    return out;
  }
}
