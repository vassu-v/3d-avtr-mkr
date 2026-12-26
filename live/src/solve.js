// Tracked points -> turns of the avatar's bones ("deltas": the turn from the rest pose, in world axes).
// Axes: x = the avatar's left, y = up, z = towards the camera. Metres.
import * as THREE from "three";
import { Latch } from "./filters.js";
import { TUNE } from "./tune.js";

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z),
  Q = () => new THREE.Quaternion(),
  clamp = (x, a, b) => Math.min(b, Math.max(a, x)),
  step = (a, b, x) => ((x = clamp((x - a) / (b - a), 0, 1)), x * x * (3 - 2 * x)),
  UP = V(0, 1, 0),
  FRONT = V(0, 0, 1);
export const FINGERS = ["thumb", "index", "middle", "ring", "little"];

// the turn that takes direction a0 to a1, and b0 as near as possible to b1
export function frame(a0, b0, a1, b1) {
  const basis = (a, b) => {
    const x = a.clone().normalize(),
      y = b.clone().addScaledVector(x, -b.dot(x)).normalize();
    return new THREE.Matrix4().makeBasis(x, y, x.clone().cross(y));
  };
  return Q().setFromRotationMatrix(basis(a1, b1).multiply(basis(a0, b0).transpose()));
}
export function limit(q, max) {
  const a = 2 * Math.acos(clamp(Math.abs(q.w), 0, 1));
  return a <= max ? q : Q().slerp(q.w < 0 ? q.clone().set(-q.x, -q.y, -q.z, -q.w) : q, max / a);
}
// split a turn into the part about an axis (twist) and the rest (swing)
export function twistAngle(q, axis) {
  const a = 2 * Math.atan2(q.x * axis.x + q.y * axis.y + q.z * axis.z, q.w);
  return ((a + 3 * Math.PI) % (2 * Math.PI)) - Math.PI;
}
const about = (axis, a) => Q().setFromAxisAngle(axis, a);

// two-bone chain: middle joint for a given end point
export function reach(from, to, a, b, pole) {
  const d = to.clone().sub(from),
    L = clamp(d.length(), Math.abs(a - b) + 1e-4, (a + b) * 0.9985),
    n = d.normalize(),
    x = (a * a - b * b + L * L) / (2 * L),
    h = Math.sqrt(Math.max(a * a - x * x, 0)),
    p = pole.clone().addScaledVector(n, -pole.dot(n)).normalize();
  return { mid: from.clone().addScaledVector(n, x).addScaledVector(p, h), end: from.clone().addScaledVector(n, L) };
}

export class Solver {
  // rest: bone name -> { p: place in the rest pose }
  constructor(rest) {
    this.R = rest;
    const p = (n) => rest[n].p;
    this.arm = {};
    this.leg = {};
    this.hand = {};
    for (const s of "LR") {
      const u = p("forearm" + s).clone().sub(p("upperarm" + s)),
        f = p("hand" + s).clone().sub(p("forearm" + s)),
        t = p("shin" + s).clone().sub(p("thigh" + s)),
        c = p("foot" + s).clone().sub(p("shin" + s)),
        foot = p("toe" + s).clone().sub(p("foot" + s)).setY(0).normalize();
      this.arm[s] = { a: u.length(), b: f.length(), u: u.normalize(), f: f.normalize() };
      this.arm[s].h = this.arm[s].u.clone().cross(FRONT).normalize();
      this.leg[s] = { a: t.length(), b: c.length(), t: t.normalize(), c: c.normalize(), foot };
      this.leg[s].h = this.leg[s].t.clone().cross(V(0, 0, -1)).normalize();
      const along = p("middle1" + s).clone().sub(p("hand" + s)).normalize(),
        across = p("index1" + s).clone().sub(p("little1" + s)).normalize();
      const H = { along, across, palm: V(), joints: {} };
      // the palm is on the side towards which the resting fingers bend
      const n = along.clone().cross(across).normalize();
      let bend = 0;
      for (const g of FINGERS.slice(1)) {
        const d1 = p(g + "2" + s).clone().sub(p(g + "1" + s)).normalize(),
          d2 = p(g + "3" + s).clone().sub(p(g + "2" + s)).normalize();
        bend += d2.sub(d1).dot(n);
      }
      H.palm.copy(n).multiplyScalar(bend >= 0 ? 1 : -1);
      H.flip = bend >= 0 ? 1 : -1;
      for (const g of FINGERS) {
        const pts = [1, 2, 3].map((k) => p(g + k + s)),
          d = [pts[1].clone().sub(pts[0]).normalize(), pts[2].clone().sub(pts[1]).normalize()];
        d.push(d[1].clone());
        H.joints[g] = { pts, d, axis: d.map((v) => v.clone().cross(g === "thumb" ? across.clone().multiplyScalar(-0.6).add(H.palm) : H.palm).normalize()) };
      }
      // the same 21 points as the tracker gives, so bends can be measured the same way on both
      const tip = (g) => p(g + "3" + s).clone().multiplyScalar(1.9).addScaledVector(p(g + "2" + s), -0.9);
      const rest21 = [p("hand" + s), ...FINGERS.flatMap((g) => [...H.joints[g].pts, tip(g)])];
      this.hand[s] = H;
      H.rest = this.bends(rest21, H.flip);
    }
    this.restHip = p("hips").clone();
    this.ground = Math.min(p("footL").y, p("footR").y); // height of the ankle when standing
    this.legLength = this.leg.L.a + this.leg.L.b;
    this.reset();
  }

  reset() {
    this.contact = { L: new Latch(0.62, 0.38, 0.09), R: new Latch(0.62, 0.38, 0.09) };
    this.lock = { L: null, R: null };
    this.slip = { L: V(), R: V() };
    this.prevFoot = { L: null, R: null };
    this.hinge = {};
    this.handOn = { L: 0, R: 0 };
    this.air = new Latch(0.055, 0.03, 0.05);
    this.t = null;
    this.floor = undefined;
  }

  // Limb with a hinge (elbow, knee). Nearly straight limbs have no clear hinge direction, so the anatomical one takes over.
  limb(key, r, u0, f0, h0, du, df, parent, maxBend) {
    const ud = du.clone().normalize(),
      home = h0.clone().applyQuaternion(parent),
      u0w = u0.clone().applyQuaternion(parent),
      fallback = home.applyQuaternion(Q().setFromUnitVectors(u0w, ud));
    let fd = df.clone().normalize();
    const c = ud.clone().cross(fd),
      sin = c.length(),
      sure = step(0.12, 0.42, sin);
    if (sin > 1e-4) c.divideScalar(sin);
    // a joint cannot bend backwards: turn such a hinge towards the possible side
    if (c.dot(fallback) < -0.2) c.lerp(fallback, 0.75).normalize();
    const h = fallback.clone().lerp(c, sure).normalize(),
      old = this.hinge[key];
    if (old && h.dot(old) < -0.3) h.copy(old); // no sudden flips
    h.addScaledVector(ud, -h.dot(ud)).normalize();
    this.hinge[key] = h.clone();
    const bend = Math.acos(clamp(ud.dot(fd), -1, 1));
    if (bend > maxBend) fd = ud.clone().applyQuaternion(about(h, maxBend));
    return { up: frame(u0, h0, ud, h), low: frame(f0, h0, fd, h), ud, fd, h, bend };
  }

  // points: 33 body points; seen: how sure 0..1; hands: {L,R} 21 points or null; head: turn or null
  // place: { x, z } of the person's hips in metres, up: how far the feet are above the floor, or null; legs 0..1: how far the legs are followed
  solve({ points: P, seen, hands, head, place, lean = 0, legs = 1, t, scale = 1, person }) {
    const D = {},
      mid = (a, b) => P[a].clone().add(P[b]).multiplyScalar(0.5),
      dt = this.t === null ? 1 / 30 : clamp(t - this.t, 1 / 240, 0.2);
    this.t = t;
    // ---- trunk
    const hipM = mid(23, 24), shM = mid(11, 12); // prettier-ignore
    const across = P[23].clone().sub(P[24]).normalize(),
      shoulders = P[11].clone().sub(P[12]).normalize(),
      spine = shM.clone().sub(hipM).normalize().applyAxisAngle(across.clone().setY(0).normalize(), -lean);
    const X = V(1, 0, 0),
      chest = frame(UP, X, spine, shoulders),
      upright = UP.clone().lerp(spine, 0.45).normalize(),
      hips = frame(UP, X, upright, across).slerp(chest, 0.25);
    const turnOnly = about(UP, twistAngle(chest, UP) * 0.35);
    D.hips = legs < 1 ? turnOnly.clone().slerp(hips, legs) : hips;
    D.chest = D.hips.clone().multiply(limit(D.hips.clone().invert().multiply(chest), 1.1));
    D.spine = D.hips.clone().slerp(D.chest, 0.5);
    // ---- head: from the face when it is seen, else from ears and nose
    let h = head;
    if (!h) {
      const ears = P[7].clone().sub(P[8]).normalize(),
        nose = P[0].clone().sub(mid(7, 8)).normalize();
      h = frame(X, FRONT, ears, nose).multiply(about(X, -0.18));
    }
    D.head = D.chest.clone().multiply(limit(D.chest.clone().invert().multiply(h), 1.25));
    D.neck = D.chest.clone().slerp(D.head, 0.45);
    // ---- arms and hands
    for (const [s, i] of [["L", 0], ["R", 1]]) {
      const A = this.arm[s], sh = P[11 + i], el = P[13 + i], wr = P[15 + i]; // prettier-ignore
      // the collar bone lifts with a raised arm
      const ud = el.clone().sub(sh).normalize().applyQuaternion(D.chest.clone().invert()),
        side = s === "L" ? 1 : -1,
        lift = Math.max(0, ud.y + 0.25) * 0.42;
      D["shoulder" + s] = D.chest.clone().multiply(about(FRONT, side * lift)).multiply(about(UP, -side * Math.max(0, ud.z) * 0.12)); // prettier-ignore
      const L = this.limb("arm" + s, null, A.u, A.f, A.h, el.clone().sub(sh), wr.clone().sub(el), D.chest, 2.65);
      D["upperarm" + s] = L.up;
      // hand: from its own 21 points, else it follows the forearm
      const H = hands?.[s], on = (this.handOn[s] = clamp(this.handOn[s] + (H ? dt / 0.12 : -dt / 0.35), 0, 1)); // prettier-ignore
      let hand = L.low.clone().multiply(this.lastRel?.[s] ? Q().slerp(this.lastRel[s], 0.35) : Q());
      if (H) {
        const R = this.hand[s],
          al = H[9].clone().sub(H[0]).normalize(),
          ac = H[5].clone().sub(H[17]).normalize(),
          raw = frame(R.along, R.across, al, ac),
          rel = L.low.clone().invert().multiply(raw);
        let tw = clamp(twistAngle(rel, A.f), -1.75, 1.75);
        const swing = limit(about(A.f, -twistAngle(rel, A.f)).multiply(rel), 1.2);
        this.lastRel = { ...this.lastRel, [s]: about(A.f, tw).multiply(swing) };
        hand = L.low.clone().multiply(this.lastRel[s]);
      }
      const rel = L.low.clone().invert().multiply(hand),
        tw = twistAngle(rel, A.f);
      D["forearm" + s] = L.low.clone().multiply(about(A.f, tw * 0.12));
      D["twist" + s] = L.low.clone().multiply(about(A.f, tw * 0.7));
      D["hand" + s] = hand;
      this.fingers(D, s, H, on, dt);
    }
    // ---- legs, feet on the ground, and where the body stands
    const root = this.stand(D, P, seen, place, legs, scale, person, dt, t);
    return { D, root };
  }

  // bend of every finger joint and its spread, from 21 points: { finger: [knuckle, middle, tip, spread] }
  bends(H, flip) {
    const along = H[9].clone().sub(H[0]).normalize(),
      across = H[5].clone().sub(H[17]).normalize(),
      palm = along.clone().cross(across).normalize().multiplyScalar(flip),
      angle = (a, b) => Math.acos(clamp(a.dot(b), -1, 1)),
      out = {};
    FINGERS.forEach((g, n) => {
      const q = [0, 1, 2, 3].map((k) => H[1 + n * 4 + k]),
        d = [q[1].clone().sub(q[0]), q[2].clone().sub(q[1]), q[3].clone().sub(q[2])].map((v) => v.normalize());
      if (g === "thumb") out[g] = [0.55 * (0.75 - d[1].dot(across)) + 0.45 * d[1].dot(palm), angle(d[0], d[1]), angle(d[1], d[2]), 0];
      else {
        const back = q[0].clone().sub(H[0]).normalize(), down = d[0].dot(palm), flat = d[0].clone().addScaledVector(palm, -down); // prettier-ignore
        out[g] = [Math.atan2(down, d[0].dot(back)), angle(d[0], d[1]), angle(d[1], d[2]), Math.atan2(flat.dot(across), Math.max(0.2, flat.dot(along)))];
      }
    });
    return out;
  }

  // finger joints: how far each one bends, measured between its two neighbours
  fingers(D, s, H, on, dt) {
    const R = this.hand[s],
      relaxed = { thumb: [0.15, 0.2, 0.2], index: [0.25, 0.35, 0.2], middle: [0.32, 0.42, 0.25], ring: [0.38, 0.48, 0.28], little: [0.42, 0.5, 0.3] };
    this.curl ??= { L: {}, R: {} };
    const B = H && this.bends(H, R.flip);
    FINGERS.forEach((g, n) => {
      const J = R.joints[g];
      let want = relaxed[g].slice(), spread = 0; // prettier-ignore
      if (H) {
        const lim = g === "thumb" ? [[-0.35, 0.8], [-0.2, 0.95], [-0.2, 1.2]] : [[-0.3, 1.6], [-0.1, 1.8], [-0.1, 1.3]]; // prettier-ignore
        want = [0, 1, 2].map((k) => clamp(B[g][k] - R.rest[g][k], ...lim[k]));
        // the last joint is hard to see; in a real finger it follows the middle one
        if (g !== "thumb") want[2] = 0.75 * clamp(want[1] * 0.67, -0.05, 1.2) + 0.25 * Math.min(want[2], want[1] + 0.3);
        if (g !== "thumb") spread = clamp(B[g][3] - R.rest[g][3], -0.35, 0.35) * (1 - step(0.4, 1.1, want[0]));
        // snap: an almost straight finger is straight, an almost closed one is closed
        want = want.map((v, k) => (Math.abs(v) < 0.07 ? v * 0.4 : g !== "thumb" && k < 2 && v > 1.32 ? v + (1.55 - v) * step(1.32, 1.45, v) : v));
      }
      const c = (this.curl[s][g] ??= [...want, spread]),
        k = 1 - Math.exp(-dt / (H ? 0.045 : 0.22));
      [...want, spread].forEach((v, i) => (c[i] += (v - c[i]) * k));
      let up = D["hand" + s];
      for (let k2 = 0; k2 < 3; k2++) {
        const turn = about(J.axis[k2], c[k2]);
        if (k2 === 0 && g !== "thumb") turn.premultiply(about(R.palm, -c[3] * R.flip)); // prettier-ignore
        up = D[g + (k2 + 1) + s] = up.clone().multiply(turn);
      }
    });
  }
  stand(D, P, seen, place, legs, scale, person, dt, t) {
    const root = this.restHip.clone(), F = {}, T = {}; // prettier-ignore
    const hipOff = (s) => this.R["thigh" + s].p.clone().sub(this.restHip).applyQuaternion(D.hips);
    // idle legs for when only the upper body is in view
    const calm = (s) => V((s === "L" ? 1 : -1) * 0.128, this.ground, -0.02);
    for (const [s, i] of [["L", 0], ["R", 1]]) {
      const G = this.leg[s], hip = P[23 + i], kn = P[25 + i], an = P[27 + i], heel = P[29 + i], toe = P[31 + i]; // prettier-ignore
      const L = this.limb("leg" + s, null, G.t, G.c, G.h, kn.clone().sub(hip), an.clone().sub(kn), D.hips, 2.6);
      const dir = toe.clone().sub(heel).normalize(),
        pitch = clamp(Math.asin(clamp(dir.y, -1, 1)), -1.1, 0.7),
        flat = dir.clone().setY(0);
      if (flat.lengthSq() < 0.05) flat.copy(FRONT).applyQuaternion(D.hips).setY(0);
      flat.normalize();
      F[s] = { L, flat, pitch, end: hipOff(s).addScaledVector(L.ud, G.a).addScaledVector(L.fd, G.b), low: Math.min(heel.y, toe.y, an.y - 0.06) };
    }
    if (legs > 0.01) {
      // height: the lower foot stands on the ground, unless the picture shows that the whole body went up
      const lowest = Math.min(F.L.end.y, F.R.end.y);
      let y = this.ground - lowest;
      if (place && person) {
        // height of the lower foot in the picture against the floor. The floor is learned: it follows quickly down and
        // slowly up, so walking away from the camera is not taken for a jump
        const low = place.up;
        this.floor ??= low;
        this.floor += (low - this.floor) * (1 - Math.exp(-dt / (low < this.floor ? 0.08 : 2.2)));
        const up = low - this.floor;
        this.rise = this.air.update(up, t) ? Math.max(0, up - 0.02) : 0;
      } else this.rise = 0;
      this.riseNow = (this.riseNow ?? 0) + (this.rise - (this.riseNow ?? 0)) * (1 - Math.exp(-dt / 0.035));
      y += this.riseNow * scale;
      const x = place ? place.x * scale : 0, z = place ? place.z * scale : 0; // prettier-ignore
      root.lerp(V(this.restHip.x + x, y, this.restHip.z + z), legs);
      for (const s of "LR") {
        const free = root.clone().add(F[s].end),
          old = this.prevFoot[s] ?? free;
        const speed = free.clone().sub(old).length() / dt,
          high = free.y - this.ground;
        this.prevFoot[s] = free.clone();
        // planted: low and slow. Two thresholds and a shortest time stop flickering
        const planted = this.riseNow < 0.02 && this.contact[s].update((1 - step(0.25, 0.75, speed)) * (1 - step(TUNE.low, TUNE.high, high)), t);
        if (planted && !this.lock[s]) this.lock[s] = { p: free.clone().add(this.slip[s]).setY(this.ground), yaw: F[s].flat.clone() };
        if (this.lock[s] && (!planted || this.lock[s].p.distanceTo(free) > 0.22)) {
          this.slip[s] = this.lock[s].p.clone().sub(free); // let go softly: the offset fades away
          this.lock[s] = null;
        }
        this.slip[s].multiplyScalar(Math.exp(-dt / 0.11));
        T[s] = this.lock[s] ? this.lock[s].p.clone() : free.add(this.slip[s]);
        if (T[s].y < this.ground - 0.002) T[s].y = this.ground;
        if (this.lock[s]) {
          F[s].flat.copy(this.lock[s].yaw);
          F[s].pitch *= 0.15;
        }
      }
    }
    for (const s of "LR") {
      const G = this.leg[s],
        from = root.clone().add(hipOff(s)),
        goal = T[s] ? calm(s).lerp(T[s], legs) : calm(s),
        front = FRONT.clone().applyQuaternion(D.hips),
        knee = F[s].L.ud.clone().multiplyScalar(G.a).addScaledVector(goal.clone().sub(from).normalize(), -G.a * 0.5).normalize(),
        pole = front.clone().multiplyScalar(1.15 - 0.75 * legs * step(0.25, 0.7, F[s].L.bend)).add(knee.multiplyScalar(legs * step(0.25, 0.7, F[s].L.bend)));
      const K = reach(from, goal, G.a, G.b, pole),
        ud = K.mid.clone().sub(from).normalize(),
        fd = K.end.clone().sub(K.mid).normalize(),
        n = K.end.clone().sub(from).normalize(),
        h = n.clone().cross(pole).negate().normalize(); // bends to the front
      if (h.dot(G.h.clone().applyQuaternion(D.hips)) < 0) h.negate();
      D["thigh" + s] = frame(G.t, G.h, ud, h);
      D["shin" + s] = frame(G.c, G.h, fd, h);
      const flat = F[s].flat.clone().lerp(V(s === "L" ? 0.12 : -0.12, 0, 1).normalize(), 1 - legs).normalize(),
        side = UP.clone().cross(flat).normalize(),
        pitch = F[s].pitch * legs * (this.lock[s] ? 1 : step(-0.02, 0.05, K.end.y - this.ground) * 0.85 + 0.15);
      D["foot" + s] = about(side, -pitch).multiply(frame(G.foot, UP, flat, UP));
      D["toe" + s] = D["foot" + s].clone();
    }
    return root;
  }
}
