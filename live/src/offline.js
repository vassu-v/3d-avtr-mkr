// A recorded video: look at every frame first, clean the whole movement, then solve. No delay and no jitter.
import { dropSpikes, fillGaps, smoothTrack } from "./filters.js";
import { nearness, Pipeline, upright } from "./pipeline.js";
import { TUNE } from "./tune.js";

const col = (R, get, n) => Array.from({ length: n }, (_, k) => R.map((r) => { const v = get(r); return v ? v[k] : null; })); // prettier-ignore

export function clean(raw, fps) {
  const N = raw.length,
    longGap = Math.round(fps * 0.4),
    // values: one track over time. limit: a jump that no body makes. fc: cutoff in Hz
    track = (x, limit, fc) => smoothTrack(fillGaps(dropSpikes(x, limit)), fps, fc),
    out = raw.map((r) => ({ t: r.t, w: r.w, h: r.h }));
  const got = raw.map((r) => !!r.pose);
  if (!got.some(Boolean)) return out;
  const W = col(raw, (r) => r.pose?.w, 99), n = col(raw, (r) => r.pose?.n, 99), v = col(raw, (r) => r.pose?.v, 33); // prettier-ignore
  const feet = new Set([27, 28, 29, 30, 31, 32]), arms = new Set([13, 14, 15, 16]); // prettier-ignore
  const w2 = W.map((x, k) => track(x, 0.22, feet.has((k / 3) | 0) ? TUNE.foot : arms.has((k / 3) | 0) ? TUNE.arm : TUNE.trunk)),
    n2 = n.map((x) => track(x, 0.12, TUNE.pic2)),
    v2 = v.map((x) => smoothTrack(fillGaps(x.map((q) => q ?? 0)), fps, 3));
  const gap = (has) => {
    // short holes are filled, long ones stay empty
    const keep = has.slice();
    for (let i = 0; i < N; ) {
      if (has[i]) { i++; continue; } // prettier-ignore
      let j = i;
      while (j < N && !has[j]) j++;
      if (j - i <= longGap && i > 0 && j < N) keep.fill(true, i, j);
      i = j;
    }
    return keep;
  };
  const okBody = gap(got);
  out.forEach((o, i) => { if (okBody[i]) o.pose = { w: w2.map((x) => x[i]), n: n2.map((x) => x[i]), v: v2.map((x) => Math.min(1, Math.max(0, x[i]))) }; }); // prettier-ignore
  // hands: give each to the nearer wrist, then smooth per side
  for (const [side, i] of [["L", 15], ["R", 16]]) {
    const pick = raw.map((r) => {
      if (!r.pose || !r.hands?.length) return null;
      const d = (h, j) => Math.hypot((h.n[0] - r.pose.n[3 * j]) * r.w, (h.n[1] - r.pose.n[3 * j + 1]) * r.h),
        other = i === 15 ? 16 : 15,
        mine = r.hands.filter((h) => d(h, i) <= d(h, other)).sort((a, b) => d(a, i) - d(b, i))[0],
        body = Math.hypot((r.pose.n[33] - r.pose.n[69]) * r.w, (r.pose.n[34] - r.pose.n[70]) * r.h);
      return mine && d(mine, i) < 0.55 * body ? mine : null;
    });
    const has = pick.map(Boolean);
    if (has.filter(Boolean).length < 4) continue;
    const tracks = col(pick, (h) => h?.w, 63).map((x) => track(x, 0.05, 6)), pn = col(pick, (h) => h?.n, 63).map((x) => track(x, 0.1, 6)), ok = gap(has); // prettier-ignore
    out.forEach((o, k) => { if (ok[k]) (o.hands ??= []).push({ w: tracks.map((x) => x[k]), n: pn.map((x) => x[k]) }); }); // prettier-ignore
  }
  const hasFace = raw.map((r) => !!r.face);
  if (hasFace.filter(Boolean).length > 4) {
    let last = null;
    const names = Object.keys(raw.find((r) => r.face).face.b),
      mats = col(raw, (r) => r.face?.m, 16).map((x) => smoothTrack(fillGaps(x), fps, 5)),
      vals = names.map((k) => smoothTrack(fillGaps(raw.map((r) => (r.face ? r.face.b[k] : null))), fps, /Blink/.test(k) ? 12 : 8)),
      ok = gap(hasFace);
    out.forEach((o, i) => { if (ok[i]) o.face = { b: Object.fromEntries(names.map((k, j) => [k, Math.max(0, vals[j][i])])), m: mats.map((x) => x[i]) }; }); // prettier-ignore
  }
  return out;
}

// The frames in which the person stands most like a post: upright, legs straight, arms hanging, facing the camera
function standing(seen) {
  const score = (r) => {
    const w = r.pose.w, d = (a, b, k) => w[3 * b + k] - w[3 * a + k], up = (a, b) => Math.abs(d(a, b, 1)) / Math.max(1e-6, Math.hypot(d(a, b, 0), d(a, b, 1), d(a, b, 2))); // prettier-ignore
    return up(23, 25) + up(24, 26) + up(25, 27) + up(26, 28) + 0.5 * (up(11, 13) + up(12, 14)) + Math.abs(d(11, 12, 0)) / Math.max(1e-6, Math.hypot(d(11, 12, 0), d(11, 12, 2)));
  };
  return seen.map((r) => [score(r), r]).sort((a, b) => b[0] - a[0]).slice(0, Math.max(6, Math.round(seen.length * 0.1))).map((x) => x[1]);
}

// Last step: the finished turns of the joints are smoothed too, which removes what switching between two solutions leaves.
// Legs stay as they are, because they are fitted to the planted feet.
function calmTurns(poses, fps) {
  const LEG = /^(hips|thigh|shin|foot|toe)/, out = poses.map((p) => p && { ...p, D: { ...p.D } }); // prettier-ignore
  for (let i = 0; i < poses.length; ) {
    if (!poses[i]) { i++; continue; } // prettier-ignore
    let j = i;
    while (j < poses.length && poses[j]) j++;
    const part = poses.slice(i, j);
    for (const n in part[0].D) {
      if (LEG.test(n) || !TUNE.turns) continue;
      let last = null;
      const q = part.map(({ D }) => {
        const c = D[n].clone();
        if (last && c.dot(last) < 0) c.set(-c.x, -c.y, -c.z, -c.w);
        return (last = c);
      });
      const [x, y, z, w] = ["x", "y", "z", "w"].map((k) => smoothTrack(q.map((v) => v[k]), fps, TUNE.turns));
      q.forEach((c, k) => (out[i + k].D[n] = c.set(x[k], y[k], z[k], w[k]).normalize()));
    }
    i = j;
  }
  return out;
}

// calm: raw results of the person standing still, if there are any
export function solveAll(raw, rest, fps, calm = null) {
  const C = clean(raw, fps), P = new Pipeline(rest, { live: false }); // prettier-ignore
  const seen = C.filter((r) => r.pose);
  if (!seen.length) return [];
  P.calibrate(calm ?? standing(seen));
  // the relaxed face of a whole clip: the low side of every value, because an expression only adds to it
  const F = C.filter((r) => r.face).map((r) => r.face.b);
  if (F.length > 10 && !calm) for (const n of Object.keys(F[0])) P.face.base[n] = F.map((b) => b[n]).sort((a, b) => a - b)[Math.floor(F.length * 0.15)];
  P.solver.reset();
  const size = C.map((r) => (r.pose ? nearness(r.pose.n, r.w, r.h, P.person) : null)),
    sure = size.map((s, i) => (s && upright(C[i].pose.n, C[i].w, C[i].h, P.person, s) ? s : null)),
    near = smoothTrack(fillGaps(sure.some(Boolean) ? sure : size), fps, TUNE.near2);
  C.forEach((r, i) => (r.near = near[i]));
  return calmTurns(C.map((r) => P.feed(r)).map((p, i) => p && { ...p, t: C[i].t }), fps);
}
