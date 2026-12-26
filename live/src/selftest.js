// How exact is it? The avatar performs its own moves, so every joint angle is known. The tracker watches the picture
// of it and the result is compared. Open the page and run: await LIVE.selftest(["Wave", "Walk"])
import * as THREE from "three";
import { Pipeline } from "./pipeline.js";
import { solveAll } from "./offline.js";

const DIR = { upperarmL: "forearmL", upperarmR: "forearmR", forearmL: "handL", forearmR: "handR", thighL: "shinL", thighR: "shinR", shinL: "footL", shinR: "footR", handL: "middle1L", handR: "middle1R", index1L: "index2L", index1R: "index2R", middle2R: "middle3R", index2R: "index3R", ring2R: "ring3R" }; // prettier-ignore
const GROUPS = { arms: /arm/, legs: /thigh|shin/, hands: /^hand/, fingers: /index|middle|ring/ };

export function makeTest({ avatar, look, tracker }) {
  const truth = () => {
    const D = {}, at = {}; // prettier-ignore
    avatar.bones.root.updateWorldMatrix(true, true);
    for (const n in avatar.rest) {
      D[n] = avatar.bones[n].getWorldQuaternion(new THREE.Quaternion()).multiply(avatar.rest[n].q.clone().invert());
      at[n] = avatar.bones[n].getWorldPosition(new THREE.Vector3());
    }
    return { D, at };
  };
  const dir = (n, D) => avatar.rest[DIR[n]].p.clone().sub(avatar.rest[n].p).normalize().applyQuaternion(D);
  const deg = (r) => (r * 180) / Math.PI,
    mean = (a) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length),
    p95 = (a) => a.slice().sort((x, y) => x - y)[Math.floor(a.length * 0.95)] ?? 0,
    r1 = (x) => Math.round(x * 10) / 10;

  function judge(poses, T, skip) {
    const err = {}, jit = [], jitTrue = [], slide = []; // prettier-ignore
    let missing = 0;
    for (let i = skip; i < T.length; i++) {
      const p = poses[i];
      if (!p) { missing++; continue; } // prettier-ignore
      for (const n in DIR) if (p.D[n]) (err[n] ??= []).push(deg(dir(n, p.D[n]).angleTo(dir(n, T[i].D[n]))));
      (err.head ??= []).push(deg(p.D.head.angleTo(T[i].D.head)));
      (err.chest ??= []).push(deg(p.D.chest.angleTo(T[i].D.chest)));
      const a = poses[i - 1], b = poses[i - 2]; // prettier-ignore
      if (a && b && i - skip > 1)
        for (const n of ["forearmL", "forearmR", "shinL", "shinR", "head"]) {
          const v = (q) => (DIR[n] ? dir(n, q[n]) : new THREE.Vector3(0, 0, 1).applyQuaternion(q[n])),
            shake = (x, y, z) => deg(v(x).add(v(z)).addScaledVector(v(y), -2).length());
          jit.push(shake(p.D, a.D, b.D));
          jitTrue.push(shake(T[i].D, T[i - 1].D, T[i - 2].D));
        }
      if (a)
        for (const s of "LR") {
          const F = (q) => { const L = avatar.locals(q), sv = {}; for (const n of ["hips", "thigh" + s, "shin" + s]) { sv[n] = avatar.bones[n].quaternion.clone(); avatar.bones[n].quaternion.copy(L.q[n]); } const h = avatar.bones.hips.position.clone(); avatar.bones.hips.position.copy(L.hip); avatar.bones.root.updateWorldMatrix(true, true); const w = avatar.bones["foot" + s].getWorldPosition(new THREE.Vector3()); for (const n in sv) avatar.bones[n].quaternion.copy(sv[n]); avatar.bones.hips.position.copy(h); return w; }; // prettier-ignore
          if (T[i].at["foot" + s].distanceTo(T[i - 1].at["foot" + s]) < 0.0015 && T[i].at["foot" + s].y < 0.1) slide.push(F(p).distanceTo(F(a)) * 1000);
        }
    }
    const out = { missing };
    for (const g in GROUPS) {
      const all = Object.keys(err).filter((n) => GROUPS[g].test(n)).flatMap((n) => err[n]); // prettier-ignore
      out[g] = `${r1(mean(all))}° (95%: ${r1(p95(all))}°)`;
    }
    out.head = `${r1(mean(err.head ?? []))}° (95%: ${r1(p95(err.head ?? []))}°)`;
    out.chest = r1(mean(err.chest ?? [])) + "°";
    out.shake = `${mean(jit).toFixed(2)}° per frame², real movement ${mean(jitTrue).toFixed(2)}°`;
    out.footSlide = slide.length ? `${mean(slide).toFixed(1)} mm per frame while planted` : "-";
    return out;
  }

  return async function selftest(clips = ["Wave"], { body = "full", seconds = 3, fps = 30, keep = false } = {}) {
    await tracker(body);
    window.HOLD = 1;
    const all = {};
    let calm = null; // first it stands still, as a person does for the calibration
    for (const c of ["Idle", ...clips]) {
      window.VIEW.play(c, 1);
      for (let i = 0; i < 6; i++) window.VIEW.step(1 / 60);
      const raw = [], T = [], canvas = document.querySelector("#stage canvas"); // prettier-ignore
      for (let i = 0; i < (c === "Idle" ? 1 : seconds) * fps; i++) {
        window.VIEW.step(1 / fps);
        T.push(truth());
        window.VIEW.draw();
        const r = await look(canvas, i / fps, false);
        if (r.type === "error") throw new Error(r.text);
        r.t = i / fps;
        raw.push(r);
      }
      calm ??= raw;
      const P = new Pipeline(avatar.rest);
      P.calibrate(calm);
      const live = raw.map((r) => { const p = P.feed(r); return p && { ...p, D: { ...p.D } }; }), after = solveAll(raw, avatar.rest, fps, calm), n = raw.filter((r) => r.pose).length; // prettier-ignore
      all[c] = { found: `${n}/${raw.length}`, face: raw.filter((r) => r.face).length, hands: raw.reduce((s, r) => s + (r.hands?.length ?? 0), 0), ms: { body: r1(mean(raw.map((r) => r.ms.body))), face: r1(mean(raw.map((r) => r.ms.face))), hands: r1(mean(raw.map((r) => r.ms.hands))) }, live: judge(live, T, 6), video: judge(after, T, 6) }; // prettier-ignore
      if (keep) Object.assign(all[c], { raw, T, poses: { live, after } });
    }
    return all;
  };
}
