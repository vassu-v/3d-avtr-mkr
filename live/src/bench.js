// Tune without a browser: replays saved recordings of the self test and prints the error per body part.
// node bench.cjs <folder> [clip ...]
import fs from "node:fs";
import * as THREE from "three";
import { solveAll } from "./offline.js";
import { Pipeline } from "./pipeline.js";
import { TUNE } from "./tune.js";
const dirPath = process.argv[2],
  J = (n) => JSON.parse(fs.readFileSync(`${dirPath}/${n}.json`, "utf8")),
  R = J("rest"), rest = Object.fromEntries(Object.entries(R.rest).map(([k, v]) => [k, { p: new THREE.Vector3(...v.p), q: new THREE.Quaternion(...v.q) }])), // prettier-ignore
  DIR = { upperarmL: "forearmL", upperarmR: "forearmR", forearmL: "handL", forearmR: "handR", thighL: "shinL", thighR: "shinR", shinL: "footL", shinR: "footR", handL: "middle1L", handR: "middle1R" }, // prettier-ignore
  F = {};
for (const s of "LR") for (const f of ["index", "middle", "ring", "little"]) for (const k of [1, 2]) F[f + k + s] = f + (k + 1) + s;
const dir = (n, D, M = DIR) => rest[M[n]].p.clone().sub(rest[n].p).normalize().applyQuaternion(D),
  deg = (x) => (x * 180) / Math.PI, mean = (a) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length); // prettier-ignore
const clips = process.argv.slice(3).length ? process.argv.slice(3) : fs.readdirSync(dirPath).filter((f) => /^[A-Z].*json$/.test(f) && f !== "Idle.json").map((f) => f.slice(0, -5)); // prettier-ignore
const foot = (p, s) => p.root.clone().add(rest["thigh" + s].p.clone().sub(rest.hips.p).applyQuaternion(p.D.hips)).add(rest["shin" + s].p.clone().sub(rest["thigh" + s].p).applyQuaternion(p.D["thigh" + s])).add(rest["foot" + s].p.clone().sub(rest["shin" + s].p).applyQuaternion(p.D["shin" + s])); // prettier-ignore
const total = { live: [], video: [], alone: [] }, calm = J("Idle").raw; // prettier-ignore
for (const kv of (process.env.TUNE ?? "").split(",").filter(Boolean)) ((k, v) => (TUNE[k] = +v))(...kv.split("="));
for (const c of clips) {
  const d = J(c), T = d.T.map((x) => ({ D: Object.fromEntries(Object.entries(x.D).map(([k, v]) => [k, new THREE.Quaternion(...v)])), at: x.at })); // prettier-ignore
  const P = new Pipeline(rest);
  P.calibrate(calm);
  const live = d.raw.map((r) => { const p = P.feed(r); return p && { ...p, D: { ...p.D } }; }); // prettier-ignore
  for (const [name, poses] of [["live", live], ["video", solveAll(d.raw, rest, 30, calm)], ["alone", solveAll(d.raw, rest, 30)]]) { // prettier-ignore
    const E = { uarm: [], farm: [], thigh: [], shin: [], hand: [], finger: [], head: [], chest: [], shake: [], real: [], slide: [], toes: [], fz: [], hip: [] }; // prettier-ignore
    poses.forEach((p, i) => {
      if (!p || i < 6) return;
      for (const s of "LR") {
        for (const [k, n] of [["uarm", "upperarm"], ["farm", "forearm"], ["thigh", "thigh"], ["shin", "shin"], ["hand", "hand"]]) E[k].push(deg(dir(n + s, p.D[n + s]).angleTo(dir(n + s, T[i].D[n + s])))); // prettier-ignore
        // fingers inside the hand, so an error of the hand is not counted again
        for (const n in F) if (n.endsWith(s)) { const a = dir(n, p.D["hand" + s].clone().invert().multiply(p.D[n]), F), b = dir(n, T[i].D["hand" + s].clone().invert().multiply(T[i].D[n]), F); E.finger.push(deg(a.angleTo(b))); } // prettier-ignore
        const a = poses[i - 1];
        if (a && T[i].at["foot" + s].every((v, k) => Math.abs(v - T[i - 1].at["foot" + s][k]) < 0.001) && T[i].at["foot" + s][1] < 0.1) E.slide.push(foot(p, s).distanceTo(foot(a, s)) * 1000);
        E.toes.push(deg(p.D["foot" + s].angleTo(T[i].D["foot" + s])));
        E.fz.push(Math.abs(foot(p, s).y - T[i].at["foot" + s][1]) * 100);
      }
      E.head.push(deg(p.D.head.angleTo(T[i].D.head)));
      E.chest.push(deg(p.D.chest.angleTo(T[i].D.chest)));
      E.hip.push(Math.abs(p.root.y - T[i].at.hips[1]) * 100);
      const a = poses[i - 1], b = poses[i - 2]; // prettier-ignore
      if (a && b && i > 8) for (const n of ["forearmL", "forearmR", "shinL", "shinR"]) E.shake.push(deg(dir(n, p.D[n]).add(dir(n, b.D[n])).addScaledVector(dir(n, a.D[n]), -2).length())); // prettier-ignore
      if (a && b && i > 8) for (const n of ["forearmL", "forearmR", "shinL", "shinR"]) E.real.push(deg(dir(n, T[i].D[n]).add(dir(n, T[i - 2].D[n])).addScaledVector(dir(n, T[i - 1].D[n]), -2).length())); // prettier-ignore
    });
    const m = Object.fromEntries(Object.entries(E).map(([k, v]) => [k, mean(v)]));
    total[name].push(m);
    console.log(c.padEnd(7), name.padEnd(6), Object.entries(m).map(([k, v]) => `${k} ${v.toFixed(k === "shake" ? 2 : 1)}`.padEnd(12)).join("")); // prettier-ignore
  }
}
for (const n in total) console.log("MEAN   ", n.padEnd(6), Object.keys(total[n][0]).map((k) => `${k} ${mean(total[n].map((m) => m[k])).toFixed(k === "shake" ? 2 : 1)}`.padEnd(12)).join("")); // prettier-ignore
