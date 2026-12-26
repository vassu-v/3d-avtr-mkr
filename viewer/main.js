import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
const ONE_OUTFIT = __ONE_OUTFIT__,
  $ = (s) => document.querySelector(s),
  st =
    ONE_OUTFIT === "hoodie"
      ? { hoodie: true, cap: false, chain: false, shoes: true, spin: false }
      : { hoodie: false, cap: false, chain: true, shoes: true, spin: false },
  P = {};
if (ONE_OUTFIT === "hoodie") $("#wear-wrap")?.remove();
const r = new THREE.WebGLRenderer({ antialias: true });
r.setPixelRatio(Math.min(devicePixelRatio, 2));
r.toneMapping = THREE.NoToneMapping;
r.shadowMap.enabled = true;
r.shadowMap.type = THREE.PCFSoftShadowMap;
$("#stage").append(r.domElement);
const sc = new THREE.Scene();
sc.background = new THREE.Color("#aeb6c2");
const pm = new THREE.PMREMGenerator(r);
sc.environment = pm.fromScene(new RoomEnvironment(), 0.04).texture;
sc.environmentIntensity = 0.72;
const cam = new THREE.PerspectiveCamera(28, 1, 0.05, 40),
  ctl = new OrbitControls(cam, r.domElement);
ctl.enableDamping = true;
ctl.minDistance = 0.6;
ctl.maxDistance = 8;
ctl.maxPolarAngle = 1.75;
ctl.enablePan = false;
const key = new THREE.DirectionalLight("#f4f6ff", 1.55);
key.position.set(-1.6, 3.2, 2.8);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
Object.assign(key.shadow.camera, { left: -1.7, right: 1.7, top: 2.6, bottom: -1.5, near: 0.1, far: 10 });
key.shadow.bias = -0.0006;
key.shadow.normalBias = 0.012;
key.shadow.radius = 5;
sc.add(key);
const rim = new THREE.DirectionalLight("#cfe0ff", 1.2);
rim.position.set(1.5, 2.5, -3);
sc.add(rim);
const floor = new THREE.Mesh(new THREE.CircleGeometry(6, 64), new THREE.ShadowMaterial({ opacity: 0.22 }));
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
sc.add(floor);
let goal = null;
const views = {
  full: [
    [0, 0.86, 0],
    [0, 1.02, 4.4],
  ],
  face: [
    [0, 1.36, 0],
    [0.28, 1.42, 1.25],
  ],
  back: [
    [0, 0.86, 0],
    [0, 1.2, -4.3],
  ],
};
const fit = () => (innerWidth < innerHeight ? 1.35 : 1);
function go(n, now) {
  last = null;
  if (n === "hand") {
    const h = hand.getWorldPosition(new THREE.Vector3());
    last = h.clone();
    goal = null;
    ctl.target.copy(h);
    cam.position.copy(h).add(new THREE.Vector3(-0.12, 0.05, 0.62 * fit()));
    return;
  }
  const [t, p] = views[n],
    T = new THREE.Vector3(...t),
    Q = new THREE.Vector3(...p).sub(T).multiplyScalar(fit()).add(T);
  if (now) {
    ctl.target.copy(T);
    cam.position.copy(Q);
  } else goal = { T, Q };
}
function apply() {
  const cc = cur?.getClip().name,
    h = st.hoodie,
    v = { Head: 1, Trousers: 1, TrouserTrim: 1, Stripe: 1 };
  for (const k of ["Tee", "TeeTrim", "ArmL", "ArmR"]) v[k] = !h;
  for (const k of [
    "Hoodie",
    "HoodDown",
    "Rib",
    "CuffL",
    "CuffR",
    "Pocket",
    "Strings",
    "Metal",
    "ZipTape",
    "TeeNeck",
    "TeeCollar",
    "Lining",
    "HandL",
    "HandR",
  ])
    v[k] = h;
  v.Cap = v.CapTrim = v.CapMetal = st.cap || cc === "CapOn" || cc === "CapOff";
  v.Chain = st.chain;
  v.ShoeL = v.ShoeR = st.shoes;
  v.Feet = v.ToeNails = !st.shoes;
  for (const k in v) if (P[k]) P[k].visible = !!v[k];
  document.querySelectorAll("[data-k]").forEach((b) => b.setAttribute("aria-pressed", !!st[b.dataset.k]));
}
let mix,
  cur,
  A = {},
  hand,
  last = null;
const X = new THREE.Vector3(1, 0, 0),
  Y = new THREE.Vector3(0, 1, 0),
  FB = {},
  MO = [],
  FS = {},
  OPEN = __LID_OPENING__;
let faceMode = "Auto",
  blinkAt = 1.5,
  blinkT = -1,
  gaze = [0, 0],
  sac = [0, 0],
  sacAt = 0,
  T = 0;
const EX = {
  Smile: { Smile: 1 },
  Grin: { BigSmile: 1, squint: 0.6 },
  Surprised: { BrowsUp: 1, Round: 0.75, wide: 1 },
  Sad: { BrowsSad: 1.35, Sad: 1.7, squint: 0.2, gy: 0.12 },
  Angry: { BrowsDown: 1.7, Sad: 1.45, Press: 0.6, squint: 0.9 },
  Wink: { SmirkL: 1, blinkL: 1 },
};
const talk = (t) => {
  const n = (f, p) => 0.5 + 0.5 * Math.sin(t * f + p),
    a = n(15.1, 0) * n(4.3, 1),
    b = n(11.3, 2) * n(3.1, 0.4),
    c = n(13.7, 4) * n(2.7, 2.2);
  return {
    Open: 0.75 * a,
    Wide: 0.55 * b,
    Round: 0.6 * c * (1 - a),
    BrowsUp: 0.35 * n(1.7, 0) * n(2.9, 1),
    Smile: 0.2,
  };
};
// face that goes with each movement; u = 0..1 through the clip
const AUTO = {
  Idle: () => ({ Smile: 0.22 }),
  Walk: () => ({ Smile: 0.3 }),
  Run: (u) => ({ Open: 0.22 + 0.1 * Math.sin(u * 12.57), BrowsDown: 0.35, squint: 0.2 }),
  Wave: (u) => (u > 0.12 && u < 0.9 ? { BigSmile: 0.85, BrowsUp: 0.3 } : { Smile: 0.4 }),
  ThumbsUp: (u) =>
    u > 0.3 && u < 0.72 ? (u > 0.42 && u < 0.6 ? { BigSmile: 0.6, blinkL: 1 } : { BigSmile: 0.6 }) : { Smile: 0.3 },
  Peace: (u) => (u > 0.15 && u < 0.85 ? { BigSmile: 1, squint: 0.5 } : { Smile: 0.3 }),
  Count: (u) => {
    const k = ((u - 0.12) / 0.76) * 7,
      f = k % 1;
    return k > 1 && k < 6
      ? [{}, { Round: 0.7 }, { Pucker: 0.7 }, { Wide: 0.9 }, { Round: 0.8 }, { Open: 0.75 }][Math.floor(k)] &&
          (f < 0.55
            ? {
                ...[{}, { Round: 0.7 }, { Pucker: 0.7 }, { Wide: 0.9 }, { Round: 0.8 }, { Open: 0.75 }][Math.floor(k)],
                BrowsUp: 0.3,
              }
            : { Smile: 0.3 })
      : { Smile: 0.3 };
  },
  Clap: () => ({ BigSmile: 0.9, squint: 0.4 }),
  Shrug: (u) => (u > 0.12 && u < 0.82 ? { BrowsUp: 1, Press: 1, Sad: 0.45 } : {}),
  Think: (u) =>
    u > 0.08 && u < 0.8 ? { BrowUpL: 0.9, Pucker: 0.3, gx: -0.28, gy: -0.22 } : { Smile: 0.4, BrowsUp: 0.5 },
  Laugh: (u) =>
    u > 0.05 && u < 0.9
      ? {
          BigSmile: 1,
          Open: 0.35 * Math.abs(Math.sin(u * 17.3)),
          blink: u > 0.25 && u < 0.75 ? 0.88 : 0.2,
          BrowsUp: 0.35,
        }
      : { Smile: 0.6 },
  Jump: (u) => (u > 0.3 && u < 0.7 ? { BigSmile: 0.8, Open: 0.35, BrowsUp: 0.8 } : { Smile: 0.4 }),
  Backflip: (u) =>
    u < 0.33 ? { BrowsDown: 0.8, Press: 0.6, squint: 0.3 } : u < 0.68 ? { Open: 0.4, BrowsDown: 0.4 } : { BigSmile: 1 },
  Dance: (u) => (Math.sin(u * 25.1) > -0.2 ? { BigSmile: 0.8, squint: 0.3 } : { Smile: 1, BrowsUp: 0.5 }),
  Talk: () => talk(T),
  Pockets: (u) => (u > 0.55 && u < 0.75 ? { SmirkL: 0.9, BrowUpL: 0.5 } : { Smile: 0.55 }),
  PocketsIn: () => ({ Smile: 0.5 }),
  Stroll: () => ({ Smile: 0.6 }),
  PocketsOut: () => ({ Smile: 0.5 }),
  CapOn: (u) =>
    u > 0.72 ? { BigSmile: 0.7, blinkL: u < 0.86 ? 1 : 0 } : { Smile: 0.5, gy: u > 0.3 && u < 0.7 ? -0.2 : 0 },
  CapOff: (u) => (u > 0.5 ? { BigSmile: 0.9, blink: u < 0.8 ? 0.85 : 0 } : { Smile: 0.5 }),
};
// springs for hair, hood and loose cloth: every tip lags behind the body, overshoots a little and settles
const JD = __PHYSICS__,
  JB = [];
function initPhys(root) {
  root.updateMatrixWorld(true);
  const B = {};
  root.traverse((o) => {
    if (o.isBone) B[o.name.replace(".", "")] = o;
  });
  for (const n in JD) {
    const o = B[n];
    if (!o) continue;
    const [, hz, z, gain, lim, out] = JD[n],
      par = o.parent,
      pq = par.getWorldQuaternion(new THREE.Quaternion()).invert(),
      r = o.quaternion.clone(),
      d = new THREE.Vector3(0, 1, 0).applyQuaternion(r);
    JB.push({
      o,
      par,
      n,
      hz,
      z,
      gain,
      lim,
      r,
      d,
      tip: o.position.clone().addScaledVector(d, 0.075),
      g0: new THREE.Vector3(0, -1, 0).applyQuaternion(pq),
      out: out ? new THREE.Vector3(...out).applyQuaternion(pq) : null,
      x: new THREE.Vector3(),
      v: new THREE.Vector3(),
      p: null,
      pv: new THREE.Vector3(),
      a: new THREE.Vector3(),
    });
  }
}
const _q = new THREE.Quaternion(),
  _f = new THREE.Vector3(),
  _p = new THREE.Vector3(),
  _w = new THREE.Vector3();
function phys(dt) {
  if (!JB.length || dt <= 0) return;
  JB[0].par.parent.updateWorldMatrix(true, true);
  const calm = dt > 0.09;
  for (const j of JB) {
    _p.copy(j.tip).applyMatrix4(j.par.matrixWorld);
    if (!j.p || calm) {
      j.p = _p.clone();
      j.pv.set(0, 0, 0);
      j.a.set(0, 0, 0);
    }
    _w.copy(_p).sub(j.p).divideScalar(dt);
    j.a.lerp(
      _f
        .copy(_w)
        .sub(j.pv)
        .divideScalar(dt * 9.8),
      0.45,
    );
    if (calm) j.a.set(0, 0, 0);
    if (j.a.length() > 3) j.a.setLength(3);
    j.pv.copy(_w);
    j.p.copy(_p);
    j.par.getWorldQuaternion(_q).invert();
    _f.set(0, -1, 0).applyQuaternion(_q).sub(j.g0).multiplyScalar(0.55).sub(_w.copy(j.a).applyQuaternion(_q));
    _f.addScaledVector(j.d, -_f.dot(j.d));
    const hair = j.par.name === "head",
      k = hair ? Math.max(0, 1 - hatM) : 1;
    if (hair) _f.x += 0.1 * Math.sin(T * 1.7 + j.tip.x * 20) * Math.sin(T * 0.63 + 1);
    _f.multiplyScalar(j.gain * k * 0.62);
    {
      const L = _f.length();
      if (L > 1e-6) _f.setLength(j.lim * Math.tanh(L / j.lim));
    }
    const w = 6.283 * j.hz,
      h = dt / 6;
    for (let i = 0; i < 6; i++) {
      j.v.addScaledVector(_w.copy(_f).sub(j.x), w * w * h).multiplyScalar(Math.max(0, 1 - 2 * j.z * w * h));
      j.x.addScaledVector(j.v, h);
    }
    if (j.out) {
      const c = j.x.dot(j.out);
      if (c < -0.015) {
        j.x.addScaledVector(j.out, -c - 0.015);
        j.v.multiplyScalar(0.6);
      }
    }
    if (j.x.length() > j.lim * 1.3) j.x.setLength(j.lim * 1.3);
    _w.copy(j.d).add(j.x).normalize();
    j.o.quaternion.setFromUnitVectors(j.d, _w).multiply(j.r);
  }
}
function face(dt) {
  if (!FB.head) return;
  T += dt;
  const clip = cur?.getClip().name,
    u = cur ? cur.time / cur.getClip().duration : 0;
  {
    const S = (a, b, x) => {
        x = Math.max(0, Math.min(1, (x - a) / (b - a)));
        return x * x * (3 - 2 * x);
      },
      tg =
        clip === "CapOff"
          ? (1 + 0.16 * S(0.24, 0.3, u)) * (1 - S(0.415, 0.455, u))
          : clip === "CapOn"
            ? S(0.535, 0.585, u) * (1.16 - 0.16 * S(0.7, 0.76, u))
            : st.cap
              ? 1
              : 0,
      wz = 6.283 * (tg > 0.5 ? 7 : 3.2),
      z = tg > 0.5 ? 1 : 0.3;
    for (let i = 0; i < 4; i++) {
      hatV += ((wz * wz * (tg - hatM) - 2 * z * wz * hatV) * dt) / 4;
      hatM += (hatV * dt) / 4;
    }
    hatM = Math.max(-0.3, Math.min(1.18, hatM));
  }
  {
    const g =
      clip === "PocketsIn" || clip === "PocketsOut" ? Math.max(0, Math.min(1, (u - 0.22) / 0.3)) : PK[clip] ? 1 : 0;
    pk += (g - pk) * (1 - Math.exp(-dt * (g < pk ? 6 : 16)));
  }
  const seen = window.DRIVER?.face; // the face of a real person, live
  let w = seen || (faceMode === "Auto" ? AUTO[clip]?.(u) || {} : faceMode === "Talk" ? talk(T) : EX[faceMode]);
  const k = 1 - Math.exp(-dt * (seen ? 34 : faceMode === "Talk" || clip === "Talk" || clip === "Laugh" ? 26 : 13));
  for (const n of new Set([...Object.keys(FS), ...Object.keys(w)]))
    FS[n] = (FS[n] || 0) + ((w[n] || 0) - (FS[n] || 0)) * k;
  for (const o of MO)
    for (const n in o.morphTargetDictionary)
      if (n !== "UnderCap") o.morphTargetInfluences[o.morphTargetDictionary[n]] = n === "HandsIn" ? pk : FS[n] || 0;
      else o.morphTargetInfluences[o.morphTargetDictionary[n]] = hatM;
  blinkAt -= dt;
  if (blinkAt < 0) {
    blinkT = 0;
    blinkAt = 1.8 + Math.random() * 3.4;
  }
  let b = 0;
  if (seen) blinkT = -1;
  if (blinkT >= 0) {
    blinkT += dt;
    b = blinkT < 0.07 ? blinkT / 0.07 : blinkT < 0.1 ? 1 : 1 - (blinkT - 0.1) / 0.11;
    if (blinkT > 0.21) blinkT = -1;
    b = Math.max(0, b);
  }
  sacAt -= dt;
  if (sacAt < 0) {
    sacAt = 0.6 + Math.random() * 2;
    sac = [(Math.random() - 0.5) * 0.1, (Math.random() - 0.5) * 0.06];
  }
  const p = FB.head.worldToLocal(cam.position.clone()).applyQuaternion(FB.hq);
  let yaw = Math.atan2(p.x, p.z),
    pit = -Math.atan2(p.y - 0.12, Math.hypot(p.x, p.z));
  const see = Math.abs(yaw) < 1.25;
  yaw = see ? Math.max(-0.4, Math.min(0.4, yaw)) : 0;
  pit = see ? Math.max(-0.22, Math.min(0.22, pit)) : 0;
  const tg = seen
      ? [w.gx || 0, w.gy || 0]
      : [FS.gx || w.gx ? FS.gx || 0 : yaw + sac[0], FS.gy || w.gy ? FS.gy || 0 : pit + sac[1]],
    q = 1 - Math.exp(-dt * 22);
  gaze = gaze.map((g, i) => g + (tg[i] - g) * q);
  for (const s of "LR") {
    const bl = Math.min(1, Math.max(b, FS.blink || 0, FS["blink" + s] || 0)),
      sq = FS.squint || 0,
      set = (n, y, x) => {
        const B = FB[n + s];
        if (B)
          B.o.quaternion
            .copy(B.r)
            .multiply(new THREE.Quaternion().setFromAxisAngle(B.y, y))
            .multiply(new THREE.Quaternion().setFromAxisAngle(B.x, x));
      };
    set("eye", gaze[0], gaze[1]);
    set(
      "lidup",
      0,
      Math.min(OPEN - 0.12, bl * (OPEN - 0.12) + (1 - bl) * (sq * 0.13 - (FS.wide || 0) * 0.12 + gaze[1] * 0.55)),
    );
    set("lidlow", 0, -sq * 0.26 - bl * 0.05 + gaze[1] * 0.25 * (1 - bl));
  }
}
const PK = { Pockets: 1, Stroll: 1, PocketsIn: 1 };
let seq = [],
  pk = 0,
  hatM = 0,
  hatV = 0;
const LOOP = { Pockets: 1, Stroll: 1, Idle: 1, Walk: 1, Run: 1, Dance: 1, Talk: 1 };
const mark = (n) =>
  document.querySelectorAll("[data-m]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.m === n));
function start(n, now) {
  const a = A[n];
  if (!a) return;
  const was = cur?.getClip().name,
    same = cur === a;
  if (same && LOOP[n]) return;
  a.reset();
  a.enabled = true;
  a.setEffectiveWeight(1);
  a.setLoop(LOOP[n] ? THREE.LoopRepeat : THREE.LoopOnce);
  a.clampWhenFinished = true;
  if (n === "PocketsOut") {
    a.timeScale = -1.35;
    a.time = a.getClip().duration;
  }
  if (cur && !same && !now) a.crossFadeFrom(cur, was === "PocketsIn" || n === "PocketsOut" ? 0.12 : 0.28, false);
  else if (cur && !same) cur.stop();
  a.play();
  cur = a;
  apply();
}
// a request becomes a chain: hands leave the pockets first, the cap goes on or off, then the movement asked for
function play(n, now) {
  const was = cur?.getClip().name,
    inP = PK[was];
  if (PK[n] && !st.hoodie) {
    st.hoodie = true;
    apply();
  }
  mark(n === "PocketsIn" ? "Pockets" : n);
  if (now) {
    seq = [];
    start(n, 1);
    return;
  }
  if (was === n && LOOP[n]) {
    seq = [];
    return;
  }
  if (was === "PocketsIn" && PK[n]) {
    seq = [n];
    return;
  }
  const L = [];
  if (inP && !PK[n]) L.push("PocketsOut");
  if (PK[n] && !inP) L.push("PocketsIn");
  L.push(n);
  seq = L.slice(1);
  start(L[0]);
}
function hat(on) {
  const was = cur?.getClip().name,
    back = LOOP[was] ? was : was === "PocketsIn" ? seq[0] || "Pockets" : seq.length ? seq[seq.length - 1] : "Idle",
    end = LOOP[back] ? back : "Idle",
    L = [];
  if (PK[was]) L.push("PocketsOut");
  L.push(on ? "CapOn" : "CapOff");
  if (PK[end]) L.push("PocketsIn");
  L.push(end);
  mark(end);
  seq = L.slice(1);
  start(L[0]);
}
document.querySelectorAll("[data-f]").forEach(
  (b) =>
    (b.onclick = () => {
      faceMode = b.dataset.f;
      document.querySelectorAll("[data-f]").forEach((q) => q.setAttribute("aria-pressed", q === b));
    }),
);
document.querySelectorAll("[data-m]").forEach((b) => (b.onclick = () => play(b.dataset.m)));
document.querySelectorAll("[data-k]").forEach(
  (b) =>
    (b.onclick = () => {
      const k = b.dataset.k;
      st[k] = !st[k];
      if (k === "cap") hat(st.cap);
      apply();
      if (k === "hoodie" && !st.hoodie && PK[cur?.getClip().name]) play("Idle");
    }),
);
document.querySelectorAll("[data-v]").forEach((b) => (b.onclick = () => go(b.dataset.v)));
ctl.addEventListener("start", () => (goal = null));
const zip = Uint8Array.from(atob($("#glb").textContent.trim()), (c) => c.charCodeAt(0));
$("#glb").remove();
new Response(new Blob([zip]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer().then((bin) =>
  new GLTFLoader().parse(
    bin,
    "",
    (g) => {
      sc.add(g.scene);
      g.scene.traverse((o) => {
        if (!o.isBone && o.name && !P[o.name]) P[o.name] = o;
        if (o.isBone && /^middle1\.?R$/.test(o.name)) hand = o;
      });
      g.scene.traverse((o) => {
        if (o.isMesh) {
          o.castShadow = o.receiveShadow = true;
          o.frustumCulled = false;
          const m = o.material;
          if (m.map) m.map.anisotropy = 8;
          if (/^(Eye|Teeth)/.test(o.name)) o.castShadow = false;
          m.envMapIntensity = m.metalness > 0.3 ? 1.3 : 1;
        }
      });
      g.scene.updateMatrixWorld(true);
      g.scene.traverse((o) => {
        if (o.isBone) {
          const n = o.name.replace(".", "");
          if (n === "head") {
            FB.head = o;
            FB.hq = o.getWorldQuaternion(new THREE.Quaternion());
          }
          if (/^(eye|lidup|lidlow)[LR]$/.test(n)) {
            const q = o.getWorldQuaternion(new THREE.Quaternion()).invert();
            FB[n] = { o, r: o.quaternion.clone(), x: X.clone().applyQuaternion(q), y: Y.clone().applyQuaternion(q) };
          }
        }
        if (o.morphTargetDictionary) MO.push(o);
      });
      initPhys(g.scene);
      window.AVATAR_READY?.(g.scene, r.domElement); // while it still stands in its rest pose
      mix = new THREE.AnimationMixer(g.scene);
      g.animations.forEach((a) => (A[a.name] = mix.clipAction(a)));
      {
        const c = A.PocketsIn.getClip().clone();
        c.name = "PocketsOut";
        A.PocketsOut = mix.clipAction(c);
      }
      mix.addEventListener("finished", (e) => {
        if (e.action !== cur) return;
        if (seq.length) start(seq.shift());
        else {
          mark("Idle");
          start("Idle");
        }
      });
      play("Idle", 1);
      mix.update(0);
      go("full", 1);
      apply();
      $("#load").remove();
      window.READY = Object.keys(P);
      window.CLIPS = Object.keys(A).filter((n) => n !== "PocketsOut");
      if (location.hash === "#test") selfTest();
    },
    (e) => {
      $("#load").textContent = "Could not load the model: " + e.message;
    },
  ),
);
// my-character.html#test presses every button by itself and writes the result into the page, for python check.py <name> browser
function selfTest() {
  window.HOLD = 1;
  const out = { pressed: 0, clips: window.CLIPS, errors: [], wide: document.documentElement.scrollWidth - innerWidth };
  for (const b of document.querySelectorAll("nav button")) {
    try {
      b.click();
      for (let i = 0; i < 20; i++) window.VIEW.step(1 / 20);
      window.VIEW.draw();
      const sick = [];
      P.Rig?.traverse?.((o) => o.isBone && o.matrixWorld.elements.some((v) => !Number.isFinite(v)) && sick.push(o.name));
      if (sick.length) out.errors.push(b.textContent + ": broken bones " + sick.slice(0, 3));
      out.pressed++;
    } catch (e) {
      out.errors.push(b.textContent + ": " + e.message);
    }
  }
  const pre = document.createElement("pre");
  pre.id = "test-result";
  pre.textContent = JSON.stringify(out);
  document.body.append(pre);
}
const nav = $("nav");
function size() {
  $("#stage").style.bottom = nav.offsetHeight + "px";
  const w = $("#stage").clientWidth,
    h = $("#stage").clientHeight;
  r.setSize(w, h, false);
  cam.aspect = w / h;
  cam.updateProjectionMatrix();
}
{
  const ro = new ResizeObserver(size);
  ro.observe($("#stage"));
  ro.observe(nav);
}
size();
const clk = new THREE.Clock();
r.setAnimationLoop(() => {
  const dt = Math.min(clk.getDelta(), 0.1);
  if (mix && !window.HOLD) {
    mix.update(dt);
    window.DRIVER?.update(dt); // live motion capture, see live/
    phys(dt);
    face(dt);
  }
  if (last) {
    const h = hand.getWorldPosition(new THREE.Vector3()),
      d = h.clone().sub(last);
    ctl.target.add(d);
    cam.position.add(d);
    last = h;
  }
  if (goal) {
    ctl.target.lerp(goal.T, 0.1);
    cam.position.lerp(goal.Q, 0.1);
    if (cam.position.distanceTo(goal.Q) < 0.004) goal = null;
  }
  ctl.autoRotate = st.spin;
  ctl.autoRotateSpeed = 2.2;
  ctl.update();
  r.render(sc, cam);
});
window.VIEW = {
  st,
  apply,
  go,
  play,
  step(d) {
    mix.update(d);
    window.DRIVER?.update(d);
    phys(d);
    face(d);
  },
  hair() {
    return [hatM, ...JB.map((j) => +j.x.length().toFixed(3))];
  },
  mode(n) {
    faceMode = n;
  },
  calm() {
    blinkAt = 99;
    sacAt = 99;
    sac = [0, 0];
  },
  draw() {
    r.render(sc, cam);
    const p = new Uint8Array(4);
    r.getContext().readPixels(0, 0, 1, 1, 6408, 5121, p);
    return r.info.render.triangles;
  },
  seek(n, t) {
    window.HOLD = 1;
    play(n, 1);
    mix.setTime(0);
    cur.time = t * cur.getClip().duration;
    mix.update(0);
    for (let i = 0; i < 40; i++) face(0.03);
  },
};
