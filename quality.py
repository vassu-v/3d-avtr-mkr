"""Measures the finished model: skeleton, skin weights and every movement.   python quality.py <name or file.glb> [--json]

check.py shows pictures for the eye. This finds what the eye misses: a jump at the end of a loop, a foot through the
floor, a hand inside the head, a bone that snaps, a crouched walk, cloth pulled too long. Exit code 1 if something FAILS.
Limits come from the first character, which its owner approved. A WARN is a place to look at, not always a mistake.
"""

import json
import os
import struct
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.abspath(__file__))
LOOPS = {"Idle", "Walk", "Run", "Dance", "Talk", "Pockets", "Stroll"}
GAITS = {"Walk", "Run", "Stroll"}  # they walk on the spot, so the feet do glide
AIR = {"Jump", "Backflip", "Run"}
NOT_FROM_IDLE = {"PocketsIn", "CapOn"} | LOOPS
FPS = 30
KIND = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Model:
    def __init__(self, path):
        b = open(path, "rb").read()
        n = struct.unpack("<I", b[12:16])[0]
        self.g = g = json.loads(b[20 : 20 + n])
        self.bin = b[28 + n :]
        N = g["nodes"]
        self.parent = [-1] * len(N)
        for i, d in enumerate(N):
            for c in d.get("children", []):
                self.parent[c] = i
        self.order = []
        todo = [i for i, p in enumerate(self.parent) if p < 0]
        while todo:
            i = todo.pop()
            self.order.append(i)
            todo += N[i].get("children", [])
        self.T = np.array([d.get("translation", [0, 0, 0]) for d in N], float)
        self.R = np.array([d.get("rotation", [0, 0, 0, 1]) for d in N], float)
        self.S = np.array([d.get("scale", [1, 1, 1]) for d in N], float)
        self.skin = g["skins"][0]
        self.J = np.array(self.skin["joints"])
        self.names = [N[j]["name"].replace(".", "") for j in self.J]
        self.id = {n: k for k, n in enumerate(self.names)}
        self.IB = self.read(self.skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        self.parts = {}
        for d in N:
            if "mesh" not in d or "skin" not in d:
                continue
            P, W, I, F, at = [], [], [], [], 0
            for p in g["meshes"][d["mesh"]]["primitives"]:
                a = p["attributes"]
                v = self.read(a["POSITION"])
                P.append(v)
                W.append(self.read(a["WEIGHTS_0"]))
                I.append(self.read(a["JOINTS_0"]).astype(int))
                F.append(self.read(p["indices"]).reshape(-1, 3).astype(int) + at)
                at += len(v)
            self.parts[d["name"]] = tuple(np.concatenate(x) for x in (P, W, I, F))
        self.clips = {a["name"]: a for a in g["animations"]}

    def read(self, i):
        a = self.g["accessors"][i]
        v = self.g["bufferViews"][a["bufferView"]]
        k = WIDTH[a["type"]]
        t = np.dtype(KIND[a["componentType"]])
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        step = v.get("byteStride", t.itemsize * k)
        if step == t.itemsize * k:
            x = np.frombuffer(self.bin, t, a["count"] * k, o)
        else:
            x = np.stack([np.frombuffer(self.bin, t, k, o + r * step) for r in range(a["count"])])
        x = x.reshape(a["count"], k).astype(float)
        if a.get("normalized"):
            x /= np.iinfo(t).max
        return x[:, 0] if k == 1 else x

    def world(self, T, R, S):
        """places of all nodes, for a number of frames at once"""
        f = len(T)
        x, y, z, w = np.moveaxis(R, -1, 0)
        M = np.zeros((f, T.shape[1], 4, 4))
        M[..., 0, 0], M[..., 0, 1], M[..., 0, 2] = 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)
        M[..., 1, 0], M[..., 1, 1], M[..., 1, 2] = 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)
        M[..., 2, 0], M[..., 2, 1], M[..., 2, 2] = 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)
        M[..., :3, :3] *= S[..., None, :]
        M[..., :3, 3] = T
        M[..., 3, 3] = 1
        for i in self.order:
            if self.parent[i] >= 0:
                M[:, i] = M[:, self.parent[i]] @ M[:, i]
        return M

    def play(self, name):
        a = self.clips[name]
        inp = {s["input"]: self.read(s["input"]) for s in a["samplers"]}
        end = max(t[-1] for t in inp.values())
        t = np.arange(round(end * FPS) + 1) / FPS
        T, R, S = (np.repeat(x[None], len(t), 0) for x in (self.T, self.R, self.S))
        for c in a["channels"]:
            s = a["samplers"][c["sampler"]]
            n, path = c["target"]["node"], c["target"]["path"]
            if path == "weights":
                continue
            ti, v = inp[s["input"]], self.read(s["output"])
            if s.get("interpolation") == "CUBICSPLINE":
                v = v.reshape(len(ti), 3, -1)[:, 1]
            k = np.clip(np.searchsorted(ti, t, "right") - 1, 0, len(ti) - 1)
            k2 = np.minimum(k + 1, len(ti) - 1)
            u = np.where(k2 > k, (t - ti[k]) / np.maximum(ti[k2] - ti[k], 1e-9), 0).clip(0, 1)[:, None]
            if s.get("interpolation") == "STEP":
                u = u * 0
            p, q = v[k], v[k2]
            if path == "rotation":
                q = np.where((p * q).sum(1, keepdims=True) < 0, -q, q)
            r = p * (1 - u) + q * u
            if path == "rotation":
                r /= np.linalg.norm(r, axis=1, keepdims=True)
            {"translation": T, "rotation": R, "scale": S}[path][:, n] = r
        return t, T, R, S, self.world(T, R, S)[:, self.J]

    def bend(self, part, M, pick=None):
        """the vertices of a part in one frame"""
        P, W, I, _ = self.parts[part]
        if pick is not None:
            P, W, I = P[pick], W[pick], I[pick]
        A = M @ self.IB
        m = (A[I] * W[..., None, None]).sum(1)
        return (m[:, :3, :3] @ P[..., None])[..., 0] + m[:, :3, 3]


def turn(a, b):
    """angle between two turns, in degrees"""
    return np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def measure(path):
    m = Model(path)
    out = []
    say = lambda level, what, text: out.append((level, what, text))
    J, ID = m.names, m.id

    # ---- skeleton
    par = [m.parent[j] for j in m.J]
    inside = {j: k for k, j in enumerate(m.J)}
    roots = [J[k] for k, p in enumerate(par) if p not in inside]
    say("ok" if len(roots) == 1 else "FAIL", "skeleton", f"{len(J)} bones, {len(roots)} root ({', '.join(roots[:4])})")
    rest = np.linalg.inv(m.IB)[:, :3, 3]
    need = [f"{b}{s}" for b in ("upperarm", "forearm", "hand", "thigh", "shin", "foot", "toe") for s in "LR"] + ["hips", "chest", "neck", "head"]
    need += [f"{f}{k}{s}" for f in ("thumb", "index", "middle", "ring", "little") for k in (1, 2, 3) for s in "LR"]
    miss = [n for n in need if n not in ID]
    say("FAIL" if miss else "ok", "skeleton", "missing: " + ", ".join(miss) if miss else "all main bones and 3 joints per finger are there")
    off = {n[:-1]: np.abs(rest[ID[n]] * [-1, 1, 1] - rest[ID[n[:-1] + "R"]]).max() * 1000 for n in J if n.endswith("L") and n[:-1] + "R" in ID and not n.startswith("hair")}
    w = max(off, key=off.get)
    say("ok" if off[w] < 4 else "WARN", "skeleton", f"left and right mirror to {off[w]:.1f} mm (worst: {w})")
    for s in "LR":
        a, e, h, f = (rest[ID[n + s]] for n in ("upperarm", "forearm", "hand", "middle3"))
        t, k, n = (rest[ID[n + s]] for n in ("thigh", "shin", "foot"))
        ang = lambda p, q, r: np.degrees(np.arccos(np.clip(np.dot(q - p, r - q) / np.linalg.norm(q - p) / np.linalg.norm(r - q), -1, 1)))
        say("ok" if ang(a, e, h) < 35 and ang(t, k, n) < 20 else "WARN", "skeleton", f"{s}: elbow bent {ang(a, e, h):.0f}, wrist {ang(e, h, f):.0f}, knee {ang(t, k, n):.0f} degrees at rest")

    # ---- skin
    bad, far = [], []
    kids = {}
    for k, p in enumerate(par):
        if p in inside:
            kids.setdefault(inside[p], []).append(k)
    for n, (P, W, I, F) in m.parts.items():
        s = W.sum(1)
        if (np.abs(s - 1) > 0.02).any():
            bad.append(f"{n} {(np.abs(s - 1) > 0.02).sum()}")
        d = np.full((len(P), len(J)), np.inf)
        for b in np.unique(I[W > 0.25]):
            ends = [rest[k] for k in kids.get(b, [])] or [rest[b]]
            for e in ends:
                v = e - rest[b]
                u = np.clip(((P - rest[b]) @ v) / max(v @ v, 1e-9), 0, 1)[:, None]
                d[:, b] = np.minimum(d[:, b], np.linalg.norm(P - rest[b] - u * v, axis=1))
        q = np.where(W > 0.25, np.take_along_axis(d, I, 1), 0).max(1)
        far.append((q.max(), n))
    say("FAIL" if bad else "ok", "skin", "weights do not add up: " + ", ".join(bad) if bad else f"every vertex of {len(m.parts)} parts is bound, weights add up")
    say("ok" if max(far)[0] < 0.34 else "WARN", "skin", f"farthest vertex from the bone that moves it: {max(far)[0] * 100:.0f} cm ({max(far)[1]})")

    # ---- movements
    idle = m.play("Idle") if "Idle" in m.clips else None
    shoes = [n for n in m.parts if n.startswith("Shoe")] or [n for n in m.parts if n == "Feet"]
    hands = [n for n in m.parts if n.startswith("Hand")]
    rng = np.random.default_rng(0)
    sole = {n: np.argsort(m.parts[n][0][:, 1])[:: max(1, len(m.parts[n][0]) // 6000)] for n in shoes}
    palm = {n: rng.permutation(len(m.parts[n][0]))[:700] for n in hands}
    head = "Head" if "Head" in m.parts else None
    edges = {}
    for n, (P, W, I, F) in m.parts.items():
        if len(F) and n in ("Tee", "Hoodie", "Trousers", "Head", "ArmL", "ArmR", "HandL", "HandR"):
            f = F[rng.permutation(len(F))[:5000]]
            L = np.linalg.norm(P[f[:, 0]] - P[f[:, 1]], axis=1)
            edges[n] = (f[L > 0.0015], L[L > 0.0015])
    worst_stretch = (0, "", "")
    table = []
    for c in sorted(m.clips):
        t, T, R, S, M = m.play(c)
        jl = m.J
        note = []
        lv = "ok"
        if not np.isfinite(M).all():
            say("FAIL", c, "broken numbers")
            continue
        # a bone that snaps: change of speed from one picture to the next
        q = R[:, jl]
        step = turn(q[1:], q[:-1])
        snap = np.abs(np.diff(step, axis=0))
        phys = np.array([n.startswith(("hair", "hood", "cloth", "cap", "jig", "string")) for n in J])
        snap[:, phys] = 0
        if len(snap):
            f, b = np.unravel_index(snap.argmax(), snap.shape)
            if snap[f, b] > 40:
                lv = "WARN"
                note.append(f"{J[b]} snaps {snap[f, b]:.0f} degrees at {t[f + 1]:.2f} s")
        # loop: the last picture must be the first one again, also in speed
        if c in LOOPS:
            e = turn(q[0], q[-1])
            k = e.argmax()
            v = np.abs(step[0] - step[-1])
            v[phys] = 0
            if e[k] > 2 or v.max() > max(12, snap.max() * 1.3):
                lv = "FAIL" if e[k] > 6 else "WARN"
                note.append(f"loop does not close: {J[k]} {e[k]:.1f} degrees, speed changes by {v.max():.0f}")
        elif c not in NOT_FROM_IDLE and idle:
            e = np.where(phys, 0, turn(q[0], idle[2][0, jl]))
            if e.max() > 25:
                note.append(f"starts {e.max():.0f} degrees away from standing ({J[e.argmax()]})")
        # stretched bones
        for name in ("forearm", "hand", "shin", "foot"):
            for s in "LR":
                k = ID[name + s]
                d = np.linalg.norm(M[:, k, :3, 3] - M[:, inside[par[k]], :3, 3], axis=1)
                if np.ptp(d) > 0.004:
                    lv = "WARN"
                    note.append(f"{name}{s} changes length by {np.ptp(d) * 1000:.0f} mm")
        # feet
        low = np.zeros(len(t))
        slide = []
        if shoes:
            pts = [np.concatenate([m.bend(n, M[f], sole[n][:900]) for n in shoes]) for f in range(len(t))]
            low = np.array([p[:, 1].min() for p in pts])
            for f in range(1, len(t)):
                on = (pts[f][:, 1] < 0.012) & (pts[f - 1][:, 1] < 0.012)
                if on.any():
                    slide.append(np.median(np.linalg.norm((pts[f] - pts[f - 1])[on][:, [0, 2]], axis=1)) * 1000)
            if low.min() < -0.012:
                lv = "FAIL" if low.min() < -0.03 else "WARN"
                note.append(f"foot {-low.min() * 1000:.0f} mm under the floor at {t[low.argmin()]:.2f} s")
            if c not in AIR and low.max() > 0.02:
                lv = "WARN"
                note.append(f"both feet {low.max() * 1000:.0f} mm above the floor at {t[low.argmax()]:.2f} s")
            sl = np.percentile(slide, 95) if slide else 0
            if c not in GAITS | AIR and sl > 6:
                lv = "WARN"
                note.append(f"planted feet slide {sl:.0f} mm a picture")
        # a walk needs a nearly straight knee when the foot lands in front, else it looks like sneaking
        if c in GAITS:
            for s in "LR":
                a, b, f = (M[:, ID[n + s], :3, 3] for n in ("thigh", "shin", "foot"))
                u, w = b - a, f - b
                bent = np.degrees(np.arccos(np.clip((u * w).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(w, axis=1), -1, 1)))
                land = bent[f[:, 2].argmax()]
                if land > (32 if c == "Run" else 22):
                    lv = "WARN"
                    note.append(f"knee{s} still bent {land:.0f} degrees when the foot lands in front")
                    break
        # hands in the head
        deep = 0
        look = range(0, len(t), max(1, len(t) // 24))
        if head:
            hp = m.parts[head][0]
            some = np.arange(0, len(hp), max(1, len(hp) // 9000))
            F = m.parts[head][3]
            nr = np.zeros_like(hp)
            fn = np.cross(hp[F[:, 1]] - hp[F[:, 0]], hp[F[:, 2]] - hp[F[:, 0]])
            for i in range(3):
                np.add.at(nr, F[:, i], fn)
            nr /= np.linalg.norm(nr, axis=1, keepdims=True) + 1e-12
            hk = ID["head"]
            tree = getattr(m, "tree", None) or cKDTree(hp[some])
            m.tree = tree
            for f in look:
                back = np.linalg.inv(M[f, hk] @ m.IB[hk])
                for n in hands:
                    v = m.bend(n, M[f], palm[n])
                    v = v @ back[:3, :3].T + back[:3, 3]
                    d, i = tree.query(v, distance_upper_bound=0.03)
                    ok = np.isfinite(d)
                    if ok.any():
                        g = some[i[ok]]
                        into = -((v[ok] - hp[g]) * nr[g]).sum(1)
                        into = into[hp[g][:, 1] > rest[ID["neck"]][1] + 0.05]
                        if len(into) and into.max() * 1000 > deep:
                            deep, when = into.max() * 1000, t[f]
            if deep > 8 and not c.startswith("Cap"):
                lv = "FAIL" if deep > 20 else "WARN"
                note.append(f"hand {deep:.0f} mm inside the head at {when:.2f} s")
        for f in list(look)[::3]:
            for n, (e, L) in edges.items():
                v = m.bend(n, M[f], e[:, :2].ravel()).reshape(-1, 2, 3)
                r = np.percentile(np.linalg.norm(v[:, 0] - v[:, 1], axis=1) / L, 99.5)
                worst_stretch = max(worst_stretch, (r, n, f"{c} at {t[f]:.2f} s"))
        table.append((c, len(t) / FPS, low.min() * 1000, np.percentile(slide, 95) if slide else 0, snap.max() if len(snap) else 0, deep))
        say(lv, c, "; ".join(note) or "clean")
    say("ok" if worst_stretch[0] < 2.6 else "WARN", "skin", f"most pulled cloth or skin: {worst_stretch[0]:.1f} times its length ({worst_stretch[1]}, {worst_stretch[2]})")
    return out, table


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    a = sys.argv[1]
    path = a if a.endswith(".glb") else f"{ROOT}/characters/{a}/finished/my-character.glb"
    out, table = measure(path)
    if "--json" in sys.argv:
        print(json.dumps({"findings": out, "clips": table}))
    else:
        for lv, what, text in out:
            print(f"{lv:5}{what:11}{text}")
        print(f"\n{'clip':11}{'seconds':>8}{'lowest mm':>11}{'slide mm':>10}{'snap deg':>10}{'in head mm':>12}")
        for c, s, lo, sl, sn, dp in table:
            print(f"{c:11}{s:8.1f}{lo:11.0f}{sl:10.1f}{sn:10.0f}{dp:12.0f}")
        n = [x[0] for x in out]
        print(f"\n{n.count('FAIL')} fail, {n.count('WARN')} to look at, {n.count('ok')} ok")
    raise SystemExit(1 if any(x[0] == "FAIL" for x in out) else 0)


if __name__ == "__main__":
    main()
