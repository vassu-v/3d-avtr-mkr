# light viewer (no Blender): python look.py out.png size mode file... ; mode clay|col ; 5 turntable views each
import sys, json, struct, numpy as np, cv2, numba as nb


def load(f):
    b = open(f, 'rb').read()
    n = struct.unpack('<I', b[12:16])[0]
    j = json.loads(b[20 : 20 + n])
    B = b[28 + n :]

    def acc(i):
        a = j['accessors'][i]
        v = j['bufferViews'][a['bufferView']]
        o = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        t = {5126: 'f4', 5125: 'u4', 5121: 'u1', 5123: 'u2'}[a['componentType']]
        k = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4}[a['type']]
        return np.frombuffer(B, t, a['count'] * k, o).reshape(-1, k)

    p = j['meshes'][0]['primitives'][0]
    return (
        acc(p['attributes']['POSITION']).astype('f8'),
        acc(p['indices']).reshape(-1, 3).astype('i8'),
        acc(p['attributes']['COLOR_0'])[:, :3].astype('f8'),
    )


@nb.njit(fastmath=True, cache=True)
def ras(P, F, N, C, S, out, Z, clay):
    for t in range(len(F)):
        a, b, c = F[t]
        x0, y0 = (P[a, 0], P[a, 1])
        x1, y1 = (P[b, 0], P[b, 1])
        x2, y2 = (P[c, 0], P[c, 1])
        d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(d) < 1e-09:
            continue
        for y in range(max(int(np.floor(min(y0, y1, y2))), 0), min(int(np.ceil(max(y0, y1, y2))) + 1, S)):
            for x in range(max(int(np.floor(min(x0, x1, x2))), 0), min(int(np.ceil(max(x0, x1, x2))) + 1, S)):
                u = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / d
                v = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / d
                if u < -1e-06 or v < -1e-06 or u + v > 1 + 1e-06:
                    continue
                w = 1 - u - v
                z = w * P[a, 2] + u * P[b, 2] + v * P[c, 2]
                if z > Z[y, x]:
                    Z[y, x] = z
                    n0 = w * N[a, 0] + u * N[b, 0] + v * N[c, 0]
                    n1 = w * N[a, 1] + u * N[b, 1] + v * N[c, 1]
                    n2 = w * N[a, 2] + u * N[b, 2] + v * N[c, 2]
                    l = (
                        0.22
                        + 0.62 * max(0.0, -0.55 * n0 + 0.5 * n1 + 0.67 * n2)
                        + 0.2 * max(0.0, 0.8 * n0 + 0.1 * n1 + 0.5 * n2)
                    )
                    for k in range(3):
                        out[y, x, k] = (
                            205 * l if clay else (w * C[a, k] + u * C[b, k] + v * C[c, k]) * (0.55 + 0.55 * l)
                        )


def views(f, S, clay, angs=(0, 45, 90, 180, 270)):
    V, F, C = load(f)
    c = (V.max(0) + V.min(0)) / 2
    V = V - c
    s = 0.94 * S / max(np.ptp(V[:, 2]), np.hypot(np.ptp(V[:, 0]), np.ptp(V[:, 1])) * 0.8)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        for q in range(3):
            N[:, q] += np.bincount(F[:, k], n[:, q], len(V))
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    R = []
    for a in angs:
        r = np.radians(a)
        ca, sa = (np.cos(r), np.sin(r))
        f_ = lambda A: np.stack([A[:, 0] * ca + A[:, 1] * sa, A[:, 2], A[:, 0] * sa - A[:, 1] * ca], 1)
        p = f_(V)
        m = f_(N)
        P = np.stack([p[:, 0] * s + S / 2, S / 2 - p[:, 1] * s, p[:, 2]], 1)
        o = np.full((S, S, 3), 60.0)
        ras(P, F, m, C, S, o, np.full((S, S), -1000000000.0), clay)
        R.append(o.clip(0, 255).astype(np.uint8))
    return np.hstack(R)


if __name__ == '__main__':
    out, S, mode = (sys.argv[1], int(sys.argv[2]), sys.argv[3])
    rows = []
    for f in sys.argv[4:]:
        r = views(f, S, mode == 'clay')[..., ::-1].copy()
        cv2.putText(r, f.split('/')[-1], (8, 22), 0, 0.6, (0, 255, 255), 2)
        rows.append(r)
    cv2.imwrite(out, np.vstack(rows))
