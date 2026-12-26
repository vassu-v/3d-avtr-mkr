# open generator surface -> one watertight body. solid.solid(V,F,C,voxel,close) ; V in metres
import numpy as np, look
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


def samples(V, F, h):
    a, b, c = (V[F[:, 0]], V[F[:, 1]], V[F[:, 2]])
    L = np.maximum(
        np.linalg.norm(b - a, axis=1), np.maximum(np.linalg.norm(c - a, axis=1), np.linalg.norm(c - b, axis=1))
    )
    out = [V]
    for n in range(1, 12):
        m = np.ceil(L / (h * 0.7)).clip(1, 11) == n if n > 1 else np.ones(len(F), bool)
        if not m.any():
            continue
        for i in range(n + 1):
            for j in range(n + 1 - i):
                (
                    out.append(a[m] * (1 - (i + j) / n) + b[m] * (i / n) + c[m] * (j / n))
                    if n > 1
                    else out.append((a + b + c) / 3) if i == j == 0 else None
                )
    return np.vstack(out)


def solid(V, F, C, h=0.003, close=4, smooth=1.1, snap=True, thin=False, hair=None):
    pad = close + 6
    lo = V.min(0) - pad * h
    P = samples(V, F, h)
    shp = np.ceil((V.max(0) - lo) / h).astype(int) + pad + 1
    g = np.zeros(shp, bool)
    g[tuple(((P - lo) / h + 0.5).astype(int).T)] = 1
    # inside = walls in at least 5 of 6 directions, so small holes cannot leak
    w = nd.binary_dilation(g, iterations=1)
    cnt = np.zeros(shp, np.int8)
    for ax in range(3):
        cnt += np.maximum.accumulate(w, ax)
        cnt += np.flip(np.maximum.accumulate(np.flip(w, ax), ax), ax)
    # air reached without squeezing through small holes
    free = nd.distance_transform_edt(~g) > close
    lab, _ = nd.label(free)
    out = lab == lab[0, 0, 0]
    st = nd.generate_binary_structure(3, 1)
    st2 = nd.generate_binary_structure(3, 2)
    room = ~g & (cnt < 6)
    # then let it back into real gaps, up to the surface
    for k in range(int(close * 1.6) + 2):
        out = nd.binary_dilation(out, st2 if k % 2 else st) & room | out
    body = ~out
    body = (
        nd.binary_opening(body, iterations=1) | nd.binary_dilation(g & body, iterations=0 or 1) & body if thin else body
    )
    print('  filled', (body.sum() * h**3 * 1000).round(1), 'litres')
    lab, n = nd.label(body)
    k = np.bincount(lab.ravel())[1:]
    body = lab == 1 + k.argmax()
    print('  parts', n, 'kept', (k.max() / k.sum() * 100).round(1), '%')
    # close slots between locks, only in the hair above the brows
    if hair:
        k = int((hair - lo[2]) / h)
        e = nd.distance_transform_edt(~body[:, :, k:]) <= 5
        up = nd.distance_transform_edt(e) > 5
        body[:, :, k:] |= up
    s = nd.gaussian_filter(nd.distance_transform_edt(body) - nd.distance_transform_edt(~body), smooth)
    v, f, _, _ = marching_cubes(s, 0.0)
    v = v * h + lo
    f = f[:, ::-1]
    P = P[
        np.unique(np.floor(P / (h * 0.5)).astype(np.int64) @ np.array([1, 4000003, 16000057003]), return_index=True)[1]
    ]
    t = cKDTree(P)
    # pull onto the original surface where it is close by
    if snap:
        N = nrm(v, f)
        d, i = t.query(v, workers=4)
        off = ((P[i] - v) * N).sum(1)
        off = np.where((d < 2.2 * h) & (np.abs(off) > 0.35 * d), off, 0)
        v = v + N * lap(off, f, len(v), 3)[:, None]
        q = v.copy()
        q = lap(q, f, len(v), 3)
        q = q + (v - lap(q, f, len(v), 2)) * 0.45
        v = q
    i = cKDTree(V).query(v, k=4, workers=4)[1]
    vol = np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()
    f = f if vol > 0 else f[:, ::-1]
    return (v, f.astype('i8'), C[i].mean(1))


def nrm(A, F):
    n = np.cross(A[F[:, 1]] - A[F[:, 0]], A[F[:, 2]] - A[F[:, 0]])
    N = np.stack([sum((np.bincount(F[:, k], n[:, j], len(A)) for k in range(3))) for j in range(3)], 1)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def lap(x, F, n, it):
    from scipy.sparse import coo_matrix, diags

    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
    A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(it):
        x = 0.5 * x + 0.5 * (A @ x)
    return x
