# paint the head: straight-on drawings -> texture on the cleaned head. Settings: head.paint in character.json
import sys, json, time, cv2, numpy as np, numba as nb
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates as mc
from common import CFG, is_hair, work, char

G = dict(CFG['head']['paint'])
G['mesh'] = work('head-uv.npz')
G['out'] = work('head')
G['views'] = [dict(v, img=char(v['img'])) for v in G['views']]
T = G.get('tex', 4096)
d = np.load(G['mesh'])
V, N, F, UV, C = [d[k].astype('f8') if k != 'F' else d[k].astype('i8') for k in ('V', 'N', 'F', 'UV', 'C')]
C = C * 255 if C.max() <= 1.01 else C
H = np.ptp(V[:, 2])
S = 1100
sc = 1000 / max(H, np.ptp(V[:, 0]), np.ptp(V[:, 1]))
cx = (V[:, 0].min() + V[:, 0].max()) / 2
cy = (V[:, 1].min() + V[:, 1].max()) / 2
z1 = V[:, 2].max()


@nb.njit(fastmath=True, cache=True)
def tri(P, D, A, h, w, e):
    o = np.zeros((h, w, A.shape[2]), np.float32)
    Z = np.full((h, w), -1000000000.0)
    for t in range(len(P)):
        x0, y0, x1, y1, x2, y2 = (P[t, 0, 0], P[t, 0, 1], P[t, 1, 0], P[t, 1, 1], P[t, 2, 0], P[t, 2, 1])
        q = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(q) < 1e-09:
            continue
        for y in range(max(int(min(y0, y1, y2)) - 1, 0), min(int(max(y0, y1, y2)) + 2, h)):
            for x in range(max(int(min(x0, x1, x2)) - 1, 0), min(int(max(x0, x1, x2)) + 2, w)):
                u = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / q
                v = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / q
                k = 1 - u - v
                if u < -e or v < -e or k < -e:
                    continue
                z = k * D[t, 0] + u * D[t, 1] + v * D[t, 2]
                if z > Z[y, x]:
                    Z[y, x] = z
                    for c in range(A.shape[2]):
                        o[y, x, c] = k * A[t, 0, c] + u * A[t, 1, c] + v * A[t, 2, c]
    return (o, Z)


def proj(A, a):
    r = np.radians(a)
    X, Y = (A[..., 0] - cx, A[..., 1] - cy)
    return (
        np.stack([(X * np.cos(r) + Y * np.sin(r)) * sc + S / 2, (z1 - A[..., 2]) * sc + 50], -1),
        X * np.sin(r) - Y * np.cos(r),
    )


def ndir(A, a):
    r = np.radians(a)
    return A[..., 0] * np.sin(r) - A[..., 1] * np.cos(r)


def contour(m):
    c = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(
        'f8'
    )
    t = np.roll(c, -7, 0) - np.roll(c, 7, 0)
    n = np.stack([t[:, 1], -t[:, 0]], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-09
    k = np.clip((c + n * 4).astype(int), 0, [m.shape[1] - 1, m.shape[0] - 1])
    return (c, -n if m[k[:, 1], k[:, 0]].mean() > 0.5 else n)


# dark cloth/hair, skin, blue cloth as three soft channels
def classes(rgb):
    x = rgb.astype('f4')
    r, g, b = (x[..., 0], x[..., 1], x[..., 2])
    m = x.max(-1) + 1
    sk = np.clip((r - b) / m * 3 - 0.4, 0, 1)
    bl = np.clip((b - r) / m * 2.2 - 0.4, 0, 1)
    return np.stack([sk, bl, np.clip(1 - sk - bl, 0, 1)], -1)


# keeps curls at the edge of the front picture from pulling eyes and brows up or down. It moves the painted face a little,
# so read the eye, mouth and brow positions after switching it
CALM_FRONT = CFG['head']['paint'].get('calm_front', False)


def flow_feat(rgb):
    c = classes(rgb)
    if CFG['hair'].get('colours'):
        h = is_hair(rgb)
        c[..., 0] = np.where(h, 0.0, c[..., 0])
        c[..., 2] = np.where(h, 1.0, c[..., 2])
    return c


def smooth(P, D, sig, step=10):
    g = np.zeros((S // step + 1, S // step + 1, 2), 'f4')
    w = np.zeros(g.shape[:2], 'f4')
    i = (P / step).astype(int).clip(0, S // step)
    np.add.at(w, (i[:, 1], i[:, 0]), 1)
    np.add.at(g, (i[:, 1], i[:, 0]), D)
    s = sig / step
    b = cv2.GaussianBlur(w, (0, 0), s)[..., None] + 0.0001
    return cv2.resize(cv2.GaussianBlur(g, (0, 0), s) / b, (S, S), interpolation=cv2.INTER_LINEAR)


def align(im, a):
    P, D = proj(V[F], a)
    r, Z = tri(P, D, C[F], S, S, 0)
    M = Z > -100000000.0
    al = im[..., 3] > 128
    ys, xs = np.nonzero(al)
    ym, xm = np.nonzero(M)
    k = np.ptp(ys) / np.ptp(ym)
    A = np.array([[k, 0, (xs.min() + xs.max()) / 2 - k * (xm.min() + xm.max()) / 2], [0, k, ys.min() - k * ym.min()]])
    # canvas px -> image px
    gx, gy = np.meshgrid(np.arange(S, dtype='f4'), np.arange(S, dtype='f4'))
    mp = np.stack([A[0, 0] * gx + A[0, 2], A[1, 1] * gy + A[1, 2]], -1).astype('f4')
    W = lambda q, m: cv2.remap(q, m[..., 0], m[..., 1], cv2.INTER_LINEAR)
    J = W(im, mp)
    disp = np.zeros((S, S, 2), 'f4')
    edge_w = np.exp(-cv2.distanceTransform(M.astype(np.uint8), cv2.DIST_L2, 5) / 55.0)[..., None].astype('f4') if a == 0 and CALM_FRONT else 1.0
    c0, n0 = contour(M)
    e0 = None
    for s in ((70, 50, 35, 28, 24) if a == 0 and CALM_FRONT else (120, 90, 60, 45, 35, 28, 24)):
        id_ = np.stack([gx, gy], -1) + disp
        cur = W(J, id_)[..., 3] > 128
        ct, nt = contour(cur)
        q, i = cKDTree(np.hstack([ct, nt * 40])).query(np.hstack([c0, n0 * 40]))
        mv = ct[i] - c0
        ok = (q < 90) & ((n0 * nt[i]).sum(1) > 0.4)
        e = np.linalg.norm(mv[ok], axis=1).mean()
        e0 = e0 or e
        dd = smooth(c0[ok], mv[ok], s) * edge_w
        disp = disp + dd
    I = W(J, np.stack([gx, gy], -1) + disp)
    a1 = (flow_feat(r) * M[..., None] * 255).astype(np.uint8)
    a2 = (flow_feat(I[..., :3]) * (I[..., 3:] > 128) * 255).astype(np.uint8)
    df = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fl = np.mean(
        [
            df.calc(cv2.GaussianBlur(a1[..., c], (0, 0), 3), cv2.GaussianBlur(a2[..., c], (0, 0), 3), None)
            for c in range(3)
        ],
        0,
    )
    mg = np.linalg.norm(fl, axis=-1)
    fl = np.where((mg < 28)[..., None], fl, 0)
    fl = cv2.GaussianBlur(fl, (0, 0), G.get('flow_sigma', 9)) * (1 - edge_w if a == 0 and CALM_FRONT else 1.0)
    disp = disp + fl
    tot = np.stack([gx, gy], -1) + disp
    full = np.stack([A[0, 0] * tot[..., 0] + A[0, 2], A[1, 1] * tot[..., 1] + A[1, 2]], -1)
    print(f'  angle {a}: outline gap {e0:.1f} -> {e:.1f} px of 1000, flow {np.linalg.norm(fl, axis=-1)[M].mean():.1f}')
    return (full.astype('f4'), r, Z, M)


# texture space
uv = np.stack([UV[..., 0] * T - 0.5, (1 - UV[..., 1]) * T - 0.5], -1)
att, Zt = tri(uv, np.zeros((len(F), 3)), np.concatenate([V[F], N[F], C[F]], -1), T, T, 0.03)
cov = Zt > -100000000.0
pt = att[cov][:, :3].astype('f8')
nt = att[cov][:, 3:6].astype('f8')
nt /= np.linalg.norm(nt, axis=1, keepdims=True) + 1e-09
vc = att[cov][:, 6:9].astype('f8')


# 0 skin, 1 blue trousers, 2 dark cloth : from position, the generator's colours only decide right at the borders
def regions():
    z = V[:, 2] - V[:, 2].min()
    l0 = classes(C).argmax(-1)
    ax = np.abs(V[:, 0] - cx)
    tor = ax < 0.07 * H
    zb = np.arange(0.02, 0.9, 0.004) * H
    fr = lambda m, k: np.array(
        [
            np.mean(l0[m & (np.abs(z - q) < 0.006 * H)] == k) if (m & (np.abs(z - q) < 0.006 * H)).sum() > 3 else np.nan
            for q in zb
        ]
    )
    f1 = fr(tor | (z < 0.4 * H), 1)
    lo_ = zb[(zb < 0.25 * H) & (f1 > 0.5)][0]
    hem = zb[(zb > 0.35 * H) & (f1 > 0.5) & (zb < 0.62 * H)][-1]
    P = np.stack([np.abs(pt[:, 0] - cx), pt[:, 1], pt[:, 2] - V[:, 2].min()], 1)
    Q = np.stack([ax, V[:, 1], z], 1)
    a = Q[(ax > 0.15 * H) & (z > 0.55 * H)]
    m0 = a.mean(0)
    d_ = np.linalg.svd(a - m0, full_matrices=False)[2][0]
    d_ *= np.sign(d_[0])
    tQ = (Q - m0) @ d_
    rQ = np.linalg.norm(Q - m0 - tQ[:, None] * d_, axis=1)
    on = (rQ < 0.055 * H) & (ax > 0.1 * H) & (z > 0.5 * H)
    tb = np.arange(tQ[on].min(), tQ[on].max(), 0.004 * H)
    fs = np.array(
        [
            np.mean(l0[on & (np.abs(tQ - q) < 0.006 * H)] == 2) if (on & (np.abs(tQ - q) < 0.006 * H)).any() else 0
            for q in tb
        ]
    )
    ts = tb[fs > 0.5][-1]
    print('  trousers from %.3f to %.3f, sleeve ends at %.3f along the arm' % (lo_ / H, hem / H, ts / H))
    t = (P - m0) @ d_
    ra = np.linalg.norm(P - m0 - t[:, None] * d_, axis=1)
    arm = (
        ((ra < 0.062 * H) & (P[:, 0] > 0.118 * H) | (P[:, 0] > 0.165 * H)) & (P[:, 2] > 0.45 * H) & (P[:, 2] < 0.8 * H)
    )
    b = 0.007 * H
    L_ = lab0.copy()
    zc = P[:, 2]
    body_ = ~arm
    L_[body_ & (zc > hem + b) & (zc < G['neck'] * H)] = 2
    L_[body_ & (zc > lo_ + b) & (zc < hem - b)] = 1
    L_[body_ & (zc < lo_ - b)] = 0
    L_[arm & (t > ts + b)] = 0
    L_[arm & (t < ts - b)] = 2
    leg = (zc > lo_ - b) & (zc < hem + b) & body_
    ly = np.array(
        [
            np.mean(
                [
                    np.percentile(V[(np.abs(z - q) < 0.01 * H) & (ax > 0.03 * H) & (ax < 0.16 * H), 1], p_)
                    for p_ in (3, 97)
                ]
            )
            for q in zb
        ]
    )
    g = zb < hem
    yc = np.polyval(np.polyfit(zb[g & (zb > lo_)], ly[g & (zb > lo_)], 3), zc)
    out_ = np.abs(nt[:, 0]) > 0.35
    st = leg & out_ & (np.sign(nt[:, 0]) == np.sign(pt[:, 0] - cx)) & (L_ == 1)
    return (L_, np.where(st, np.clip((0.0048 * H - np.abs(pt[:, 1] - yc)) / (0.0007 * H), 0, 1), 0))


lab0 = classes(vc).argmax(-1)
stripe = None
if 'neck' in G:
    lab0, stripe = regions()
acc = np.zeros((len(pt), 3))
wt = np.zeros(len(pt))
L = []
chk = []
for v in G['views']:
    im = cv2.cvtColor(cv2.imread(v['img'], -1), cv2.COLOR_BGRA2RGBA)
    im = im[:, ::-1].copy() if v.get('mirror') else im
    a = v['angle']
    full, r, Z, M = align(im, a)
    p, dp = proj(pt, a)
    s = lambda A, o=1: mc(A, [p[:, 1], p[:, 0]], order=o, mode='nearest')
    m = np.stack([s(full[..., k]) for k in (0, 1)], 1)
    e = cv2.distanceTransform((im[..., 3] > 128).astype(np.uint8), cv2.DIST_L2, 5)
    g = lambda A, o=1: mc(A.astype('f4'), [m[:, 1], m[:, 0]], order=o, mode='nearest')
    w = (
        v.get('w', 1.0)
        * np.clip((ndir(nt, a) - 0.2) / 0.6, 0, 1) ** 2
        * (dp > s(np.where(M, Z, -9)) - 0.012 * H)
        * np.clip((g(e) - 2) / 5, 0, 1)
    )
    col = np.stack([g(im[..., k]) for k in range(3)], 1)
    vk = np.eye(3)[lab0] if stripe is not None else classes(vc)
    wh = (lab0 == 1) & (col.min(1) > 95) if stripe is not None else np.zeros(len(pt), bool)
    ck = classes(col)
    clash = np.abs(vk - ck).sum(1) / 2
    pr = G.get('print')
    inp = (
        (pt[:, 2] - V[:, 2].min() > pr[0] * H)
        & (pt[:, 2] - V[:, 2].min() < pr[1] * H)
        & (np.abs(pt[:, 0] - cx) < pr[2] * H)
        & (nt[:, 1] < -0.45)
        if pr
        else np.zeros(len(pt), bool)
    )
    face_ = pt[:, 2] - V[:, 2].min() > G.get('head_z', 0.85) * H
    core = G.get('core')
    face_ = (
        (np.abs(pt[:, 0] - cx) < core[0] * H)
        & (pt[:, 2] - V[:, 2].min() > core[1] * H)
        & (pt[:, 2] - V[:, 2].min() < core[2] * H)
        & (nt[:, 1] < 0)
        if core
        else face_
    )
    w = w * np.where(
        inp | face_ | (stripe is None) & (vk.argmax(1) == 1) & (col.min(1) > 105) & (np.ptp(col, axis=1) < 70),
        1,
        np.clip((0.55 - clash) / 0.2, 0, 1),
    )
    w = np.where(wh, 0, w)
    # the hand hides the hip in the side drawing
    if stripe is not None and abs(a) == 90:
        w = w * (1 - (lab0 == 1) * np.clip((pt[:, 2] - V[:, 2].min() - 0.375 * H) / (0.02 * H), 0, 1))
    # eyes and mouth come from the front only
    if v.get('no_face'):
        ax = np.abs(pt[:, 0] - cx) / H
        fz = (pt[:, 2] - V[:, 2].min()) / H
        zin = (
            np.clip((fz - G['face'][0]) / 0.1, 0, 1)
            * np.clip((G['face'][1] - fz) / 0.05, 0, 1)
            * np.clip((-0.0 - nt[:, 1]) / 0.35, 0, 1)
        )
        w = w * (1 - zin * (1 - np.clip((ax - G['face'][2]) / 0.1, 0, 1)))
    # a hand may only take skin, trousers only cloth
    L.append([w, col, v])
    I = cv2.remap(im, full[..., 0], full[..., 1], cv2.INTER_LINEAR)
    ov = I[..., :3].copy()
    ov[I[..., 3] < 128] = 90
    cc = np.zeros((S, S), np.uint8)
    cv2.drawContours(cc, cv2.findContours(M.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, 1, 2)
    ov[cc > 0] = (0, 255, 0)
    chk += [r.clip(0, 255).astype(np.uint8), ov]
print('views done', round(time.process_time()))
cv2.imwrite(G['out'] + '-align.jpg', cv2.resize(np.hstack(chk)[..., ::-1], None, fx=0.5, fy=0.5))
for w, col, v in L:
    acc += col * w[:, None]
    wt += w
ok = wt > 0.012
col = acc / np.maximum(wt, 1e-06)[:, None]
print('texels painted from views', (ok.mean() * 100).round(1), '%')
cl = lambda c: classes(c).argmax(-1)
lab = lab0
miss = np.where(~ok)[0]
for k in range(3):
    a_ = np.where(ok & (lab == k) & (cl(col) == k))[0]
    b_ = miss[lab[miss] == k]
    if len(a_) > 50 and len(b_):
        a_ = a_[:: max(len(a_) // 120000, 1)]
        g_ = H / 900
        key = np.round((pt[b_] - V.min(0)) / g_).astype(np.int64) @ np.array([1, 4001, 16008001])
        u, ix, iv = np.unique(key, return_index=True, return_inverse=True)
        dd, j = cKDTree(pt[a_]).query(pt[b_][ix], k=12, workers=4)
        q = 1 / (dd + 0.0001) ** 2
        col[b_] = ((col[a_][j] * q[..., None]).sum(1) / q.sum(1)[:, None])[iv.ravel()]
    else:
        if len(b_):
            col[b_] = vc[b_]
if G.get('skin'):
    sk = classes(col)[:, 0] * (lab == 0)
    m0 = np.median(col[(sk > 0.8) & ok], 0)
    print('skin', m0.round(), '->', G['skin'])
    col = col * (1 - sk[:, None]) + col * (np.array(G['skin']) / m0) * sk[:, None]
if stripe is not None:
    col = col * (1 - stripe[:, None]) + np.array([236, 238, 242]) * stripe[:, None]
tex = np.zeros((T, T, 3), 'f4')
tex[cov] = col
m = cov.copy()
for _ in range(10):
    b = cv2.blur(tex * m[..., None], (3, 3))
    n = cv2.blur(m.astype('f4'), (3, 3))
    g = ~m & (n > 0)
    tex[g] = b[g] / n[g][:, None]
    m |= g
cv2.imwrite(G['out'] + '-color.png', tex[..., ::-1].clip(0, 255).astype(np.uint8))
np.savez_compressed(G['out'] + '-texel.npz', cov=np.packbits(cov), ok=np.packbits(ok))
R = []
for a in (0, -45, -90, 180, 90, 45):
    P, D = proj(V[F], a)
    o, Z = tri(P, D, np.concatenate([uv, N[F]], -1), S, S, 0)
    M = Z > -100000000.0
    c = cv2.remap(tex, o[..., 0], o[..., 1], cv2.INTER_LINEAR)
    sh = (0.72 + 0.33 * np.clip(ndir(o[..., 2:5], a) * 0.7 + o[..., 4] * 0.35, 0, 1))[..., None]
    im = np.where(M[..., None], c * sh, 105)
    w = int(0.56 * S)
    R.append(im[:, (S - w) // 2 : (S + w) // 2].clip(0, 255).astype(np.uint8))
cv2.imwrite(G['out'] + '-view.jpg', np.hstack(R)[..., ::-1])
