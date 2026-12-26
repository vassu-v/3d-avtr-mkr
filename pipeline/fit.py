# put the raw head, T-shirt body and hoodie body at one scale on the centre line; the detailed head is fitted on the body's own head
from common import CFG, work, out, char
import sys, os, numpy as np, cv2, look
from solid import solid, nrm
from scipy.spatial import cKDTree

H = CFG['height']
hd, te, ho = (CFG['shapes'][k] for k in ('head', 'tee', 'hoodie'))
rng = np.random.default_rng(0)


def load(n, h=None):
    V, F, C = look.load(char(f'shapes/{n}.glb'))
    V = V - [(V[:, 0].min() + V[:, 0].max()) / 2, 0, V[:, 2].min()]
    return (V * (h / V[:, 2].max()) if h else V, F, C)


def save(n, v, f, c):
    np.savez_compressed(work(n + '.npz'), V=v.astype('f4'), F=f.astype('i4'), C=c.astype('f4'))
    print(n, 'verts', len(v), 'size', np.ptp(v, 0).round(3))


T = load(te, H)
O = load(ho, H)
T[0][:, 1] -= np.median(T[0][:, 1])
O[0][:, 1] -= np.median(O[0][:, 1])


# hoodie body onto tee body: same legs, so align by the trousers
# returns s,R,t taking A onto Bp ; upright rotation only slightly free
def icp(A, Bp, it, scale=True, keep=0.8):
    s, R, t = (1.0, np.eye(3), np.zeros(3))
    k = cKDTree(Bp)
    for i in range(it):
        P = s * A @ R.T + t
        d, j = k.query(P)
        m = d <= np.quantile(d, keep)
        a, b = (A[m], Bp[j[m]])
        ma, mb = (a.mean(0), b.mean(0))
        U, S, Vt = np.linalg.svd((b - mb).T @ (a - ma))
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = U @ D @ Vt
        s = (S * np.diag(D)).sum() / ((a - ma) ** 2).sum() if scale else 1.0
        t = mb - s * R @ ma
    return (s, R, t, d[m].mean())


pick = lambda A, n: A[rng.choice(len(A), min(n, len(A)), False)]
leg = lambda V: V[(V[:, 2] < 0.5 * H) & (V[:, 2] > 0.05 * H)]
s, R, t, e = icp(pick(leg(O[0]), 6000), pick(leg(T[0]), 30000), 40)
print('hoodie fit scale', round(s, 4), 'gap mm', (e * 1000).round(1))
O = (s * O[0] @ R.T + t, O[1], O[2])
# head: start from height of chin-to-top, then ICP on the body's head
Hd = load(hd)
hb = T[0][T[0][:, 2] > 0.8 * H]
V = Hd[0]
top = V[:, 2].max()
a = V[V[:, 2] > 0.42 * top]
s0 = np.ptp(hb[:, 0]) / np.ptp(a[:, 0])
V = V * s0
V = V + [hb[:, 0].mean() - V[V[:, 2] > 0.42 * V[:, 2].max()][:, 0].mean(), 0, T[0][:, 2].max() - V[:, 2].max()]
up = V[:, 2] > 0.815 * H
V[:, 1] += (hb[:, 1].min() + hb[:, 1].max()) / 2 - (V[up][:, 1].min() + V[up][:, 1].max()) / 2
# no roll, no turn
s, R, t, e = icp(pick(V[V[:, 2] > 0.8 * H], 9000), pick(T[0][T[0][:, 2] > 0.78 * H], 40000), 60, keep=0.85)
print(
    'head fit scale',
    round(s, 4),
    'tilt deg',
    np.degrees(np.arccos((np.trace(R) - 1) / 2)).round(1),
    'gap mm',
    (e * 1000).round(1),
)
p_ = np.arctan2(R[2, 1], R[2, 2])
q_ = V.copy()
Rp = np.array([[1, 0, 0], [0, np.cos(p_), -np.sin(p_)], [0, np.sin(p_), np.cos(p_)]])
print('keep only nod', np.degrees(p_).round(1))
m0 = q_[q_[:, 2] > 0.8 * H].mean(0)
t = s * R @ m0 + t - s * Rp @ m0
V = s * q_ @ Rp.T + t
head = (V, Hd[1], Hd[2])
tv = T[0]
b = tv[(tv[:, 2] > 0.52 * H) & (tv[:, 2] < 0.56 * H) & (np.abs(tv[:, 0]) < 0.2)]
xt = (np.percentile(b[:, 0], 1) + np.percentile(b[:, 0], 99)) / 2
hv = head[0]
fz = hv[:, 2].max()
nose = hv[(hv[:, 2] < fz - 0.19) & (hv[:, 2] > fz - 0.26)]
xn = nose[nose[:, 1].argsort()[:200], 0].mean()
print('torso centre', xt.round(4), 'nose', xn.round(4))
# everything on the centre line
T[0][:, 0] -= xt
O[0][:, 0] -= xt
head[0][:, 0] -= xn
save('raw-head', *head)
save('raw-tee', *T)
save('raw-hoodie', *O)
