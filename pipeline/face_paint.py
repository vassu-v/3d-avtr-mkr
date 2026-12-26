# take the painted lashes, stray lines and hair crumbs off the head picture, so real lids can move there -> work/head-face.png, lid.png, eye.png
from common import CFG, is_hair, work, out, char
import cv2, numpy as np
from face_marks import *

i = cv2.imread(work('face-front.png'))
H = i.shape[0]
ring = np.zeros((H, H), np.uint8)
ins = np.zeros((H, H), np.uint8)
for e in EYE.values():
    p = smooth_loop(e) + OFF
    cv2.fillPoly(ins, [np.round(p).astype(np.int32)], 255)
o = cv2.dilate(ins, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
hsv = cv2.cvtColor(i, cv2.COLOR_BGR2HSV)
# the lash tail at the outer corner and inner corner
for s, e in EYE.items():
    q = np.array(e[0] if s == 'R' else e[8]) + OFF
    cv2.ellipse(o, tuple((int(v) for v in q + np.array([-16 if s == 'R' else 16, -6]))), (30, 32), 0, 0, 360, 255, -1)
    q_in = np.array(e[8] if s == 'R' else e[0]) + OFF
    cv2.ellipse(o, tuple((int(v) for v in q_in + np.array([6 if s == 'R' else -6, 0]))), (18, 20), 0, 0, 360, 255, -1)
for a_, b_ in F.get('erase_lines', []):
    cv2.line(o, tuple((int(v) for v in np.array(a_) + OFF)), tuple((int(v) for v in np.array(b_) + OFF)), 255, 9)
m = (o > 0).astype(np.uint8)
# skin-coloured crumbs inside and along the hair
f = cv2.inpaint(i, m * 255, 9, cv2.INPAINT_TELEA)
f = np.where(m[..., None] > 0, cv2.GaussianBlur(f, (0, 0), 4), f)
dq = np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 5) / 26, 0, 1)[..., None]
f = f * (1 - dq) + cv2.GaussianBlur(f.astype(np.float32), (0, 0), 15) * dq
dk = (is_hair(i[..., ::-1]) if CFG['hair'].get('colours') else i.max(2) < 92).astype(np.uint8)
bgd = (np.abs(i.astype(int) - i[2, 2].astype(int)).max(2) < 6).astype(np.uint8)
yy, xx = np.mgrid[0:H, 0:H]
face = ((xx > 330) & (xx < 1160) & (yy > 415 + DOWN)).astype(np.uint8)
dk[(face > 0) & (xx > 385) & (xx < 1125)] = 0
sk = ((dk == 0) & (bgd == 0)).astype(np.uint8)
op = cv2.morphologyEx(sk, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
near = cv2.dilate(dk, np.ones((25, 25)))
cr = ((sk == 1) & (op == 0) & (near > 0) & (yy < 760 + DOWN) & ~((face > 0) & (xx > 385) & (xx < 1125))).astype(np.uint8)
nc, lb, stt, _ = cv2.connectedComponentsWithStats(op)
for c_ in range(1, nc):
    if stt[c_, 4] < 2600:
        cr[(lb == c_) & (near > 0) & (yy < 760 + DOWN)] = 1
cr = cv2.dilate(cr, np.ones((3, 3))) * (1 - bgd)
src = i.copy()
wm = ((cr > 0) | (dk == 0) & (cv2.dilate(cr, np.ones((15, 15))) > 0)).astype(np.uint8)
hf = cv2.inpaint(i, wm * 255, 7, cv2.INPAINT_TELEA)
hf = np.where(~is_hair(hf[..., ::-1])[..., None] if CFG['hair'].get('colours') else hf.max(2, keepdims=True) > 95, np.array(CFG['hair'].get('colours', [[36, 36, 40]])[0][::-1]), hf)
f = np.where(cr[..., None] > 0, hf, f)
m = np.maximum(m, cr)
print('hair crumbs', int(cr.sum()))
al = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.5)
al = np.maximum(al, m)[..., None]
rng = np.random.default_rng(1)
gr = cv2.GaussianBlur(rng.normal(0, 1, (H, H)).astype(np.float32), (0, 0), 1.6)
f = np.clip(f + gr[..., None] * 3.5 * (m[..., None] > 0), 0, 255)
front = i * (1 - al) + f * al
cv2.imwrite(work('check-clean-eyes.jpg'), front[480 + DOWN : 720 + DOWN, 400:1100])
cv2.imwrite(work('lid.png'), front[LID_Y0 : LID_Y0 + 320, 350:1150])
T = cv2.imread(work('head-color.png')).astype(np.float32)
S = T.shape[0]
h = np.load(work('face-head.npz'))
V, F = (h['V'], h['F'])
UV = np.load(work('head-uv.npz'))['UV'].reshape(len(F), 3, 2)
P = V[F]
n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
px = np.stack([P[..., 0] / PX + 750, 750 - (P[..., 2] - CZ) / PX], -1)
D = cv2.dilate((al[..., 0] > 0.02).astype(np.uint8), np.ones((9, 9)))
c = px.mean(1)
ok = (c > 1).all(1) & (c < H - 2).all(1)
sel = np.where(ok & (n[:, 1] < 0) & (P[..., 1].max(1) < -0.03))[0]
sel = sel[D[c[sel, 1].astype(int), c[sel, 0].astype(int)] > 0]
print('triangles', len(sel))
uvp = np.stack([UV[..., 0] * S - 0.5, (1 - UV[..., 1]) * S - 0.5], -1)
done = np.zeros((S, S), bool)
for k in sel:
    a = uvp[k]
    x0, y0 = np.floor(a.min(0) - 1.5).astype(int).clip(0)
    x1, y1 = np.ceil(a.max(0) + 1.5).astype(int).clip(0, S - 1)
    X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    M = np.linalg.pinv(np.vstack([a.T, np.ones(3)]))
    b = M @ np.stack([X.ravel(), Y.ravel(), np.ones(X.size)])
    g = (b > -0.35).all(0)
    if not g.any():  # a triangle so thin that it holds no pixel
        continue
    q = b.T[g] @ px[k]
    Xg, Yg = (X.ravel()[g], Y.ravel()[g])
    col = cv2.remap(
        front.astype(np.float32), q[:, 0].astype(np.float32)[None], q[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR
    )[0]
    w = cv2.remap(
        al[..., 0].astype(np.float32),
        q[:, 0].astype(np.float32)[None],
        q[:, 1].astype(np.float32)[None],
        cv2.INTER_LINEAR,
    )[0][:, None]
    T[Yg, Xg] = T[Yg, Xg] * (1 - w) + col * w
cv2.imwrite(work('head-face.png'), T.clip(0, 255).astype(np.uint8))
rgb_iris = np.array(CFG['colours']['iris'][::-1], float)
# iris picture: disc for the front of the eyeball (u,v = -1..1 across the front)
N = 1024
y, x = np.mgrid[0:N, 0:N] / (N - 1) * 2 - 1
r = np.hypot(x, y)
an = np.arctan2(y, x)
st = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
W = np.array([226, 232, 238.0])
im = np.ones((N, N, 3)) * W * (1 - 0.1 * st(0.55, 1.0, r))[..., None]
ri = 0.5
f = 0.5 + 0.5 * np.sin(an * 37 + 2.2 * np.sin(an * 9))
f = cv2.GaussianBlur(f.astype(np.float32), (0, 0), 2)
ir = (
    rgb_iris
    * (1 + 0.55 * np.clip(y / ri, -0.6, 1)[..., None] * 1.0 + 0.22 * (f[..., None] - 0.5))
    * (1.1 - 0.35 * st(0.75, 1, r / ri))[..., None]
)
k = 1 - st(ri - 0.012, ri + 0.012, r)
im = im * (1 - k[..., None]) + ir.clip(8, 255) * k[..., None]
rk = st(ri * 0.84, ri * 0.93, r) * (1 - st(ri - 0.006, ri + 0.022, r))
im = im * (1 - 0.85 * rk[..., None]) + np.array([14, 18, 26.0]) * 0.85 * rk[..., None]
pu = 1 - st(0.235, 0.255, r)
im = im * (1 - pu[..., None]) + np.array([10, 9, 10.0]) * pu[..., None]
hi = 1 - st(0.068, 0.088, np.hypot((x - 0.15) * 1.05, y + 0.2))
im = im * (1 - hi[..., None]) + np.array([250, 250, 250.0]) * hi[..., None]
cv2.imwrite(work('eye.png'), im.clip(0, 255).astype(np.uint8))
