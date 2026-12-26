# split a 4-view drawing into square cutouts at one common scale: cutouts.py <head|tee|hoodie|cap>
# reads drawings/<part>.png, writes cutouts/<part>-<front|side|back|threequarter>.png
from common import CFG, work, out, char
import sys, os, cv2, numpy as np
from PIL import Image
from rembg import remove, new_session

pre = sys.argv[1]
f = char(f'drawings/{pre}.png')
os.makedirs(char('cutouts'), exist_ok=True)
im = Image.open(f).convert('RGB')
a = np.array(im).astype('f4')
bg = np.median(a[:12].reshape(-1, 3), 0)
d = np.abs(a - bg).max(2)
ses = new_session('isnet-general-use')
big = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
m = (d > 26).astype(np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5)))
n, l, st, _ = cv2.connectedComponentsWithStats(m)
k = sorted(sorted(range(1, n), key=lambda i: -st[i, 4])[:4], key=lambda i: st[i, 0])
print([st[i].tolist() for i in k])
H = max((st[i, 3] for i in k))
W = max((st[i, 2] for i in k))
S = int(max(H, W) * 1.08)
y0 = min((st[i, 1] for i in k))
T = []
for i, v in zip(k, ('front', 'side', 'back', 'threequarter')):
    x, y, w, h, _ = st[i]
    cx = x + w / 2
    box = (int(cx - S / 2), int(y0 - (S - H) / 2))
    cr = Image.new('RGB', (S, S), tuple((int(q) for q in bg)))
    cr.paste(
        Image.fromarray(np.where((l == i)[..., None] | (l == 0)[..., None], a, bg).astype(np.uint8)), (-box[0], -box[1])
    )
    c = cr.resize((1024, 1024), Image.LANCZOS)
    r = np.array(remove(c, session=ses, only_mask=True)).astype('f4')
    q = np.array(c).astype('f4')
    dd = np.abs(q - bg).max(2)
    al = np.maximum(r, np.clip((dd - 14) * 14, 0, 255))
    core = (al > 128).astype(np.uint8)
    nn, ll, ss, _ = cv2.connectedComponentsWithStats(core)
    al *= cv2.dilate((ll == 1 + ss[1:, 4].argmax()).astype(np.uint8), np.ones((5, 5)))
    cl = (
        cv2.morphologyEx(
            (al > 128).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        )
        if pre in ('tee', 'hoodie')
        else None
    )
    if cl is not None:
        yy = np.arange(1024)[:, None]
        fill = ((cl > 0) & (al <= 128) & (yy > 1024 * 0.52) & (yy < 1024 * 0.93)).astype(np.uint8)
        nf, lf, sf, _ = cv2.connectedComponentsWithStats(fill)
        for j in range(1, nf):  # a light stripe is filled again; the gap between the legs is pure background and stays open
            if dd[lf == j].mean() > 6:
                al[lf == j] = 255
    inv = (al < 200).astype(np.uint8)
    nn, ll, ss, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for j in range(1, nn):
        if ss[j, 4] < 900:
            al[ll == j] = 255
    o = np.dstack([q, al]).clip(0, 255).astype(np.uint8)
    Image.fromarray(o).save(char(f'cutouts/{pre}-{v}.png'))
    T.append(Image.fromarray(o).resize((480, 480)))
s = Image.new('RGB', (1920, 480), (60, 170, 80))
[s.paste(t, (j * 480, 0), t) for (j, t) in enumerate(T)]
s.save(work(f'check-cutouts-{pre}.png'))
