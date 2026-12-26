# flat pictures for the shirt and the cap, cut from the drawings and snapped to a few clean colours
# settings: clothes.shirt_print and cap.icon in character.json; leave them out for plain cloth
from common import CFG, work, out, char
import cv2, numpy as np
from scipy import ndimage as nd

rgb = lambda c: np.array(c, float)[::-1]


def shirt():
    J = CFG['clothes'].get('shirt_print')
    base = rgb(CFG['colours']['shirt'])
    N = 1024
    T = np.full((N, N, 3), base)
    if J:
        i = cv2.imread(char(J['drawing']))
        x0, y0, x1, y1 = J['crop']
        k = cv2.resize(i[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC).astype(float)
        see = np.array([rgb(p['seen']) for p in J['palette']])
        use = np.array([base if p['use'] == 'shirt' else rgb(p['use']) for p in J['palette']])
        m = cv2.medianBlur(((k[..., None, :] - see) ** 2).sum(-1).argmin(-1).astype(np.uint8), 7)
        thin = [n for (n, p) in enumerate(J['palette']) if p.get('no_thin_lines')]
        # drops the false blue rims between white and black
        b = np.isin(m, thin)
        keep = np.where(b, cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_OPEN, np.ones((11, 11))) > 0, True)
        for v in thin[1:]:
            x = m == v
            keep &= ~x | (cv2.morphologyEx(x.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9))) > 0)
        m = m[tuple(nd.distance_transform_edt(~keep, return_distances=False, return_indices=True))]
        w, h = (int(v / J['square'] * N) for v in J['size'])
        im = cv2.resize(use[m].astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA)
        y, x = ((N - h) // 2, (N - w) // 2)
        T[y : y + h, x : x + w] = im
    cv2.imwrite(work('tee-print.png'), T.astype(np.uint8))


def cap():
    J = CFG['cap'].get('icon')
    N = 1024
    T = np.full((N, N, 3), rgb(CFG['colours']['cap']))
    if J:
        c = cv2.imread(char(J['drawing']))
        x0, y0, x1, y1 = J['crop']
        big = cv2.resize(c[y0:y1, x0:x1].astype(np.float32), None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
        M = cv2.GaussianBlur(cv2.medianBlur((big.min(2) > 140).astype(np.uint8) * 255, 9), (5, 5), 0) / 255.0
        h, w = M.shape
        y, x = ((N - h) // 2, (N - w) // 2)
        T[y : y + h, x : x + w] = T[y : y + h, x : x + w] * (1 - M[..., None]) + rgb((240, 243, 245)) * M[..., None]
    cv2.imwrite(work('cap-print.png'), T.astype(np.uint8))


shirt()
cap()
print('PRINTS done')
