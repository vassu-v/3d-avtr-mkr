# open generator surface -> one watertight body: mk_solid.py <head|tee|hoodie> <voxel size> <closing>
from common import CFG, work, out, char
import sys, time, numpy as np
from solid import solid

n, h = (sys.argv[1], float(sys.argv[2]))
t = time.time()
d = np.load(work(f'raw-{n}.npz'))
V, F, C = (d['V'].astype('f8'), d['F'].astype('i8'), d['C'].astype('f8'))
v, f, c = solid(V, F, C, h=h, close=int(sys.argv[3]), smooth=1.0, hair=V[:, 2].max() - 0.062 if n == 'head' else None)
np.savez_compressed(work(f'{n}.npz'), V=v.astype('f4'), F=f.astype('i4'), C=c.astype('f4'))
print(n, 'verts', len(v), 'size', np.ptp(v, 0).round(3), round(time.time() - t), 's')
