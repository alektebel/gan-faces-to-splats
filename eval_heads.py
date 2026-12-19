"""Is each splat a plausible head shape, or a mask / flat sheet?  Usage: eval_heads.py <folder of .ply> [...]
Works on the Gaussian centres (opacity > 0.3) of the head region only: from the top of the object down 1.35 head
widths, so shoulders in a bust do not count.  Metrics:
  depth/width  front-to-back extent over side-to-side extent. A real head is about 1.0-1.4.
  sphericity   of the convex hull: 1 = ball, 0 = flat sheet.
  coverage     seen from the vertical axis, fraction of the 360 degrees around that has surface, averaged over
               horizontal slices. Closed head ~1, mask ~0.5, sheet lower.
Thresholds for the verdict are hand-picked, not calibrated against real head scans."""
import glob, os, sys, numpy as np
from plyfile import PlyData
from scipy.spatial import ConvexHull

def ext(a): return np.ptp(np.percentile(a, [2, 98]))

def evaluate(path):
    v = PlyData.read(path)['vertex']
    keep = 1 / (1 + np.exp(-v['opacity'])) > 0.3
    depth, up, side = v['x'][keep], -v['y'][keep], v['z'][keep]      # PLY: face looks along x, up is -y
    top = np.percentile(up, 99.5)
    width = ext(side[up > top - 0.4 * (top - np.percentile(up, 0.5))])
    head = up > top - 1.35 * width
    depth, up, side = depth[head], up[head], side[head]
    pts = np.stack([depth, side, up], 1)
    hull = ConvexHull(pts[np.random.RandomState(0).choice(len(pts), min(len(pts), 30000), replace=False)])
    sphericity = np.pi ** (1 / 3) * (6 * hull.volume) ** (2 / 3) / hull.area
    cx, cy = np.mean(np.percentile(depth, [2, 98])), np.mean(np.percentile(side, [2, 98]))
    lo, hi = np.percentile(up, [20, 80]); cover = []
    for a, b in zip(np.linspace(lo, hi, 13)[:-1], np.linspace(lo, hi, 13)[1:]):
        s = (up >= a) & (up < b)
        ang = np.degrees(np.arctan2(side[s] - cy, depth[s] - cx)) % 360
        cover.append((np.bincount((ang // 10).astype(int), minlength=36)[:36] >= 5).mean())
    ratio, cover = ext(depth) / ext(side), float(np.mean(cover))
    verdict = 'head' if cover > 0.85 and ratio > 0.8 else 'flat' if ratio < 0.12 else 'mask'
    return ratio, sphericity, cover, verdict

for folder in sys.argv[1:]:
    print(f'\n{folder}\n{"name":<12}{"depth/width":>12}{"sphericity":>12}{"coverage":>10}  verdict')
    rows = [(os.path.basename(p)[:-4], *evaluate(p)) for p in sorted(glob.glob(os.path.join(folder, '*.ply')))]
    for n, r, s, c, verdict in rows: print(f'{n:<12}{r:>12.2f}{s:>12.2f}{c:>10.2f}  {verdict}')
    print(f'{"heads":<12}{sum(r[4] == "head" for r in rows)} of {len(rows)}')
