"""Rough turntable preview of Idol splats (z-buffered points, not a real Gaussian rasteriser).
Usage: preview.py  -> previews/<name>.jpg : input image + 8 views around the vertical axis."""
import glob, os, numpy as np
from plyfile import PlyData
from PIL import Image
S, VIEWS = 384, 8
os.makedirs('previews', exist_ok=True)
def render(xyz, rgb, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    x = c * xyz[:, 0] + s * xyz[:, 2]; depth = -s * xyz[:, 0] + c * xyz[:, 2]; y = xyz[:, 1]
    order = np.argsort(-depth)                      # far first, so near points overwrite
    u = ((x[order] + 0.6) / 1.2 * S).astype(int); v = ((y[order] + 0.6) / 1.2 * S).astype(int)
    img = np.full((S + 2, S + 2, 3), 255, np.uint8); col = rgb[order]
    ok = (u >= 0) & (u < S) & (v >= 0) & (v < S)
    for du in (0, 1):
        for dv in (0, 1):
            img[v[ok] + dv, u[ok] + du] = col[ok]
    return Image.fromarray(img[:S, :S])
for path in sorted(glob.glob('splats/*.ply')):
    name = os.path.basename(path)[:-4]
    v = PlyData.read(path)['vertex']
    keep = 1 / (1 + np.exp(-v['opacity'])) > 0.3
    xyz = np.stack([v['x'], v['y'], v['z']], 1)[keep]
    rgb = (np.clip(0.5 + 0.2820948 * np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], 1)[keep], 0, 1) * 255).astype(np.uint8)
    sheet = Image.new('RGB', (S * (VIEWS + 1), S), 'white')
    sheet.paste(Image.open(f'splats/{name}_input.png').convert('RGB').resize((S, S)), (0, 0))
    for i in range(VIEWS):
        sheet.paste(render(xyz, rgb, 2 * np.pi * i / VIEWS), (S * (i + 1), 0))
    sheet.save(f'previews/{name}.jpg', quality=88); print(name, keep.sum(), 'of', len(keep), 'gaussians kept')
