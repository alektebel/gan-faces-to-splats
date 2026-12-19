"""Fit the ICT-FaceKit head model to each image in faces/: fitted/<name>.obj (pose-free, with the fitted expression),
fitted/<name>_neutral.obj (identity only: the reusable character), fitted/<name>.json and a landmark overlay.
Every output has ICT's fixed topology (26,719 vertices, same UVs), so rigs and blendshapes transfer.
Usage: fit_ict.py [image ...]"""
import glob, json, os, sys, numpy as np, torch
from PIL import Image, ImageDraw
import face_alignment
ICT = 'ict-facekit/FaceXModel'
CACHE = 'weights/ict_model.npz'
REG_ID, REG_EXP, W_Z, STEPS = 5e-4, 5e-3, 0.0, 800   # W_Z = 0: the detector's depth guess distorts the identity

def obj_vertices(path):
    with open(path) as f:
        return np.array([l.split()[1:4] for l in f if l.startswith('v ')], dtype=np.float32)

def load_model():
    if not os.path.exists(CACHE):
        meta = json.load(open(f'{ICT}/vertex_indices.json'))
        neutral = obj_vertices(f'{ICT}/generic_neutral_mesh.obj')
        ident = np.stack([obj_vertices(f'{ICT}/identity{i:03d}.obj') - neutral for i in range(100)])
        expr = np.stack([obj_vertices(f'{ICT}/{n}.obj') - neutral for n in meta['expressions']])
        np.savez_compressed(CACHE, neutral=neutral, ident=ident, expr=expr,
                            landmarks=np.array(meta['idx_to_landmark_verts']), names=np.array(meta['expressions']))
    return np.load(CACHE)

def write_obj(path, vertices):
    """The template OBJ with its vertex positions replaced: UVs, faces and material groups are untouched."""
    it = iter(vertices)
    with open(f'{ICT}/generic_neutral_mesh.obj') as src, open(path, 'w') as dst:
        for line in src:
            if line.startswith('v '):
                x, y, z = next(it); line = f'v {x:.5f} {y:.5f} {z:.5f}\n'
            elif line.startswith('mtllib'):
                continue
            dst.write(line)

def rotation(r):
    """Axis-angle [3] -> rotation matrix (Rodrigues)."""
    angle = r.norm() + 1e-8; k = r / angle
    K = torch.zeros(3, 3); K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    return torch.eye(3) + torch.sin(angle) * K + (1 - torch.cos(angle)) * K @ K

def fit(target, model):
    """target [68, 3]: detected landmarks in pixels (x right, y down, z relative depth). Weak-perspective camera."""
    lm = torch.tensor(model['landmarks'])
    N, I, E = (torch.tensor(model[k][..., lm, :] if k != 'neutral' else model[k][lm]) for k in ('neutral', 'ident', 'expr'))
    tgt = torch.tensor(target, dtype=torch.float32) * torch.tensor([1.0, -1.0, -1.0])   # to y up, z towards camera
    weight = torch.ones(68); weight[:17] = 0.3                                          # jaw contour is unreliable
    scale = torch.tensor(float(np.ptp(target[:, 0]) / 15.0), requires_grad=True)
    rot, trans = torch.full((3,), 1e-3, requires_grad=True), tgt.mean(0).clone().requires_grad_(True)
    alpha, beta = torch.zeros(100, requires_grad=True), torch.zeros(53, requires_grad=True)
    def residual():
        pts = N + torch.einsum('i,ivc->vc', alpha, I) + torch.einsum('j,jvc->vc', beta, E)
        proj = scale * pts @ rotation(rot).T + trans
        d = (proj - tgt) / scale.detach()                    # error in model units (cm)
        return (weight * (d[:, :2] ** 2).sum(1)).mean() + W_Z * (weight * d[:, 2] ** 2).mean()
    for params, steps, lr in (([scale, rot, trans], 300, None), ([scale, rot, trans, alpha, beta], STEPS, None)):
        opt = torch.optim.Adam([{'params': [scale], 'lr': 0.5}, {'params': [rot], 'lr': 0.01},
                                {'params': [trans], 'lr': 1.0}] +
                               ([{'params': [alpha], 'lr': 0.03}, {'params': [beta], 'lr': 0.01}] if len(params) > 3 else []))
        for _ in range(steps):
            opt.zero_grad()
            loss = residual() + REG_ID * (alpha ** 2).sum() + REG_EXP * (beta ** 2).sum()
            loss.backward(); opt.step()
            with torch.no_grad(): beta.clamp_(0, 1)
    with torch.no_grad():
        err = float(residual()) ** 0.5
    return alpha.detach().numpy(), beta.detach().clamp(0, 1).numpy(), float(scale), rot.detach(), trans.detach(), err

def main():
    model = load_model(); os.makedirs('fitted', exist_ok=True)
    detector = face_alignment.FaceAlignment(face_alignment.LandmarksType.THREE_D, device='cuda', flip_input=False)
    for path in sys.argv[1:] or sorted(glob.glob('faces/*.png')):
        name = os.path.splitext(os.path.basename(path))[0]
        image = Image.open(path).convert('RGB')
        found = detector.get_landmarks(np.array(image))
        if not found:
            print(name, 'no face detected'); continue
        alpha, beta, scale, rot, trans, err = fit(found[0], model)
        identity = model['neutral'] + np.einsum('i,ivc->vc', alpha, model['ident'])
        posed = identity + np.einsum('j,jvc->vc', beta, model['expr'])
        write_obj(f'fitted/{name}_neutral.obj', identity); write_obj(f'fitted/{name}.obj', posed)
        top = sorted(zip(beta, model['names']), reverse=True)[:4]
        json.dump({'identity': alpha.tolist(), 'expression': dict(zip(model['names'].tolist(), beta.tolist())),
                   'scale_px_per_cm': scale, 'rotation_axis_angle': rot.tolist(), 'translation_px': trans.tolist(),
                   'landmark_rms_cm': err}, open(f'fitted/{name}.json', 'w'), indent=1)
        # overlay: detected landmarks (green) against the fitted model's landmarks (red)
        proj = scale * torch.tensor(posed[model['landmarks']]) @ rotation(rot).T + trans
        draw = ImageDraw.Draw(image)
        for (x, y, _), (u, v, _) in zip(found[0], proj.numpy() * [1, -1, -1]):
            draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(0, 255, 0)); draw.ellipse([u - 4, v - 4, u + 4, v + 4], fill=(255, 0, 0))
        image.resize((512, 512)).save(f'fitted/{name}_landmarks.jpg', quality=88)
        print(f'{name}  landmark error {err * 10:.1f} mm  |identity| {np.abs(alpha).mean():.2f}  '
              f'expression: {", ".join(f"{n} {b:.2f}" for b, n in top)}', flush=True)

if __name__ == '__main__':
    main()
