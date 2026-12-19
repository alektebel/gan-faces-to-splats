"""Generate N random faces with StyleGAN2 FFHQ. Usage: gen_faces.py <n> [first_seed] [truncation]"""
import sys, pickle, numpy as np, torch
from PIL import Image
sys.path.insert(0, 'stylegan3')
n = int(sys.argv[1]); s0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
psi = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7
with open('weights/stylegan2-ffhq-1024x1024.pkl', 'rb') as f:
    G = pickle.load(f)['G_ema'].cuda().eval()
for seed in range(s0, s0 + n):
    z = torch.from_numpy(np.random.RandomState(seed).randn(1, G.z_dim)).cuda()
    with torch.no_grad():
        img = G(z, None, truncation_psi=psi, noise_mode='const')
    img = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)[0].cpu().numpy()
    Image.fromarray(img).save(f'faces/face_{seed:04d}.png')
    print('face', seed)
