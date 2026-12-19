"""Prepare each photo for projection onto its fitted head: remove the background (Idol's BiRefNet), sample skin and
hair colours, and write fitted/<name>_src.png with the background replaced by the skin colour.
Adds "skin_rgb" and "hair_rgb" to fitted/<name>.json."""
import glob, json, os, sys, numpy as np, torch
from PIL import Image
from safetensors.torch import load_file
from huggingface_hub import snapshot_download
sys.path.insert(0, 'idol-sdk')
from idol.models import BiRefNet
from fit_ict import load_model, rotation
model = load_model()
w = snapshot_download('speridlabs/idol', allow_patterns=['birefnet.safetensors'])
remover = BiRefNet(); remover.load_state_dict(load_file(os.path.join(w, 'birefnet.safetensors'))); remover = remover.eval().cuda()
for path in sorted(glob.glob('faces/*.png')):
    name = os.path.basename(path)[:-4]; meta = json.load(open(f'fitted/{name}.json'))
    image = Image.open(path).convert('RGB'); rgb = np.array(image).astype(np.float32)
    with torch.no_grad():
        alpha = np.array(remover.remove_background(image).getchannel(3)).astype(np.float32)[..., None] / 255
    # fitted landmark positions in pixels
    posed = model['neutral'] + np.einsum('i,ivc->vc', np.array(meta['identity'], np.float32), model['ident']) \
        + np.einsum('j,jvc->vc', np.array(list(meta['expression'].values()), np.float32), model['expr'])
    lm = (meta['scale_px_per_cm'] * torch.tensor(posed[model['landmarks']]) @ rotation(torch.tensor(meta['rotation_axis_angle'])).T
          + torch.tensor(meta['translation_px'])).numpy() * [1, -1, -1]
    def patch(x, y, r=22):
        x, y = int(np.clip(x, r, 1023 - r)), int(np.clip(y, r, 1023 - r))
        return rgb[y - r:y + r, x - r:x + r].reshape(-1, 3)
    cheeks = np.concatenate([patch(*(0.5 * (lm[30] + lm[k]))[:2]) for k in (2, 14)])
    skin = np.median(cheeks, 0)
    brow_y, eye_span = lm[17:27, 1].min(), lm[45, 0] - lm[36, 0]
    band = np.zeros(alpha.shape[:2], bool); band[:max(int(brow_y - 0.75 * eye_span), 40)] = True   # above the forehead
    person = band & (alpha[..., 0] > 0.8)
    hair = np.median(rgb[person], 0) if person.sum() > 500 else skin * 0.4
    Image.fromarray((rgb * alpha + skin * (1 - alpha)).astype(np.uint8)).save(f'fitted/{name}_src.png')
    meta['skin_rgb'], meta['hair_rgb'] = (skin / 255).tolist(), (hair / 255).tolist()
    json.dump(meta, open(f'fitted/{name}.json', 'w'), indent=1)
    print(name, 'skin', skin.astype(int), 'hair', hair.astype(int), flush=True)
