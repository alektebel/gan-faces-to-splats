"""Outpaint each faces/*.png (tight FFHQ crop) into a head-and-shoulders bust: busts/<name>.png.
The person is cut out of its background first (Idol's BiRefNet), shrunk and kept; SDXL inpainting paints everything
else from pure noise: the rest of the hair, the neck and the shoulders.  Usage: make_busts.py [name ...]"""
import glob, os, sys, torch, numpy as np
from PIL import Image, ImageFilter
from safetensors.torch import load_file
from huggingface_hub import snapshot_download
from diffusers import AutoPipelineForInpainting
sys.path.insert(0, 'idol-sdk')
from idol.models import BiRefNet
S, F = 1024, 500                      # canvas, size of the pasted face crop
X, Y = (S - F) // 2, 150              # room above for hair, below for neck and shoulders
paths = [f'faces/{n}' for n in sys.argv[1:]] or sorted(glob.glob('faces/*.png'))
weights = snapshot_download('speridlabs/idol', allow_patterns=['birefnet.safetensors'])
remover = BiRefNet(); remover.load_state_dict(load_file(os.path.join(weights, 'birefnet.safetensors')))
remover = remover.eval().cuda()
with torch.no_grad():
    cutouts = [remover.remove_background(Image.open(p).convert('RGB')) for p in paths]
del remover; torch.cuda.empty_cache()
pipe = AutoPipelineForInpainting.from_pretrained('diffusers/stable-diffusion-xl-1.0-inpainting-0.1',
                                                 torch_dtype=torch.float16, variant='fp16')
pipe.enable_model_cpu_offload(); pipe.vae.enable_tiling()
for path, cut in zip(paths, cutouts):
    cut = cut.resize((F, F), Image.LANCZOS)
    alpha = cut.getchannel(3).point(lambda a: 255 if a > 128 else 0).filter(ImageFilter.MinFilter(9))
    a = np.array(alpha); a[:6] = a[-6:] = 0; a[:, :6] = a[:, -6:] = 0   # repaint the straight cut edges too
    alpha = Image.fromarray(a)
    canvas = Image.new('RGB', (S, S), (150, 150, 150)); canvas.paste(cut.convert('RGB'), (X, Y), alpha)
    mask = Image.new('L', (S, S), 255); mask.paste(Image.eval(alpha, lambda v: 255 - v), (X, Y))
    out = pipe(prompt='professional studio portrait photograph of a person, head and shoulders, the whole head and '
                      'all of the hair visible, neck, shoulders and upper chest wearing a plain t-shirt, '
                      'plain light grey backdrop, photorealistic, sharp focus',
               negative_prompt='cropped head, cut off, frame, border, badge, sticker, collage, text, floating head',
               image=canvas, mask_image=mask, strength=1.0, guidance_scale=8.0, num_inference_steps=30,
               generator=torch.Generator('cuda').manual_seed(1)).images[0]
    out.save(f'busts/{os.path.basename(path)}'); print('bust', path, flush=True)
