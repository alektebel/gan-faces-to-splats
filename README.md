# Caras GAN → splats 3D con Idol

¿Se puede poblar un juego con cabezas generadas así: **cara aleatoria de una GAN → modelo imagen-a-3D → cabeza**?
Este repo es una prueba rápida de esa idea, con ocho caras, en una GPU de portátil de 8 GB.

**Resultado corto:** con el recorte de cara tal cual, no. Idol devuelve una máscara o una lámina plana en 7 de 8 casos.
Si antes se amplía la imagen a un busto (cabeza y hombros), 5 de 8 pasan a tener la cabeza cerrada por detrás.
En ningún caso sale un mesh: son nubes de 262.144 Gaussians sin topología ni esqueleto.

![Comparación girando: arriba el recorte, abajo el busto](assets/turntable_comparison.gif)

*Arriba, el splat generado a partir del recorte de cara. Abajo, el generado a partir del busto de la misma cara.
Vídeos completos en primer plano: [recortes](assets/crops_turntable.mp4) · [bustos](assets/busts_turntable.mp4).*

> Las caras son sintéticas (StyleGAN2). No son personas reales.

## El pipeline

| Paso | Qué hace | Script |
|---|---|---|
| 1 | Genera caras 1024×1024 con StyleGAN2 FFHQ | `gen_faces.py` |
| 2 | Opcional: amplía cada cara a un busto con outpainting (SDXL inpainting) | `make_busts.py` |
| 3 | Imagen → splat 3D con [Idol](https://huggingface.co/speridlabs/idol) (50 pasos, 262.144 Gaussians, `--mode real`) | `run_idol.sh` |
| 4 | Mide si el resultado tiene forma de cabeza | `eval_heads.py` |
| 5 | Vista previa y vídeo giratorio en Blender | `preview.py`, `blender_show.py` |

Las entradas, en el mismo orden que la animación (arriba recorte, abajo busto):

![Entradas: recortes y bustos](assets/inputs.jpg)

## Resultados

Vistas de perfil. Lo que debería ser una cabeza es, con el recorte, una careta:

![Perfiles: recorte arriba, busto abajo](assets/profiles.jpg)

### Eval de forma

`eval_heads.py` trabaja sobre los centros de los Gaussians (opacidad > 0,3) de la zona de la cabeza, sin contar los hombros:

- **Fondo/ancho:** cuánto mide de delante a atrás frente a de lado a lado. Una cabeza real ronda 1,0–1,4.
- **Esfericidad** de la envolvente convexa: 1 es una bola, 0 una lámina.
- **Cobertura:** desde el eje vertical, qué fracción de los 360° tiene superficie. Cabeza cerrada ≈ 1, máscara ≈ 0,5.

| Cara | Fondo/ancho recorte | Fondo/ancho busto | Esfericidad recorte | Esfericidad busto | Cobertura recorte | Cobertura busto |
|---|---|---|---|---|---|---|
| `face_0100` | 0,05 | 0,68 | 0,22 | 0,87 | 0,54 | **1,00** |
| `face_0101` | 0,28 | 0,60 | 0,61 | 0,85 | 0,60 | **1,00** |
| `face_0102` | 1,12 | 1,39 | 0,92 | 0,89 | **1,00** | **1,00** |
| `face_0103` | 0,25 | 0,39 | 0,57 | 0,74 | 0,61 | 0,67 |
| `face_0104` | 0,45 | 0,78 | 0,77 | 0,89 | 0,64 | **1,00** |
| `face_0105` | 0,35 | 1,08 | 0,68 | 0,89 | 0,64 | **0,99** |
| `face_0106` | 0,31 | 0,33 | 0,61 | 0,69 | 0,61 | 0,65 |
| `face_0107` | 0,00 | 0,51 | 0,05 | 0,79 | 0,21 | 0,82 |

| | Recorte | Busto |
|---|---|---|
| Cabeza cerrada (cobertura ≥ 0,99) | 1 de 8 | 5 de 8 |
| Veredicto estricto de la eval (cobertura > 0,85 y fondo/ancho > 0,8) | 1 de 8 | 2 de 8 |

Salida completa en [`results/eval.txt`](results/eval.txt).

### Coste

RTX 5060 Laptop (8 GB): unos 2,5 minutos por imagen a 50 pasos, con un pico de unos 6,4 GB de VRAM.

## Errores y límites

**Del modelo**
- **Máscaras y láminas.** Con el recorte, dos caras salen completamente planas y cinco como un relieve sin nuca.
  Desde atrás se ve la cara en espejo porque no hay nada generado que la tape.
- **El busto no lo arregla siempre.** `face_0103` y `face_0106` siguen siendo máscaras y `face_0107` no llega a cerrar.
- **La parte de atrás es poco densa** en las cabezas que sí cierran.
- **La única cabeza completa desde el recorte** (`face_0102`) es la cara con artefactos de la GAN y pose algo girada. Con una sola muestra no se puede saber por qué.

**Del outpainting**
- **Inventa cosas que luego salen en 3D:** brazos cruzados en dos bustos, y en `face_0102` los artefactos se convierten en una especie de velo.
- **El primer intento no servía:** al conservar el fondo original, el modelo dejaba la cara como una pegatina sobre gris. Ahora se recorta antes a la persona y se pinta el resto desde ruido.

**De la eval**
- **Detecta el fallo, no lo humano.** Una pelota sacaría nota perfecta. Para medir si la forma es de persona habría que comparar con una cabeza de referencia (FLAME, ICT-FaceKit).
- **Umbrales puestos a ojo,** sin calibrar con escaneos reales.
- **El pelo largo ensancha la cabeza** y baja fondo/ancho; por eso el veredicto estricto da 2 de 8 cuando 5 están cerradas.

**Del experimento**
- **Ocho caras son muy pocas** para fiarse de las proporciones.
- **La hipótesis no está aislada.** Creo que el recorte falla porque corta la cabeza y Idol espera objetos enteros, pero el busto cambia más cosas a la vez (escala, fondo, ropa).
- **Los renders no son un rasterizador de Gaussians.** Blender dibuja cada Gaussian como un punto, sin su tamaño ni orientación, así que las superficies se ven más granuladas y con más huecos que en un visor de splats.

## Reproducirlo

Hace falta una GPU NVIDIA con 8 GB, Blender y `ffmpeg` para los vídeos, y una cuenta de Hugging Face con acceso a los dos encoders con licencia restringida que usa Idol:
[DINOv3](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) y [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) (solo se descarga su VAE).

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/speridlabs/idol-sdk.git && pip install -e ./idol-sdk
pip install -r requirements.txt

# StyleGAN2 FFHQ (código y pesos de NVIDIA, no incluidos aquí)
git clone https://github.com/NVlabs/stylegan3.git
mkdir -p weights faces busts
curl -L -o weights/stylegan2-ffhq-1024x1024.pkl \
  https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/stylegan2-ffhq-1024x1024.pkl
# sin CUDA toolkit para compilar sus ops: forzar la ruta en PyTorch puro
for f in bias_act upfirdn2d filtered_lrelu; do
  sed -i 's/^def _init():$/def _init():\n    return False/' stylegan3/torch_utils/ops/$f.py
done

python gen_faces.py 8 100              # 8 caras, semillas 100-107
./run_idol.sh                          # faces/ -> splats/
python make_busts.py                   # faces/ -> busts/
python -m idol.sample --image busts/ --mode real --out splats_bust
python eval_heads.py splats splats_bust
blender --python blender_show.py                                  # ver en Blender
SPLATS=splats_bust blender -b --python blender_show.py -- turntable 72   # fotogramas del vídeo
```

## Licencias de terceros

- **StyleGAN2 / StyleGAN3 y el checkpoint FFHQ:** licencia no comercial de NVIDIA. Sirve para esta prueba, no para distribuir en un juego.
- **Idol:** Apache-2.0. Sus encoders (DINOv3, FLUX.2-dev) tienen licencias propias.
- **SDXL inpainting:** CreativeML Open RAIL++-M.
