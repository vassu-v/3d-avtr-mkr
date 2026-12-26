"""Cutouts -> raw 3D shapes with TRELLIS. Runs on Colab (the notebook contains this file) or on a Linux PC
with an NVIDIA card of 16 GB or more, after setup.sh.

    python make_shapes.py <folder with cutouts> <folder for the shapes> [tries]
"""

import os
import sys

os.environ["ATTN_BACKEND"] = "xformers"
os.environ["SPCONV_ALGO"] = "native"
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "TRELLIS"))
import numpy as np
import torch
import trimesh
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline

source, target = sys.argv[1], sys.argv[2]
tries = int(sys.argv[3]) if len(sys.argv) > 3 else 2
VIEWS = ("front", "side", "back", "threequarter")
os.makedirs(target, exist_ok=True)
parts = [p for p in ("head", "tee", "hoodie") if all(os.path.exists(f"{source}/{p}-{v}.png") for v in VIEWS)]
print("PARTS", parts, flush=True)

pipe = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
for k in ("slat_decoder_gs", "slat_decoder_rf"):  # only the mesh is needed; this saves GPU memory
    pipe.models.pop(k, None)
pipe.cuda()
settings = dict(
    sparse_structure_sampler_params={"steps": 50, "cfg_strength": 7.5},
    slat_sampler_params={"steps": 50, "cfg_strength": 3.0},
    formats=["mesh"],
)
# "multidiffusion" gave the cleanest shapes. Every try uses another random start; compare them afterwards.
for seed in range(1, tries + 1):
    for part in parts:
        name = f"{part}-multi-s{seed}"
        try:
            images = [Image.open(f"{source}/{part}-{v}.png").convert("RGBA") for v in VIEWS]
            mesh = pipe.run_multi_image(images, seed=seed, mode="multidiffusion", **settings)["mesh"][0]
            colour = (mesh.vertex_attrs[:, :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            out = trimesh.Trimesh(mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy(), vertex_colors=colour, process=False)
            out.export(f"{target}/{name}.glb")
            print("OK", name, len(colour), flush=True)
        except Exception as e:
            print("FAIL", name, type(e).__name__, str(e)[:300], flush=True)
        torch.cuda.empty_cache()
print("ALL-DONE", flush=True)
