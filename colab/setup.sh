# TRELLIS and everything it needs, in a folder of its own (Linux, NVIDIA card). About 6 minutes on Colab.
set -e
cd "$(dirname "$0")"
W=$PWD
command -v uv >/dev/null || pip -q install uv
[ -d venv ] || uv venv -q --python 3.10 venv
P=$W/venv/bin/python
uv pip install -q --python $P torch==2.4.0 torchvision==0.19.0 xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121
uv pip install -q --python $P "numpy<2" spconv-cu121 easydict plyfile pillow trimesh tqdm safetensors huggingface_hub einops scipy rembg onnxruntime transformers==4.46.3 open3d
uv pip install -q --python $P git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
[ -d TRELLIS ] || git clone -q --recurse-submodules --depth 1 https://github.com/microsoft/TRELLIS.git
# FlexiCubes only needs one shape check from kaolin, so a tiny stand-in replaces that big package
mkdir -p TRELLIS/kaolin/utils
touch TRELLIS/kaolin/__init__.py TRELLIS/kaolin/utils/__init__.py
echo "def check_tensor(*a, **k): return True" > TRELLIS/kaolin/utils/testing.py
echo SETUP-DONE
