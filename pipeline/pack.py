"""Write the Colab notebook for this character and zip its cutouts: characters/<name>/to-colab/.

The person opens the notebook in Colab, presses "Run all", chooses the zip when asked, and gets one file back:
<name>-shapes.zip. Unpack that into shapes/ (run.py step `unpack` does it).
"""

import glob
import json
import os
import zipfile

from common import NAME, ROOT, char

files = sorted(f for f in glob.glob(char("cutouts/*.png")))
have = {os.path.basename(f).rsplit("-", 1)[0] for f in files}
if "head" not in have or "tee" not in have:
    raise SystemExit("The cutouts of head and tee are needed first: python run.py <name> --only cutouts")
folder = char("to-colab")
os.makedirs(folder, exist_ok=True)
with zipfile.ZipFile(f"{folder}/{NAME}-cutouts.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, os.path.basename(f))

setup = open(f"{ROOT}/colab/setup.sh", encoding="utf8").read()
make = open(f"{ROOT}/colab/make_shapes.py", encoding="utf8").read()


def text(s):
    return dict(cell_type="markdown", metadata={}, source=s.strip().splitlines(True))


def code(s):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(True))


cells = [
    text(f"""# {NAME}: drawings to 3D shapes

1. Menu **Runtime > Change runtime type > T4 GPU > Save**. The free one is enough.
2. Menu **Runtime > Run all**.
3. The first cell asks for a file: choose **{NAME}-cutouts.zip**.
4. Leave the tab open, it takes 25 to 40 minutes.
5. Your browser then downloads **{NAME}-shapes.zip**. Give that file to your agent.
6. Last: **Runtime > Disconnect and delete runtime**. That removes your pictures from Colab.

If the page loses its connection, wait and reload it. The run usually keeps going. If the download does not start, open the folder icon on the left and download `{NAME}-shapes.zip` there."""),
    code(f"""# 1. your cutouts
import os, subprocess, zipfile
NAME = "{NAME}"
if "Tesla" not in subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout and not os.path.exists("/dev/nvidia0"):
    raise RuntimeError("No GPU. Menu Runtime > Change runtime type > T4 GPU, then Run all again.")
if not os.path.exists(f"/content/{{NAME}}-cutouts.zip"):
    from google.colab import files
    print(f"Choose {{NAME}}-cutouts.zip")
    for name, data in files.upload().items():
        open(f"/content/{{NAME}}-cutouts.zip", "wb").write(data)
zipfile.ZipFile(f"/content/{{NAME}}-cutouts.zip").extractall("/content/in")
print(len(os.listdir("/content/in")), "pictures")"""),
    code("%%writefile /content/setup.sh\n" + setup),
    code("%%writefile /content/make_shapes.py\n" + make),
    code("""# 2. install, about 6 minutes
!bash /content/setup.sh 2>&1 | tail -n 15"""),
    code("""# 3. make the shapes, about 15 to 20 minutes. Each finished one prints OK
!cd /content && venv/bin/python make_shapes.py /content/in /content/out 2>/content/errors.txt | grep --line-buffered -E "PARTS|OK|FAIL|DONE"
made = [f for f in os.listdir("/content/out") if f.endswith(".glb")] if os.path.exists("/content/out") else []
if not made:
    print(open("/content/errors.txt").read()[-3000:])
    raise RuntimeError("No shapes were made. Copy the text above to your agent.")"""),
    code("""# 4. one file to take home
with zipfile.ZipFile(f"/content/{NAME}-shapes.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(made):
        z.write("/content/out/" + f, f)
print(len(made), "shapes packed")
from google.colab import files
files.download(f"/content/{NAME}-shapes.zip")"""),
]
book = dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(gpuType="T4", provenance=[]), kernelspec=dict(name="python3", display_name="Python 3")), nbformat=4, nbformat_minor=0)
json.dump(book, open(f"{folder}/{NAME}-shapes.ipynb", "w", encoding="utf8"), indent=1)
size = os.path.getsize(f"{folder}/{NAME}-cutouts.zip") / 1e6
print(f"PACKED {len(files)} pictures of {', '.join(sorted(have))} ({size:.1f} MB) and the notebook in characters/{NAME}/to-colab/")
