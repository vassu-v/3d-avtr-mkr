"""Pictures of the weak spots: python check.py <name> [sheet ...]   -> characters/<name>/work/checks/<sheet>.jpg

Instead of a sheet you can give one shot; it lands in look.jpg.
LOOK at every sheet before you show the character to anyone. Every one of these views caught a real mistake once.
A shot is "parts;angle;tilt;x,y,z;distance;clay;Clip@fraction;ShapeKey=1,blink=1".
Angle 0 is the front, 90 his left side, 180 the back. Leave parts of the end away if not needed.
"""

import glob
import html
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

from run import P, ROOT, blender

FULL = "0,0,.80;3.5;0"
FACE = "0,-.1,@face;@near;0;Idle@0"  # @ is filled in from the size of this head, see head_size()
HAND = "-.24,-.2,1.24;.6;0"
SHEETS = {  # name: (columns, what to look for, shots)
    "stance": (4, "straight legs, relaxed elbows, head size, no gaps", [f"plain+chain;0;2;{FULL};Idle@0", f"plain;-90;2;{FULL};Idle@0", f"hoodie+chain;40;2;{FULL};Idle@0", f"hoodie;180;2;{FULL};Idle@0"]),
    "hands": (5, "one smooth arm, separate fingers, no crossed fingers, thumb outside the fist", [f"plain;0;2;{HAND};Count@.18", f"plain;0;2;{HAND};Count@.27", f"plain;0;2;{HAND};Peace@.5", f"plain;0;2;{HAND};Count@.72", "plain;-20;2;-.17,-.25,1.12;.6;0;ThumbsUp@.5"]),
    "feet": (4, "five toes, nails on top, nothing hanging down", ["bare;30;35;.13,-.07,.04;.45;0;Idle@0", "bare;0;55;0,-.05,.03;.8;0;Idle@0", "bare;95;12;.13,-.04,.05;.45;0;Idle@0", "bare;180;10;0,0,.08;.8;0;Idle@0"]),
    "hoodie": (5, "no view inside from below, behind or beside the zip; cuffs line up with the hands", ["hoodie+chain;0;5;0,0,1.24;.75;0;Idle@0", "hoodie;60;25;0,0,1.24;.75;0;Idle@0", "hoodie;0;-20;0,0,.80;.8;0;Idle@0", "hoodie;30;0;.2,0,.85;.6;0;Idle@0", "hoodie;180;40;0,0,1.24;.75;0;Idle@0"]),
    "stretch": (5, "no skin through the sleeves, no trousers through the band", ["plain;0;5;0,0,1.45;1.3;0;Jump@.5", "hoodie;0;5;0,0,1.45;1.3;0;Jump@.5", "plain;150;5;0,0,.8;1.9;0;Jump@.24", "hoodie;-60;0;0,0,.84;.95;0;Run@.1", "hoodie;160;5;0,0,.84;.95;0;Backflip@.27"]),
    "faces": (4, "clean lids, no skin inside the mouth, sad and angry clearly different", [f"plain;0;0;{FACE};", f"plain;0;0;{FACE};BigSmile=1,squint=.6", f"plain;0;0;{FACE};Round=.75,BrowsUp=1,wide=1", f"plain;0;0;{FACE};BrowsSad=1.35,Sad=1.7", f"plain;0;0;{FACE};BrowsDown=1.7,Sad=1.45,Press=.6,squint=.9", f"plain;0;0;{FACE};blink=1", f"plain;0;0;{FACE};SmirkL=1,blinkL=1", f"plain;30;0;{FACE};Open=1"]),
    "closeups": (4, "everything. Go through it picture by picture, corner by corner", ["hoodie;0;0;0,-.1,@eye;@close;0;Idle@0", "hoodie;0;0;0,-.1,@eye;@close;0;Idle@0;blink=1", "hoodie;35;-12;0,-.12,@nose;@close;0;Idle@0", "hoodie;-35;-12;0,-.12,@nose;@close;0;Idle@0", "hoodie;0;0;0,-.1,@mouth;@close;0;Idle@0;BigSmile=1", "hoodie;30;0;0,-.1,@mouth;@close;0;Idle@0;Open=1", "hoodie;55;5;0,-.04,@brow;@mid;0;Idle@0", "hoodie;-55;5;0,-.04,@brow;@mid;0;Idle@0", "hoodie;150;10;0,0,@mouth;@mid;0;Idle@0", "hoodie;0;35;0,-.05,1.24;.42;0;Idle@0", "hoodie;25;0;.03,-.1,1.17;.45;0;Idle@0", "hoodie;90;5;.1,0,1.0;.7;0;Idle@0", "hoodie;20;0;.22,-.03,.84;.35;0;Idle@0", "hoodie;0;5;0,-.02,.80;.6;0;Idle@0", "hoodie;0;5;0,-.02,.12;.65;0;Idle@0", "hoodie;90;5;.12,-.02,.12;.5;0;Idle@0"]),
    "gaits": (4, "standing leg nearly straight, feet flat on the ground", [f"plain;-90;2;{FULL};Walk@{t}" for t in ("0", ".125", ".25", ".375")] + [f"hoodie;-90;2;{FULL};Run@{t}" for t in ("0", ".15", ".3", ".45")]),
    "pockets": (4, "hand under the pocket cloth, edge not torn", ["hoodie;0;3;0,0,1.0;1.5;0;Pockets@0;HandsIn=1", "hoodie;50;8;.13,-.08,.92;.45;0;Pockets@0;HandsIn=1", "hoodie;-60;5;-.13,-.08,.92;.45;0;Stroll@.25;HandsIn=1", "hoodie;20;3;0,0,1.0;1.5;0;PocketsIn@.55;HandsIn=1"]),
    "cap": (5, "hair stays inside while the cap lifts, cap clear of the face", [f"plain+cap;-15;3;0,-.05,1.35;1.3;0;CapOff@{t};UnderCap={k}" for t, k in ((".2", 1), (".34", 1.16), (".42", 1), (".52", 0), (".66", 0))]),
    "backflip": (6, "tucks, turns fully, lands on both feet", [f"plain;-60;2;0,0,.95;4.4;0;Backflip@{t}" for t in (".25", ".37", ".44", ".50", ".60", ".78")]),
}


GREY = (189, 181, 176)


def outline(img, al=None):
    """where the figure is: rows, columns, and the width of every row"""
    m = al > 128 if al is not None else (np.abs(img.astype(int) - img[4, 4].astype(int)).sum(2) > 26)
    return m, np.where(m.any(1))[0], m.sum(1)


def head_only(img, m, wide):
    """from the top of the hair down to the neck; wide: width of the hair from the front, the ruler for all views"""
    top = np.where(m.any(1))[0][0]
    end = min(len(m), top + int(wide * 1.34))
    c = np.where(m[top : top + int(wide * 1.05)].any(0))[0]
    out = np.full((int(wide * 1.34), c[-1] - c[0] + 1, 3), GREY, np.uint8)
    out[: end - top] = img[top:end, c[0] : c[-1] + 1]
    return out


def hair_width(m):
    top = np.where(m.any(1))[0][0]
    w = m.sum(1)
    first = w[top : top + max(30, int(w.max() * 0.5))].max()
    return int(w[top : top + int(first * 0.75)].max())


def compare(name, work):
    """drawings above, model below, same angle and same size"""
    cuts = f"{ROOT}/characters/{name}/cutouts"
    angles = {"front": 0, "side": -90, "back": 180, "threequarter": 40}
    top = "hoodie" if os.path.exists(f"{cuts}/hoodie-front.png") else "plain"
    kit = CFG_OF(name).get("one_outfit") or "hoodie"
    kit, top = ("hoodie", "hoodie") if kit == "hoodie" and top == "hoodie" else ("plain", "tee")
    shots = [f"plain;{a};0;0,0,@head;@far;0;Idle@0" for a in angles.values()] + [f"{kit};{a};1;0,0,.84;3.6;0;Idle@0" for a in angles.values()]
    pics = render(name, work, "compare", shots)
    rows = []
    for part, H, got in (("head", 620, pics[:4]), (top, 900, pics[4:])):
        a, b, ruler = [], [], None
        for v, g in zip(angles, got):
            d = cv2.imread(f"{cuts}/{part}-{v}.png", cv2.IMREAD_UNCHANGED)
            al = d[..., 3]
            d = (d[..., :3] * (al[..., None] / 255.0) + np.array(GREY) * (1 - al[..., None] / 255.0)).astype(np.uint8)
            m, mg = outline(d, al)[0], outline(g)[0]
            if part == "head":
                ruler = ruler or (hair_width(m), hair_width(mg))
                d, g = head_only(d, m, ruler[0]), head_only(g, mg, ruler[1])
            else:
                box = lambda i, m: i[np.where(m.any(1))[0][0] : np.where(m.any(1))[0][-1] + 1, np.where(m.any(0))[0][0] : np.where(m.any(0))[0][-1] + 1]
                d, g = box(d, m), box(g, mg)
            for im, L in ((d, a), (g, b)):
                w = round(im.shape[1] * H / im.shape[0])
                L.append(cv2.resize(im, (w, H), interpolation=cv2.INTER_AREA if im.shape[0] > H else cv2.INTER_CUBIC))
        W = [max(x.shape[1], y.shape[1]) + 24 for x, y in zip(a, b)]
        for L in (a, b):
            cells = []
            for im, w in zip(L, W):
                c = np.full((H + 16, w, 3), GREY, np.uint8)
                x = (w - im.shape[1]) // 2
                c[8 : 8 + H, x : x + im.shape[1]] = im
                cells.append(c)
            rows.append(np.hstack(cells))
    W = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.full((r.shape[0], W - r.shape[1], 3), GREY, np.uint8)]) for r in rows]
    cv2.imwrite(f"{work}/checks/compare-head.jpg", np.vstack(rows[:2]))
    cv2.imwrite(f"{work}/checks/compare-body.jpg", np.vstack(rows[2:]))
    print("compare   drawing above, model below. Write down every difference, part by part, before you decide what to fix")


def browser(name):
    """opens the page in a hidden Edge or Chrome, presses every button, at laptop and phone size"""
    page = f"{ROOT}/characters/{name}/finished/my-character.html"
    spots = [os.environ.get("BROWSER_EXE"), r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
    spots += [shutil.which(x) for x in ("google-chrome", "chromium", "chrome", "microsoft-edge")] + ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    exe = next((x for x in spots if x and os.path.exists(x)), None)
    if not exe:
        print("browser   no Edge or Chrome found: ask the person to open the page and press every button")
        return True
    good = True
    for size in ("1280,800", "390,844"):
        for _ in range(2):  # a busy computer sometimes gives no answer the first time
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                line = [exe, "--headless=new", "--no-first-run", f"--user-data-dir={tmp}", f"--window-size={size}", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--virtual-time-budget=90000", "--dump-dom", pathlib.Path(page).as_uri() + "#test"]  # fmt: skip
                try:
                    r = subprocess.run(line, capture_output=True, text=True, encoding="utf8", errors="replace", timeout=240).stdout
                except subprocess.TimeoutExpired:
                    r = ""
            m = re.search(r'<pre id="test-result">(.*?)</pre>', r, re.S)
            if m:
                break
        if not m:
            print(f"browser   {size}: no answer from the page. Not tested; ask the person to try it")
            good = False
            continue
        d = json.loads(html.unescape(m[1]))
        ok = not d["errors"] and d["wide"] <= 0
        good &= ok
        print(f"browser   {size}: {d['pressed']} buttons pressed, {len(d['clips'])} movements, errors: {'; '.join(d['errors']) or 'none'}" + (f", page {d['wide']} px too wide" if d["wide"] > 0 else ""))
    return good


def CFG_OF(name):
    return json.load(open(f"{ROOT}/characters/{name}/character.json", encoding="utf8"))


def head_size(work):
    """The pictures follow the head, so that a taller one is not cut off."""
    z = np.load(f"{work}/face-head.npz")["V"][:, 2]
    top, k = z.max(), (z.max() - z.min()) / 0.373  # 0.373 m: the first character's head with its neck
    e = np.load(f"{work}/eyes.npz")
    eye = float(e["L_C"][2] + e["R_C"][2]) / 2
    c = json.load(open(f"{os.path.dirname(work)}/character.json", encoding="utf8"))
    F, H = c["face"], c["head"]
    px = 0.0002 * H.get("scale", 1) / H.get("positions_at_scale", H.get("scale", 1))
    down = px * float(np.mean([p[1] for p in F["mouth"]]) - np.mean([p[1] for v in F["eyes"].values() for p in v]))
    near = {"@eye": eye, "@nose": eye - 0.62 * down, "@mouth": eye - down, "@brow": eye + 0.03 * k, "@close": 0.26 * k, "@mid": 0.45 * k}
    return {**{a: f"{b:.3f}" for a, b in near.items()}, "@face": f"{top - 0.193 * k:.3f}", "@near": f"{0.5 * k:.3f}", "@head": f"{top - 0.133 * k:.3f}", "@far": f"{0.95 * k:.3f}"}


def render(name, work, s, shots):
    for a, b in head_size(work).items():
        shots = [x.replace(a, b) for x in shots]
    for f in glob.glob(f"{work}/checks/{s}-*.png"):
        os.remove(f)
    line = [blender(), "-b", f"{work}/3-rigged.blend", "--python-exit-code", "1", "-P", f"{P}/zoom.py", "--", f"{work}/checks/{s}", *shots]
    r = subprocess.run(line, env=dict(os.environ, CHARACTER=name), capture_output=True, text=True, encoding="utf8", errors="replace")
    if r.returncode:
        raise SystemExit(r.stdout[-2500:])
    files = sorted(glob.glob(f"{work}/checks/{s}-*.png"))
    pics = [cv2.imread(f) for f in files]
    for f in files:
        os.remove(f)
    return pics


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__ + "\nSheets: compare, browser, " + ", ".join(SHEETS))
    name, want = sys.argv[1], sys.argv[2:] or ["compare", *SHEETS, "browser"]
    work = f"{ROOT}/characters/{name}/work"
    os.makedirs(f"{work}/checks", exist_ok=True)
    good = True
    for s in want:
        if s == "compare":
            compare(name, work)
            continue
        if s == "browser":
            good &= browser(name)
            continue
        if ";" in s:  # one moment, for example "hoodie;0;2;0,0,1.3;1;0;Wave@.5"
            cv2.imwrite(f"{work}/checks/look.jpg", np.hstack(render(name, work, "look", [s])))
            print("look      work/checks/look.jpg")
            continue
        columns, look_for, shots = SHEETS[s]
        pics = render(name, work, s, shots)
        while len(pics) % columns:
            pics.append(np.full_like(pics[0], 255))
        cv2.imwrite(f"{work}/checks/{s}.jpg", np.vstack([np.hstack(pics[i : i + columns]) for i in range(0, len(pics), columns)]))
        print(f"{s:9s} look for: {look_for}", flush=True)
    print("Now also measure what pictures cannot show:  python quality.py", name)
    raise SystemExit(0 if good else 1)


if __name__ == "__main__":
    main()
