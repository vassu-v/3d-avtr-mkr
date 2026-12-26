---
name: make-3d-character
description: Turn photos of a person into a rigged, animated 3D cartoon character (browser page, Blender file, glb) with the pipeline in this repo. Use when someone wants a 3D character, avatar or cartoon model of themselves or another person, wants a new outfit, movement or expression on such a character, or wants to fix how one looks or moves.
---

# Make a 3D character from photos

You are in a repo with a working pipeline. Do not write a new one. Paths below start at the repo's top folder.

## The conversation

This is how it goes, whatever the person starts with: a photo, several photos, or only an idea.

```
person: photo or idea      -> you: a few questions, then a finished drawing prompt
person: brings the drawing -> you: check it, next prompt (three drawings in all)
                           -> you: "On your machine or on Colab?"
Colab: you write the whole notebook; they press Run all and bring one file back
person: brings that file   -> you: everything else, until the character is finished
```

The drawings and the Colab run use the person's own accounts. **Do not skip them, do not invent a replacement, and do not go on without their files.** After each request, stop and wait. If they ask you to use their browser and you have a tool for it, do these steps yourself in the same order.

## Before the first prompt

1. Read `README.md`, `docs/how-it-works.md` and `docs/problems.md`. The last one lists mistakes that you would otherwise repeat.
2. Check the tools quietly: exact Python 3.10 path (`NUMBA_CACHE_DIR` in a writable folder if `site-packages` is read-only — test `import rembg` once and let first-run `numba` JIT compile ~40 s), `$USERPROFILE/.u2net`, Blender 5.2, `node_modules` in `viewer/`. Note Windows PowerShell 5.1 has no `&&` (use `; if ($?) { ... }`), and `cutouts` / `check.py ... browser` may need permission outside a restricted sandbox to read `.u2net` or launch the browser. Ask before you install programs. Run one build at a time.
3. If you got photos, open them and look: hair, face shape, skin, brows, eyes, nose, build, clothes, prints. One photo is enough to start. Say which other photo would help most (straight front face, side, back), but do not insist.
4. Ask everything open in **one** short message, with your own suggestion for each point, so that "go ahead" is a complete answer:
   - a name for the folder
   - only for photos of a real person: is that person fine with it, and may the photos go to an image AI and the drawings to Colab?
   - which photo has the right hair, and rough height
   - clothes. The code can build a T-shirt, a zip hoodie over it, long trousers, sneakers, a neck chain and a cap, in any colours, with or without a print and a side stripe

If anyone in the photos may be under 18, keep the clothes ordinary and never edit their real photos. Never make sexual content of anyone.

## Steps

### 1. Drawings

Copy `characters/_template` to `characters/<name>`. Save photos in `photos/`. Then hand over the prompts of `docs/drawing-prompts.md`, **one at a time**:

| Order | Prompt there | Save as |
|---|---|---|
| 1 | with photos: 1, then 2 if it looks like a photo or the wrong age. Without photos: skip to the next row and describe the looks fully | nothing |
| 2 | 4, the A-pose sheet with T-shirt and trousers | `drawings/tee.png` |
| 3 | 5, the same sheet with the hoodie | `drawings/hoodie.png` |
| 4 | 6, the head close-up | `drawings/head.png` |
| 5 | 3 and 7, only for a shirt print or a cap icon | `drawings/front-large.png`, `drawings/cap.png` |

The hoodie sheet is always needed, because the build measures the hoodie on it, even if only the T-shirt will be shown.

Each hand-over has these parts, short:

- the finished prompt in a code block, every `[bracket]` filled in, nothing left for them to edit
- which photos to attach, by file name: all face and body photos for the first prompt; none after that, in the same chat
- "Save the picture as `characters/<name>/drawings/tee.png`, or drop it here, and tell me."

When a drawing comes back, open it and check: the order front, side facing right, back, three-quarter; same scale; arms and legs with clear gaps; five fingers; no shadow; white clothes clearly different from the background. If something is wrong, give a short correction prompt. After the head, ask: **"Does this look right to you?"**

### 2. Raw 3D shapes: your machine or Colab?

Run `python run.py <name> --only cutouts`, look at `work/check-cutouts-*.png`, then `python run.py <name> --only pack`.

Look at their computer first (`nvidia-smi`, system), then ask: **"Shall I make the 3D shapes on your machine or on Colab?"** and say what you found:

- *Their machine* works only on Linux (or WSL) with an NVIDIA card of 16 GB or more: copy `colab/setup.sh` and `colab/make_shapes.py` into an empty folder, run the first, then `venv/bin/python make_shapes.py <cutouts> <shapes>`. It downloads many gigabytes, so ask first. This way has not been tested.
- *Colab* works for everyone and is free. Recommend it if the machine does not fit.

For Colab, `characters/<name>/to-colab/` now holds the finished notebook and the zip. Tell them:

1. Open colab.research.google.com, File > Upload notebook, choose `<name>-shapes.ipynb`.
2. Runtime > Change runtime type > T4 GPU. Then Runtime > Run all.
3. Choose `<name>-cutouts.zip` when it asks. It takes 25 to 40 minutes. If the box in the page does not work, drag the zip into the Files panel on the left and run all again.
4. It downloads `<name>-shapes.zip`. Put it in `characters/<name>/` or drop it here.
5. Runtime > Disconnect and delete runtime.

Never sign in, solve captchas or accept licences for them.

### 3. The rest is yours

1. `python run.py <name> --only unpack`. Open `work/check-shapes.jpg` and inspect **every** view for spikes, hanging flaps, or fused limbs; pick the cleanest try of each part and write the names into `shapes` in `character.json`.
2. `python run.py <name> --from fit --to solid`, then `pipeline/measure.py`. Draw `measure.py`'s `arm` and `legs` points plus a height grid onto `cutouts/tee-front.png` and `cutouts/hoodie-front.png` and look (generated shapes can stretch fingers past the drawing). Check the hardcoded height limits in `pipeline/clothes.py` (`0.845` trouser waist, `1.30`/`1.312` torso top, `0.985` pocket top) and `head.npz` neck height before setting `clothes.hem`, `zip_top`, `head.pivot`, `scale_from`, and `face.centre_z`. Sample colours from `cutouts/` and `head-front.png`, and for any non-black hair set `hair.colours` and `hair.skin_colours` **before** running `head`, with `docs/settings.md`.
3. `python run.py <name> --from head --to faceshot`. Open `work/head-align.jpg` and `work/head-view.jpg` right after `head` to catch alignment warps, curl/ear specks, or 3/4 nostril creases early. Draw a coordinate grid on `work/face-front.png` to read the eye, mouth and brow positions into `character.json`, then draw those points **and** the dilated eye-mask border onto `work/face-front.png` and look at it (zero white sclera may touch the mask border). Compare `work/face-front.png` and `head-view.jpg` against `cutouts/head-*.png`.
4. `python run.py <name> --from face`. Open `work/check-clean-eyes.jpg` and `work/lid.png` right away and check that both frame the eyes cleanly with smooth skin tone.
5. `python check.py <name> compare`. Open `work/checks/compare-head.jpg` and `compare-body.jpg`: the drawing is above, the model below, same size. **Write down the differences you see**, part by part from the hair to the shoes across front, side, back, **and** three-quarter views. For each one decide: fix it, or say why it stays. "Looks fine" is not an answer, and never excuse a bulge, ridge, stretched UV, or crease just because it came from the scan or a previous fix was close enough.
6. `python check.py <name>` for the other sheets. Open **every** sheet and `finished/preview.png`, zooming into collars, cuffs, ankles, nostril wings, open mouths, and hair valleys. `browser` also presses every button in a hidden browser.
7. `python quality.py <name>` measures skeleton, skin and all movements. Nothing may FAIL. Look at each WARN.
8. Fix and repeat 5 to 7 until your list holds only things you decided to keep. Re-render **all** affected views after the last edit, never before it.
9. **The inspection.** You built it, so you will be kind to it. Before you say "finished", a stranger has to look:
   - If you can start a second agent or a fresh conversation, give it only the folder with the drawings, `finished/preview.png` and `work/checks/`. No story, no list of what you know. Ask: "You are a strict art director. Somebody made this model from these drawings. List every flaw you see with picture, place and severity. Enlarge the pictures and go through them piece by piece."
   - If you cannot, do it yourself, but start over: close your notes, pretend somebody you do not like made it, and write the list from the pictures alone, `closeups.jpg` first. Only then compare it with your notes.
   - Fix everything that is serious or visible and inspect again. If the list is as long as before, you are fixing symptoms: find the step that causes them.
10. **Show the page, one still picture and the last list**, in plain words and without making it smaller than it is, and say what you did not test.

After any change, start again from the step that owns it: `python run.py <name> --from <step>`.

## Rules that keep the quality up

- Trust pictures, not logs. A build can succeed and look wrong.
- When you see a dark spot or seam, render a close-up in both textured and clay (`clay=1`) views first, and compare `head-color.png` vs `head-face.png`, to find the owning stage before editing.
- Look close and from all sides (including 3/4 and close-ups): wrists, cuffs, collar interior, hem from below, ankle cuffs, nostril wings, mouth corners, open mouth, lids, toes.
- When you shift or extend any cloth, stripe, or neck mesh, re-check its whole length immediately — small shifts can miss narrow cuffs or stretch UVs.
- Fix geometry poke-through in depth (`Y`) or curve, not by shrinking width (`X`).
- Generated shapes are guides. If a part looks bad, build it from fields (`pipeline/fields.py`) and do not patch it.
- Shoulder, wrist and fingertip on one straight line. Standing legs almost straight.
- Size the cap to the head, not to the hair.
- When the person says something looks odd, make close-ups of it first, then say what is wrong, then fix the cause.
- A number that sits in the code and not in `character.json` was fitted to the first character. If something is slightly off on yours, suspect such a number: make it a setting or tie it to a measured point, and do not move it by eye for one character.
- Change one thing at a time, test from every camera angle it will be seen from, and compare before and after.

## Common requests

| Request | Where |
|---|---|
| New movement | A function in `pipeline/moves.py`, an entry in `CL` (and `LOOPS` if it repeats). Then a button in `viewer/page.html` and a face in `AUTO` in `viewer/main.js`. Run from `rig`. `Body.arm` solves `at` in chest-local space (so chest/shoulder touches stay put as the spine bends; legs/hips are world space, his left is +x, front is -y), `palm` and `fing` are directions, `pole` is where the elbow points, `lift` raises the shoulder. Derive heights from `CFG['arm']` rather than fixed metres. Inspect front, 3/4, **and** side at transitions and peak (`@.25`, `@.5`, `@.75`) plus a close-up to verify fingertips clear drawstrings, zipper, and pockets, then run `quality.py` |
| Move it with a webcam or a video | `python live.py <name>`, see `docs/live.md`. Ask before `--models` downloads 52 MB |
| New hand shape | `SH` in `moves.py`: curl of index, middle, ring, little, thumb, then spread |
| New expression | `face.expressions` in `character.json`, then `EX` in `main.js` and a button. Run from `face` |
| Other colours or print | `colours`, `clothes.shirt_print`. Run from `prints` |
| Other clothes | `pipeline/clothes.py`, then `SETS` in `finish.py`, the lists in `zoom.py` and in `apply` in `main.js`, and `rig.py` for the weights |
| Different hair | New drawings and head shape, then `hair` and `physics` |
| Smaller file for a game | Reduce triangles in `uvmesh.py` and the mesh steps in `clothes.py`; not done yet |

## Do not

- Commit anything in `characters/` except the template. It is private.
- Push or publish without a clear yes from the owner.
- Call it finished before you have compared it with the drawings and `quality.py` shows no FAIL.
