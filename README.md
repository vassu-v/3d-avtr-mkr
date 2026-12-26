<div align="center">

# 3D Avatar Maker

**From a photo or an idea to a moving 3D cartoon character, built together with your AI agent.**

`76 bones` · `20 movements` · `live hair and cloth` · `works offline in one file`

<img src="docs/images/drawing.jpg" width="560" alt="Drawing of an invented character from four sides"><br>
<sub>the drawing</sub>

<img src="docs/images/model.jpg" width="300" alt="The finished 3D model waving a peace sign"><br>
<sub>the finished 3D model. He is invented, and an AI agent chose all his settings.</sub>

</div>

## What you get

| File | For |
|---|---|
| `my-character.html` | any browser, no internet needed: movements, expressions, spin, zoom |
| `my-character.blend` | Blender, tidy and with everything inside |
| `my-character.glb` | other 3D apps |

Your webcam or a video can move the character too: [docs/live.md](docs/live.md).

## Start

```
git clone https://github.com/vassu-v/3d-avtr-mkr
cd 3d-avtr-mkr
pip install -r requirements.txt
cd viewer && npm install && cd ..
```

Open the folder in Claude Code, Codex, Antigravity or another agent and say:

> Make a 3D character from this photo.

The agent reads the [skill](skills/make-3d-character/SKILL.md) and leads you through it.

## How it goes

| | You | Your agent |
|---|---|---|
| 1 | give a photo or an idea | asks a few questions, writes the drawing prompts |
| 2 | paste them into an image AI, bring back 3 drawings | checks them, writes a Colab notebook |
| 3 | press *Run all*, bring back one file (25 to 40 minutes) | builds body, clothes, face, skeleton and movements |
| 4 | enjoy | compares, measures, lets a stranger inspect it, repairs |

You need Python 3.10, [Blender 5.2](https://www.blender.org), Node.js, an image AI and a free Google Colab account. A laptop with 16 GB of memory and no graphics card is enough.

## What is inside

```
skills/make-3d-character/   the skill, start here
characters/_template/       settings to copy for a new character
docs/lessons.md             what we learned, and what is still weak
docs/problems.md            every problem we met and its fix
docs/settings.md            what each number means
run.py                      builds a character
check.py  quality.py        pictures of weak spots, measuring of movements
live.py                     webcam and video
```

It builds a T-shirt, zip hoodie, trousers, sneakers, chain and cap in any colour. Dresses, jackets, glasses, beards and long hanging hair need new code.

**Tested:** three characters on Windows, all buttons at laptop and phone size. **Not tested:** Mac, Linux, a real phone.

## Privacy

Photos and characters stay in `characters/`, which git ignores except for the template. Get a person's OK before their photo goes to any online service.

## Credits

[TRELLIS](https://github.com/microsoft/TRELLIS) for raw shapes, [three.js](https://threejs.org), [rembg](https://github.com/danielgatis/rembg), [MediaPipe](https://ai.google.dev/edge/mediapipe) and [Blender](https://www.blender.org). Check their licences before commercial use.

No licence has been chosen for this repo yet.
