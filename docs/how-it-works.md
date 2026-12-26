# How it works, step by step

Units are metres. Z is up. The character faces -Y, feet at z = 0, his left side is +X. Everything a step reads or writes is in `characters/<name>/`, and made files go to `work/`.

| Step | Script | What it does | Look at this before going on |
|---|---|---|---|
| (by hand) | [drawing-prompts.md](drawing-prompts.md) | photos to drawings | likeness, five fingers, clear gaps |
| `cutouts` | `cutouts.py` | splits each four-view drawing into square cutouts at one scale | `work/check-cutouts-*.png`: white parts still there? |
| `pack` | `pack.py`, `colab/` | writes the Colab notebook and the zip to upload | `to-colab/` |
| (by hand) | the notebook on Colab | cutouts to raw 3D shapes, two tries each | every shape printed OK |
| `unpack` | `unpack.py` | shapes from the zip | `work/check-shapes.jpg`: cleanest try per part, no spikes/flaps |
| `fit` | `fit.py`, `plug.py` | puts head, T-shirt body and hoodie body at one scale on the centre line; closes generator pits | printed gap and plug fit mm |
| `solid` | `mk_solid.py`, `solid.py` | the raw shapes are open sheets with holes; this makes closed bodies | "kept" near 100 % |
| `head` | `uvmesh.py`, `paint_head.py` | reduces the head to 120,000 triangles, unwraps it and paints it from the drawings | `work/head-view.jpg` |
| `prints` | `prints.py` | cuts the shirt print and cap icon out of the drawings and snaps them to clean colours | `work/tee-print.png` |
| `clothes` | `clothes.py`, `cap.py`, `feet.py` | builds the clothes, cap and feet | the numbers it prints |
| `assemble` | `assemble.py`, `arms.py`, `parts/` | everything as separate objects in one Blender file | open `work/1-assembled.blend` |
| `faceshot` | `face_shot.py` | flat front picture of the face, 1500 pixels = 0.30 m | read the positions, see [settings.md](settings.md) |
| `face` | `face_paint.py`, `face.py` | real eyes, lids, mouth, teeth, tongue, expressions | `work/lid.png`, `work/check-clean-eyes.jpg`, then `check.py <name> faces` |
| `rig` | `rig.py`, `moves.py` | skeleton, skin weights, 20 movement clips, baked physics | all sheets of `check.py` |
| `export`, `viewer`, `finish` | same names | the three finished files | open the page and press every button |

## Clothes from smooth fields (`fields.py`, `clothes.py`)

A garment is a *distance field*: a number for every point in space that is negative inside the shape. The raw body gives a rough field. It is blurred, mirrored left to right and joined with simple shapes such as a cone for a sleeve. Joining fields softly gives clean armpits and a clean crotch.

1. Turn the field into an even mesh of squares and slide its points onto the exact surface.
2. Cut the openings (`isocut`): neck, sleeves, hem. The cut is exact, so there are no torn edges.
3. Cover every cut edge with a band swept along it: rib, hem, cuff.
4. Add details on the surface: zip teeth, pocket, drawstrings, side stripe.
5. Add linings that close the view into the garment.

Note that `clothes.py` uses fixed metres around a ~1.66 m torso (`0.845` trouser waist, `1.30` top, `0.985` pocket top). Pocket stitches stay in `Pocket` so they match the hoodie rather than `Strings`.

## Hands and arms (`arms.py`, `parts/hands.py`)

One field from the upper arm to the fingertips, so there is no seam at the wrist. The arm and hand follow **one straight line** in the rest pose. The nails are separate small shells.

## Face (`face_paint.py`, `face.py`)

The generated face has eyes and a mouth that are only painted on. So:

- The painted lashes are taken off the picture and the skin is filled in.
- Eye holes are cut and a ball sits behind each one. The lids are parts of a slightly larger ball and turn on bones, so they slide exactly over the eye.
- The mouth is cut along the lip line and the lips roll inwards. Behind them are a dark bag, teeth and a tongue.
- Expressions move the skin *sideways along its own surface*, so the painted brows and lips travel with it.
- The hidden inner wall of the generated head is removed (both via outside raycast and behind the mouth plane `Yf`). Without that step you see skin inside the open mouth.

`BigSmile` and `BrowsUp` can use the person's own amounts: run `pipeline/expressions_from_photos.py`.

## Skeleton and movement (`rig.py`, `moves.py`)

- Skin weights come from *where a point is*, not from automatic weights. Arm or body is decided by comparing the sleeve field with the torso field. Every layer uses the same rule, so skin does not poke through cloth.
- Small parts (zip, pocket, trim) copy the weights of the cloth under them.
- Movements are short Python functions: "at this moment the hand is here, the palm faces there" (`Body.arm` solves in chest-local space; `hang` and `swing` scale defaults from `CFG['arm']`). Two-bone solvers find the elbows and knees. A line such as `reach missed by 11 mm` means that a target was too far away.
- Half of a wrist turn goes into a twist bone in the forearm, so the wrist does not pinch.

## Physics

Each hair, hood and cloth bone is a small spring that lags behind the body, overshoots and settles. The numbers are in `physics` in `character.json`. The same springs run twice: baked into the clips for Blender and other apps (`jiggle` in `moves.py`), and live in the browser (`phys` in `viewer/main.js`).

## Cap

While the hand holds the cap, the `cap` bone follows the hand. The shape key `UnderCap` presses the hair inside the cap. In the browser, that key is a spring too, so the hair pops out when the cap comes off.

## The browser page

The `.glb` file is packed into one HTML page with three.js. Moves are chained: from pockets to a wave means hands out first, then the wave. Blinking, eye contact and the face for each move are in `viewer/main.js` (`AUTO`, `face`).
