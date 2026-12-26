# Settings: character.json

Copy `characters/_template/character.json` and work through this list. Lengths are metres, colours are 0 to 255.

## Do first

| Setting | How to find it |
|---|---|
| `height` | The person's height. Everything is scaled to it. |
| `shapes` | File names in `shapes/`, without `.glb`. |
| `colours` | Pick them from the drawings. The browser lights are strong, so choose skin a little darker than it looks. |
| `arm.shoulder`, `arm.wrist`, `arm.hand_length` | `pipeline/measure.py` suggests them. Draw the line on `cutouts/tee-front.png` and `hoodie-front.png` (scans can stretch fingers): shoulder, wrist and fingertip must lie on **one straight line**. |
| `arm.radius` | Thickness of the arm. First row: distance up from the wrist. Second row: radius there. |
| `legs` | `measure.py` suggests them. `ball` and `toe` lie on the foot, pointing where the foot points. |
| `shoes` | Length, width and turn from `measure.py`; `at` is the ankle centre on the ground (~25.5 % from heel to toe). `height` must cover the trouser cuff (`z = 0.106`). |

To run the measuring script on Windows PowerShell: `$env:CHARACTER="name"; python pipeline/measure.py`

## Head

| Setting | Meaning |
|---|---|
| `head.scale` | Final head size. `1` matches the drawing's head-to-body ratio; `0.85` shrinks a large cartoon head. Compare sizes against the drawing in `check.py <name> compare`. |
| `head.positions_at_scale` | The head size at which you read the face, hair and hair-bone positions. Leave it alone when you later change `head.scale`; those positions then move along by themselves. |
| `head.pivot`, `head.scale_from` | The point the head shrinks towards, and the neck height where scaling starts (check `head.npz` neck bounds). |
| `head.slim_neck` | How much the neck narrows inside the collar. |
| `head.paint` | Which drawing paints which side. `no_face` keeps the side drawing away from the eyes. |
| `head.paint.calm_front` | `true` for curly or uneven hair, if `work/head-align.jpg` shows eyes or brows pulled out of line. It moves the painted face a little: after switching it, read all face positions again. |

## Clothes

| Setting | Meaning |
|---|---|
| `one_outfit` | Optional: set `"hoodie"` to export only the hoodie outfit and hide the `Wear` toggles in the viewer. Leave out for all outfits. |
| `clothes.hem`, `zip_top`, `zip_width` | Measure on `cutouts/hoodie-front.png`, checking `clothes.py`'s fixed cuts (`0.845` trouser top, `1.30` torso top, `0.985` pocket top): `Rib` spans `[hem - 0.012, hem + 0.032]`, so keep `hem - 0.012 < 0.845` unless you scale `clothes.py`. `zip_width` controls how wide the V-neck opens. |
| `clothes.shirt_print` | `drawing`, `crop` (pixels: left, top, right, bottom), real `size` and `centre` on the chest, and the colours. `seen` is the colour in the drawing, `use` is the clean one; `"shirt"` means the shirt shows. Leave `shirt_print` out for a plain shirt. |
| `cap` | Built around the head at its *full* size, before `head.scale`. `rim` gives the height of the rim from front to back. Fit it to the head, never to the hair. |
| `cap.icon` | Crop from the cap drawing. A smaller `square` makes a smaller icon. |

Other shapes, such as a different collar or a longer sleeve, are in `pipeline/clothes.py`. The numbers there fit a 1.66 m body.

## Face positions

1. `python run.py <name> --from assemble --to faceshot`
2. Open `work/face-front.png` (1500 x 1500) with a coordinate grid overlaid (`face.offset` can be `[0, 0]` to read raw pixels directly). `face.centre_z` is the height of its middle; the whole face should be in the picture.
3. Draw the points and the dilated eye-inpaint mask onto `face-front.png` before running `face`, and inspect `work/check-clean-eyes.jpg` + `work/lid.png` right after.

| Setting | What to mark |
|---|---|
| `face.eyes.L`, `.R` | About 15 points round the **edge of the white**, inside the lash line. `L` is his left eye, on the right side of the picture. |
| `face.mouth` | 7 points along the line between the lips, corner to corner. |
| `face.brows` | The middle of each brow. |
| `face.erase_lines` | Stray marks or nose-wing creases to paint over, as pairs of points. Look for them in `face-front.png` and 3/4 `head-view.jpg`. |
| `face.expressions` | Amounts in half mouth widths: `cx` corners out, `cy` corners up, `uy` upper lip up, `ly` lower lip down, `jaw`, `nar` narrower, `pr` lips forward, `bu` brows up, `bi` inner brows, `bo` outer brows, `bx` brows together, `ck` cheeks. |

## Hair and physics

| Setting | Meaning |
|---|---|
| `hair.colours`, `hair.skin_colours` | Not needed for black or very dark hair. For any other hair sample dark, middle and light hair plus bright and shaded skin from `head-front.png` / `head-color.png` **before** running `head` so both head painting and `rig` hair physics tell hair from skin. |
| `hair.above_brows` | Below this height, dark points on the forehead are brows and stay still. |
| `hair.skull_centre`, `loose_distance`, `loose_height` | Hair further from the skull than the first distance starts to move, and moves fully from the second. |
| `physics` | One entry per loose part: `root`, `tip`, `parent`, `speed` in Hz (lower is heavier), `damping` (lower swings longer), `push`, `limit`. `outward` stops cloth from moving into the body. |

For another hairstyle, put one bone in each big lump of hair. Names must start with `hair`. Hair that hangs below the ears needs chains of bones, which this code does not have yet.
