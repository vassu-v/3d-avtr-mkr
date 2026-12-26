# Problems we met, and what fixed them

Read this before you start. Each row cost real time once. "Check" names the sheet of `check.py` that shows it.

## Ways of working that prevented repeats

1. **Look at everything, including 3/4 and close-ups, not only at what a sheet's line asks for.** A full-body picture can hide a sliced wrist, a nostril crease, stretched neck UVs, or fingertips clipping a drawstring.
2. **After a fix, look at the whole area again from every angle, not only at the fixed spot.** One fix often causes the next flaw beside it (a stripe shift can spike at the ankle; dragging a neck ring stretches UVs).
3. **Find the step that caused it before you edit.** Render a close-up with colours and one in clay (`clay=1`), and compare the pictures that the steps leave in `work/`. Three wrong guesses cost more than one look.
4. **If a generated part looks bad, rebuild it, do not patch it.** Building it from fields took less time and bends well.
5. **Make Blender report errors.** Blender ends with "success" even when the script crashed. Always use `--python-exit-code 1` (run.py does).
6. **Look from the front and from three-quarters after every fix.** A hand can look right from one side and wrong from the other.
7. **Measure what the eye cannot see.** After pictures of every movement were approved, `quality.py` still found feet under the floor, snapping hands and loops that did not close.
8. **Put the drawing next to the model.** Looked at alone, almost everything seems fine. `check.py <name> compare`.
9. **Do not explain a flaw away.** If the drawing does not have it, it is a flaw, whatever the reason.
10. **Let a stranger inspect it.** Two agents in a row called their work finished with flaws in plain sight. Asked afterwards to look again as if somebody else had made it, both found nearly all of them within minutes. They could see the flaws; the builder in them did not want to.
11. **After a change to shared code, compare `closeups.jpg` of a finished character before and after.** A fix that was right for one face smeared the eye of another; the usual sheets looked fine, the close-ups showed it at once.
12. **Say what was not tested.** For example a real phone.

## Drawings and raw 3D shapes

| What you see | Why | Fix |
|---|---|---|
| Hands look melted | The generator spends its detail on the whole body, so a hand gets almost none | Hands are built by code (`parts/hands.py`). Never use generated hands |
| A realistic body looks creepy | Photos taken in different light and poses do not agree | The realistic version was dropped; the drawn cartoon works far better |
| Arms glued to the body | Arms close to the body in the drawing | A-pose, arms 45 degrees out, clear gaps |
| Blurred face | The head is small on a full-body sheet | A separate head-only sheet |
| White trouser stripes vanished | They matched the light background when cut out | `cutouts.py` closes such holes; look at the check picture |
| Wrong hairstyle | Older hair in the body photos | Say in the prompt which photo decides the hair |
| Colab page disconnects | Weak internet, or a sleeping tab | Wait and reload; the run usually goes on. Download finished shapes one by one |

## Cleaning and painting

| What you see | Why | Fix |
|---|---|---|
| Large parts of the surface missing | A cleaning script deleted open sheets | `solid.py`: fill from outside, then turn into one closed body. Compare the shape before and after |
| Round pit or pinhole on brow or forehead | Generator fault (`raw-head.npz`) or small exterior faces culled by inner-wall raycast | `plug.py` covers pits; `face.py` filters inner-wall deletion to large connected shells |
| The patch sits beside the pit | The character stood 2 cm off the centre line | `fit.py` centres everything first |
| Skin colour on the shirt side, double stripes | Drawings from different sides do not match exactly | Do not paint clothes from drawings; give them plain colours and build the details |
| Blue rims round the white print | Grey pixels between white and black are nearest to blue | `no_thin_lines` in the print's palette |
| Thin creases or dark specks beside the nose | Front projection grazing the nose wing (often clearest in 3/4 view) | Compare `face-front.png` and 3/4 `head-view.jpg` / `faces.jpg` with `cutouts/head-front.png`; trace the curve with short segments in `face.erase_lines` |
| Warm or light hair warped into eyes/brows, or specks on curls/ears | `classes()` treated warm/light hair as skin in optical flow, front contour offsets dragged hair curl differences into the face, or `clash` rejected valid hair texels | Set `hair.colours` / `hair.skin_colours` before `head`, separate `flow_feat()` from `classes()`, damp front contour shifts inward, and check `work/head-align.jpg` + `work/head-view.jpg` |

## Hands, arms and clothes

| What you see | Why | Fix | Check |
|---|---|---|---|
| The forearm looks sliced where the hand starts | Hand and arm were two pieces at different angles | One field from upper arm to fingertip, on one straight line | `hands` |
| Two cuffs on one sleeve | The band code also ran on the sleeve ends, because it only tested the height | Test the side position too | `hoodie` |
| Jagged sleeve gap before the cuff | Wide A-pose wrist exceeded the voxel grid | Size clothing grid `GX` from `arm.wrist[0]` and save `lo` for `rig.py` | `hoodie` |
| Side stripe hidden from front or zigzags/spikes at the ankle | Stripe sits too far back in `Y`, takes noisy `near()` weights from `Trousers`, or its ray scan misses the narrow ankle cuff | Place `Stripe` on the outer-front contour, keep it centred at the ankle, interpolate any missed scan rows, and bind with smoothed `legs()` weights | `stance`, `gaits` |
| Lumpy shoulders, bite at the hip, or front belly/lapel bulge | A cutting rule for arms hit the body, or `low` / `HoodDown` chest rolls sat proud of the torso/zip | Limit each cut to its own area and compare the side silhouette directly against the drawing | `stance`, `hoodie` |
| Dark hollow at the neck, zip and bottom, or stretched neck inside collar | The hoodie is a thin shell, or the scanned neck stopped right at `Tee` top (`1.30` m) | `Lining`, full collar, hugging bottom band, and a clean neck extension inside `TeeCollar` without stretching UV-mapped triangles | `hoodie` |
| Pocket stitching turns bright white on a coloured hoodie | Pocket stitches (`ST`) were joined into `Strings` (`Cord` material) instead of `Pocket` | Keep `ST` inside `Pocket` so stitches match the hoodie | `hoodie`, `pockets` |
| Skin shows through the sleeve | Skin and cloth had different weights | Same rule for every layer, and the hidden part of the arm is removed | `stretch` |
| A spike under the toe | The big toenail's front points slid off the toe | Limit how far down a nail may go | `feet` |
| The raised hood looked like a poncho | It was wrapped round the head and did not join the hoodie | Dropped; the hood stays folded | |

## Proportions

| What you see | Why | Fix |
|---|---|---|
| Cap looks like a helmet | It was sized to the hair | Size it to the head and press the hair inside (`UnderCap`) |
| Reads as a small child | A big head on a now clean, slim body | `head.scale` 0.85, picked from three sizes side by side |
| Icon on the cap too big | The printed square works the other way round: a smaller square gives a smaller icon | `cap.icon.square` |

## Face

| What you see | Why | Fix | Check |
|---|---|---|---|
| Skin inside the open mouth | The generated head has a second wall inside, and 1–2 rays out of 96 can escape through the lip crease | Delete every face no outside ray can reach **and** cull mouth-box faces behind outer `Yf` before cutting the mouth | `faces` |
| Dark blobs on the closed lids | The lid picture was turned the wrong way, so it showed the brows | Work out lid colours in the *closed* position | `faces` |
| Pale patches on closed lids or eye corners | White sclera touched the `face_paint.py` mask edge, or `lid.png` crop missed the eyes | Expand `eyes` round the white, inspect `lid.png` and `check-clean-eyes.jpg`, and keep `cr` out of the eyes | `faces` |
| Black corner gaps or teeth poking through lower lip | Teeth narrowed in `X` or didn't track back in `Y` with the chin | Keep full tooth width, curve `yb` back, and clamp `TeethLow` behind `Yf` | `faces` |
| Eyes too light | Browser and Blender lights brighten them | Darker iris colour, larger pupil | `faces` |
| "Angry" and "sad" look mild | The resting mouth already curls up | Use amounts above 1 for these two | `faces` |
| `face_paint.py` crashes with "_map1.empty()" | A triangle so thin that it covers no pixel | Such triangles are skipped | |
| Blender crash "BMesh data has been removed" | A new data layer was added after points were stored | Create layers first | |

## Skeleton and movement

| What you see | Why | Fix | Check |
|---|---|---|---|
| Arms bend at rest or miss reach on taller/shorter bodies | `hang()` / `swing()` had fixed `1.66` m wrist coordinates | Derive default `hang()` / `swing()` heights from `CFG['arm']` and stand almost to full reach (`hips +3 mm`) | `stance`, `gaits` |
| Hand on chest clips drawstrings or zipper | `Body.arm` solves in chest space, and fingertips extend ~16 cm past `at` | Check front and 3/4 close-ups at peak (`@.5`) and adjust `at` / `fing` length | `look.jpg` |
| Fingers cross when they should spread | Wrong sign | Flipped, and checked in a picture | `hands` |
| Hoodie wings when the arms go up | Too much of the side follows the arm | Narrower blend; some stretch remains | `stretch` |
| Pocket edge torn round the hand | The hand was thicker than the opening | `HandsIn` lifts the cloth 37 mm, and the hand sits deeper | `pockets` |
| Hands pass through the pocket when leaving | The next move started at once | Moves are chained: `PocketsOut` first | |
| Cap swings through the face | Straight path from head to hip | A stop out to the side | `cap` |
| Hair pokes through the cap while it lifts | The cap slid backwards and the hair was released early | Lift straight up, press a little harder (1.16), release late | `cap` |
| Foot goes 2 to 4 cm through the floor when pushing off or landing | The shoe bends less than the foot turns. Nobody saw it in pictures | The foot is lifted by what the real sole is under the floor (`under` in `moves.py`) | `quality.py` |
| Hand or leg jumps round within one picture | Halfway between two hand directions the shortest way flips | `unsnap` spreads the turn over its neighbours | `quality.py` |
| A string jumps at the end of a loop | The last picture of a loop, which is the first one again, was counted twice | One picture less in the loop | `quality.py` |
| Hair jerks while running | The spring hit its limit on every step | Soft limit (`tanh`) and less push | |

## Files and browser page

| What you see | Why | Fix |
|---|---|---|
| Hair looks flat in the finished file | The shape key `UnderCap` was still on when it was saved | `rig.py` sets all keys to 0 before saving |
| Orange skin | Tone mapping | Turned off, neutral lights |
| Picture does not resize on a phone | Fixed canvas size | `ResizeObserver` on the stage |
| Page over 20 MB | The model inside it | Compressed with gzip; pictures at 2048 pixels as JPEG |
| Seems to run at 1 frame a second | A hidden tab is slowed down by the browser | Measure with `VIEW.draw()`; it takes about 10 ms |
| An invisible head | A model loaded, but an error in the button code hid it | Read the console and press every button in a test |
| Active button turns plain white on hover | `:hover:not(:disabled)` beats `[aria-pressed="true"]` in CSS specificity | Exclude `[aria-pressed="true"]` from the plain `:hover` rule and style active hover separately |
