# Live motion capture

A person in front of the webcam, or in a recorded video, moves the finished character: body, arms, legs, fingers, head, eyes and face.

```
python live.py --models     once: gets the four tracking models (52 MB, from Google) into live/models
python live.py <name>       opens http://localhost:8475
```

The page is only reachable from this computer, and no picture leaves it.

## Using it

- **Use my camera**: allow the camera, stand relaxed with the arms down and a normal face until the countdown ends. That measures the person. Press **Calibrate** again after moving the camera or for another person.
- **Open a video**: every picture is looked at first, then the cleaned movement plays. Reading takes several times the length of the video; two minutes at most.
- **Mirror**: like a mirror (on) or like another person facing you (off). **Record** saves the avatar as a video.
- Best results: whole body in view, camera level at chest height about 2.5 m away, light from the front, nobody else in the picture, clothes that are not too wide. Sitting at a desk works too; then only the upper body and the face are used.

## How it works

1. **Look** (`worker.js`): MediaPipe finds 33 body points, 21 per hand and 52 face values. Face and hands get their own enlarged cut-out, because they are small in a whole-body picture. When the computer is slow, face and hands take turns.
2. **Measure the person** (`calibrate` in `pipeline.js`): limb lengths, distance, floor, neutral face, and the constant errors of the tracker (trunk and legs lean back, feet turn inwards).
3. **Depth**: one camera sees left-right and up-down well but guesses depth. Known limb lengths give it: a limb that looks short points towards the camera. Hips closer to the ankles bend the knees.
4. **Smooth** (`filters.js`): live a One Euro filter, calm when still and quick when moving. For videos a Butterworth filter run forwards and backwards, which adds no delay, plus removal of single wild values and filling of short gaps.
5. **Joints** (`solve.js`): turns with limits, elbows and knees that cannot bend backwards, planted feet locked to the floor and released softly, straight fingers and closed fists and blinks that snap.
6. **Draw** (`avatar.js`): the bones glide between two measurements.

All numbers are in `tune.js`.

## How exact is it

Measured with the avatar as actor: it performs its own movements, the tracker sees only the picture, and the true joint angles are known. Averages over clap, dance, jump, run, shrug, think, walk and wave:

| | Live | Video |
|---|---|---|
| Upper arm / forearm | 17° / 15° | 17° / 14° |
| Thigh / shin | 11° / 8° | 11° / 7° |
| Head / chest | 4° / 6° | 3° / 6° |
| Height of the hips | 1.2 cm | 1.1 cm |

Slow and frontal movements are clearly better than this average (clap: arms 3° to 6°), quick ones worse (run: upper arms 42°). A cartoon is not what the tracker learned from, so a real person can give different numbers. Fingers are the weakest part when the whole body is in view.

What one camera cannot do well: hands behind the back, turning around, lying down, elbows straight behind the body, crossed fingers.

## Testing and tuning

- In the page's console: `await LIVE.selftest(["Wave", "Walk"])`.
- `live/src/bench.js` replays saved recordings without a browser, so a setting can be tried in seconds: `TUNE=bodyMin=2 node bench.cjs <folder>`.

## Mistakes made on the way

- **The tracker needs a clock that always runs on.** Every new video started at 0 again, the clock then moved one millisecond per picture, and the tracker's own smoothing made everything late and flat.
- **An unfiltered input shakes everything after it.** The body points were filtered, the picture points were not.
- **Depth from limb length is unstable when a limb lies flat.** Mix both sources by how sure each one is instead of cutting off hard.
- **Crouching looks like coming closer.** The trunk leans towards the camera and gets larger. Measure distance only while a leg is stretched.
- **The face must not depend on the body.** Close to the camera the body is sometimes not recognised.
- **Browsers keep old scripts.** The server forbids it, otherwise tests run with yesterday's code.
