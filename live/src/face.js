// MediaPipe's 52 face values -> the avatar's expressions. A relaxed face is not zero for most people,
// so everything counts from the person's own neutral face, taken while calibrating.
import { Latch } from "./filters.js";
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)),
  step = (a, b, x) => ((x = clamp((x - a) / (b - a))), x * x * (3 - 2 * x));

export class FaceMap {
  constructor() {
    this.base = {};
    this.shut = { L: new Latch(0.62, 0.42, 0.03), R: new Latch(0.62, 0.42, 0.03) };
  }
  // samples: list of { name: value } while the face is relaxed
  calibrate(samples) {
    const all = {};
    for (const s of samples) for (const n in s) (all[n] ??= []).push(s[n]);
    for (const n in all) this.base[n] = all[n].sort((a, b) => a - b)[all[n].length >> 1];
  }
  map(raw, t) {
    const v = (n, full = 0.9) => {
        const b = Math.min(this.base[n] ?? 0, 0.75);
        return clamp(((raw[n] ?? 0) - b) / Math.max(0.12, full - b));
      },
      both = (n, f) => (v(n + "Left", f) + v(n + "Right", f)) / 2,
      dead = (x, d = 0.06) => clamp((x - d) / (1 - d)); // tiny twitches stay still
    const jaw = dead(v("jawOpen", 0.65)),
      smL = v("mouthSmileLeft", 0.8), smR = v("mouthSmileRight", 0.8), smile = dead((smL + smR) / 2), // prettier-ignore
      teeth = clamp(both("mouthUpperUp", 0.5) + both("mouthLowerDown", 0.5) * 0.6 + jaw * 0.5),
      round = dead(v("mouthFunnel", 0.6)), pucker = dead(v("mouthPucker", 0.95), 0.12), // prettier-ignore
      inner = v("browInnerUp", 0.85), outer = both("browOuterUp", 0.85), down = both("browDown", 0.7), // prettier-ignore
      sad = dead(both("mouthFrown", 0.55)),
      uneven = clamp((smL - smR) * 1.4, -1, 1);
    const big = smile * step(0.12, 0.5, teeth),
      o = {
        BigSmile: big,
        Smile: clamp(smile - big) * (1 - clamp(uneven) * 0.7),
        SmirkL: clamp(uneven) * (1 - big),
        SmirkR: clamp(-uneven) * (1 - big),
        Open: clamp(jaw * (1 - round * 0.8) - big * 0.35) * 1.25,
        Round: clamp(round * 0.9 + jaw * pucker * 0.8) * (1 - smile * 0.6),
        Pucker: clamp(pucker - round * 0.6 - jaw * 0.6) * (1 - smile),
        Wide: dead(both("mouthStretch", 0.6)) * 0.8 * (1 - big),
        Press: dead(both("mouthPress", 0.7)) * (1 - jaw),
        Sad: sad * 1.4 * (1 - smile),
        BrowsUp: dead(clamp(outer * 0.75 + inner * 0.35)) * 1.15,
        BrowsSad: dead(clamp(inner - outer * 0.9)) * 1.2,
        BrowsDown: dead(down) * 1.6,
        squint: dead(both("eyeSquint", 0.75), 0.15) * 0.8,
        wide: dead(both("eyeWide", 0.65), 0.25),
      };
    // eyelids snap: a real blink closes fully, half-closed eyes stay half-closed
    for (const s of "LR") {
      const n = s === "L" ? "Left" : "Right",
        c = v("eyeBlink" + n, 0.62),
        shut = this.shut[s].update(c, t);
      o["blink" + s] = shut ? 1 : clamp((c - 0.12) / 0.9) * 0.75;
    }
    // one eye almost shut and the other open is a wink, both nearly equal is a blink
    if (Math.abs(o.blinkL - o.blinkR) < 0.35) o.blinkL = o.blinkR = Math.max(o.blinkL, o.blinkR);
    const look = (a, b) => (raw[a] ?? 0) - (raw[b] ?? 0),
      rest = (a, b) => (this.base[a] ?? 0) - (this.base[b] ?? 0),
      d = (a, b) => look(a, b) - rest(a, b);
    // his left is +x; looking to his left: left eye out, right eye in
    o.gx = clamp((d("eyeLookOutLeft", "eyeLookInLeft") + d("eyeLookInRight", "eyeLookOutRight")) * 0.27, -0.42, 0.42);
    o.gy = clamp((d("eyeLookDownLeft", "eyeLookUpLeft") + d("eyeLookDownRight", "eyeLookUpRight")) * 0.16, -0.25, 0.25);
    return o;
  }
}
