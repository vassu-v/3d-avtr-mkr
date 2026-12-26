// Smoothing tools.
// Live: One Euro filter (Casiez, Roussel, Vogel 2012) - calm when still, quick when moving. No look-ahead, so almost no delay.
// Recorded video: zero-phase Butterworth - uses past and future, so it is smooth without any delay.

export class OneEuro {
  // min: cutoff in Hz when still (lower = calmer). beta: how much speed opens the filter. Units of the signal per second.
  constructor(size, min = 1.2, beta = 1.5, dcut = 1) {
    Object.assign(this, { min, beta, dcut, x: new Float64Array(size), dx: new Float64Array(size), t: null });
  }
  reset() {
    this.t = null;
  }
  // trust 0..1 makes unsure measurements count less; group: values that share one speed (3 for a point)
  filter(v, t, trust = 1, group = 3) {
    if (this.t === null || t - this.t > 0.6) {
      this.x.set(v);
      this.dx.fill(0);
      this.t = t;
      return this.x;
    }
    const dt = Math.max(1e-3, t - this.t),
      a = (fc) => 1 / (1 + 1 / (2 * Math.PI * fc * dt)),
      ad = a(this.dcut);
    this.t = t;
    for (let i = 0; i < v.length; i += group) {
      let speed = 0;
      for (let j = i; j < i + group; j++) {
        this.dx[j] += ad * ((v[j] - this.x[j]) / dt - this.dx[j]);
        speed += this.dx[j] ** 2;
      }
      const w = typeof trust === "number" ? trust : trust[i / group],
        k = a((this.min + this.beta * Math.sqrt(speed)) * (0.25 + 0.75 * w));
      for (let j = i; j < i + group; j++) this.x[j] += k * (v[j] - this.x[j]);
    }
    return this.x;
  }
}

// Second-order Butterworth low-pass, run forwards and backwards (zero phase). x: plain array, fs: samples per second.
export function smoothTrack(x, fs, fc) {
  const n = x.length;
  if (n < 8) return x.slice();
  const c = Math.tan((Math.PI * Math.min(fc * 1.247, fs * 0.45)) / fs), // 1.247 keeps the cutoff right after two passes
    q = Math.SQRT2 * c,
    b0 = (c * c) / (1 + q + c * c),
    a1 = (2 * (c * c - 1)) / (1 + q + c * c),
    a2 = (1 - q + c * c) / (1 + q + c * c),
    pad = Math.min(n - 1, Math.round(fs / 2)),
    run = (v) => {
      let x1 = v[0], x2 = v[0], y1 = v[0], y2 = v[0]; // prettier-ignore
      return v.map((s) => {
        const y = b0 * (s + 2 * x1 + x2) - a1 * y1 - a2 * y2;
        [x2, x1, y2, y1] = [x1, s, y1, y];
        return y;
      });
    };
  // mirrored ends, so the start and the end do not bend
  const head = [], tail = []; // prettier-ignore
  for (let i = pad; i > 0; i--) head.push(2 * x[0] - x[i]);
  for (let i = 1; i <= pad; i++) tail.push(2 * x[n - 1] - x[n - 1 - i]);
  return run(run([...head, ...x, ...tail]).reverse()).reverse().slice(pad, pad + n);
}

// Remove single wild values: further from the median of their neighbours than `limit` -> null (a gap)
export function dropSpikes(x, limit, half = 3) {
  return x.map((v, i) => {
    if (v === null) return null;
    const near = x.slice(Math.max(0, i - half), i + half + 1).filter((q) => q !== null).sort((a, b) => a - b); // prettier-ignore
    return Math.abs(v - near[near.length >> 1]) > limit ? null : v;
  });
}

// Fill gaps with a smooth curve through the values around them; hold the last value at the ends
export function fillGaps(x) {
  const out = x.slice(),
    n = x.length;
  let i = 0;
  while (i < n) {
    if (out[i] !== null) {
      i++;
      continue;
    }
    let j = i;
    while (j < n && out[j] === null) j++;
    const a = i - 1, b = j; // prettier-ignore
    for (let k = i; k < j; k++) {
      if (a < 0 && b >= n) out[k] = 0;
      else if (a < 0) out[k] = out[b];
      else if (b >= n) out[k] = out[a];
      else {
        const t = (k - a) / (b - a);
        out[k] = out[a] + (out[b] - out[a]) * t * t * (3 - 2 * t);
      }
    }
    i = j;
  }
  return out;
}

// Switch with two thresholds and a shortest time, so it never flickers
export class Latch {
  constructor(on, off, hold = 0.1) {
    Object.assign(this, { on, off, hold, state: false, since: -9 });
  }
  update(v, t) {
    const want = this.state ? v > this.off : v > this.on;
    if (want !== this.state && t - this.since >= this.hold) {
      this.state = want;
      this.since = t;
    }
    return this.state;
  }
}
