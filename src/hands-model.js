// Which hand plays each note of a piano part, read by a small trained network:
// it goes through the notes forwards and backwards, sees what the rules
// (hands-rules.js) say of each, and gives its own answer.
//
// Ported from Orfeo (https://github.com/Squarebow/Orfeo, commit f2dfada),
// src/utils/handModelFeatures.ts and src/utils/handModel.ts.
// Copyright (C) 2026 SquareBow. Free software under the GNU General Public
// License, version 3 or (at your option) any later version, with no warranty:
// https://www.gnu.org/licenses/gpl-3.0.html
//
// Changed for Adagio, December 2026: plain JavaScript in one file; it takes
// Adagio's notes, already sorted, and writes `hand` on them; how sure the
// answer is, which nothing here shows, is left out.
//
// The numbers it learned are vendor/orfeo-hands.js. They fit the features as
// they are worked out here: change one and the model must be trained again.

const FEATURES = 22;
const CHORD_SEC = 0.02; // as in hands-rules.js
const AROUND_SEC = 1.5; // as WINDOW_SEC there
const HELD_SEC = 0.03; // a note still sounding this long after another's start is held under it
const HELD_LOOKBACK = 4; // seconds back to look for held notes

const logTime = (s) => Math.log(Math.max(0, s) + 0.01) / 4.6; // 0.01 s: -1, 1 s: 0, about 100 s: 1

// One row of FEATURES numbers per note: where it sits on the keyboard, how
// long after the last one it comes, its place in its chord, the range of the
// notes around it, what is held under and over it, and what the rules say.
function noteFeatures(notes) {
  const N = notes.length;
  const out = new Float32Array(N * FEATURES);
  const ms = notes.map((n) => n.pitch);
  const ts = notes.map((n) => n.start);
  const ds = notes.map((n) => n.end - n.start);

  // The chords: runs of notes starting within CHORD_SEC of the run's first.
  const chordStart = new Int32Array(N);
  const chordEnd = new Int32Array(N);
  for (let i = 0; i < N; ) {
    let j = i;
    while (j < N && ts[j] - ts[i] <= CHORD_SEC) j++;
    chordStart.fill(i, i, j);
    chordEnd.fill(j, i, j);
    i = j;
  }

  let a = 0;
  let b = 0;
  for (let k = 0; k < N; k++) {
    const m = ms[k];
    const t = ts[k];
    const cs = chordStart[k];
    const ce = chordEnd[k];
    const prevOnset = cs > 0 ? ts[cs - 1] : t - 10;
    const nextOnset = ce < N ? ts[ce] : t + 10;

    // The notes around it.
    while (a < N && ts[a] < t - AROUND_SEC) a++;
    while (b < N && ts[b] <= t + AROUND_SEC) b++;
    const win = ms.slice(a, b).sort((x, y) => x - y);
    const pick = (p) => win[Math.min(win.length - 1, Math.floor(p * win.length))];
    const sum = win.reduce((s, v) => s + v, 0);

    // Held under and over it.
    let below = 0;
    let above = 0;
    for (let q = cs - 1; q >= 0 && t - ts[q] <= HELD_LOOKBACK; q--) {
      if (ts[q] + ds[q] <= t + HELD_SEC) continue;
      if (ms[q] < m) below++;
      else if (ms[q] > m) above++;
    }

    const { hand, confidence } = notes[k];
    const side = hand === "R" ? 1 : -1;
    const lower = k > cs ? m - ms[k - 1] : 0;
    const upper = k + 1 < ce ? ms[k + 1] - m : 0;
    out.set(
      [
        (m - 60) / 24,
        logTime(t - prevOnset),
        logTime(nextOnset - t),
        logTime(ds[k]),
        Math.min(ce - cs, 8) / 4,
        Math.min(k - cs, 6) / 4,
        Math.min(ce - 1 - k, 6) / 4,
        Math.min(lower, 24) / 12,
        Math.min(upper, 24) / 12,
        k > cs ? 1 : 0,
        k + 1 < ce ? 1 : 0,
        (win[0] - m) / 24,
        (win.at(-1) - m) / 24,
        (sum / win.length - m) / 24,
        (pick(0.25) - m) / 24,
        (pick(0.75) - m) / 24,
        Math.min(below, 8) / 4,
        Math.min(above, 8) / 4,
        side,
        confidence,
        side * confidence,
        Math.min(win.length, 60) / 30,
      ],
      k * FEATURES,
    );
  }
  return out;
}

// A half-precision number, from its 16 bits.
function fromHalf(h) {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}
function unpack(base64) {
  const bin = atob(base64);
  return Float64Array.from({ length: bin.length / 2 }, (_, i) => fromHalf(bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8)));
}

// a·b over n numbers, four at a time (four running sums keep the processor busy).
function dot(a, ao, b, bo, n) {
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  let s3 = 0;
  let i = 0;
  for (; i + 3 < n; i += 4) {
    s0 += a[ao + i] * b[bo + i];
    s1 += a[ao + i + 1] * b[bo + i + 1];
    s2 += a[ao + i + 2] * b[bo + i + 2];
    s3 += a[ao + i + 3] * b[bo + i + 3];
  }
  for (; i < n; i++) s0 += a[ao + i] * b[bo + i];
  return s0 + s1 + (s2 + s3);
}

// One direction of a GRU layer (PyTorch's gates: reset, update, new), over N
// rows of `size` numbers; its H numbers a row go in `out` from `offset`.
function runGru(g, input, size, N, H, out, offset, reverse) {
  const H3 = 3 * H;
  // The input's share of every gate, for every note at once.
  const gi = new Float64Array(N * H3);
  for (let t = 0; t < N; t++) for (let o = 0; o < H3; o++) gi[t * H3 + o] = g.bih[o] + dot(g.wih, o * size, input, t * size, size);
  const h = new Float64Array(H);
  const gh = new Float64Array(H3);
  for (let step = 0; step < N; step++) {
    const t = reverse ? N - 1 - step : step;
    for (let o = 0; o < H3; o++) gh[o] = g.bhh[o] + dot(g.whh, o * H, h, 0, H);
    const gr = t * H3;
    for (let k = 0; k < H; k++) {
      const r = 1 / (1 + Math.exp(-(gi[gr + k] + gh[k])));
      const z = 1 / (1 + Math.exp(-(gi[gr + H + k] + gh[H + k])));
      const n = Math.tanh(gi[gr + 2 * H + k] + r * gh[2 * H + k]);
      h[k] = (1 - z) * n + z * h[k];
      out[t * 2 * H + offset + k] = h[k];
    }
  }
}

/**
 * The model, from its packed numbers (vendor/orfeo-hands.js): a function that
 * sets `hand` anew on notes sorted by start then pitch, which have the rules'
 * `hand` and `confidence`.
 * @returns {(notes: import("./hands-rules.js").HandNote[]) => void}
 */
export function handModel({ embed: E, hidden: H, layers, tensors }) {
  const f = (name) => unpack(tensors[name][1]);
  const [inW, inB, outW, [outB]] = [f("inp.weight"), f("inp.bias"), f("out.weight"), f("out.bias")];
  const gru = (end) => ({ wih: f(`gru.weight_ih_${end}`), whh: f(`gru.weight_hh_${end}`), bih: f(`gru.bias_ih_${end}`), bhh: f(`gru.bias_hh_${end}`) });
  const grus = Array.from({ length: layers }, (_, l) => [gru(`l${l}`), gru(`l${l}_reverse`)]);
  return (notes) => {
    const N = notes.length;
    const x = noteFeatures(notes);
    let seq = new Float64Array(N * E);
    for (let t = 0; t < N; t++) {
      for (let o = 0; o < E; o++) {
        let s = inB[o];
        for (let i = 0; i < FEATURES; i++) s += inW[o * FEATURES + i] * x[t * FEATURES + i];
        seq[t * E + o] = s > 0 ? s : 0;
      }
    }
    let width = E;
    for (const [forwards, backwards] of grus) {
      const next = new Float64Array(N * 2 * H);
      runGru(forwards, seq, width, N, H, next, 0, false);
      runGru(backwards, seq, width, N, H, next, H, true);
      seq = next;
      width = 2 * H;
    }
    for (let t = 0; t < N; t++) {
      let s = outB;
      for (let i = 0; i < width; i++) s += outW[i] * seq[t * width + i];
      notes[t].hand = s >= 0 ? "R" : "L";
    }
  };
}
