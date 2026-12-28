// Which hand plays each note of a piano part, by rules: a line between the
// hands that moves with the music. What the trained model (hands-model.js)
// starts from.
//
// Ported from Orfeo (https://github.com/Squarebow/Orfeo, commit f2dfada),
// src/utils/handAssignment.ts: assignHands and what it calls.
// Copyright (C) 2026 SquareBow. Free software under the GNU General Public
// License, version 3 or (at your option) any later version, with no warranty:
// https://www.gnu.org/licenses/gpl-3.0.html
//
// Changed for Adagio, December 2026: plain JavaScript; it takes Adagio's notes,
// already sorted, and writes `hand` and `confidence` on them; the options are
// their defaults; hands read from tracks or channels are left out (score.js
// does that: what comes here is one stream of notes). The numbers and the
// steps are Orfeo's, measured there on 74 scores: change none by feel.
//
//   1. A single melodic line (hardly ever two notes sounding together) stays
//      in one hand, chosen by register.
//   2. Otherwise a moving dividing line: notes at or above it are the right
//      hand's. At each moment the line is pulled toward the gap between the
//      low and high group of the notes around it; when only one hand plays,
//      register decides which. A Viterbi pass picks the path that best
//      balances that pull, how far the line moves, and what a hand can reach.
//   3. A second look at notes inside a right-hand run, and at the tune dipping
//      toward the left hand (`refine`).

/** @typedef {{ start: number, end: number, pitch: number, hand?: "L" | "R", confidence?: number }} HandNote times in seconds; `confidence`: 0 to 1, how clearly its hand won */

const MAX_SPAN = 15; // semitones a hand stretches with ease: a 10th
const MAX_FINGERS = 4; // notes of a chord a hand takes with ease
const CHORD_SEC = 0.02; // notes starting this close are one chord

// A single melodic line: the share of sounding time with two notes or more
// overlapping (by more than LINE_OVERLAP_SEC). Real two-hand parts: 43 % and up.
const SINGLE_LINE_MAX_POLY_SHARE = 0.15;
const LINE_OVERLAP_SEC = 0.05;
const SINGLE_LINE_MAX_RANGE = 24; // wider than this (5th to 95th percentile, semitones) is not one hand's

const WINDOW_SEC = 1.5; // the notes before and after a moment that set its target line
const MIN_GROUP_SEPARATION = 9; // semitones between the low and high group's averages to count as two hands
const REGISTER_SPLIT = 59; // one group alone: average at or above B3 is the right hand
const STRIDE_MAX_SHARED = 0.2; // share of chord moments that may also strike a bass note
const STRIDE_CHORD_MAX = 59; // the middle group's average is below this to be the left hand's chord
const THREE_GROUP_MIN_GAP = 12; // semitones between bass, chord and melody groups' averages
const TARGET_WEIGHT = 1; // per semitone the line sits away from its target
const MOVE_WEIGHT = 0.6; // per semitone the line moves from one moment to the next
const SPAN_WEIGHT = 2; // quadratic, per semitone a hand stretches past MAX_SPAN
const FINGER_WEIGHT = 3; // quadratic, per note a hand holds past MAX_FINGERS
// How often two neighbouring notes of one chord belong to different hands, by
// the interval between them (index: semitones, last: 13 or more).
const GAP_SPLIT_CHANCE = [0.38, 0.1, 0.08, 0.07, 0.08, 0.09, 0.23, 0.25, 0.36, 0.44, 0.58, 0.77, 0.24, 0.98];
const GAP_WEIGHT = 2;
const CONFIDENCE_SCALE = 5; // the cost margin at which confidence reaches 0.5

const average = (nums) => nums.reduce((s, v) => s + v, 0) / nums.length;

/**
 * Sets `hand` and `confidence` on each note (sorted by start; changed in
 * place). Answers whether another reading can help: not for a single line.
 * @param {HandNote[]} notes
 */
export function handsByRules(notes) {
  if (!notes.length) return false;
  const line = singleLineHand(notes);
  if (line) for (const n of notes) [n.hand, n.confidence] = [line, 1];
  else dividingLine(notes);
  return !line;
}

// A sung melody, a bass line: one hand plays it, so it is never split. Null
// when it isn't one, or there are too few notes to tell.
function singleLineHand(notes) {
  if (notes.length < 8) return null;
  const events = [];
  for (const n of notes) {
    const end = n.end - LINE_OVERLAP_SEC;
    if (end > n.start) events.push([n.start, 1], [end, -1]);
  }
  if (events.length < notes.length) return null; // most notes are too short to tell
  events.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let count = 0;
  let last = 0;
  let sounding = 0;
  let poly = 0;
  for (const [t, d] of events) {
    if (count >= 1) sounding += t - last;
    if (count >= 2) poly += t - last;
    count += d;
    last = t;
  }
  if (sounding <= 0 || poly / sounding >= SINGLE_LINE_MAX_POLY_SHARE) return null;
  const sorted = notes.map((n) => n.pitch).sort((a, b) => a - b);
  const p = (q) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
  if (p(0.95) - p(0.05) > SINGLE_LINE_MAX_RANGE) return null;
  return average(sorted) >= REGISTER_SPLIT ? "R" : "L";
}

/* ---------- The dividing line ---------- */

// The chords: { notes, pitches (low to high), time }.
function clustersOf(notes) {
  const clusters = [];
  for (const note of notes) {
    const cur = clusters.at(-1);
    if (cur && note.start - cur.time <= CHORD_SEC) cur.notes.push(note);
    else clusters.push({ notes: [note], pitches: [], time: note.start });
  }
  for (const c of clusters) c.pitches = c.notes.map((n) => n.pitch).sort((a, b) => a - b);
  return clusters;
}

// The best split of sorted pitches into a low and a high group (least spread
// within the groups): the line between them and the groups' averages.
function twoGroups(ps) {
  const n = ps.length;
  if (n < 2) return null;
  const pre = [0];
  const pre2 = [0];
  for (const p of ps) {
    pre.push(pre.at(-1) + p);
    pre2.push(pre2.at(-1) + p * p);
  }
  let best = null;
  for (let k = 1; k < n; k++) {
    if (ps[k] === ps[k - 1]) continue;
    const s1 = pre[k];
    const s2 = pre[n] - pre[k];
    const q1 = pre2[k];
    const q2 = pre2[n] - pre2[k];
    const v = q1 - (s1 * s1) / k + (q2 - (s2 * s2) / (n - k));
    if (!best || v < best.v) best = { v, line: (ps[k - 1] + ps[k]) / 2 + 0.5, low: s1 / k, high: s2 / (n - k) };
  }
  return best;
}

// The best split into a low, a middle and a high group, over the distinct
// pitches: the two lines between the groups and the groups' averages.
function threeGroups(ps) {
  const u = [];
  const c = [];
  for (const p of ps) {
    if (u.length && u.at(-1) === p) c[c.length - 1]++;
    else {
      u.push(p);
      c.push(1);
    }
  }
  const m = u.length;
  if (m < 3) return null;
  const N = [0];
  const S = [0];
  const Q = [0];
  for (let i = 0; i < m; i++) {
    N.push(N[i] + c[i]);
    S.push(S[i] + c[i] * u[i]);
    Q.push(Q[i] + c[i] * u[i] * u[i]);
  }
  const spread = (i, j) => {
    const s = S[j] - S[i];
    return Q[j] - Q[i] - (s * s) / (N[j] - N[i]);
  };
  const mean = (i, j) => (S[j] - S[i]) / (N[j] - N[i]);
  let best = null;
  for (let i = 1; i < m - 1; i++) {
    const lowSpread = spread(0, i);
    for (let j = i + 1; j < m; j++) {
      const v = lowSpread + spread(i, j) + spread(j, m);
      if (!best || v < best.v) best = { v, i, j };
    }
  }
  if (!best) return null;
  const { i, j } = best;
  return { line1: (u[i - 1] + u[i]) / 2 + 0.5, line2: (u[j - 1] + u[j]) / 2 + 0.5, low: mean(0, i), mid: mean(i, j), high: mean(j, m) };
}

// Where the line wants to be at each moment, from the notes around it: in the
// widest gap between two groups. An oom-pah or stride left hand (a bass note,
// then a chord around middle C, the melody above) fools that: the widest gap
// is bass to chord. But its bass and chord take turns, never struck together:
// with three clear groups, the middle one in the left hand's register and
// almost never struck with the low one, the line goes above it.
function targetLines(clusters, notes) {
  const target = [];
  let a = 0;
  let b = 0;
  let ca = 0;
  let cb = 0;
  for (const c of clusters) {
    while (a < notes.length && notes[a].start < c.time - WINDOW_SEC) a++;
    while (b < notes.length && notes[b].start <= c.time + WINDOW_SEC) b++;
    while (ca < clusters.length && clusters[ca].time < c.time - WINDOW_SEC) ca++;
    while (cb < clusters.length && clusters[cb].time <= c.time + WINDOW_SEC) cb++;
    const ps = [];
    for (let i = a; i < b; i++) ps.push(notes[i].pitch);
    ps.sort((x, y) => x - y);
    const g = twoGroups(ps);
    if (g && g.high - g.low >= MIN_GROUP_SEPARATION) {
      const three = threeGroups(ps);
      let line = g.line;
      if (three && three.mid < STRIDE_CHORD_MAX && three.mid - three.low >= THREE_GROUP_MIN_GAP && three.high - three.mid >= THREE_GROUP_MIN_GAP) {
        // Of the moments that strike a middle note, how many also strike a bass note.
        let withMid = 0;
        let withBoth = 0;
        for (let k = ca; k < cb; k++) {
          const cp = clusters[k].pitches;
          if (!cp.some((p) => p >= three.line1 && p < three.line2)) continue;
          withMid++;
          if (cp.some((p) => p < three.line1)) withBoth++;
        }
        if (withMid > 0 && withBoth / withMid <= STRIDE_MAX_SHARED) line = three.line2;
      }
      target.push(line);
    } else {
      // One hand only: register decides which, the line stays clear of it.
      target.push(average(ps) >= REGISTER_SPLIT ? Math.min(ps[0] - 1, REGISTER_SPLIT) : Math.max(ps.at(-1) + 1, REGISTER_SPLIT));
    }
  }
  return target;
}

// In place: f[s] = the least over t of f[t] + w·|s − t|, with that t in idx.
function distanceTransform(f, idx, w) {
  const S = f.length;
  for (let s = 0; s < S; s++) idx[s] = s;
  for (let s = 1; s < S; s++) if (f[s - 1] + w < f[s]) [f[s], idx[s]] = [f[s - 1] + w, idx[s - 1]];
  for (let s = S - 2; s >= 0; s--) if (f[s + 1] + w < f[s]) [f[s], idx[s]] = [f[s + 1] + w, idx[s + 1]];
}

function dividingLine(notes) {
  const clusters = clustersOf(notes);
  const target = targetLines(clusters, notes);

  // Line positions: notes at or above LO + s are the right hand's. From the
  // lowest note to one above the highest, so "all left" and "all right" exist.
  let minP = Infinity;
  let maxP = -Infinity;
  for (const n of notes) {
    if (n.pitch < minP) minP = n.pitch;
    if (n.pitch > maxP) maxP = n.pitch;
  }
  const LO = minP;
  const S = maxP - minP + 2;
  const K = clusters.length;

  const emission = (k, out) => {
    const ps = clusters[k].pitches;
    // The chord's gaps: every neighbouring pair kept in one hand, plus the
    // change for the one pair the line falls between.
    const together = [];
    const apart = [];
    let allTogether = 0;
    for (let q = 1; q < ps.length; q++) {
      const chance = GAP_SPLIT_CHANCE[Math.min(ps[q] - ps[q - 1], GAP_SPLIT_CHANCE.length - 1)];
      together.push(-Math.log(1 - chance));
      apart.push(-Math.log(chance));
      allTogether += together[q - 1];
    }
    let split = 0;
    for (let s = 0; s < S; s++) {
      const line = LO + s;
      while (split < ps.length && ps[split] < line) split++;
      const nL = split;
      const nR = ps.length - split;
      const overL = Math.max(0, (nL ? ps[nL - 1] - ps[0] : 0) - MAX_SPAN);
      const overR = Math.max(0, (nR ? ps.at(-1) - ps[split] : 0) - MAX_SPAN);
      const fL = Math.max(0, nL - MAX_FINGERS);
      const fR = Math.max(0, nR - MAX_FINGERS);
      const gap = split > 0 && split < ps.length ? allTogether - together[split - 1] + apart[split - 1] : allTogether;
      out[s] = TARGET_WEIGHT * Math.abs(line - target[k]) + SPAN_WEIGHT * (overL * overL + overR * overR) + FINGER_WEIGHT * (fL * fL + fR * fR) + GAP_WEIGHT * gap;
    }
  };

  // Forward (Viterbi), keeping each moment's emission for the way back.
  const em = [];
  const fwd = [];
  const back = [];
  for (let k = 0; k < K; k++) {
    const e = new Float64Array(S);
    emission(k, e);
    em.push(e);
    const cur = new Float64Array(S);
    const bk = new Int16Array(S);
    if (k === 0) cur.set(e);
    else {
      const f = Float64Array.from(fwd[k - 1]);
      distanceTransform(f, bk, MOVE_WEIGHT);
      for (let s = 0; s < S; s++) cur[s] = f[s] + e[s];
    }
    fwd.push(cur);
    back.push(bk);
  }

  // The best path.
  const path = new Int16Array(K);
  let s = 0;
  for (let i = 1; i < S; i++) if (fwd[K - 1][i] < fwd[K - 1][s]) s = i;
  for (let k = K - 1; k >= 0; k--) {
    path[k] = s;
    if (k > 0) s = back[k][s];
  }

  // Backward, for the confidence: how much more the cheapest path that splits
  // a moment's notes differently would cost.
  let bwd = new Float64Array(S);
  const tmpIdx = new Int16Array(S);
  for (let k = K - 1; k >= 0; k--) {
    const total = (pos) => fwd[k][pos] + bwd[pos];
    const ps = clusters[k].pitches;
    const splitAt = (pos) => {
      let c = 0;
      while (c < ps.length && ps[c] < LO + pos) c++;
      return c;
    };
    const chosen = path[k];
    const chosenSplit = splitAt(chosen);
    let alt = Infinity;
    for (let pos = 0; pos < S; pos++) if (splitAt(pos) !== chosenSplit) alt = Math.min(alt, total(pos));
    const margin = Math.max(0, alt - total(chosen));
    const confidence = Number.isFinite(margin) ? margin / (margin + CONFIDENCE_SCALE) : 1;
    for (const note of clusters[k].notes) [note.hand, note.confidence] = [note.pitch >= LO + chosen ? "R" : "L", confidence];
    if (k > 0) {
      const next = new Float64Array(S);
      for (let p = 0; p < S; p++) next[p] = em[k][p] + bwd[p];
      distanceTransform(next, tmpIdx, MOVE_WEIGHT);
      bwd = next;
    }
  }

  refine(clusters);
}

/* ---------- A second look, after the line ---------- */

// A: the left hand holds notes struck earlier and the right hand runs a figure
// around them: a new note between the right hand's notes just before and after
// is the right hand's, even when it dips close to the left hand.
const RUN_NEAR_SEC = 0.5;
const RUN_LEAP = 7; // within a 5th of the note
// B: the tune dipping toward the accompaniment. The right hand's top notes
// draw the tune's range; the left hand's top note of a moment inside it is the
// tune's, when the tune goes on just before and after, the left hand is busy
// lower down, and the note is nearer the tune's last note than the left hand's
// own (a tie stays left).
const TUNE_WIN_SEC = 1;
const TUNE_NEAR_SEC = 0.6;
const TUNE_MIN_NOTES = 3; // right-hand moments needed to draw a range
const TUNE_LH_BELOW = 5; // semitones

function refine(clusters) {
  const isL = (n) => n.hand === "L";
  const K = clusters.length;
  for (let k = 0; k < K; k++) {
    const c = clusters[k];
    // A
    for (const n of c.notes) {
      // Only the left hand's top note of the moment.
      if (!isL(n) || c.notes.some((m) => m !== n && m.pitch > n.pitch && isL(m))) continue;
      // The left hand already holds something below it, struck earlier.
      let held = false;
      for (let j = k - 1; j >= 0 && !held && c.time - clusters[j].time < 4; j--) held = clusters[j].notes.some((m) => isL(m) && m.pitch < n.pitch && m.end > c.time + 0.03);
      if (!held) continue;
      const near = (j) => clusters[j].notes.some((m) => !isL(m) && Math.abs(m.pitch - n.pitch) <= RUN_LEAP);
      let before = false;
      let after = false;
      for (let j = k - 1; j >= 0 && !before && c.time - clusters[j].time <= RUN_NEAR_SEC; j--) before = near(j);
      for (let j = k + 1; j < K && !after && clusters[j].time - c.time <= RUN_NEAR_SEC; j++) after = near(j);
      if (before && after) n.hand = "R";
    }
    // B
    for (const n of c.notes) {
      // The top of its moment, not doubled by another note.
      if (!isL(n) || c.notes.some((m) => m !== n && m.pitch >= n.pitch)) continue;
      const tune = [];
      let before = false;
      let after = false;
      const look = (j, near) => {
        const rs = clusters[j].notes.filter((m) => !isL(m));
        if (!rs.length) return false;
        tune.push(Math.max(...rs.map((m) => m.pitch)));
        return near;
      };
      for (let j = k - 1; j >= 0 && c.time - clusters[j].time <= TUNE_WIN_SEC; j--) if (look(j, c.time - clusters[j].time <= TUNE_NEAR_SEC)) before = true;
      for (let j = k + 1; j < K && clusters[j].time - c.time <= TUNE_WIN_SEC; j++) if (look(j, clusters[j].time - c.time <= TUNE_NEAR_SEC)) after = true;
      if (!before || !after || tune.length < TUNE_MIN_NOTES || n.pitch < Math.min(...tune)) continue;
      // The left hand busy lower down just before or after.
      const lower = (j) => clusters[j].notes.some((m) => isL(m) && m.pitch < n.pitch - TUNE_LH_BELOW);
      let busy = false;
      for (let j = k - 1; j >= 0 && !busy && c.time - clusters[j].time <= TUNE_NEAR_SEC; j--) busy = lower(j);
      for (let j = k + 1; j < K && !busy && clusters[j].time - c.time <= TUNE_NEAR_SEC; j++) busy = lower(j);
      if (!busy) continue;
      // Nearer the tune's last note than the left hand's own.
      let dL = Infinity;
      let dR = Infinity;
      const away = (notes) => Math.min(...notes.map((m) => Math.abs(m.pitch - n.pitch))); // no notes: Infinity
      for (let j = k - 1; j >= 0 && c.time - clusters[j].time <= TUNE_NEAR_SEC && (dL === Infinity || dR === Infinity); j--) {
        if (dL === Infinity) dL = away(clusters[j].notes.filter(isL));
        if (dR === Infinity) dR = away(clusters[j].notes.filter((m) => !isL(m)));
      }
      if (dL >= dR + 0.5) n.hand = "R";
    }
  }
}
