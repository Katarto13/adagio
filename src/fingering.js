// A suggested fingering for one hand of a piano part.
//
// Ported from Orfeo (https://github.com/Squarebow/Orfeo, commit f2dfada),
// src/practice/suggestFingering.ts.
// Copyright (C) 2026 SquareBow. Free software under the GNU General Public
// License, version 3 or (at your option) any later version, with no warranty:
// https://www.gnu.org/licenses/gpl-3.0.html
//
// Changed for Adagio, December 2026: plain JavaScript; it takes Adagio's notes;
// the hand is always a medium one; the song's key isn't given, so the minor
// scales' tables, which need it, are left out.
//
// The fingering that asks least of the hand over the whole piece: every
// possible finger for every note (and every finger shape for a chord) weighed
// note to note, and the cheapest path kept. The weights are the ergonomic
// rules of Parncutt, Sloboda, Clarke, Raekallio & Desain (1997, "An ergonomic
// model of keyboard fingering for melodic fragments") plus what method books
// teach: stay in position, no same finger on two different notes in a row, no
// awkward crossings, chords in their usual shapes. The idea of searching the
// whole piece for the least effort follows pianoplayer by Marco Musy (MIT).
//
// 1 is the thumb, 5 the little finger, in both hands. The left hand is worked
// out as a mirror of the right, its pitches turned round. It can't know the
// phrasing, the tempo or the player's hand: a teacher's fingering is better. Pure.

// Spans in semitones between two fingers of the right hand, the lower finger
// first: [MinPrac, MinComf, MinRel, MaxRel, MaxComf, MaxPrac] (Parncutt et al.
// 1997, table 1). Negative: the thumb passing under, a finger over the thumb.
const SPANS = {
  "1-2": [-5, -3, 1, 5, 8, 10],
  "1-3": [-4, -2, 3, 7, 10, 12],
  "1-4": [-3, -1, 5, 9, 12, 14],
  "1-5": [-1, 1, 7, 10, 13, 15],
  "2-3": [1, 1, 1, 2, 3, 5],
  "2-4": [1, 1, 3, 4, 5, 7],
  "2-5": [2, 2, 5, 6, 8, 10],
  "3-4": [1, 1, 1, 2, 2, 4],
  "3-5": [1, 1, 3, 4, 5, 7],
  "4-5": [1, 1, 1, 2, 3, 5],
};
const PASS = 3; // the thumb passing under, or a finger crossing over it

const BLACK = new Set([1, 3, 6, 8, 10]);
const WHITE_OF = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6];
const classOf = (pitch) => ((pitch % 12) + 12) % 12;
const whiteAt = (pitch) => Math.floor(pitch / 12) * 7 + WHITE_OF[classOf(pitch)]; // white keys from C-1 (a black key: the white one below it)
const isBlack = (pitch) => BLACK.has(classOf(pitch));

// The standard fingerings of the major scales, as in scale books: the finger on
// each note of the scale as it goes on over several octaves. A run of scale
// notes follows its table; its last note is left to the search.
const SCALES = {
  R: [
    "C1 D2 E3 F1 G2 A3 B4", "G1 A2 B3 C1 D2 E3 F#4", "D1 E2 F#3 G1 A2 B3 C#4", "A1 B2 C#3 D1 E2 F#3 G#4", "E1 F#2 G#3 A1 B2 C#3 D#4", "B1 C#2 D#3 E1 F#2 G#3 A#4",
    "F1 G2 A3 Bb4 C1 D2 E3", "Bb4 C1 D2 Eb3 F1 G2 A3", "Eb3 F1 G2 Ab3 Bb4 C1 D2", "Ab3 Bb4 C1 Db2 Eb3 F1 G2", "Db2 Eb3 F1 Gb2 Ab3 Bb4 C1", "F#2 G#3 A#4 B1 C#2 D#3 F1",
  ],
  L: [
    "C1 D4 E3 F2 G1 A3 B2", "G1 A4 B3 C2 D1 E3 F#2", "D1 E4 F#3 G2 A1 B3 C#2", "A1 B4 C#3 D2 E1 F#3 G#2", "E1 F#4 G#3 A2 B1 C#3 D#2", "B4 C#3 D#2 E1 F#4 G#3 A#2",
    "F1 G4 A3 Bb2 C1 D3 E2", "Bb3 C2 D1 Eb4 F3 G2 A1", "Eb3 F2 G1 Ab4 Bb3 C2 D1", "Ab3 Bb2 C1 Db4 Eb3 F2 G1", "Db3 Eb2 F1 Gb4 Ab3 Bb2 C1", "F#4 G#3 A#2 B1 C#3 D#2 F1",
  ],
};
const LETTERS = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
const readScale = (row) => new Map(row.split(" ").map((x) => [classOf(LETTERS[x[0]] + (x.includes("#") ? 1 : x.includes("b") ? -1 : 0)), +x.at(-1)]));
const TABLES = { R: SCALES.R.map(readScale), L: SCALES.L.map(readScale) };
const SCALE_PULL = 3; // how much a finger that matches its scale's table is preferred
const SCALE_RUN = 6; // the shortest run that counts as a scale
// The table for a run of these pitch classes: the one major scale that holds them all, else none.
function scaleTable(classes, hand) {
  const fit = TABLES[hand].filter((table) => classes.every((pc) => table.has(pc)));
  return fit.length === 1 ? fit[0] : null;
}

const CHORD_SEC = 0.03; // notes this close together are one moment (a chord)
const FAST_REPEAT = 0.14; // a key struck again this soon is a fast repeat (sixteenths at about 110)
const LIFT_SEC = 0.35; // a rest or a long note this long frees the hand to move anywhere
const HELD_LOOKBACK = 16; // how many moments back a held note is looked for

// The cost of one finger to the next, `d` semitones apart (mirrored pitch), the
// hand still in place; Infinity when it can't be done without lifting.
function pairCost(f1, f2, d, b1, b2) {
  if (f1 === f2) return d === 0 ? 0 : Infinity;
  const lo = Math.min(f1, f2);
  const hi = Math.max(f1, f2);
  const iv = f1 < f2 ? d : -d; // from the lower finger to the higher one
  const [minP, minC, minR, maxR, maxC, maxP] = SPANS[`${lo}-${hi}`];
  const thumb = lo === 1;
  // The thumb passing under (or a finger crossing over it): the thumb's key is
  // then the higher one. Worth it only when the hand has to travel (a scale),
  // up to about a 6th; easy from a black key, hard onto one.
  if (thumb && iv < 0) {
    // Never under the little finger; from the 4th only now and then (F major).
    if (hi === 5 || iv < -9) return Infinity;
    const [bThumb, bOther] = f1 === 1 ? [b1, b2] : [b2, b1];
    return PASS + 0.6 * -iv + (hi === 4 ? 1 : 0) + (bThumb && !bOther ? 2 : 0);
  }
  if (iv > maxP || iv < minP) return Infinity;
  let c = 0;
  if (iv > maxC) c += 2 * (iv - maxC);
  if (iv < minC) c += 2 * (minC - iv);
  if (iv > maxR) c += iv - maxR; // (Parncutt weighs 2 without the thumb; 1 keeps arpeggio thirds natural)
  if (iv < minR) c += (thumb ? 2 : 1) * (minR - iv);
  // 3 then 4, or 4 then 3 with 4 on a black key above a white 3: awkward.
  if (f1 === 3 && f2 === 4) c += 1;
  if (lo === 3 && hi === 4 && ((f1 === 4 && b1 && !b2) || (f2 === 4 && b2 && !b1))) c += 1;
  return c;
}

// The cost of a finger on a key, wherever it comes from.
function placeCost(f, black, prevBlack) {
  let c = 0;
  if (f === 4 || f === 5) c += 0.5; // weaker fingers
  if (f === 1 && black) c += 1 + (prevBlack === false ? 2 : 0);
  if (f === 5 && black) c += prevBlack === false ? 2 : 0;
  return c;
}

// Every way to put fingers on a moment's notes (low to high, fingers rising).
function shapes(m) {
  const k = m.pitch.length;
  const out = [];
  const more = (start, held) => {
    if (held.length === k) return void out.push(held);
    for (let f = start; f <= 5 - (k - held.length - 1); f++) if (!m.fixed[held.length] || m.fixed[held.length] === f) more(f + 1, [...held, f]);
  };
  more(1, []);
  return out;
}

// A chord's own cost: the stretch between neighbouring fingers.
function shapeCost(m, sh) {
  let c = 0;
  if (m.scale !== undefined && sh[0] === m.scale) c -= SCALE_PULL; // the scale book's finger
  // The usual shapes (1-3-5, 5-3-1): fingers as far apart as the keys, within the hand.
  for (let i = 1; i < sh.length; i++) c += 0.6 * Math.abs(sh[i] - sh[i - 1] - Math.min(4, Math.abs(m.white[i] - m.white[i - 1])));
  for (let i = 0; i < sh.length; i++) c += placeCost(sh[i], m.black[i], null);
  for (let i = 1; i < sh.length; i++) c += pairCost(sh[i - 1], sh[i], m.pitch[i] - m.pitch[i - 1], m.black[i - 1], m.black[i]);
  return c;
}

// From one moment's shape to the next.
function moveCost(a, sa, b, sb) {
  const lifted = b.time - a.end >= LIFT_SEC || b.time - a.time >= LIFT_SEC * 2.5;
  const fast = b.time - a.time < FAST_REPEAT;
  // A finger still holding its key can't play another one.
  for (let i = 0; i < sa.length; i++) {
    if (a.ends[i] <= b.time + CHORD_SEC) continue;
    for (let j = 0; j < sb.length; j++) if (sb[j] === sa[i] && b.pitch[j] !== a.pitch[i]) return Infinity;
  }
  // The outer notes lead the hand: the lowest and the highest of each moment.
  const pairs = [[0, 0]];
  if (sa.length > 1 || sb.length > 1) pairs.push([sa.length - 1, sb.length - 1]);
  let c = 0;
  for (const [i, j] of pairs) {
    const d = b.pitch[j] - a.pitch[i];
    if (d === 0 && sa.length === 1 && sb.length === 1) {
      // The same key again: at a calm pace the same finger; quickly repeated,
      // the fingers take turns inwards (3-2-1, 4-3-2-1).
      c += sa[i] === sb[j] ? (fast ? 1.5 : 0) : fast ? (sb[j] === sa[i] - 1 ? 0.2 : 1) : 2.5;
      continue;
    }
    let pc = pairCost(sa[i], sb[j], d, a.black[i], b.black[j]);
    if (sa[i] === sb[j] && d !== 0) pc = lifted ? 3 + Math.abs(d) * 0.1 : Infinity; // same finger, another key: only after lifting the hand
    // Staying in position: the fingers as far apart as the keys.
    else if (Number.isFinite(pc) && (sb[j] - sa[i]) * d > 0) pc += 0.3 * Math.abs(Math.abs(sb[j] - sa[i]) - Math.min(4, Math.abs(b.white[j] - a.white[i])));
    if (!Number.isFinite(pc)) pc = lifted ? 4 + Math.min(12, Math.abs(d)) * 0.25 : Infinity;
    else if (lifted) pc *= 0.3;
    c += pc;
  }
  c /= pairs.length;
  // The thumb or little finger on a black key, next to white ones (Parncutt).
  c += placeCost(sb[0], b.black[0], a.black[0]) - placeCost(sb[0], b.black[0], null);
  if (a.black[0] && !b.black[0] && (sa[0] === 1 || sa[0] === 5)) c += 2;
  return c;
}

// Whether `sb` puts a finger that still holds an earlier key (on the path ending
// in state `p` of the previous moment) onto another key.
function heldClash(held, p, sb, m, seg, S, back) {
  // The states along the path, from the previous moment back to the oldest held one.
  let state = p;
  const stateAt = new Map([[seg.length - 1, p]]);
  const oldest = Math.min(...held.map((h) => h[0]));
  for (let v = seg.length - 1; v > oldest; v--) {
    state = back[v][state];
    if (state < 0) return false;
    stateAt.set(v - 1, state);
  }
  return held.some(([u, i]) => sb.some((f, j) => f === S[u][stateAt.get(u)][i] && m.pitch[j] !== seg[u].pitch[i]));
}

/**
 * Suggested fingers for one hand's notes (in any order): 1 to 5 for each, or
 * undefined where none can be given (more than five notes at once). Notes that
 * have a finger keep it, and the rest is worked out around them.
 * @param {{ start: number, end: number, pitch: number, finger?: number }[]} notes times in seconds, whole pitches
 * @param {"L" | "R"} hand
 * @returns {(number | undefined)[]}
 */
export function suggestFingering(notes, hand) {
  const out = notes.map((n) => n.finger);
  const order = notes.map((_, i) => i).sort((a, b) => notes[a].start - notes[b].start || notes[a].pitch - notes[b].pitch);
  const mirror = (pitch) => (hand === "R" ? pitch : -pitch);

  // The moments, each a chain broken where a moment can't be fingered.
  const chains = [[]];
  for (let i = 0; i < order.length; ) {
    let j = i;
    while (j < order.length && notes[order[j]].start - notes[order[i]].start < CHORD_SEC) j++;
    const idx = order.slice(i, j);
    i = j;
    // One key once; low to high in the hand's own direction.
    const byKey = new Map();
    for (const k of idx) if (!byKey.has(notes[k].pitch) || notes[k].finger) byKey.set(notes[k].pitch, k);
    const keys = [...byKey.values()].sort((a, b) => mirror(notes[a].pitch) - mirror(notes[b].pitch));
    if (keys.length > 5) {
      chains.push([]);
      continue;
    }
    const mine = keys.map((k) => notes[k]);
    chains.at(-1).push({
      idx: keys,
      pitch: mine.map((n) => mirror(n.pitch)),
      white: mine.map((n) => whiteAt(n.pitch)),
      black: mine.map((n) => isBlack(n.pitch)),
      time: mine[0].start,
      ends: mine.map((n) => n.end),
      end: Math.max(...idx.map((k) => notes[k].end)),
      fixed: mine.map((n) => n.finger),
    });
  }

  // Scale runs: single notes stepping the same way, long enough, all in one
  // scale. Their inner notes get the table's finger.
  for (const chain of chains) {
    for (let i = 0; i < chain.length; ) {
      let j = i + 1;
      let way = 0;
      while (j < chain.length && chain[j].pitch.length === 1 && chain[j - 1].pitch.length === 1) {
        const d = chain[j].pitch[0] - chain[j - 1].pitch[0];
        if (Math.abs(d) < 1 || Math.abs(d) > 3 || (way && Math.sign(d) !== way)) break;
        way = Math.sign(d);
        j++;
      }
      if (j - i >= SCALE_RUN) {
        const classes = chain.slice(i, j).map((m) => classOf(mirror(m.pitch[0])));
        const table = scaleTable(classes, hand);
        // The first note too, unless the table gives it 4 or 5: a scale begins on a lower finger.
        if (table) for (let u = i; u < j - 1; u++) if (u > i || table.get(classes[0]) < 4) chain[u].scale = table.get(classes[u - i]);
      }
      i = Math.max(i + 1, j - 1);
    }
  }

  for (const chain of chains) {
    // The cheapest path (Viterbi), in stretches: where nothing can follow (a jump
    // too far with no time to lift the hand) a fresh stretch starts.
    for (let from = 0; from < chain.length; ) {
      const seg = [chain[from]];
      const S = [shapes(chain[from])];
      let cost = S[0].map((sh) => shapeCost(chain[from], sh));
      const back = [S[0].map(() => -1)];
      let t = from + 1;
      for (; t < chain.length; t++) {
        const m = chain[t];
        // The notes held from further back: their fingers stay on them.
        const held = [];
        for (let u = seg.length - 2; u >= Math.max(0, seg.length - 1 - HELD_LOOKBACK); u--) seg[u].ends.forEach((e, i) => e > m.time + CHORD_SEC && held.push([u, i]));
        const shs = shapes(m);
        const next = [];
        const via = [];
        for (const sb of shs) {
          const own = shapeCost(m, sb);
          let best = Infinity;
          let arg = -1;
          if (Number.isFinite(own))
            for (let p = 0; p < cost.length; p++) {
              if (!Number.isFinite(cost[p]) || (held.length && heldClash(held, p, sb, m, seg, S, back))) continue;
              const c = cost[p] + moveCost(seg.at(-1), S.at(-1)[p], m, sb);
              if (c < best) [best, arg] = [c, p];
            }
          next.push(best + own);
          via.push(arg);
        }
        if (!next.some(Number.isFinite)) break;
        seg.push(m);
        S.push(shs);
        cost = next;
        back.push(via);
      }
      // Back along it. (A moment no hand can play at all gets no numbers.)
      const least = Math.min(...cost);
      let state = Number.isFinite(least) ? cost.indexOf(least) : -1;
      for (let u = seg.length - 1; u >= 0 && state >= 0; u--) {
        seg[u].idx.forEach((k, i) => (out[k] ||= S[u][state][i]));
        state = back[u][state];
      }
      from = t;
    }
  }
  // Notes sharing a key in a moment (doubled) take that key's finger.
  order.forEach((k, i) => {
    if (out[k] !== undefined) return;
    const same = (o) => out[o] !== undefined && notes[o].pitch === notes[k].pitch;
    let twin;
    for (let j = i - 1; j >= 0 && notes[k].start - notes[order[j]].start < CHORD_SEC; j--) if (same(order[j])) twin = order[j];
    for (let j = i + 1; twin === undefined && j < order.length && notes[order[j]].start - notes[k].start < CHORD_SEC; j++) if (same(order[j])) twin = order[j];
    if (twin !== undefined) out[k] = out[twin];
  });
  return out;
}
