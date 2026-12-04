// Nonogram solver — my own implementation.
// Reads every puzzle under <input>/<id>/puzzle.txt and writes
// <output>/<id>/solution.txt ('#' filled, '.' empty).
// Input/output dirs come from MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
// (default /input and /output, the grader's paths).
//
// Method: exact line solving by forward/backward placement DP, propagated
// to a fixed point; then full probing (try every unknown cell both ways and
// keep what both trials agree on, or rule out the contradicting value);
// then depth-first search branching on the most constrained line.
// All search is bounded by counted work (line solves), never by the clock,
// so two runs on the same set produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(' ').map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// One line, solved exactly. Scratch buffers are reused across calls (a line
// solve never calls itself, so sharing them is safe).
// `line` holds UNKNOWN/FILLED/EMPTY, `clue` the block lengths. Writes into
// `out` the value forced in every completion (UNKNOWN when both values are
// possible). Returns false on contradiction.
// ---------------------------------------------------------------------------
const MAXL = 128;
const MAXK = 80;
const _preE = new Int32Array(MAXL + 1);
const _preF = new Int32Array(MAXL + 1);
const _fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const _bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));

function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;

  for (let i = 0; i < L; i++) {
    _preE[i + 1] = _preE[i] + (line[i] === EMPTY ? 1 : 0);
    _preF[i + 1] = _preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const hasEmpty = (a, b) => _preE[b] - _preE[a] > 0;
  const hasFilled = (a, b) => _preF[b] - _preF[a] > 0;

  // fwd[j][i] = blocks 0..j-1 can be placed inside [0, i).
  _fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) _fwd[i] = hasFilled(0, i) ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      // Cell i-1 stays empty: j blocks already fit in [0, i-1).
      let ok = _fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        // Block j-1 ends at i: it occupies [i-len, i).
        const s = i - len;
        if (s >= 0 && !hasEmpty(s, i)) {
          if (j === 1) ok = _fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && _fwd[prev + s - 1] === 1;
        }
      }
      _fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (_fwd[k * W1 + L] !== 1) return false;

  // bwd[j][i] = blocks j..k-1 can be placed inside [i, L).
  _bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) _bwd[k * W2 + i] = hasFilled(i, L) ? 0 : 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      // Cell i stays empty: blocks j.. fit in [i+1, L).
      let ok = line[i] !== FILLED && _bwd[base + i + 1] === 1;
      if (!ok) {
        // Block j starts at i: it occupies [i, i+len).
        const e = i + len;
        if (e <= L && !hasEmpty(i, e)) {
          if (j === k - 1) ok = _bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && _bwd[next + e + 1] === 1;
        }
      }
      _bwd[base + i] = ok ? 1 : 0;
    }
  }

  // For every cell, can it be empty? Can it be filled?
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) {
      out[c] = line[c];
      continue;
    }
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (_fwd[j * W1 + c] === 1 && _bwd[j * W2 + c + 1] === 1) {
        canEmpty = true;
        break;
      }
    }
    let canFill = false;
    for (let j = 0; j < k && !canFill; j++) {
      const len = clue[j];
      const lo = Math.max(0, c - len + 1);
      const hi = Math.min(c, L - len);
      for (let s = lo; s <= hi; s++) {
        const e = s + len;
        if (hasEmpty(s, e)) continue;
        const left = j === 0 ? _fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && _fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const right = j === k - 1 ? _bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && _bwd[(j + 1) * W2 + e + 1] === 1;
        if (right) {
          canFill = true;
          break;
        }
      }
    }
    if (!canEmpty && !canFill) return false;
    out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Whole-grid propagation to a fixed point.
// `work` is a {n} counter of line solves spent (the budget unit).
// Returns 'solved' | 'stuck' | 'contradiction'.
// ---------------------------------------------------------------------------
function propagate(puzzle, grid, work, budget, dirtyRows, dirtyCols) {
  const W = puzzle.width;
  const H = puzzle.height;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (;;) {
    let moved = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > budget) return 'stuck';
      if (!solveLine(rowBuf, puzzle.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          moved = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > budget) return 'stuck';
      if (!solveLine(colBuf, puzzle.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          moved = true;
        }
      }
    }
    if (!moved) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return isSolved(puzzle, grid) ? 'solved' : 'contradiction';
}

function isSolved(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const lineClue = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), puzzle.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), puzzle.cols[x])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// One trial: copy the grid, set one cell, propagate from that cell's lines.
function trial(puzzle, grid, cell, value, work, budget) {
  const W = puzzle.width;
  const H = puzzle.height;
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const status = propagate(puzzle, g, work, budget, dr, dc);
  return { grid: g, status };
}

// ---------------------------------------------------------------------------
// Probing: for every unknown cell, try both values. A value that
// contradicts is ruled out; cells both trials agree on are set. Repeats
// until a full pass changes nothing.
// ---------------------------------------------------------------------------
function probe(puzzle, grid, work, budget) {
  let status = propagate(puzzle, grid, work, budget);
  if (status !== 'stuck' || work.n > budget) return status;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED, work, budget);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(puzzle, grid, cell, EMPTY, work, budget);
      if (work.n > budget) return 'stuck';
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
      } else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const s = propagate(puzzle, grid, work, budget);
          if (s !== 'stuck') return s;
          moved = true;
        }
      }
      if (work.n > budget) return 'stuck';
    }
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Branch choice: first unknown cell of the line (row or column) with the
// fewest unknown cells.
// ---------------------------------------------------------------------------
function branchCell(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Depth-first search. Probing at the root is what cracks the small and
// medium grids (it settles i005 outright); on the big random grids it
// settles almost nothing and just burns the budget before any branching
// happens, so it runs only up to medium size.
function search(puzzle, grid, work, budget, depth) {
  let status = propagate(puzzle, grid, work, budget);
  if (work.n > budget) return null;
  if (status === 'contradiction') return null;
  if (status === 'solved') return grid;
  if (depth === 0 && grid.length <= 2600) {
    status = probe(puzzle, grid, work, budget);
    if (work.n > budget) return null;
    if (status === 'contradiction') return null;
    if (status === 'solved') return grid;
  }
  const cell = branchCell(puzzle, grid);
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const found = search(puzzle, g, work, budget, depth + 1);
    if (found) return found;
    if (work.n > budget) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (mulberry32) and a puzzle hash for seeding it.
// No Math.random, no clock: identical input always gives identical output.
// ---------------------------------------------------------------------------
function mulberry32(a) {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashPuzzle(puzzle) {
  let h = 2166136261;
  const mix = (n) => {
    h ^= n & 0xff;
    h = Math.imul(h, 16777619);
    h ^= (n >> 8) & 0xff;
    h = Math.imul(h, 16777619);
  };
  mix(puzzle.width);
  mix(puzzle.height);
  for (const c of [...puzzle.rows, ...puzzle.cols]) for (const b of c) mix(b + 1);
  return h | 0;
}

// ---------------------------------------------------------------------------
// Clue automaton: states are (j, r) — j blocks finished, r cells of block j
// filled so far (r = 0: between blocks). trans0/trans1 give the next state
// for an empty / filled cell, or -1. `accept` marks states that finish a
// line exactly.
// ---------------------------------------------------------------------------
function buildAutomaton(clue) {
  const k = clue.length;
  const index = new Map();
  const js = [];
  const rs = [];
  for (let j = 0; j <= k; j++) {
    const maxR = j < k ? clue[j] : 0;
    for (let r = 0; r <= maxR; r++) {
      index.set(j * 1000 + r, js.length);
      js.push(j);
      rs.push(r);
    }
  }
  const S = js.length;
  const trans0 = new Int32Array(S).fill(-1);
  const trans1 = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let s = 0; s < S; s++) {
    const j = js[s];
    const r = rs[s];
    if (r === 0) trans0[s] = index.get(j * 1000);
    else if (r === clue[j]) trans0[s] = index.get((j + 1) * 1000);
    if (r === 0) trans1[s] = j < k ? index.get(j * 1000 + 1) : -1;
    else if (r < clue[j]) trans1[s] = index.get(j * 1000 + (r + 1));
    accept[s] = (j === k && r === 0) || (j === k - 1 && r === clue[k - 1]) ? 1 : 0;
  }
  return { S, trans0, trans1, accept, start: index.get(0) };
}

// ---------------------------------------------------------------------------
// Beam search over rows, scored by (log) number of column completions.
// Rows are placed top to bottom. For each column we keep the set of
// automaton states reachable by the rows placed so far, and a table
// logCount[m][s] = log of the number of ways state s can still finish the
// column with m rows left. A partial grid's score is the sum over columns
// of the log of its remaining completions: placements that keep the
// columns' options open score higher. Each row, every beam state is
// expanded with a few sampled placements (uniform among the ones that
// keep every column completable) and only the best-scoring states survive.
// Deterministic: all randomness comes from the seeded PRNG.
// ---------------------------------------------------------------------------
function beamSolve(puzzle, seedBase, budget, beamWidth, perState, stat) {
  const W = puzzle.width;
  const H = puzzle.height;

  const colAuto = puzzle.cols.map(buildAutomaton);
  // log-count completion tables per column.
  const colLog = colAuto.map((a) => {
    const lg = new Float64Array((H + 1) * a.S);
    for (let s = 0; s < a.S; s++) lg[s] = a.accept[s] ? 0 : -Infinity;
    for (let m = 1; m <= H; m++) {
      for (let s = 0; s < a.S; s++) {
        let v = -Infinity;
        const t0 = a.trans0[s];
        if (t0 >= 0) v = lg[(m - 1) * a.S + t0];
        const t1 = a.trans1[s];
        if (t1 >= 0) {
          const w = lg[(m - 1) * a.S + t1];
          if (w !== -Infinity) v = v === -Infinity ? w : Math.max(v, w) + Math.log1p(Math.exp(-Math.abs(v - w)));
        }
        lg[m * a.S + s] = v;
      }
    }
    return lg;
  });
  const rowAuto = puzzle.rows.map(buildAutomaton);

  const freshColSets = () =>
    colAuto.map((a) => {
      const set = new Uint8Array(a.S);
      set[a.start] = 1;
      return set;
    });

  // Values allowed in each cell of row y, given the current column sets:
  // bit 1 = empty allowed, bit 2 = filled allowed. (Uses the boolean
  // completion table, derived from the log table's finite entries.)
  // Writes into `into` so the lookahead can use a second array.
  const allowed = new Uint8Array(W);
  const allowedNext = new Uint8Array(W);
  const computeAllowedInto = (y, colSets, into) => {
    const remain = H - y - 1;
    for (let x = 0; x < W; x++) {
      const a = colAuto[x];
      const set = colSets[x];
      const lg = colLog[x];
      let bits = 0;
      for (let s = 0; s < a.S; s++) {
        if (!set[s]) continue;
        const t0 = a.trans0[s];
        if (t0 >= 0 && lg[remain * a.S + t0] !== -Infinity) bits |= 1;
        const t1 = a.trans1[s];
        if (t1 >= 0 && lg[remain * a.S + t1] !== -Infinity) bits |= 2;
        if (bits === 3) break;
      }
      into[x] = bits;
    }
  };
  const computeAllowed = (y, colSets) => computeAllowedInto(y, colSets, allowed);

  // Backward placement counts for row y under the per-cell values in
  // `allow`. Fills the table `tbl`; returns the number of placements
  // (capped at 1e15), 0 when the row cannot be placed at all. The sampler
  // and the lookahead use separate tables so they never clobber each other.
  const cnt = new Float64Array((W + 1) * 128);
  const cnt2 = new Float64Array((W + 1) * 128);
  const countRowPlacements = (y, allow, tbl) => {
    const a = rowAuto[y];
    const Sr = a.S;
    for (let s = 0; s < Sr; s++) tbl[W * Sr + s] = a.accept[s] ? 1 : 0;
    for (let pos = W - 1; pos >= 0; pos--) {
      const bits = allow[pos];
      for (let s = 0; s < Sr; s++) {
        let tot = 0;
        if (bits & 1) {
          const t = a.trans0[s];
          if (t >= 0) tot += tbl[(pos + 1) * Sr + t];
        }
        if (bits & 2) {
          const t = a.trans1[s];
          if (t >= 0) tot += tbl[(pos + 1) * Sr + t];
        }
        tbl[pos * Sr + s] = tot > 1e15 ? 1e15 : tot;
      }
    }
    return tbl[a.start];
  };

  // Sample one placement of row y uniformly among those the columns allow.
  // Callers must first fill `cnt` with countRowPlacements(y, allowed, cnt)
  // for this state; the walk below reuses that table without recomputing.
  const sampleRow = (y, rng) => {
    const a = rowAuto[y];
    const Sr = a.S;
    if (cnt[a.start] === 0) return null;
    const row = new Int8Array(W);
    let state = a.start;
    for (let pos = 0; pos < W; pos++) {
      const bits = allowed[pos];
      let w0 = 0;
      let w1 = 0;
      if (bits & 1) {
        const t = a.trans0[state];
        if (t >= 0) w0 = cnt[(pos + 1) * Sr + t];
      }
      if (bits & 2) {
        const t = a.trans1[state];
        if (t >= 0) w1 = cnt[(pos + 1) * Sr + t];
      }
      const pick = rng() * (w0 + w1);
      if (pick < w0) {
        row[pos] = 0;
        state = a.trans0[state];
      } else {
        row[pos] = 1;
        state = a.trans1[state];
      }
    }
    return row;
  };

  // Advance column sets by one placed row; returns fresh sets.
  const applyRow = (colSets, row) => {
    const out = new Array(W);
    for (let x = 0; x < W; x++) {
      const a = colAuto[x];
      const set = colSets[x];
      const next = new Uint8Array(a.S);
      const trans = row[x] === 0 ? a.trans0 : a.trans1;
      for (let s = 0; s < a.S; s++) if (set[s]) {
        const t = trans[s];
        if (t >= 0) next[t] = 1;
      }
      out[x] = next;
    }
    return out;
  };

  // Score of a column-set state with `remain` rows left to place.
  const logAdd = (a, b) => {
    if (a === -Infinity) return b;
    if (b === -Infinity) return a;
    return Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));
  };
  const scoreOf = (colSets, remain) => {
    let total = 0;
    for (let x = 0; x < W; x++) {
      const a = colAuto[x];
      const set = colSets[x];
      const lg = colLog[x];
      let v = -Infinity;
      for (let s = 0; s < a.S; s++) {
        if (set[s]) v = logAdd(v, lg[remain * a.S + s]);
      }
      if (v === -Infinity) return -Infinity;
      total += v;
    }
    return total;
  };

  let samples = 0;
  let restarts = 0;
  while (samples < budget) {
    const rng = mulberry32((seedBase + restarts * 2654435761) | 0);
    restarts++;
    let beam = [{ grid: new Int8Array(W * H), colSets: freshColSets(), score: 0 }];
    let dead = false;
    for (let y = 0; y < H; y++) {
      const cands = [];
      for (const st of beam) {
        computeAllowed(y, st.colSets);
        // One placement-count table per state; every sample reuses it.
        if (countRowPlacements(y, allowed, cnt) === 0) continue;
        let got = 0;
        // Keep sampling until this state yields `perState` placements that
        // leave the next row feasible, or the try cap is hit. (Only ~7% of
        // uniform row placements keep the next row placeable, so a fixed
        // small sample almost always starves the beam.)
        for (let k = 0; k < perState * 12 && got < perState; k++) {
          if (samples >= budget) break;
          const row = sampleRow(y, rng);
          samples++;
          if (!row) continue;
          const ns = applyRow(st.colSets, row);
          let sc = scoreOf(ns, H - y - 1);
          if (sc === -Infinity) continue;
          // 1-row lookahead: reward placements that leave the NEXT row many
          // feasible placements, and reject ones that kill it outright.
          if (y + 1 < H) {
            computeAllowedInto(y + 1, ns, allowedNext);
            const nc = countRowPlacements(y + 1, allowedNext, cnt2);
            if (nc === 0) continue;
            sc += Math.log(nc);
          }
          got++;
          const g = st.grid.slice();
          for (let x = 0; x < W; x++) g[y * W + x] = row[x] === 1 ? FILLED : EMPTY;
          cands.push({ grid: g, colSets: ns, score: sc });
        }
        if (samples >= budget) break;
      }
      if (cands.length === 0) {
        dead = true;
        break;
      }
      cands.sort((a, b) => b.score - a.score);
      beam = cands.slice(0, beamWidth);
    }
    if (!dead) {
      const g = beam[0].grid;
      if (stat) {
        stat.samples = samples;
        stat.restarts = restarts;
      }
      return isSolved(puzzle, g) ? g : null;
    }
    // Beam died out: restart with a fresh seed.
  }
  if (stat) {
    stat.samples = samples;
    stat.restarts = restarts;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Solve one puzzle. Budgets are counted in work units, never in seconds.
// ---------------------------------------------------------------------------
function solveOne(puzzle, id) {
  const cells = puzzle.width * puzzle.height;
  const grid = new Int8Array(cells);
  const work = { n: 0 };
  // Phase 1: propagation + probing + DFS. Fast on small and medium grids.
  const budget1 = cells <= 900 ? 60000 : cells <= 2600 ? 400000 : 40000;
  let found = search(puzzle, grid, work, budget1, 0);
  if (!found) {
    // Phase 2: beam search over rows, scored by remaining column options.
    const res = beamSolve(puzzle, hashPuzzle(puzzle), 12000, 32, 3, null);
    if (res) found = res;
  }
  return { grid: found ?? grid, solved: found !== null };
}

function gridText(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const rows = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main: solve every instance in the input dir.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solveOne(puzzle, id);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
