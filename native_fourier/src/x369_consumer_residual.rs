//! P0.2–P0.8 Consumer-Sufficiency, Reverse-Solved F3 Readout, Signed Residual
//! Learning, 27-Term Trialectic Basis, Fibre Splitting, and Reversible Steering.
use std::collections::HashMap;

pub const STATE_WORDS: usize = 12; // 384 / 32
pub const STATE_WIDTH: usize = 384;

#[inline]
pub fn bal(x: i32) -> i32 {
    (x + 1).rem_euclid(3) - 1
}

/// Convert signed balanced trit {-1, 0, +1} to F3 {0, 1, 2} and back.
#[inline]
pub fn to_f3(t: i32) -> u8 {
    t.rem_euclid(3) as u8
}

#[inline]
pub fn from_f3(v: u8) -> i32 {
    match v % 3 {
        0 => 0,
        1 => 1,
        _ => -1,
    }
}

/// Unpack 12 SWAR uvec2 words (nz, pos) into 384 balanced trits {-1, 0, +1}.
pub fn unpack_swar_384(words: &[[u32; 2]]) -> [i32; STATE_WIDTH] {
    let mut out = [0i32; STATE_WIDTH];
    for (lane, &[nz, pos]) in words.iter().take(STATE_WORDS).enumerate() {
        for b in 0..32 {
            let mask = 1u32 << b;
            if (nz & mask) != 0 {
                out[lane * 32 + b] = if (pos & mask) != 0 { 1 } else { -1 };
            }
        }
    }
    out
}

pub fn encode_token_f3(mut tok: u32, lex_w: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(lex_w);
    for _ in 0..lex_w {
        out.push(to_f3((tok % 3) as i32 - 1));
        tok /= 3;
    }
    out
}

pub fn decode_token_f3(trits_f3: &[u8], vocab: u32) -> u32 {
    let mut tok = 0u32;
    let mut p3 = 1u32;
    for &v in trits_f3 {
        let d = (from_f3(v) + 1) as u32;
        tok += d * p3;
        p3 *= 3;
    }
    if tok >= vocab { tok % vocab } else { tok }
}

/// P0.2 Frozen causal multi-order context incumbent B(x) (4 -> 3 -> 2 -> 1 -> global).
pub struct FrozenContextIncumbent {
    pub vocab: u32,
    pub c4: HashMap<u64, u32>,
    pub c3: HashMap<u64, u32>,
    pub c2: HashMap<u64, u32>,
    pub c1: HashMap<u32, u32>,
    pub unigram: u32,
}

impl FrozenContextIncumbent {
    pub fn fit(windows: &[&[u32]], vocab: u32) -> Self {
        let mut h4: HashMap<u64, HashMap<u32, u32>> = HashMap::new();
        let mut h3: HashMap<u64, HashMap<u32, u32>> = HashMap::new();
        let mut h2: HashMap<u64, HashMap<u32, u32>> = HashMap::new();
        let mut h1: HashMap<u32, HashMap<u32, u32>> = HashMap::new();
        let mut hu: HashMap<u32, u32> = HashMap::new();

        for w in windows {
            for i in 1..w.len() {
                let y = w[i];
                let t1 = w[i - 1];
                *hu.entry(y).or_insert(0) += 1;
                *h1.entry(t1).or_default().entry(y).or_insert(0) += 1;
                if i >= 2 {
                    let k2 = ((w[i - 2] as u64) << 16) | (t1 as u64);
                    *h2.entry(k2).or_default().entry(y).or_insert(0) += 1;
                }
                if i >= 3 {
                    let k3 = ((w[i - 3] as u64) << 32) | ((w[i - 2] as u64) << 16) | (t1 as u64);
                    *h3.entry(k3).or_default().entry(y).or_insert(0) += 1;
                }
                if i >= 4 {
                    let k4 = ((w[i - 4] as u64) << 48) | ((w[i - 3] as u64) << 32) | ((w[i - 2] as u64) << 16) | (t1 as u64);
                    *h4.entry(k4).or_default().entry(y).or_insert(0) += 1;
                }
            }
        }
        let argmax_map = |m: HashMap<u32, u32>| -> u32 {
            m.into_iter().max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0))).map(|x| x.0).unwrap_or(0)
        };
        let c4 = h4.into_iter().map(|(k, m)| (k, argmax_map(m))).collect();
        let c3 = h3.into_iter().map(|(k, m)| (k, argmax_map(m))).collect();
        let c2 = h2.into_iter().map(|(k, m)| (k, argmax_map(m))).collect();
        let c1 = h1.into_iter().map(|(k, m)| (k, argmax_map(m))).collect();
        let unigram = argmax_map(hu);
        Self { vocab, c4, c3, c2, c1, unigram }
    }

    pub fn predict_window(&self, w: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(w.len().saturating_sub(1));
        for i in 1..w.len() {
            let t1 = w[i - 1];
            let p = if i >= 4 {
                let k4 = ((w[i - 4] as u64) << 48) | ((w[i - 3] as u64) << 32) | ((w[i - 2] as u64) << 16) | (t1 as u64);
                self.c4.get(&k4).copied()
            } else { None }
            .or_else(|| if i >= 3 {
                let k3 = ((w[i - 3] as u64) << 32) | ((w[i - 2] as u64) << 16) | (t1 as u64);
                self.c3.get(&k3).copied()
            } else { None })
            .or_else(|| if i >= 2 {
                let k2 = ((w[i - 2] as u64) << 16) | (t1 as u64);
                self.c2.get(&k2).copied()
            } else { None })
            .or_else(|| self.c1.get(&t1).copied())
            .unwrap_or(self.unigram);
            out.push(p);
        }
        out
    }
}

/// P0.3 Consumer-sufficiency ceiling: A_max(q) = (1/N) sum_z max_y N(z, y).
#[derive(Clone, Debug)]
pub struct ConsumerCeiling {
    pub total: usize,
    pub unique_states: usize,
    pub colliding_states: usize,
    pub max_exact: usize,
    pub a_max: f64,
}

pub fn measure_consumer_ceiling(keys: &[u64], targets: &[u32]) -> ConsumerCeiling {
    let mut table: HashMap<u64, HashMap<u32, usize>> = HashMap::new();
    for (&z, &y) in keys.iter().zip(targets.iter()) {
        *table.entry(z).or_default().entry(y).or_insert(0) += 1;
    }
    let unique_states = table.len();
    let mut colliding_states = 0usize;
    let mut max_exact = 0usize;
    for counts in table.values() {
        if counts.len() > 1 {
            colliding_states += 1;
        }
        max_exact += counts.values().copied().max().unwrap_or(0);
    }
    let total = targets.len();
    let a_max = if total == 0 { 0.0 } else { max_exact as f64 / total as f64 };
    ConsumerCeiling { total, unique_states, colliding_states, max_exact, a_max }
}

/// P0.7 Fibre-split gain Delta(r) = sum_{z,v} max_y N(z,v,y) - sum_z max_y N(z,y).
pub fn fibre_split_gain(base_keys: &[u64], observables: &[i32], targets: &[u32]) -> isize {
    let base = measure_consumer_ceiling(base_keys, targets);
    let refined_keys: Vec<u64> = base_keys.iter().zip(observables.iter())
        .map(|(&z, &r)| z.wrapping_mul(1315423911u64) ^ ((r + 2) as u64))
        .collect();
    let refined = measure_consumer_ceiling(&refined_keys, targets);
    refined.max_exact as isize - base.max_exact as isize
}

/// P0.6 Complete 27-term trialectic basis {a^i b^j c^k : i,j,k in {0,1,2}} over F3.
pub fn trialectic_27_features(a: i32, b: i32, c: i32) -> [u8; 27] {
    let mut out = [0u8; 27];
    let pows = |x: i32| -> [u8; 3] {
        let xf = to_f3(x);
        [1, xf, (xf * xf) % 3]
    };
    let pa = pows(a);
    let pb = pows(b);
    let pc = pows(c);
    let mut idx = 0;
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                out[idx] = (pa[i] * pb[j] * pc[k]) % 3;
                idx += 1;
            }
        }
    }
    out
}

/// P0.4 Exact F3 Gauss-Jordan solver for Phi * C = Y (mod 3).
/// Returns C as [n_features][n_outputs] in F3 {0, 1, 2}, plus rank.
pub fn solve_f3_linear(phi: &[Vec<u8>], y: &[Vec<u8>]) -> (Vec<Vec<u8>>, usize) {
    let n_rows = phi.len();
    if n_rows == 0 {
        return (vec![], 0);
    }
    let n_cols = phi[0].len();
    let n_out = y[0].len();
    let mut a = vec![vec![0u8; n_cols + n_out]; n_rows];
    for r in 0..n_rows {
        for c in 0..n_cols {
            a[r][c] = phi[r][c] % 3;
        }
        for o in 0..n_out {
            a[r][n_cols + o] = y[r][o] % 3;
        }
    }

    let mut pivot_row = 0usize;
    let mut pivot_cols = Vec::new();
    for col in 0..n_cols {
        if pivot_row >= n_rows { break; }
        let Some(sel) = (pivot_row..n_rows).find(|&r| a[r][col] != 0) else { continue; };
        a.swap(pivot_row, sel);
        let inv = if a[pivot_row][col] == 1 { 1 } else { 2 }; // inv in F3
        for j in col..(n_cols + n_out) {
            a[pivot_row][j] = (a[pivot_row][j] * inv) % 3;
        }
        for r in 0..n_rows {
            if r == pivot_row || a[r][col] == 0 { continue; }
            let factor = a[r][col];
            for j in col..(n_cols + n_out) {
                a[r][j] = (a[r][j] + 3 - (factor * a[pivot_row][j]) % 3) % 3;
            }
        }
        pivot_cols.push((col, pivot_row));
        pivot_row += 1;
    }

    let mut coeffs = vec![vec![0u8; n_out]; n_cols];
    for &(col, prow) in &pivot_cols {
        for o in 0..n_out {
            coeffs[col][o] = a[prow][n_cols + o];
        }
    }
    (coeffs, pivot_cols.len())
}

pub fn eval_f3_linear(phi: &[Vec<u8>], coeffs: &[Vec<u8>], targets: &[u32], lex_w: usize, vocab: u32) -> (usize, usize) {
    let mut exact = 0usize;
    let n_out = lex_w;
    for (row, &tgt) in phi.iter().zip(targets.iter()) {
        let mut pred_f3 = vec![0u8; n_out];
        for (c_idx, &xv) in row.iter().enumerate() {
            if xv == 0 { continue; }
            for o in 0..n_out {
                pred_f3[o] = (pred_f3[o] + xv * coeffs[c_idx][o]) % 3;
            }
        }
        if decode_token_f3(&pred_f3, vocab) == tgt {
            exact += 1;
        }
    }
    (exact, targets.len())
}

/// P0.8 Exact affine steering solver over F3:
/// Solve W_fix * delta = rhs (mod 3) AND W_keep * delta = 0 (mod 3).
/// Returns Ok(Some(delta)) if consistent, Ok(None) if inconsistent.
pub fn solve_affine_steering(
    w_fix: &[Vec<u8>],
    rhs: &[u8],
    w_keep: &[Vec<u8>],
) -> Option<Vec<i32>> {
    let n_fix = w_fix.len();
    let n_keep = w_keep.len();
    let n_rows = n_fix + n_keep;
    if n_rows == 0 {
        return Some(vec![]);
    }
    let n_cols = if n_fix > 0 { w_fix[0].len() } else { w_keep[0].len() };
    let mut mat = Vec::with_capacity(n_rows);
    let mut vec_rhs = Vec::with_capacity(n_rows);
    for (row, &r) in w_fix.iter().zip(rhs.iter()) {
        mat.push(row.clone());
        vec_rhs.push(vec![r % 3]);
    }
    for row in w_keep {
        mat.push(row.clone());
        vec_rhs.push(vec![0u8]);
    }

    // RREF on [mat | vec_rhs] to check consistency and extract particular solution delta_0
    let mut a = vec![vec![0u8; n_cols + 1]; n_rows];
    for r in 0..n_rows {
        for c in 0..n_cols { a[r][c] = mat[r][c] % 3; }
        a[r][n_cols] = vec_rhs[r][0] % 3;
    }
    let mut pivot_row = 0usize;
    let mut pivot_cols = Vec::new();
    for col in 0..n_cols {
        if pivot_row >= n_rows { break; }
        let Some(sel) = (pivot_row..n_rows).find(|&r| a[r][col] != 0) else { continue; };
        a.swap(pivot_row, sel);
        let inv = if a[pivot_row][col] == 1 { 1 } else { 2 };
        for j in col..=n_cols { a[pivot_row][j] = (a[pivot_row][j] * inv) % 3; }
        for r in 0..n_rows {
            if r == pivot_row || a[r][col] == 0 { continue; }
            let f = a[r][col];
            for j in col..=n_cols {
                a[r][j] = (a[r][j] + 3 - (f * a[pivot_row][j]) % 3) % 3;
            }
        }
        pivot_cols.push((col, pivot_row));
        pivot_row += 1;
    }
    for r in pivot_row..n_rows {
        if a[r][n_cols] != 0 {
            return None; // inconsistent
        }
    }
    let mut delta = vec![0i32; n_cols];
    for &(col, prow) in &pivot_cols {
        delta[col] = from_f3(a[prow][n_cols]);
    }
    Some(delta)
}

#[inline]
pub fn pack_residual_delta_u32(delta_16: &[i32; 16]) -> u32 {
    let mut out = 0u32;
    for (i, &v) in delta_16.iter().enumerate() {
        let c = if v > 0 { 1u32 } else if v < 0 { 2u32 } else { 0u32 };
        out |= c << (i * 2);
    }
    out
}

#[inline]
pub fn eval_mat_int_argmax(w_mat: &[[u8; 64]], pv: &[i32; 64]) -> usize {
    let mut best_c = 0usize;
    let mut best_s = i32::MIN;
    for (c, row) in w_mat.iter().enumerate() {
        let mut s = 0i32;
        for f in 0..64 {
            let wt = match row[f] % 3 { 1 => 1i32, 2 => -1i32, _ => 0i32 };
            s += wt * pv[f];
        }
        if s > best_s {
            best_s = s;
            best_c = c;
        }
    }
    best_c
}

/// Solve F3 affine steering while constraining BOTH winning and runner-up rows in W_keep,
/// and verifying exact integer argmax damaged_hits == 0 across all keep_states.
pub fn solve_affine_steering_argmax_safe(
    w_mat: &[[u8; 64]],
    tgt_slot: usize,
    pred_slot: usize,
    pv_fix: &[i32; 64],
    keep_states: &[([i32; 64], usize)],
) -> Option<(Vec<i32>, usize)> {
    if tgt_slot >= w_mat.len() || pred_slot >= w_mat.len() || tgt_slot == pred_slot {
        return None;
    }
    let mut w_diff = vec![0u8; 64];
    for f in 0..64 {
        w_diff[f] = (w_mat[tgt_slot][f] + 3 - (w_mat[pred_slot][f] % 3)) % 3;
    }
    let w_fix = vec![w_diff];
    let mut w_keep: Vec<Vec<u8>> = Vec::new();
    for &(ref pv_k, win_k) in keep_states {
        if win_k >= w_mat.len() { continue; }
        // Constrain BOTH the winning row AND the actual runner-up row on pv_k
        w_keep.push(w_mat[win_k].to_vec());
        let mut best_other = None;
        let mut best_other_s = i32::MIN;
        for (other, row) in w_mat.iter().enumerate() {
            if other == win_k { continue; }
            let mut s = 0i32;
            for f in 0..64 {
                let wt = match row[f] % 3 { 1 => 1i32, 2 => -1i32, _ => 0i32 };
                s += wt * pv_k[f];
            }
            if s > best_other_s {
                best_other_s = s;
                best_other = Some(other);
            }
        }
        if let Some(ru) = best_other {
            let mut margin_row = vec![0u8; 64];
            for f in 0..64 {
                margin_row[f] = (w_mat[win_k][f] + 3 - (w_mat[ru][f] % 3)) % 3;
            }
            w_keep.push(margin_row);
        }
    }
    for rhs_val in [1u8, 2u8] {
        let Some(delta) = solve_affine_steering(&w_fix, &[rhs_val], &w_keep) else { continue; };
        for scale in 1usize..=3 {
            let mut pv_new = [0i32; 64];
            for f in 0..64 { pv_new[f] = pv_fix[f] + (scale as i32) * delta[f]; }
            if eval_mat_int_argmax(w_mat, &pv_new) != tgt_slot {
                continue;
            }
            let mut damaged = 0usize;
            for &(ref pv_k, win_k) in keep_states {
                let mut pv_kc = [0i32; 64];
                for f in 0..64 { pv_kc[f] = pv_k[f] + (scale as i32) * delta[f]; }
                if eval_mat_int_argmax(w_mat, &pv_kc) != win_k {
                    damaged += 1;
                    break;
                }
            }
            if damaged == 0 {
                return Some((delta, scale));
            }
        }
    }
    None
}

/// P0.5 Fibre-local F3 signed residual learner:
/// Groups (phi_t, r_t) by causal fibre z = (b_pred_t, q(h_t)), solves Phi_z C_z = R_z (mod 3),
/// and admits only fibres with strictly positive net gain (G > L) on a held-out validation slice.
pub struct FibreResidualPolicy {
    pub lex_w: usize,
    pub vocab: u32,
    pub admitted: HashMap<u64, Vec<Vec<u8>>>,
}

impl FibreResidualPolicy {
    pub fn fit_and_confirm(
        keys: &[u64],
        phi: &[Vec<u8>],
        b_preds: &[u32],
        targets: &[u32],
        lex_w: usize,
        vocab: u32,
    ) -> Self {
        let n = keys.len();
        let split = (n * 3) / 4;
        let mut by_fibre: HashMap<u64, Vec<usize>> = HashMap::new();
        for i in 0..split {
            let z = keys[i].wrapping_mul(1099511628211) ^ (b_preds[i] as u64);
            by_fibre.entry(z).or_default().push(i);
        }

        let mut candidates: HashMap<u64, Vec<Vec<u8>>> = HashMap::new();
        for (z, idxs) in by_fibre {
            if idxs.len() < 3 { continue; }
            let misses = idxs.iter().filter(|&&i| b_preds[i] != targets[i]).count();
            if misses * 2 <= idxs.len() { continue; } // incumbent already right >= 50%
            // Solve Phi_z C_z = R_z (mod 3) on consistent subset / mode target
            let f_phi: Vec<Vec<u8>> = idxs.iter().map(|&i| phi[i].clone()).collect();
            let f_res: Vec<Vec<u8>> = idxs.iter().map(|&i| {
                let yf = encode_token_f3(targets[i], lex_w);
                let bf = encode_token_f3(b_preds[i], lex_w);
                yf.iter().zip(bf.iter()).map(|(&a, &c)| (a + 3 - c) % 3).collect()
            }).collect();
            let (c_mat, _) = solve_f3_linear(&f_phi, &f_res);
            // Check net gain on fit slice
            let mut net = 0isize;
            for (row_i, &i) in idxs.iter().enumerate() {
                let mut rpred = vec![0u8; lex_w];
                for (ci, &xv) in f_phi[row_i].iter().enumerate() {
                    if xv == 0 { continue; }
                    for o in 0..lex_w { rpred[o] = (rpred[o] + xv * c_mat[ci][o]) % 3; }
                }
                let bf = encode_token_f3(b_preds[i], lex_w);
                let comb: Vec<u8> = bf.iter().zip(rpred.iter()).map(|(&a, &c)| (a + c) % 3).collect();
                let ok_now = decode_token_f3(&comb, vocab) == targets[i];
                let ok_was = b_preds[i] == targets[i];
                if !ok_was && ok_now { net += 1; }
                else if ok_was && !ok_now { net -= 1; }
            }
            if net > 0 {
                candidates.insert(z, c_mat);
            }
        }

        // Confirm on validation slice [split..n]
        let mut val_net: HashMap<u64, isize> = HashMap::new();
        for i in split..n {
            let z = keys[i].wrapping_mul(1099511628211) ^ (b_preds[i] as u64);
            let Some(c_mat) = candidates.get(&z) else { continue; };
            let mut rpred = vec![0u8; lex_w];
            for (ci, &xv) in phi[i].iter().enumerate() {
                if xv == 0 { continue; }
                for o in 0..lex_w { rpred[o] = (rpred[o] + xv * c_mat[ci][o]) % 3; }
            }
            let bf = encode_token_f3(b_preds[i], lex_w);
            let comb: Vec<u8> = bf.iter().zip(rpred.iter()).map(|(&a, &c)| (a + c) % 3).collect();
            let ok_now = decode_token_f3(&comb, vocab) == targets[i];
            let ok_was = b_preds[i] == targets[i];
            let d = if !ok_was && ok_now { 1 } else if ok_was && !ok_now { -1 } else { 0 };
            *val_net.entry(z).or_insert(0) += d;
        }
        let admitted = candidates.into_iter()
            .filter(|(z, _)| val_net.get(z).copied().unwrap_or(0) > 0)
            .collect();
        Self { lex_w, vocab, admitted }
    }

    pub fn eval(&self, keys: &[u64], phi: &[Vec<u8>], b_preds: &[u32], targets: &[u32]) -> (usize, usize, usize) {
        let (mut exact, mut g, mut l) = (0usize, 0usize, 0usize);
        for i in 0..keys.len() {
            let z = keys[i].wrapping_mul(1099511628211) ^ (b_preds[i] as u64);
            let pred = if let Some(c_mat) = self.admitted.get(&z) {
                let mut rpred = vec![0u8; self.lex_w];
                for (ci, &xv) in phi[i].iter().enumerate() {
                    if xv == 0 { continue; }
                    for o in 0..self.lex_w { rpred[o] = (rpred[o] + xv * c_mat[ci][o]) % 3; }
                }
                let bf = encode_token_f3(b_preds[i], self.lex_w);
                let comb: Vec<u8> = bf.iter().zip(rpred.iter()).map(|(&a, &c)| (a + c) % 3).collect();
                decode_token_f3(&comb, self.vocab)
            } else {
                b_preds[i]
            };
            let ok_was = b_preds[i] == targets[i];
            let ok_now = pred == targets[i];
            if ok_now { exact += 1; }
            if !ok_was && ok_now { g += 1; }
            if ok_was && !ok_now { l += 1; }
        }
        (exact, g, l)
    }
}

/// P0.8 Persistent Correction & Intervention Subsystem (Level 1 + Level 2 + Level 3).
#[derive(Clone, Debug)]
pub struct CorrectionRecord {
    pub source_id: String,
    pub model_id: String,
    pub fibre_key: u64,
    pub causal_state_prefix: Vec<i32>,
    pub original_pred: u32,
    pub verified_correction: u32,
    pub signed_residual_f3: Vec<u8>,
    pub dependencies: Vec<usize>,
    pub compatible_delta: Vec<i32>,
    pub confirmed_hits: usize,
    pub damaged_hits: usize,
}

pub struct CorrectionSubsystem {
    pub records: Vec<CorrectionRecord>,
    pub absorbed_fibres: HashMap<u64, Vec<i32>>,
}

impl CorrectionSubsystem {
    pub fn new() -> Self {
        Self { records: Vec::new(), absorbed_fibres: HashMap::new() }
    }

    pub fn admit_conditional(
        &mut self,
        source_id: &str,
        model_id: &str,
        fibre_key: u64,
        causal_state_prefix: Vec<i32>,
        original_pred: u32,
        verified_correction: u32,
        w_fix: &[Vec<u8>],
        rhs: &[u8],
    ) -> bool {
        let Some(delta) = solve_affine_steering(w_fix, rhs, &[]) else { return false; };
        let deps: Vec<usize> = delta.iter().enumerate().filter_map(|(i, &v)| (v != 0).then_some(i)).collect();
        self.records.push(CorrectionRecord {
            source_id: source_id.to_string(),
            model_id: model_id.to_string(),
            fibre_key,
            causal_state_prefix,
            original_pred,
            verified_correction,
            signed_residual_f3: rhs.to_vec(),
            dependencies: deps,
            compatible_delta: delta,
            confirmed_hits: 0,
            damaged_hits: 0,
        });
        true
    }

    pub fn delta_for_fibre(&self, fibre_key: u64) -> Option<&[i32]> {
        if let Some(d) = self.absorbed_fibres.get(&fibre_key) {
            return Some(d.as_slice());
        }
        self.records.iter().find(|r| r.fibre_key == fibre_key).map(|r| r.compatible_delta.as_slice())
    }

    pub fn promote_permanent(&mut self, min_hits: usize) -> usize {
        let mut promoted = 0usize;
        for r in &self.records {
            if r.confirmed_hits >= min_hits && r.damaged_hits == 0 {
                self.absorbed_fibres.entry(r.fibre_key).or_insert_with(|| {
                    promoted += 1;
                    r.compatible_delta.clone()
                });
            }
        }
        promoted
    }

    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"schema\":\"x369.correction-subsystem.v1\",\"records\":[");
        for (i, r) in self.records.iter().enumerate() {
            if i > 0 { out.push(','); }
            out.push_str(&format!(
                "{{\"source_id\":\"{}\",\"model_id\":\"{}\",\"fibre_key\":{},\"original_pred\":{},\"verified_correction\":{},\"confirmed_hits\":{},\"damaged_hits\":{},\"l0_norm\":{}}}",
                r.source_id, r.model_id, r.fibre_key, r.original_pred, r.verified_correction,
                r.confirmed_hits, r.damaged_hits, r.dependencies.len()
            ));
        }
        out.push_str(&format!("],\"absorbed_count\":{}}}", self.absorbed_fibres.len()));
        out
    }
}

/// P0.9 Teacher-free autoregressive generation from the 384-D cross-block TaskModel
/// + reverse-solved F3 geometric readout (with incumbent B(x) completely removed).
pub fn generate_teacher_free_structured(
    model: &crate::x369_task_gpu::TaskGpuModel,
    readout_c: &[Vec<u8>],
    prompt: &[u32],
    steps: usize,
) -> (Vec<u32>, usize, usize) {
    let width = model.width().min(STATE_WIDTH);
    let lex_w = model.lexical_width();
    let vocab = model.vocab();
    let experts = model.experts();
    let rsite1 = model.words[5] as usize;
    let rc_route = [
        model.words[42] as i32, model.words[43] as i32,
        model.words[44] as i32, model.words[45] as i32,
    ];
    let mut h = [[0i32; STATE_WIDTH]; 4];
    let step_h = |tok: u32, h: &mut [[i32; STATE_WIDTH]; 4]| {
        let mut lex_x = [0i32; 16];
        let mut tx = tok;
        for d in 0..lex_w { lex_x[d] = (tx % 3) as i32 - 1; tx /= 3; }
        let xr = lex_x[rsite1 % lex_w];
        for e in 0..experts {
            let s = if e == 0 { bal(rc_route[0]) } else { bal(rc_route[e] * xr) };
            if s == 0 { continue; }
            let eb = 6 + e * 10;
            let f = [
                model.words[eb] as i32, model.words[eb + 1] as i32, model.words[eb + 2] as i32,
                model.words[eb + 3] as i32, model.words[eb + 4] as i32, model.words[eb + 5] as i32,
            ];
            let t0 = model.words[eb + 6] as i32;
            let t1 = model.words[eb + 7] as i32;
            let t2 = model.words[eb + 8] as i32;
            let mut y_vec = [0i32; STATE_WIDTH];
            for i in 0..width {
                let blk = (i / 24) * 24; let lane = i / 8; let pt = i % 8;
                let i_g1 = blk + 8 * ((lane + 1) % 3) + pt;
                let i_g2 = blk + 8 * ((lane + 2) % 3) + pt;
                let x0 = if i < lex_w { s * lex_x[i] } else { 0 };
                let x1 = if i_g1 < lex_w { s * lex_x[i_g1] } else { 0 };
                let x2 = if i_g2 < lex_w { s * lex_x[i_g2] } else { 0 };
                let hi = s * h[e][i];
                y_vec[i] = bal(f[0] * x0 + f[1] * x1 + f[2] * x2 + f[3] * (x0 * hi) + f[4] * (x1 * hi) + f[5] * (x2 * hi));
            }
            let mut next_h = [0i32; STATE_WIDTH];
            for i in 0..width {
                let h_anti = s * h[e][i ^ 1];
                let h_cross = s * h[e][if i >= 24 { i - 24 } else { i }];
                next_h[i] = s * bal(t0 * h_anti + t1 * y_vec[i] + t2 * h_cross);
            }
            h[e][..width].copy_from_slice(&next_h[..width]);
        }
    };
    for &tok in prompt.iter().take(prompt.len().saturating_sub(1)) {
        step_h(tok, &mut h);
    }
    let mut cur = prompt.last().copied().unwrap_or(0);
    let mut out = Vec::with_capacity(steps);
    for _ in 0..steps {
        step_h(cur, &mut h);
        let h0 = &h[0];
        let mut phi = trialectic_27_features(h0[0], h0[8], h0[16]).to_vec();
        for &s in &[1usize,2,3,4,5,6,24,25,26,27,28,29,30,48,49,50,51,52,53,54,72,73,74,75,76,77,78] {
            phi.push(to_f3(h0[s]));
        }
        for d in 0..7 { phi.push(to_f3(h0[d] * h0[24 + d])); }
        for d in 0..7 { phi.push(to_f3(bal(h0[d] - h0[d ^ 1]))); }
        let mut pred_f3 = vec![0u8; lex_w];
        for (ci, &xv) in phi.iter().enumerate() {
            if xv == 0 || ci >= readout_c.len() { continue; }
            for o in 0..lex_w { pred_f3[o] = (pred_f3[o] + xv * readout_c[ci][o]) % 3; }
        }
        let tok = decode_token_f3(&pred_f3, vocab);
        out.push(tok);
        cur = tok;
    }
    let uniq: std::collections::HashSet<u32> = out.iter().copied().collect();
    let mut seen_8 = std::collections::HashSet::new();
    let mut rep_8 = 0usize;
    for w in out.windows(8) {
        if !seen_8.insert(w.to_vec()) { rep_8 += 1; }
    }
    (out, uniq.len(), rep_8)
}

/// P0.4+P0.7 Fibre-split F3 readout using demand-driven 16 -> 8 -> 4 -> 3 -> 2 -> 1
/// block hierarchical backoff over the 384-D cross-block state.
pub struct FibreSplitReadout {
    pub k16: HashMap<u64, u32>,
    pub k8: HashMap<u64, u32>,
    pub k4: HashMap<u64, u32>,
    pub k3: HashMap<u64, u32>,
    pub k2: HashMap<u64, u32>,
    pub k1: HashMap<u64, u32>,
    pub fallback: u32,
}

impl FibreSplitReadout {
    #[inline]
    pub fn keys(h: &[i32; STATE_WIDTH]) -> [u64; 6] {
        let mut acc = 14695981039346656037u64;
        let mut ks = [0u64; 6]; // [k1, k2, k3, k4, k8, k16]
        for blk in 0..16 {
            let base = blk * 24;
            for &v in &h[base..base + 24] {
                acc = acc.wrapping_mul(1099511628211) ^ ((v + 2) as u64);
            }
            match blk {
                0 => ks[0] = acc,
                1 => ks[1] = acc,
                2 => ks[2] = acc,
                3 => ks[3] = acc,
                7 => ks[4] = acc,
                15 => ks[5] = acc,
                _ => {}
            }
        }
        ks
    }

    #[inline]
    pub fn key_lex_u32(h: &[i32; STATE_WIDTH]) -> (u32, u32) {
        let mut h_lo = 2166136261u32;
        let mut h_hi = 2166136261u32;
        for i in 0..8 {
            let tv = (h[i] + 2) as u32;
            h_lo = h_lo.wrapping_mul(16777619u32) ^ tv;
            h_hi = h_hi.wrapping_mul(2246822519u32) ^ tv.wrapping_mul(2654435761u32);
        }
        (h_lo, h_hi)
    }

    #[inline]
    pub fn key_k2_lex_u32(h: &[i32; STATE_WIDTH]) -> (u32, u32) {
        let mut h_lo = 2166136261u32;
        let mut h_hi = 2166136261u32;
        for blk in 0..2 {
            let b = blk * 24;
            for i in 0..8 {
                let tv = (h[b + i] + 2) as u32;
                h_lo = h_lo.wrapping_mul(16777619u32) ^ tv;
                h_hi = h_hi.wrapping_mul(2246822519u32) ^ tv.wrapping_mul(2654435761u32);
            }
        }
        (h_lo, h_hi)
    }

    #[inline]
    pub fn key_k3_lex_u32(h: &[i32; STATE_WIDTH]) -> (u32, u32) {
        let mut h_lo = 2166136261u32;
        let mut h_hi = 2166136261u32;
        for blk in 0..3 {
            let b = blk * 24;
            for i in 0..8 {
                let tv = (h[b + i] + 2) as u32;
                h_lo = h_lo.wrapping_mul(16777619u32) ^ tv;
                h_hi = h_hi.wrapping_mul(2246822519u32) ^ tv.wrapping_mul(2654435761u32);
            }
        }
        (h_lo, h_hi)
    }

    #[inline]
    pub fn key_k4_lex_u32(h: &[i32; STATE_WIDTH]) -> (u32, u32) {
        let mut h_lo = 2166136261u32;
        let mut h_hi = 2166136261u32;
        for blk in 0..4 {
            let b = blk * 24;
            for i in 0..8 {
                let tv = (h[b + i] + 2) as u32;
                h_lo = h_lo.wrapping_mul(16777619u32) ^ tv;
                h_hi = h_hi.wrapping_mul(2246822519u32) ^ tv.wrapping_mul(2654435761u32);
            }
        }
        (h_lo, h_hi)
    }

    pub fn fit(states: &[[i32; STATE_WIDTH]], targets: &[u32]) -> Self {
        let mut ms: [HashMap<u64, HashMap<u32, u32>>; 6] = Default::default();
        let mut mg: HashMap<u32, u32> = HashMap::new();
        for (h, &y) in states.iter().zip(targets.iter()) {
            let ks = Self::keys(h);
            for lvl in 0..6 {
                *ms[lvl].entry(ks[lvl]).or_default().entry(y).or_insert(0) += 1;
            }
            *mg.entry(y).or_insert(0) += 1;
        }
        let argmax = |m: HashMap<u32, u32>| -> u32 {
            m.into_iter().max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0))).map(|x| x.0).unwrap_or(0)
        };
        let [m1, m2, m3, m4, m8, m16] = ms;
        Self {
            k1: m1.into_iter().map(|(k, m)| (k, argmax(m))).collect(),
            k2: m2.into_iter().map(|(k, m)| (k, argmax(m))).collect(),
            k3: m3.into_iter().map(|(k, m)| (k, argmax(m))).collect(),
            k4: m4.into_iter().map(|(k, m)| (k, argmax(m))).collect(),
            k8: m8.into_iter().map(|(k, m)| (k, argmax(m))).collect(),
            k16: m16.into_iter().map(|(k, m)| (k, argmax(m))).collect(),
            fallback: argmax(mg),
        }
    }

    #[inline]
    pub fn predict(&self, h: &[i32; STATE_WIDTH]) -> u32 {
        let ks = Self::keys(h);
        self.k16.get(&ks[5]).copied()
            .or_else(|| self.k8.get(&ks[4]).copied())
            .or_else(|| self.k4.get(&ks[3]).copied())
            .or_else(|| self.k3.get(&ks[2]).copied())
            .or_else(|| self.k2.get(&ks[1]).copied())
            .or_else(|| self.k1.get(&ks[0]).copied())
            .unwrap_or(self.fallback)
    }

    pub fn eval(&self, states: &[[i32; STATE_WIDTH]], targets: &[u32]) -> (usize, usize) {
        let exact = states.iter().zip(targets.iter()).filter(|&(h, &y)| self.predict(h) == y).count();
        (exact, targets.len())
    }

    /// Build open-addressed GPU hash table `[key_lo, key_hi, val_plus_1, tag]` matching
    /// `x369_ternary_fibre_readout.comp` bit-for-bit.
    pub fn export_gpu_table(&self, states: &[[i32; STATE_WIDTH]], targets: &[u32]) -> (Vec<u32>, u32, u32) {
        let mut acc = FibreSplitCounts::new();
        for (h, &y) in states.iter().zip(targets.iter()) {
            acc.observe(h, y);
        }
        acc.export_gpu_table()
    }
}

/// Compact inline target-count storage: avoids heap allocation for single-target fibres (~90%+ of keys).
#[derive(Clone, Debug)]
pub enum InlineCounts {
    Single(u32, u32),
    Multi(Box<Vec<(u32, u32)>>),
}

impl InlineCounts {
    #[inline]
    pub fn add(&mut self, y: u32, delta: u32) {
        match self {
            InlineCounts::Single(y0, c0) => {
                if *y0 == y {
                    *c0 = c0.saturating_add(delta);
                } else {
                    let v = vec![(*y0, *c0), (y, delta)];
                    *self = InlineCounts::Multi(Box::new(v));
                }
            }
            InlineCounts::Multi(v) => {
                for (yi, ci) in v.iter_mut() {
                    if *yi == y {
                        *ci = ci.saturating_add(delta);
                        return;
                    }
                }
                v.push((y, delta));
            }
        }
    }

    #[inline]
    pub fn argmax(&self) -> u32 {
        match self {
            InlineCounts::Single(y0, _) => *y0,
            InlineCounts::Multi(v) => v
                .iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|&(y, _)| y)
                .unwrap_or(0),
        }
    }

    #[inline]
    pub fn top2(&self) -> (u32, Option<u32>) {
        match self {
            InlineCounts::Single(y0, _) => (*y0, None),
            InlineCounts::Multi(v) => {
                let mut best = (0u32, 0u32);
                let mut second = (0u32, 0u32);
                let mut has_best = false;
                let mut has_second = false;
                for &(y, c) in v.iter() {
                    let better_best = !has_best || c > best.1 || (c == best.1 && y < best.0);
                    if better_best {
                        if has_best {
                            second = best;
                            has_second = true;
                        }
                        best = (y, c);
                        has_best = true;
                    } else if !has_second || c > second.1 || (c == second.1 && y < second.0) {
                        second = (y, c);
                        has_second = true;
                    }
                }
                (best.0, if has_second { Some(second.0) } else { None })
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            InlineCounts::Single(_, _) => 1,
            InlineCounts::Multi(v) => v.len(),
        }
    }

    #[inline]
    pub fn total_count(&self) -> u32 {
        match self {
            InlineCounts::Single(_, c) => *c,
            InlineCounts::Multi(v) => v.iter().map(|&(_, c)| c).sum(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct FibreEntry {
    pub parent: (u32, u32),
    pub counts: InlineCounts,
}

/// Durable cumulative fibre-count accumulator across disjoint corpus shards,
/// preserving both shared and domain-indexed (`Index`) fibres.
#[derive(Clone, Debug)]
pub struct FibreSplitCounts {
    pub maps: [HashMap<(u32, u32), FibreEntry>; 6],
    pub domain_maps: HashMap<u32, [HashMap<(u32, u32), FibreEntry>; 6]>,
    pub face_maps: HashMap<(u32, u32), InlineCounts>,
    pub domain_face_maps: HashMap<u32, HashMap<(u32, u32), InlineCounts>>,
    pub mg: HashMap<u32, u32>,
    pub total_transitions: u64,
}

impl FibreSplitCounts {
    pub fn new() -> Self {
        Self {
            maps: Default::default(),
            domain_maps: HashMap::new(),
            face_maps: HashMap::new(),
            domain_face_maps: HashMap::new(),
            mg: HashMap::new(),
            total_transitions: 0,
        }
    }

    #[inline]
    pub fn face_key_u32(h: &[i32; STATE_WIDTH]) -> (u32, u32) {
        let mut flo = 2166136261u32;
        let mut fhi = 2166136261u32;
        for blk in 0..3 {
            let b = blk * 24;
            for d in 0..7 {
                let rec = h[b + d] * h[b + 24 + d];
                let anti = bal(h[b + d] - h[b + (d ^ 1)]);
                let tv = ((rec + 2) as u32) ^ (((anti + 2) as u32) << 3);
                flo = flo.wrapping_mul(16777619u32) ^ tv;
                fhi = fhi.wrapping_mul(2246822519u32) ^ tv.wrapping_mul(2654435761u32);
            }
        }
        (flo, fhi)
    }

    #[inline]
    pub fn keys_u32(h: &[i32; STATE_WIDTH]) -> [(u32, u32); 6] {
        let mut h_lo = 2166136261u32;
        let mut h_hi = 2166136261u32;
        let mut ks = [(0u32, 0u32); 6];
        for blk in 0..16 {
            let b = blk * 24;
            for i in 0..24 {
                let tv = (h[b + i] + 2) as u32;
                h_lo = h_lo.wrapping_mul(16777619u32) ^ tv;
                h_hi = h_hi.wrapping_mul(2246822519u32) ^ tv.wrapping_mul(2654435761u32);
            }
            match blk {
                0 => ks[0] = (h_lo, h_hi),
                1 => ks[1] = (h_lo, h_hi),
                2 => ks[2] = (h_lo, h_hi),
                3 => ks[3] = (h_lo, h_hi),
                7 => ks[4] = (h_lo, h_hi),
                15 => ks[5] = (h_lo, h_hi),
                _ => {}
            }
        }
        ks
    }

    #[inline]
    pub fn key_lex_u32(h: &[i32; STATE_WIDTH]) -> (u32, u32) {
        let mut h_lo = 2166136261u32;
        let mut h_hi = 2166136261u32;
        for i in 0..8 {
            let tv = (h[i] + 2) as u32;
            h_lo = h_lo.wrapping_mul(16777619u32) ^ tv;
            h_hi = h_hi.wrapping_mul(2246822519u32) ^ tv.wrapping_mul(2654435761u32);
        }
        (h_lo, h_hi)
    }

    #[inline]
    pub fn key_k2_lex_u32(h: &[i32; STATE_WIDTH]) -> (u32, u32) {
        let mut h_lo = 2166136261u32;
        let mut h_hi = 2166136261u32;
        for blk in 0..2 {
            let b = blk * 24;
            for i in 0..8 {
                let tv = (h[b + i] + 2) as u32;
                h_lo = h_lo.wrapping_mul(16777619u32) ^ tv;
                h_hi = h_hi.wrapping_mul(2246822519u32) ^ tv.wrapping_mul(2654435761u32);
            }
        }
        (h_lo, h_hi)
    }

    #[inline]
    pub fn key_k3_lex_u32(h: &[i32; STATE_WIDTH]) -> (u32, u32) {
        let mut h_lo = 2166136261u32;
        let mut h_hi = 2166136261u32;
        for blk in 0..3 {
            let b = blk * 24;
            for i in 0..8 {
                let tv = (h[b + i] + 2) as u32;
                h_lo = h_lo.wrapping_mul(16777619u32) ^ tv;
                h_hi = h_hi.wrapping_mul(2246822519u32) ^ tv.wrapping_mul(2654435761u32);
            }
        }
        (h_lo, h_hi)
    }

    #[inline]
    pub fn key_k4_lex_u32(h: &[i32; STATE_WIDTH]) -> (u32, u32) {
        let mut h_lo = 2166136261u32;
        let mut h_hi = 2166136261u32;
        for blk in 0..4 {
            let b = blk * 24;
            for i in 0..8 {
                let tv = (h[b + i] + 2) as u32;
                h_lo = h_lo.wrapping_mul(16777619u32) ^ tv;
                h_hi = h_hi.wrapping_mul(2246822519u32) ^ tv.wrapping_mul(2654435761u32);
            }
        }
        (h_lo, h_hi)
    }

    #[inline]
    pub fn observe(&mut self, h: &[i32; STATE_WIDTH], y: u32) {
        self.observe_indexed(h, 0, y);
    }

    #[inline]
    pub fn observe_indexed(&mut self, h: &[i32; STATE_WIDTH], domain_id: u32, y: u32) {
        let ks = Self::keys_u32(h);
        for lvl in 0..6 {
            let parent = if lvl == 0 { (0, 0) } else { ks[lvl - 1] };
            match self.maps[lvl].entry(ks[lvl]) {
                std::collections::hash_map::Entry::Occupied(mut e) => e.get_mut().counts.add(y, 1),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(FibreEntry {
                        parent,
                        counts: InlineCounts::Single(y, 1),
                    });
                }
            }
        }
        let fk = Self::face_key_u32(h);
        match self.face_maps.entry(fk) {
            std::collections::hash_map::Entry::Occupied(mut e) => e.get_mut().add(y, 1),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(InlineCounts::Single(y, 1));
            }
        }
        if domain_id != 0 {
            let dm = self.domain_maps.entry(domain_id).or_default();
            for lvl in 0..6 {
                let parent = if lvl == 0 { (0, 0) } else { ks[lvl - 1] };
                match dm[lvl].entry(ks[lvl]) {
                    std::collections::hash_map::Entry::Occupied(mut e) => e.get_mut().counts.add(y, 1),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(FibreEntry {
                            parent,
                            counts: InlineCounts::Single(y, 1),
                        });
                    }
                }
            }
            let dfm = self.domain_face_maps.entry(domain_id).or_default();
            match dfm.entry(fk) {
                std::collections::hash_map::Entry::Occupied(mut e) => e.get_mut().add(y, 1),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(InlineCounts::Single(y, 1));
                }
            }
        }
        *self.mg.entry(y).or_insert(0) += 1;
        self.total_transitions += 1;
    }

    #[inline]
    fn argmax_map(m: &HashMap<u32, u32>) -> u32 {
        m.iter()
            .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
            .map(|(&k, _)| k)
            .unwrap_or(0)
    }

    #[inline]
    pub fn predict_u32(&self, h: &[i32; STATE_WIDTH]) -> u32 {
        self.predict_indexed(h, 0)
    }

    #[inline]
    pub fn predict_indexed(&self, h: &[i32; STATE_WIDTH], domain_id: u32) -> u32 {
        let ks = Self::keys_u32(h);
        let fk = Self::face_key_u32(h);
        if domain_id != 0 {
            if let Some(dm) = self.domain_maps.get(&domain_id) {
                for lvl in (0..6).rev() {
                    if let Some(entry) = dm[lvl].get(&ks[lvl]) {
                        return entry.counts.argmax();
                    }
                }
            }
            if let Some(dfm) = self.domain_face_maps.get(&domain_id) {
                if let Some(c) = dfm.get(&fk) {
                    return c.argmax();
                }
            }
        }
        for lvl in (0..6).rev() {
            if let Some(entry) = self.maps[lvl].get(&ks[lvl]) {
                return entry.counts.argmax();
            }
        }
        if let Some(c) = self.face_maps.get(&fk) {
            return c.argmax();
        }
        Self::argmax_map(&self.mg)
    }

    pub fn eval_u32(&self, states: &[[i32; STATE_WIDTH]], targets: &[u32]) -> (usize, usize) {
        let exact = states.iter().zip(targets.iter()).filter(|&(h, &y)| self.predict_u32(h) == y).count();
        (exact, targets.len())
    }

    pub fn total_entries(&self) -> usize {
        let base: usize = self.maps.iter().map(|m| m.len()).sum();
        let dom: usize = self.domain_maps.values().map(|dm| dm.iter().map(|m| m.len()).sum::<usize>()).sum();
        let f_dom: usize = self.domain_face_maps.values().map(|m| m.len()).sum();
        base + dom + self.face_maps.len() + f_dom
    }

    fn quotient_levels(maps: &mut [HashMap<(u32, u32), FibreEntry>; 6]) -> usize {
        let mut removed = 0usize;
        for lvl in (1..6).rev() {
            let (low, high) = maps.split_at_mut(lvl);
            let parent_map = &low[lvl - 1];
            let cur_map = &mut high[0];
            let before = cur_map.len();
            cur_map.retain(|_, entry| {
                match parent_map.get(&entry.parent) {
                    Some(p) => p.counts.argmax() != entry.counts.argmax(),
                    None => true,
                }
            });
            removed += before - cur_map.len();
        }
        removed
    }

    /// Exact lossless ConsumerSufficient quotient across shared and domain-indexed maps.
    pub fn quotient_redundant(&mut self) -> usize {
        let mut removed = Self::quotient_levels(&mut self.maps);
        for dm in self.domain_maps.values_mut() {
            removed += Self::quotient_levels(dm);
        }
        removed
    }

    pub fn export_gpu_table(&self) -> (Vec<u32>, u32, u32) {
        self.export_gpu_table_with_overrides(&[])
    }

    pub fn export_gpu_table_with_overrides(&self, overrides: &[((u32, u32), u32)]) -> (Vec<u32>, u32, u32) {
        let total_entries = self.total_entries() + overrides.len();
        let cap = (total_entries * 2).next_power_of_two().max(1 << 20).min(1 << 26);
        let mask = (cap - 1) as u32;
        let mut table = vec![0u32; cap * 4];
        let mut insert = |klo: u32, khi: u32, val: u32, val2: Option<u32>, tag: u32| {
            let mut slot = (klo ^ khi.wrapping_mul(2654435761u32)) & mask;
            let packed_v = (val + 1) | (val2.map(|v| (v + 1) << 12).unwrap_or(0));
            for _ in 0..32 {
                let base = (slot as usize) * 4;
                if table[base + 2] == 0 {
                    table[base] = klo;
                    table[base + 1] = khi;
                    table[base + 2] = packed_v;
                    table[base + 3] = tag;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        };
        // Tag 7 CorrectionSubsystem overrides (keyed on full 384-D k16) inserted first.
        for &((klo, khi), val) in overrides {
            insert(klo, khi, val, None, 7u32);
        }
        for (lvl, m) in self.maps.iter().enumerate() {
            let tag = (lvl + 1) as u32;
            for (&(klo, khi), entry) in m {
                let (v1, v2) = entry.counts.top2();
                insert(klo, khi, v1, v2, tag);
            }
        }
        for (&did, dm) in &self.domain_maps {
            for (lvl, m) in dm.iter().enumerate() {
                let tag = did * 8 + (lvl + 1) as u32;
                for (&(klo, khi), entry) in m {
                    let (v1, v2) = entry.counts.top2();
                    insert(klo, khi, v1, v2, tag);
                }
            }
        }
        for (&(klo, khi), counts) in &self.face_maps {
            let (v1, v2) = counts.top2();
            insert(klo, khi, v1, v2, 8u32);
        }
        for (&did, dfm) in &self.domain_face_maps {
            let tag = did * 8 + 7u32;
            for (&(klo, khi), counts) in dfm {
                let (v1, v2) = counts.top2();
                insert(klo, khi, v1, v2, tag);
            }
        }
        (table, mask, Self::argmax_map(&self.mg))
    }

    pub fn save_bin(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let tmp = path.with_extension("bin.tmp");
        let mut w = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
        w.write_all(b"X369FC04")?;
        w.write_all(&self.total_transitions.to_le_bytes())?;
        w.write_all(&(self.mg.len() as u32).to_le_bytes())?;
        for (&y, &cnt) in &self.mg {
            w.write_all(&y.to_le_bytes())?;
            w.write_all(&cnt.to_le_bytes())?;
        }
        let write_levels = |w: &mut std::io::BufWriter<std::fs::File>, maps: &[HashMap<(u32, u32), FibreEntry>; 6]| -> std::io::Result<()> {
            for m in maps {
                w.write_all(&(m.len() as u32).to_le_bytes())?;
                for (&(klo, khi), entry) in m {
                    w.write_all(&klo.to_le_bytes())?;
                    w.write_all(&khi.to_le_bytes())?;
                    w.write_all(&entry.parent.0.to_le_bytes())?;
                    w.write_all(&entry.parent.1.to_le_bytes())?;
                    w.write_all(&(entry.counts.len() as u32).to_le_bytes())?;
                    match &entry.counts {
                        InlineCounts::Single(y, cnt) => {
                            w.write_all(&y.to_le_bytes())?;
                            w.write_all(&cnt.to_le_bytes())?;
                        }
                        InlineCounts::Multi(v) => {
                            for &(y, cnt) in v.iter() {
                                w.write_all(&y.to_le_bytes())?;
                                w.write_all(&cnt.to_le_bytes())?;
                            }
                        }
                    }
                }
            }
            Ok(())
        };
        write_levels(&mut w, &self.maps)?;
        w.write_all(&(self.domain_maps.len() as u32).to_le_bytes())?;
        for (&did, dm) in &self.domain_maps {
            w.write_all(&did.to_le_bytes())?;
            write_levels(&mut w, dm)?;
        }
        let write_face = |w: &mut std::io::BufWriter<std::fs::File>, fm: &HashMap<(u32, u32), InlineCounts>| -> std::io::Result<()> {
            w.write_all(&(fm.len() as u32).to_le_bytes())?;
            for (&(klo, khi), counts) in fm {
                w.write_all(&klo.to_le_bytes())?;
                w.write_all(&khi.to_le_bytes())?;
                w.write_all(&(counts.len() as u32).to_le_bytes())?;
                match counts {
                    InlineCounts::Single(y, cnt) => {
                        w.write_all(&y.to_le_bytes())?;
                        w.write_all(&cnt.to_le_bytes())?;
                    }
                    InlineCounts::Multi(v) => {
                        for &(y, cnt) in v.iter() {
                            w.write_all(&y.to_le_bytes())?;
                            w.write_all(&cnt.to_le_bytes())?;
                        }
                    }
                }
            }
            Ok(())
        };
        write_face(&mut w, &self.face_maps)?;
        w.write_all(&(self.domain_face_maps.len() as u32).to_le_bytes())?;
        for (&did, dfm) in &self.domain_face_maps {
            w.write_all(&did.to_le_bytes())?;
            write_face(&mut w, dfm)?;
        }
        w.flush()?;
        std::fs::rename(tmp, path)?;
        Ok(())
    }

    pub fn load_bin(path: &std::path::Path) -> std::io::Result<Self> {
        use std::io::Read;
        let mut r = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != b"X369FC04" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad magic"));
        }
        let read_u32 = |r: &mut std::io::BufReader<std::fs::File>| -> std::io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let total_transitions = u64::from_le_bytes(b8);
        let mg_len = read_u32(&mut r)? as usize;
        let mut mg = HashMap::with_capacity(mg_len);
        for _ in 0..mg_len {
            let y = read_u32(&mut r)?;
            let cnt = read_u32(&mut r)?;
            mg.insert(y, cnt);
        }
        let read_levels = |r: &mut std::io::BufReader<std::fs::File>| -> std::io::Result<[HashMap<(u32, u32), FibreEntry>; 6]> {
            let mut maps: [HashMap<(u32, u32), FibreEntry>; 6] = Default::default();
            for lvl in 0..6 {
                let m_len = read_u32(r)? as usize;
                maps[lvl].reserve(m_len);
                for _ in 0..m_len {
                    let klo = read_u32(r)?;
                    let khi = read_u32(r)?;
                    let pklo = read_u32(r)?;
                    let pkhi = read_u32(r)?;
                    let n_tgt = read_u32(r)? as usize;
                    let ic = if n_tgt == 1 {
                        let y = read_u32(r)?;
                        let cnt = read_u32(r)?;
                        InlineCounts::Single(y, cnt)
                    } else {
                        let mut v = Vec::with_capacity(n_tgt);
                        for _ in 0..n_tgt {
                            let y = read_u32(r)?;
                            let cnt = read_u32(r)?;
                            v.push((y, cnt));
                        }
                        InlineCounts::Multi(Box::new(v))
                    };
                    maps[lvl].insert((klo, khi), FibreEntry { parent: (pklo, pkhi), counts: ic });
                }
            }
            Ok(maps)
        };
        let maps = read_levels(&mut r)?;
        let n_dom = read_u32(&mut r)? as usize;
        let mut domain_maps = HashMap::with_capacity(n_dom);
        for _ in 0..n_dom {
            let did = read_u32(&mut r)?;
            let dm = read_levels(&mut r)?;
            domain_maps.insert(did, dm);
        }
        let read_face = |r: &mut std::io::BufReader<std::fs::File>| -> std::io::Result<HashMap<(u32, u32), InlineCounts>> {
            let fm_len = read_u32(r)? as usize;
            let mut fm = HashMap::with_capacity(fm_len);
            for _ in 0..fm_len {
                let klo = read_u32(r)?;
                let khi = read_u32(r)?;
                let n_tgt = read_u32(r)? as usize;
                let ic = if n_tgt == 1 {
                    let y = read_u32(r)?;
                    let cnt = read_u32(r)?;
                    InlineCounts::Single(y, cnt)
                } else {
                    let mut v = Vec::with_capacity(n_tgt);
                    for _ in 0..n_tgt {
                        let y = read_u32(r)?;
                        let cnt = read_u32(r)?;
                        v.push((y, cnt));
                    }
                    InlineCounts::Multi(Box::new(v))
                };
                fm.insert((klo, khi), ic);
            }
            Ok(fm)
        };
        let face_maps = read_face(&mut r)?;
        let n_fdom = read_u32(&mut r)? as usize;
        let mut domain_face_maps = HashMap::with_capacity(n_fdom);
        for _ in 0..n_fdom {
            let did = read_u32(&mut r)?;
            let dfm = read_face(&mut r)?;
            domain_face_maps.insert(did, dfm);
        }
        Ok(Self { maps, domain_maps, face_maps, domain_face_maps, mg, total_transitions })
    }
}

/// Exact 32-feature F3 trialectic + cross-block + antipodal vector for compositional generalization.
#[inline]
pub fn phi32_f3(h: &[i32; STATE_WIDTH]) -> [u8; 32] {
    let mut phi = [0u8; 32];
    for d in 0..7 {
        phi[d] = to_f3(h[24 + d]);
        phi[7 + d] = to_f3(h[48 + d]);
        phi[14 + d] = to_f3(h[72 + d]);
        phi[21 + d] = to_f3(h[d] * h[24 + d]);
    }
    phi[28] = to_f3(h[0] * h[8] * h[16]);
    phi[29] = to_f3(h[24] * h[32] * h[40]);
    phi[30] = to_f3(bal(h[0] - h[1]));
    phi[31] = 1;
    phi
}

#[inline]
pub fn eval_packed_f3_mat(phi: &[u8; 32], packed: &[u32], vocab: u32) -> u32 {
    let mut digs = [0u8; 7];
    for o in 0..7 {
        let mut acc = 0u32;
        for f in 0..32 {
            let idx = f * 7 + o;
            let w = (packed[idx / 16] >> ((idx % 16) * 2)) & 3;
            acc += (phi[f] as u32) * w;
        }
        digs[o] = (acc % 3) as u8;
    }
    let mut tok = 0u32;
    let mut p3 = 1u32;
    for &v in &digs {
        let d = (from_f3(v) + 1) as u32;
        tok += d * p3;
        p3 *= 3;
    }
    if tok >= vocab { u32::MAX } else { tok }
}

/// Compositional per-(domain_id, k1) local F3 trialectic algebraic readout bank.
pub struct F3LocalReadoutBank {
    pub samples: HashMap<(u32, u32, u32), Vec<([u8; 32], u32)>>,
    pub max_fibres: usize,
    pub max_per_fibre: usize,
    pub min_samples: usize,
    pub min_margin: usize,
}

impl F3LocalReadoutBank {
    pub fn new(max_fibres: usize, max_per_fibre: usize) -> Self {
        Self::with_thresholds(max_fibres, max_per_fibre, 16, 1)
    }

    pub fn with_thresholds(
        max_fibres: usize,
        max_per_fibre: usize,
        min_samples: usize,
        min_margin: usize,
    ) -> Self {
        Self {
            samples: HashMap::new(),
            max_fibres,
            max_per_fibre,
            min_samples,
            min_margin,
        }
    }

    #[inline]
    pub fn observe(&mut self, domain_id: u32, k1: (u32, u32), h: &[i32; STATE_WIDTH], y: u32) {
        let key = (domain_id, k1.0, k1.1);
        if let Some(v) = self.samples.get_mut(&key) {
            if v.len() < self.max_per_fibre {
                v.push((phi32_f3(h), y));
            }
        } else if self.samples.len() < self.max_fibres {
            let mut v = Vec::with_capacity(self.max_per_fibre.min(16));
            v.push((phi32_f3(h), y));
            self.samples.insert(key, v);
        }
    }

    /// Solve W_{domain, k1} over F3; keep only matrices that strictly beat k1 unigram on samples.
    pub fn fit_and_pack(&self, base_offset: u32, vocab: u32) -> (HashMap<(u32, u32, u32), [u32; 14]>, Vec<((u32, u32), u32, u32)>, Vec<u32>) {
        let mut mats_map = HashMap::new();
        let mut slots = Vec::new();
        let mut packed_buf = Vec::new();
        for (&(did, klo, khi), rows) in &self.samples {
            if rows.len() < self.min_samples {
                continue;
            }
            let mid = rows.len() / 2;
            let (train_rows, val_rows) = rows.split_at(mid);
            let mut counts: HashMap<u32, usize> = HashMap::new();
            for &(_, y) in val_rows {
                *counts.entry(y).or_insert(0) += 1;
            }
            let uni_hits = counts.values().copied().max().unwrap_or(0);
            let phi_vec: Vec<Vec<u8>> = train_rows.iter().map(|(p, _)| p.to_vec()).collect();
            let y_vec: Vec<Vec<u8>> = train_rows.iter().map(|&(_, y)| encode_token_f3(y, 7)).collect();
            let (coeffs, _) = solve_f3_linear(&phi_vec, &y_vec);
            let mut mat = [0u32; 14];
            for f in 0..32 {
                for o in 0..7 {
                    let idx = f * 7 + o;
                    let w = (coeffs[f][o] % 3) as u32;
                    mat[idx / 16] |= w << ((idx % 16) * 2);
                }
            }
            let f3_hits = val_rows.iter().filter(|(p, y)| eval_packed_f3_mat(p, &mat, vocab) == *y).count();
            if f3_hits >= uni_hits + self.min_margin {
                let mat_off = base_offset + (packed_buf.len() as u32);
                packed_buf.extend_from_slice(&mat);
                mats_map.insert((did, klo, khi), mat);
                slots.push(((klo, khi), did, mat_off));
            }
        }
        (mats_map, slots, packed_buf)
    }
}

impl FibreSplitCounts {
    #[inline]
    pub fn predict_indexed_with_f3(
        &self,
        h: &[i32; STATE_WIDTH],
        domain_id: u32,
        mats: &HashMap<(u32, u32, u32), [u32; 14]>,
        vocab: u32,
    ) -> u32 {
        let ks = Self::keys_u32(h);
        let fk = Self::face_key_u32(h);
        let phi = phi32_f3(h);
        if domain_id != 0 {
            if let Some(dm) = self.domain_maps.get(&domain_id) {
                for lvl in (1..6).rev() {
                    if let Some(entry) = dm[lvl].get(&ks[lvl]) {
                        return entry.counts.argmax();
                    }
                }
            }
            if let Some(mat) = mats.get(&(domain_id, ks[0].0, ks[0].1)) {
                let tok = eval_packed_f3_mat(&phi, mat, vocab);
                if tok < vocab {
                    return tok;
                }
            }
            if let Some(dm) = self.domain_maps.get(&domain_id) {
                if let Some(entry) = dm[0].get(&ks[0]) {
                    return entry.counts.argmax();
                }
            }
            if let Some(dfm) = self.domain_face_maps.get(&domain_id) {
                if let Some(c) = dfm.get(&fk) {
                    return c.argmax();
                }
            }
        }
        for lvl in (1..6).rev() {
            if let Some(entry) = self.maps[lvl].get(&ks[lvl]) {
                return entry.counts.argmax();
            }
        }
        if let Some(mat) = mats.get(&(0, ks[0].0, ks[0].1)) {
            let tok = eval_packed_f3_mat(&phi, mat, vocab);
            if tok < vocab {
                return tok;
            }
        }
        if let Some(entry) = self.maps[0].get(&ks[0]) {
            return entry.counts.argmax();
        }
        if let Some(c) = self.face_maps.get(&fk) {
            return c.argmax();
        }
        Self::argmax_map(&self.mg)
    }

    pub fn export_gpu_table_with_f3(
        &self,
        overrides: &[((u32, u32), u32)],
        f3_bank: &F3LocalReadoutBank,
        vocab: u32,
    ) -> (Vec<u32>, u32, u32, HashMap<(u32, u32, u32), [u32; 14]>) {
        let total_entries = self.total_entries() + overrides.len() + f3_bank.max_fibres;
        let cap = (total_entries * 2).next_power_of_two().max(1 << 20).min(1 << 26);
        let mask = (cap - 1) as u32;
        let (mats_map, f3_slots, f3_buf) = f3_bank.fit_and_pack((cap * 4) as u32, vocab);
        let mut table = vec![0u32; cap * 4 + f3_buf.len()];
        table[cap * 4..].copy_from_slice(&f3_buf);
        let mut insert_raw = |klo: u32, khi: u32, raw_v: u32, tag: u32| {
            let mut slot = (klo ^ khi.wrapping_mul(2654435761u32)) & mask;
            for _ in 0..32 {
                let base = (slot as usize) * 4;
                if table[base + 2] == 0 {
                    table[base] = klo;
                    table[base + 1] = khi;
                    table[base + 2] = raw_v;
                    table[base + 3] = tag;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        };
        for &((klo, khi), val) in overrides {
            insert_raw(klo, khi, val + 1, 7u32);
        }
        for &((klo, khi), did, mat_off) in &f3_slots {
            insert_raw(klo, khi, mat_off, 128u32 + did);
        }
        for (lvl, m) in self.maps.iter().enumerate() {
            let tag = (lvl + 1) as u32;
            for (&(klo, khi), entry) in m {
                let (v1, v2) = entry.counts.top2();
                insert_raw(klo, khi, (v1 + 1) | (v2.map(|v| (v + 1) << 12).unwrap_or(0)), tag);
            }
        }
        for (&did, dm) in &self.domain_maps {
            for (lvl, m) in dm.iter().enumerate() {
                let tag = did * 8 + (lvl + 1) as u32;
                for (&(klo, khi), entry) in m {
                    let (v1, v2) = entry.counts.top2();
                    insert_raw(klo, khi, (v1 + 1) | (v2.map(|v| (v + 1) << 12).unwrap_or(0)), tag);
                }
            }
        }
        for (&(klo, khi), counts) in &self.face_maps {
            let (v1, v2) = counts.top2();
            insert_raw(klo, khi, (v1 + 1) | (v2.map(|v| (v + 1) << 12).unwrap_or(0)), 8u32);
        }
        for (&did, dfm) in &self.domain_face_maps {
            let tag = did * 8 + 7u32;
            for (&(klo, khi), counts) in dfm {
                let (v1, v2) = counts.top2();
                insert_raw(klo, khi, (v1 + 1) | (v2.map(|v| (v + 1) << 12).unwrap_or(0)), tag);
            }
        }
        (table, mask, Self::argmax_map(&self.mg), mats_map)
    }

    pub fn domain_vocab_masks(&self, vocab: u32) -> HashMap<u32, Vec<u16>> {
        let words = ((vocab + 15) / 16) as usize;
        let mut out = HashMap::new();
        for (&did, dm) in &self.domain_maps {
            let mut mask = vec![0u16; words];
            for entry in dm[0].values() {
                match &entry.counts {
                    InlineCounts::Single(y, _) => {
                        if *y < vocab {
                            mask[(*y >> 4) as usize] |= 1u16 << (*y & 15);
                        }
                    }
                    InlineCounts::Multi(v) => {
                        for &(y, _) in v.iter() {
                            if y < vocab {
                                mask[(y >> 4) as usize] |= 1u16 << (y & 15);
                            }
                        }
                    }
                }
            }
            out.insert(did, mask);
        }
        out
    }

    #[inline]
    pub fn predict_indexed_with_f3_levels(
        &self,
        h: &[i32; STATE_WIDTH],
        domain_id: u32,
        mats_k2: &HashMap<(u32, u32, u32), [u32; 14]>,
        mats_k1: &HashMap<(u32, u32, u32), [u32; 14]>,
        vocab: u32,
    ) -> u32 {
        let ks = Self::keys_u32(h);
        let fk = Self::face_key_u32(h);
        let phi = phi32_f3(h);
        if domain_id != 0 {
            if let Some(dm) = self.domain_maps.get(&domain_id) {
                for lvl in (1..6).rev() {
                    if let Some(entry) = dm[lvl].get(&ks[lvl]) {
                        return entry.counts.argmax();
                    }
                }
            }
            if let Some(mat) = mats_k2.get(&(domain_id, ks[1].0, ks[1].1)) {
                let tok = eval_packed_f3_mat(&phi, mat, vocab);
                if tok < vocab {
                    return tok;
                }
            }
            if let Some(mat) = mats_k1.get(&(domain_id, ks[0].0, ks[0].1)) {
                let tok = eval_packed_f3_mat(&phi, mat, vocab);
                if tok < vocab {
                    return tok;
                }
            }
            if let Some(dm) = self.domain_maps.get(&domain_id) {
                if let Some(entry) = dm[0].get(&ks[0]) {
                    return entry.counts.argmax();
                }
            }
            if let Some(dfm) = self.domain_face_maps.get(&domain_id) {
                if let Some(c) = dfm.get(&fk) {
                    return c.argmax();
                }
            }
        }
        for lvl in (1..6).rev() {
            if let Some(entry) = self.maps[lvl].get(&ks[lvl]) {
                return entry.counts.argmax();
            }
        }
        if let Some(mat) = mats_k2.get(&(0, ks[1].0, ks[1].1)) {
            let tok = eval_packed_f3_mat(&phi, mat, vocab);
            if tok < vocab {
                return tok;
            }
        }
        if let Some(mat) = mats_k1.get(&(0, ks[0].0, ks[0].1)) {
            let tok = eval_packed_f3_mat(&phi, mat, vocab);
            if tok < vocab {
                return tok;
            }
        }
        if let Some(entry) = self.maps[0].get(&ks[0]) {
            return entry.counts.argmax();
        }
        if let Some(c) = self.face_maps.get(&fk) {
            return c.argmax();
        }
        Self::argmax_map(&self.mg)
    }

    pub fn export_gpu_table_round9(
        &self,
        overrides: &[((u32, u32), u32)],
        f3_k1: &F3LocalReadoutBank,
        f3_k2: &F3LocalReadoutBank,
        vocab: u32,
    ) -> (Vec<u32>, u32, u32, HashMap<(u32, u32, u32), [u32; 14]>, HashMap<(u32, u32, u32), [u32; 14]>) {
        let dom_masks = self.domain_vocab_masks(vocab);
        let mask_entries: usize = dom_masks.values().map(|v| v.len()).sum();
        let total_entries = self.total_entries() + overrides.len() + f3_k1.max_fibres + f3_k2.max_fibres + mask_entries;
        let cap = (total_entries * 2).next_power_of_two().max(1 << 20).min(1 << 26);
        let mask = (cap - 1) as u32;
        let (mats_k1, slots_k1, buf_k1) = f3_k1.fit_and_pack((cap * 4) as u32, vocab);
        let (mats_k2, slots_k2, buf_k2) = f3_k2.fit_and_pack((cap * 4 + buf_k1.len()) as u32, vocab);
        let mut table = vec![0u32; cap * 4 + buf_k1.len() + buf_k2.len()];
        table[cap * 4..cap * 4 + buf_k1.len()].copy_from_slice(&buf_k1);
        table[cap * 4 + buf_k1.len()..].copy_from_slice(&buf_k2);
        let mut insert_raw = |klo: u32, khi: u32, raw_v: u32, tag: u32| {
            let mut slot = (klo ^ khi.wrapping_mul(2654435761u32)) & mask;
            for _ in 0..32 {
                let base = (slot as usize) * 4;
                if table[base + 2] == 0 {
                    table[base] = klo;
                    table[base + 1] = khi;
                    table[base + 2] = raw_v;
                    table[base + 3] = tag;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        };
        for &((klo, khi), val) in overrides {
            insert_raw(klo, khi, val + 1, 7u32);
        }
        for &((klo, khi), did, mat_off) in &slots_k1 {
            insert_raw(klo, khi, mat_off, 128u32 + did);
        }
        for &((klo, khi), did, mat_off) in &slots_k2 {
            insert_raw(klo, khi, mat_off, 160u32 + did);
        }
        for (&did, mvec) in &dom_masks {
            for (widx, &bits) in mvec.iter().enumerate() {
                insert_raw(widx as u32, did, (bits as u32) | 0x10000u32, 192u32);
            }
        }
        for (lvl, m) in self.maps.iter().enumerate() {
            let tag = (lvl + 1) as u32;
            for (&(klo, khi), entry) in m {
                let (v1, v2) = entry.counts.top2();
                insert_raw(klo, khi, (v1 + 1) | (v2.map(|v| (v + 1) << 12).unwrap_or(0)), tag);
            }
        }
        for (&did, dm) in &self.domain_maps {
            for (lvl, m) in dm.iter().enumerate() {
                let tag = did * 8 + (lvl + 1) as u32;
                for (&(klo, khi), entry) in m {
                    let (v1, v2) = entry.counts.top2();
                    insert_raw(klo, khi, (v1 + 1) | (v2.map(|v| (v + 1) << 12).unwrap_or(0)), tag);
                }
            }
        }
        for (&(klo, khi), counts) in &self.face_maps {
            let (v1, v2) = counts.top2();
            insert_raw(klo, khi, (v1 + 1) | (v2.map(|v| (v + 1) << 12).unwrap_or(0)), 8u32);
        }
        for (&did, dfm) in &self.domain_face_maps {
            let tag = did * 8 + 7u32;
            for (&(klo, khi), counts) in dfm {
                let (v1, v2) = counts.top2();
                insert_raw(klo, khi, (v1 + 1) | (v2.map(|v| (v + 1) << 12).unwrap_or(0)), tag);
            }
        }
        (table, mask, Self::argmax_map(&self.mg), mats_k1, mats_k2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trialectic_27_basis_and_f3_reverse_solve_work() {
        // Test exact recovery of a triadic interaction y = a * b * c (mod 3)
        let mut phi = Vec::new();
        let mut y = Vec::new();
        for a in -1..=1 {
            for b in -1..=1 {
                for c in -1..=1 {
                    phi.push(trialectic_27_features(a, b, c).to_vec());
                    y.push(vec![to_f3(a * b * c)]);
                }
            }
        }
        let (coeffs, rank) = solve_f3_linear(&phi, &y);
        assert_eq!(rank, 27);
        // Verify exact reconstruction across all 27 points
        for (row, tgt) in phi.iter().zip(y.iter()) {
            let pred: u8 = row.iter().zip(coeffs.iter()).map(|(&x, c)| (x * c[0]) % 3).sum::<u8>() % 3;
            assert_eq!(pred, tgt[0]);
        }
    }

    #[test]
    fn consumer_ceiling_and_fibre_split_measure_exact_gain() {
        let base_keys = vec![10u64, 10, 10, 10];
        let targets = vec![1u32, 1, 2, 2];
        let c0 = measure_consumer_ceiling(&base_keys, &targets);
        assert_eq!(c0.max_exact, 2);
        assert_eq!(c0.colliding_states, 1);
        let gain = fibre_split_gain(&base_keys, &[-1, -1, 1, 1], &targets);
        assert_eq!(gain, 2);
    }

    #[test]
    fn affine_steering_fixes_target_while_preserving_keep_set() {
        // W_fix: [1, 1, 0] * delta = 2 (i.e. -1); W_keep: [0, 1, 1] * delta = 0
        let w_fix = vec![vec![1, 1, 0]];
        let rhs = vec![2u8];
        let w_keep = vec![vec![0, 1, 1]];
        let delta = solve_affine_steering(&w_fix, &rhs, &w_keep).unwrap();
        let fix_val = (delta[0] + delta[1]).rem_euclid(3);
        let keep_val = (delta[1] + delta[2]).rem_euclid(3);
        assert_eq!(fix_val, 2);
        assert_eq!(keep_val, 0);
    }

    #[test]
    fn conditional_correction_subsystem_and_fibre_residual_preserve_clean_fibres() {
        let mut sub = CorrectionSubsystem::new();
        assert!(sub.admit_conditional(
            "src0", "mod0", 42u64, vec![1, -1], 5, 9,
            &[vec![1, 1, 0]], &[2u8],
        ));
        assert!(sub.delta_for_fibre(42u64).is_some());
        assert!(sub.delta_for_fibre(99u64).is_none()); // clean fibres untouched!
        sub.records[0].confirmed_hits = 2;
        assert_eq!(sub.promote_permanent(2), 1);
        assert!(sub.absorbed_fibres.contains_key(&42u64));
    }

    #[test]
    fn fibre_split_counts_save_load_and_export_match_eval() {
        let mut h1 = [0i32; STATE_WIDTH];
        h1[0] = 1;
        h1[24] = -1;
        let mut h2 = [0i32; STATE_WIDTH];
        h2[0] = -1;
        h2[24] = 1;

        let mut acc1 = FibreSplitCounts::new();
        acc1.observe_indexed(&h1, 4, 7);
        acc1.observe_indexed(&h1, 3, 99);
        let p = std::env::temp_dir().join("test_x369_fibre_counts.bin");
        acc1.save_bin(&p).unwrap();

        let mut acc2 = FibreSplitCounts::load_bin(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(acc2.predict_indexed(&h1, 4), 7);
        assert_eq!(acc2.predict_indexed(&h1, 3), 99);
        acc2.observe(&h2, 13);
        acc2.observe_indexed(&h1, 4, 7);

        assert_eq!(acc2.total_transitions, 4);
        assert_eq!(acc2.predict_u32(&h1), 7);
        assert_eq!(acc2.predict_u32(&h2), 13);
        let (tbl, mask, fb) = acc2.export_gpu_table();
        assert!(!tbl.is_empty());
        assert!(mask > 0);
        assert_eq!(fb, 7);

        let k16 = FibreSplitCounts::keys_u32(&h1)[5];
        let (tbl_ov, _, _) = acc2.export_gpu_table_with_overrides(&[(k16, 99)]);
        let mut found_tag7 = false;
        for chunk in tbl_ov.chunks_exact(4) {
            if chunk[0] == k16.0 && chunk[1] == k16.1 && chunk[3] == 7 && chunk[2] == 100 {
                found_tag7 = true;
                break;
            }
        }
        assert!(found_tag7);
        let p1_before = acc2.predict_u32(&h1);
        let p2_before = acc2.predict_u32(&h2);
        let removed = acc2.quotient_redundant();
        assert!(removed > 0);
        assert_eq!(acc2.predict_u32(&h1), p1_before);
        assert_eq!(acc2.predict_u32(&h2), p2_before);
    }

    #[test]
    fn f3_local_readout_bank_solves_and_packs_trialectic_rule() {
        let mut bank = F3LocalReadoutBank::new(64, 64);
        let acc = FibreSplitCounts::new();
        let mut h = [0i32; STATE_WIDTH];
        h[0] = 1;
        let k1 = FibreSplitCounts::keys_u32(&h)[0];
        // Construct 20 samples where target depends algebraically on h[24]
        for i in 0..20 {
            let mut hi = h;
            hi[24] = if i % 2 == 0 { 1 } else { -1 };
            let y = if i % 2 == 0 { 3 } else { 5 };
            bank.observe(4, k1, &hi, y);
        }
        let (tbl, _mask, _fb, mats) = acc.export_gpu_table_with_f3(&[], &bank, 2048);
        assert!(!mats.is_empty());
        assert!(tbl.len() > (1 << 20) * 4);
        let mut h_test = h;
        h_test[24] = -1;
        assert_eq!(acc.predict_indexed_with_f3(&h_test, 4, &mats, 2048), 5);
    }

    #[test]
    fn round9_k2_self_indexed_f3_and_domain_pullback_mask_work() {
        let mut bank_k1 = F3LocalReadoutBank::new(64, 64);
        let mut bank_k2 = F3LocalReadoutBank::new(64, 64);
        let mut acc = FibreSplitCounts::new();
        let mut h = [0i32; STATE_WIDTH];
        h[0] = 1;
        h[24] = 1;
        let k2 = FibreSplitCounts::keys_u32(&h)[1];
        for i in 0..20 {
            let mut hi = h;
            hi[48] = if i % 2 == 0 { 1 } else { -1 };
            let y = if i % 2 == 0 { 7 } else { 11 };
            acc.observe_indexed(&hi, 2, y);
            bank_k2.observe(2, k2, &hi, y);
        }
        let (_tbl, _mask, _fb, mats_k1, mats_k2) = acc.export_gpu_table_round9(&[], &bank_k1, &bank_k2, 2048);
        assert!(!mats_k2.is_empty());
        let dom_masks = acc.domain_vocab_masks(2048);
        let m2 = dom_masks.get(&2).unwrap();
        assert_ne!(m2[0] & (1 << 7), 0);
        assert_ne!(m2[0] & (1 << 11), 0);
        assert_eq!(m2[0] & (1 << 5), 0);
        let mut h_test = h;
        h_test[48] = -1;
        // Clear dm[1] / dm[0] in a clone to verify k2 F3 self-indexed fallback directly
        let acc_empty = FibreSplitCounts::new();
        assert_eq!(acc_empty.predict_indexed_with_f3_levels(&h_test, 2, &mats_k2, &mats_k1, 2048), 11);
        let _ = bank_k1.samples.len();
    }

    #[test]
    fn round11_compositional_phi64_f3_quotient_bank_learns_residual_coupling() {
        let mut bank = F3QuotientReadoutBank::new(64, 128, 32, 1);
        let acc = FibreSplitCounts::new();
        let mut h = [0i32; STATE_WIDTH];
        h[0] = 1;
        h[8] = 1;
        let k1 = FibreSplitCounts::key_lex_u32(&h);
        // Target depends on cross-block context h[24] and h[48] + Residual h[8], invisible to k1!
        for i in 0..40 {
            let mut hi = h;
            hi[24] = if i % 2 == 0 { 1 } else { -1 };
            hi[48] = if (i / 2) % 2 == 0 { 1 } else { -1 };
            let y = match (hi[24], hi[48]) {
                (1, 1) => 3,
                (1, -1) => 5,
                (-1, 1) => 7,
                _ => 11,
            };
            bank.observe(1, k1, &hi, y);
        }
        let (_tbl, _mask, _fb, mats64, _mats64_k2) = acc.export_gpu_compositional_f3(&[], &bank, &bank, 2048);
        assert!(!mats64.is_empty());
        let mut h_test = h;
        h_test[24] = -1;
        h_test[48] = 1;
        assert_eq!(acc.predict_compositional_f3(&h_test, 1, &mats64, &mats64, 2048), 7);
    }

    #[test]
    fn radix_padic_path_mod9_and_coarsen_match_formalism() {
        let mut h = [0i32; STATE_WIDTH];
        h[24] = 1;
        h[25] = -1; // (1+1)*3 + (-1+1) = 6 -> base-9 digit 6
        h[48] = -1;
        h[49] = 1;  // (-1+1)*3 + (1+1) = 2 -> base-9 digit 2
        let p = radix_path_base9(&h, 2);
        assert_eq!(p % 9, 2);
        assert_eq!(coarsen_base9(p) % 9, 6);
    }

    #[test]
    fn k1_lex_preserves_full_factor_invariance_under_residual_changes() {
        let mut h_a = [0i32; STATE_WIDTH];
        h_a[0..8].copy_from_slice(&[1, -1, 0, 1, 1, 0, -1, 1]);
        let mut h_b = h_a;
        h_b[8] = 1;
        h_b[15] = -1;
        h_b[23] = 1;
        // Full (sites 0..7) quotient key is invariant under Residual (sites 8..23) changes.
        assert_eq!(FibreSplitCounts::key_lex_u32(&h_a), FibreSplitCounts::key_lex_u32(&h_b));

        let k_lex = FibreSplitCounts::key_lex_u32(&h_a);
        let mut bank = F3QuotientReadoutBank::new(64, 128, 32, 1);
        let acc = FibreSplitCounts::new();
        for _ in 0..20 {
            bank.observe(1, k_lex, &h_a, 3);
            bank.observe(1, k_lex, &h_b, 9);
        }
        let empty = F3QuotientReadoutBank::new(16, 0, 16, 1);
        let (_tbl, _mask, _fb, mats_k1, mats_k2, mats_r9) =
            acc.export_gpu_compositional_f3_r9(&[], &bank, &empty, &empty, 2048);
        assert_eq!(acc.predict_compositional_f3_r9(&h_a, 1, &mats_r9, &mats_k2, &mats_k1, 2048), 3);
        assert_eq!(acc.predict_compositional_f3_r9(&h_b, 1, &mats_r9, &mats_k2, &mats_k1, 2048), 9);
    }

    #[test]
    fn k2_lex_preserves_full_factor_invariance_under_residual_changes() {
        let mut h_a = [0i32; STATE_WIDTH];
        h_a[0..8].copy_from_slice(&[1, 0, -1, 1, 0, 1, -1, 0]);
        h_a[24..32].copy_from_slice(&[-1, 1, 0, -1, 1, 0, 1, -1]);
        let mut h_b = h_a;
        h_b[8] = 1;
        h_b[32] = -1;
        assert_eq!(FibreSplitCounts::key_k2_lex_u32(&h_a), FibreSplitCounts::key_k2_lex_u32(&h_b));

        let k2_lex = FibreSplitCounts::key_k2_lex_u32(&h_a);
        let mut bank_k2 = F3QuotientReadoutBank::new(64, 128, 32, 1);
        let empty = F3QuotientReadoutBank::new(16, 0, 16, 1);
        let acc = FibreSplitCounts::new();
        for _ in 0..20 {
            bank_k2.observe(1, k2_lex, &h_a, 4);
            bank_k2.observe(1, k2_lex, &h_b, 10);
        }
        let (_tbl, _mask, _fb, mats_k1, mats_k2, mats_r9) =
            acc.export_gpu_compositional_f3_r9(&[], &empty, &bank_k2, &empty, 2048);
        assert_eq!(acc.predict_compositional_f3_r9(&h_a, 1, &mats_r9, &mats_k2, &mats_k1, 2048), 4);
        assert_eq!(acc.predict_compositional_f3_r9(&h_b, 1, &mats_r9, &mats_k2, &mats_k1, 2048), 10);
    }

    #[test]
    fn k3_lex_preserves_full_factor_invariance_under_residual_changes() {
        let mut h_a = [0i32; STATE_WIDTH];
        h_a[0..8].copy_from_slice(&[1, 0, -1, 1, 0, 1, -1, 0]);
        h_a[24..32].copy_from_slice(&[-1, 1, 0, -1, 1, 0, 1, -1]);
        h_a[48..56].copy_from_slice(&[0, 1, 1, -1, 0, -1, 1, 0]);
        let mut h_b = h_a;
        h_b[8] = 1;
        h_b[32] = -1;
        h_b[56] = 1;
        assert_eq!(FibreSplitCounts::key_k3_lex_u32(&h_a), FibreSplitCounts::key_k3_lex_u32(&h_b));

        let k3_lex = FibreSplitCounts::key_k3_lex_u32(&h_a);
        let mut bank_k3 = F3QuotientReadoutBank::new(64, 128, 32, 1);
        let empty = F3QuotientReadoutBank::new(16, 0, 16, 1);
        let acc = FibreSplitCounts::new();
        for _ in 0..20 {
            bank_k3.observe(1, k3_lex, &h_a, 6);
            bank_k3.observe(1, k3_lex, &h_b, 12);
        }
        let (_tbl, _mask, _fb, mats_k1, mats_k2, mats_r9) =
            acc.export_gpu_compositional_f3_r9(&[], &empty, &empty, &bank_k3, 2048);
        assert_eq!(acc.predict_compositional_f3_r9(&h_a, 1, &mats_r9, &mats_k2, &mats_k1, 2048), 6);
        assert_eq!(acc.predict_compositional_f3_r9(&h_b, 1, &mats_r9, &mats_k2, &mats_k1, 2048), 12);
    }

    #[test]
    fn affine_steering_argmax_safe_preserves_winner_and_runnerup_zero_damage() {
        let mut w_mat = vec![[0u8; 64]; 4];
        // Slot 0 (target for fix): feature 0 = +1, feature 1 = +1
        w_mat[0][0] = 1;
        w_mat[0][1] = 1;
        // Slot 1 (wrong pred on fix): 0
        // Slot 2 (keep winner) vs Slot 3 (runner-up on keep): features 2 and 3
        w_mat[2][2] = 1;
        w_mat[3][3] = 1;

        let mut pv_fix = [0i32; 64];
        pv_fix[1] = -1; // slot 0 scores -1, slot 1 scores 0 -> slot 1 wrongly wins
        let mut pv_keep = [0i32; 64];
        pv_keep[2] = 2; // slot 2 scores +2
        pv_keep[3] = 1; // slot 3 (runner-up) scores +1 -> slot 2 wins by +1

        let (delta, scale) = solve_affine_steering_argmax_safe(
            &w_mat, 0, 1, &pv_fix, &[(pv_keep, 2)]
        ).expect("expected argmax-safe steering");
        let mut pv_fixed = [0i32; 64];
        let mut pv_kept = [0i32; 64];
        for f in 0..64 {
            pv_fixed[f] = pv_fix[f] + (scale as i32) * delta[f];
            pv_kept[f] = pv_keep[f] + (scale as i32) * delta[f];
        }
        assert_eq!(eval_mat_int_argmax(&w_mat, &pv_fixed), 0);
        assert_eq!(eval_mat_int_argmax(&w_mat, &pv_kept), 2);
    }

    #[test]
    fn residual_delta_pack_roundtrips_16_trits() {
        let d = [1, -1, 0, 1, 0, -1, 1, 0, -1, 1, 0, 0, 1, -1, 0, 1];
        let packed = pack_residual_delta_u32(&d);
        assert_ne!(packed, 0);
        for (i, &expected) in d.iter().enumerate() {
            let code = (packed >> (i * 2)) & 3;
            let decoded = match code { 1 => 1, 2 => -1, _ => 0 };
            assert_eq!(decoded, expected);
        }
    }

    #[test]
    fn k4_lex_preserves_full_factor_invariance_under_residual_changes() {
        let mut h_a = [0i32; STATE_WIDTH];
        h_a[0..8].copy_from_slice(&[1, 0, -1, 1, 0, 1, -1, 0]);
        h_a[24..32].copy_from_slice(&[-1, 1, 0, -1, 1, 0, 1, -1]);
        h_a[48..56].copy_from_slice(&[0, 1, 1, -1, 0, -1, 1, 0]);
        h_a[72..80].copy_from_slice(&[1, -1, 1, 0, -1, 1, 0, -1]);
        let mut h_b = h_a;
        h_b[8] = 1;
        h_b[80] = -1;
        assert_eq!(FibreSplitCounts::key_k4_lex_u32(&h_a), FibreSplitCounts::key_k4_lex_u32(&h_b));
    }

    #[test]
    fn f3_ternary_address_bank_learns_rare_tokens_beyond_top8_and_pulls_back_domain() {
        let mut addr_bank = F3TernaryAddressBank::new(64, 16, 1);
        let mut acc = FibreSplitCounts::new();
        // Register 12 distinct domain-1 tokens (exceeding top-8 truncation!)
        let rare_toks: [u32; 12] = [17, 139, 251, 389, 512, 677, 811, 997, 1153, 1409, 1723, 1999];
        let mut states = Vec::new();
        // 21 coordinates (h[48..55], h[72..79], h[8..15]) are invisible to k2_lex: give each of 12 tokens 2 dedicated orthogonal features
        let feat_pool: [usize; 24] = [
            48, 49, 50, 51, 52, 53, 54,
            72, 73, 74, 75, 76, 77, 78,
            8, 9, 10, 11, 12, 13, 14, 15,
            120, 121,
        ];
        for (idx, &tok) in rare_toks.iter().enumerate() {
            let mut h = [0i32; STATE_WIDTH];
            h[0] = 1;
            h[24] = -1;
            h[feat_pool[2 * idx]] = 1;
            h[feat_pool[2 * idx + 1]] = 1;
            acc.observe_indexed(&h, 1, tok);
            states.push((h, tok));
        }
        let k2 = FibreSplitCounts::key_k2_lex_u32(&states[0].0);
        for round in 0..240 {
            let (ref h, tok) = states[(round * 5) % 12];
            addr_bank.observe(1, k2, h, tok);
        }
        let empty_q = F3QuotientReadoutBank::new(0, 0, 16, 1);
        let (_tbl, _mask, _fb, mk1, mk2, mr9, mk4, maddr, dmasks) =
            acc.export_gpu_compositional_f3_addr(&[], &empty_q, &empty_q, &empty_q, &empty_q, &addr_bank, 2048);
        assert!(!maddr.is_empty(), "expected 7-trit TernaryAddress matrix emitted");
        // Verify prediction on the 11th token (index 10 = 1723, outside top-8!)
        let pred = acc.predict_compositional_f3_addr(&states[10].0, 1, &mk4, &mr9, &mk2, &maddr, &mk1, &dmasks, 2048);
        assert_eq!(pred, 1723);
    }
}

/// Base-9 p-adic path encoding over blocks 1..=depth (RecursiveRadixHypervoxel: mod 9 = local branch, div 9 = coarsen).
#[inline]
pub fn radix_path_base9(h: &[i32; STATE_WIDTH], depth: usize) -> u64 {
    let mut path = 0u64;
    let d_max = depth.min(15);
    for blk in 1..=d_max {
        let b = blk * 24;
        let t0 = (h[b] + 1) as u64;
        let t1 = (h[b + 1] + 1) as u64;
        let digit = t0 * 3 + t1; // 0..8 in Fin 9
        path = path * 9 + digit;
    }
    path
}

#[inline]
pub fn coarsen_base9(path: u64) -> u64 {
    path / 9
}

/// 64-feature compositional F3 basis over all 3x8 lanes, retained Residual (8..15), and 27-term trialectic faces.
#[inline]
pub fn phi64_f3(h: &[i32; STATE_WIDTH]) -> [u8; 64] {
    let mut phi = [0u8; 64];
    for d in 0..7 {
        phi[d] = to_f3(h[24 + d]);
        phi[7 + d] = to_f3(h[48 + d]);
        phi[14 + d] = to_f3(h[72 + d]);
        phi[21 + d] = to_f3(h[d] * h[24 + d]);
        phi[28 + d] = to_f3(h[8 + d]);              // Retained Residual lane (sites 8..14)
        phi[35 + d] = to_f3(h[8 + d] * h[24 + d]);  // Residual x Context interaction
    }
    // Dynamic ternary Key-Value induction attention over blocks 5..15:
    // Match Query h[0..6] against Key h[blk*24..], read Value h[(best_blk - 1)*24..]
    let mut best_blk = 5usize;
    let mut best_attn = i32::MIN;
    for blk in 5..16usize {
        let b = blk * 24;
        let mut nz = 0i32;
        let mut sc = 0i32;
        for d in 0..7usize {
            let hb = h[b + d];
            let hr = h[b + 8 + d];
            if hb != 0 || hr != 0 {
                nz += 1;
            }
            sc += h[d] * hb + h[8 + d] * hr;
        }
        let total = if nz > 0 { sc * 2 + nz } else { -1000 };
        if total > best_attn {
            best_attn = total;
            best_blk = blk;
        }
    }
    let ab = (best_blk - 1) * 24;
    for d in 0..7usize {
        phi[42 + d] = to_f3(h[ab + d]);             // Value block lexical trits (following matched Key)
    }
    phi[49] = to_f3(h[15]);                         // Residual lane bit 15
    phi[50] = to_f3(h[0] * h[8] * h[16]);           // Intra-block triadic face
    phi[51] = to_f3(h[24] * h[32] * h[40]);         // Block-1 triadic face
    phi[52] = to_f3(h[0] * h[24] * h[48]);          // 3-step temporal triadic face d=0
    phi[53] = to_f3(h[1] * h[25] * h[49]);          // 3-step temporal triadic face d=1
    phi[54] = to_f3(h[2] * h[26] * h[50]);          // 3-step temporal triadic face d=2
    phi[55] = to_f3(h[1] * h[9] * h[17]);           // Intra-block triadic face d=1
    phi[56] = to_f3(h[2] * h[10] * h[18]);          // Intra-block triadic face d=2
    phi[57] = to_f3(h[3] * h[11] * h[19]);          // Intra-block triadic face d=3
    phi[58] = to_f3(h[4] * h[12] * h[20]);          // Intra-block triadic face d=4
    phi[59] = to_f3(h[ab + 8]);                     // Attended block Residual 0
    phi[60] = to_f3(h[ab + 9]);                     // Attended block Residual 1
    phi[61] = to_f3(h[ab + 10]);                    // Attended block Residual 2
    phi[62] = to_f3(bal(best_blk as i32 - 9));      // Attended distance trit
    phi[63] = 1;
    phi
}

#[inline]
pub fn eval_packed_f3_mat64(phi: &[u8; 64], packed: &[u32], _vocab: u32) -> u32 {
    // packed[0..4]: 8 candidate u16 token IDs
    // packed[4..36]: 8 x 64 ternary weights {-1, 0, +1} encoded as 2-bit (0->0, 1->+1, 2->-1)
    let mut best_tok = u32::MAX;
    let mut best_score = i32::MIN;
    for m in 0..8usize {
        let cand = (packed[m / 2] >> ((m % 2) * 16)) & 0xffff;
        if cand == 0xffff {
            continue;
        }
        let mut score = 0i32;
        for f in 0..64usize {
            let idx = m * 64 + f;
            let w_code = (packed[4 + idx / 16] >> ((idx % 16) * 2)) & 3;
            let w = if w_code == 1 { 1i32 } else if w_code == 2 { -1i32 } else { 0i32 };
            let pv = from_f3(phi[f]) as i32;
            score += w * pv;
        }
        if score > best_score {
            best_score = score;
            best_tok = cand;
        }
    }
    if best_score <= -6 {
        return u32::MAX;
    }
    best_tok
}

#[inline]
pub fn eval_packed_f3_addr64(
    phi: &[u8; 64],
    packed: &[u32],
    vocab: u32,
    dom_mask: Option<&[u16]>,
) -> u32 {
    let is_adm = |t: u32| -> bool {
        if t >= vocab {
            return false;
        }
        if let Some(m) = dom_mask {
            let w = (t as usize) >> 4;
            if w < m.len() {
                return (m[w] & (1u16 << (t & 15))) != 0;
            }
        }
        true
    };
    let mut s = [0i32; 7];
    let mut d = [1u32; 7];
    let mut tok0 = 0u32;
    let mut pow3 = 1u32;
    for j in 0..7usize {
        let mut sc = 0i32;
        for f in 0..64usize {
            let idx = j * 64 + f;
            let wc = (packed[4 + idx / 16] >> ((idx % 16) * 2)) & 3;
            let w = if wc == 1 { 1i32 } else if wc == 2 { -1i32 } else { 0i32 };
            sc += w * (from_f3(phi[f]) as i32);
        }
        s[j] = sc;
        let dj = if sc >= 2 { 2u32 } else if sc <= -2 { 0u32 } else { 1u32 };
        d[j] = dj;
        tok0 += dj * pow3;
        pow3 *= 3;
    }
    if is_adm(tok0) {
        return tok0;
    }
    // RankedBlockPullback: paid high-margin digits stay locked; reopen single lowest-margin digit
    let mut best_j = 0usize;
    let mut best_dist = i32::MAX;
    for j in 0..7usize {
        let dist = (2 * s[j].abs() - 3).abs();
        if dist < best_dist {
            best_dist = dist;
            best_j = j;
        }
    }
    d[best_j] = match d[best_j] {
        2 => 1,
        0 => 1,
        _ => if s[best_j] >= 0 { 2 } else { 0 },
    };
    let mut tok1 = 0u32;
    let mut p3 = 1u32;
    for j in 0..7usize {
        tok1 += d[j] * p3;
        p3 *= 3;
    }
    if is_adm(tok1) {
        tok1
    } else {
        u32::MAX
    }
}

pub struct StreamingTernaryAddressFibre {
    pub weights: [i32; 512], // 7 x 64 digit weights (row 7 unused, 36-u32 stride aligned)
    pub uni_tok: u32,
    pub uni_cnt: u32,
    pub total_seen: u32,
    pub val_addr_hits: u32,
    pub val_uni_hits: u32,
}

impl Default for StreamingTernaryAddressFibre {
    fn default() -> Self {
        Self {
            weights: [0; 512],
            uni_tok: u32::MAX,
            uni_cnt: 0,
            total_seen: 0,
            val_addr_hits: 0,
            val_uni_hits: 0,
        }
    }
}

impl StreamingTernaryAddressFibre {
    #[inline]
    pub fn update(&mut self, phi: &[u8; 64], y: u32) {
        if y >= 2187 {
            return;
        }
        if self.uni_tok == y {
            self.uni_cnt = self.uni_cnt.saturating_add(1);
        } else if self.uni_cnt == 0 {
            self.uni_tok = y;
            self.uni_cnt = 1;
        } else {
            self.uni_cnt -= 1;
        }
        let mut s = [0i32; 7];
        let mut pred_tok = 0u32;
        let mut pow3 = 1u32;
        for j in 0..7usize {
            let mut sc = 0i32;
            let base = j * 64;
            for f in 0..64usize {
                let w = self.weights[base + f];
                let ws = if w > 1 { 1i32 } else if w < -1 { -1i32 } else { 0i32 };
                sc += ws * (from_f3(phi[f]) as i32);
            }
            s[j] = sc;
            let dj = if sc >= 2 { 2u32 } else if sc <= -2 { 0u32 } else { 1u32 };
            pred_tok += dj * pow3;
            pow3 *= 3;
        }
        self.total_seen = self.total_seen.saturating_add(1);
        if self.total_seen % 8 == 0 && self.total_seen >= 16 {
            if pred_tok == y {
                self.val_addr_hits += 1;
            }
            if self.uni_tok == y {
                self.val_uni_hits += 1;
            }
        } else {
            let mut rem = y;
            for j in 0..7usize {
                let dj = (rem % 3) as i32; // 0, 1, 2 -> balanced -1, 0, +1
                rem /= 3;
                let tj = dj - 1;
                let dir = if tj == 1 && s[j] < 2 {
                    1
                } else if tj == -1 && s[j] > -2 {
                    -1
                } else if tj == 0 && s[j] >= 2 {
                    -1
                } else if tj == 0 && s[j] <= -2 {
                    1
                } else {
                    0
                };
                if dir != 0 {
                    let base = j * 64;
                    for f in 0..64usize {
                        let pv = from_f3(phi[f]) as i32;
                        if pv != 0 {
                            self.weights[base + f] = self.weights[base + f].saturating_add(dir * pv);
                        }
                    }
                }
            }
        }
    }
}

pub struct F3TernaryAddressBank {
    pub samples: HashMap<(u32, u32, u32), StreamingTernaryAddressFibre>,
    pub max_fibres: usize,
    pub min_samples: usize,
    pub min_margin: usize,
}

impl F3TernaryAddressBank {
    pub fn new(max_fibres: usize, min_samples: usize, min_margin: usize) -> Self {
        Self {
            samples: HashMap::new(),
            max_fibres,
            min_samples,
            min_margin,
        }
    }

    #[inline]
    pub fn observe(&mut self, domain_id: u32, k: (u32, u32), h: &[i32; STATE_WIDTH], y: u32) {
        let key = (domain_id, k.0, k.1);
        let phi = phi64_f3(h);
        if let Some(f) = self.samples.get_mut(&key) {
            f.update(&phi, y);
        } else if self.samples.len() < self.max_fibres {
            let mut f = StreamingTernaryAddressFibre::default();
            f.update(&phi, y);
            self.samples.insert(key, f);
        }
    }

    pub fn fit_and_pack(&self, base_offset: u32) -> (HashMap<(u32, u32, u32), [u32; 36]>, Vec<((u32, u32), u32, u32)>, Vec<u32>) {
        let mut mats_map = HashMap::new();
        let mut slots = Vec::new();
        let mut packed_buf = Vec::new();
        for (&(did, klo, khi), fibre) in &self.samples {
            if (fibre.total_seen as usize) < self.min_samples {
                continue;
            }
            if (fibre.val_addr_hits as usize) < (fibre.val_uni_hits as usize) + self.min_margin {
                continue;
            }
            let mut mat = [0u32; 36];
            mat[0] = 0xFFFF_FFFF;
            mat[1] = 0xFFFF_FFFF;
            mat[2] = 0xFFFF_FFFF;
            mat[3] = 0xFFFF_FFFF;
            for j in 0..7usize {
                for f in 0..64usize {
                    let w = fibre.weights[j * 64 + f];
                    let wc = if w > 1 { 1u32 } else if w < -1 { 2u32 } else { 0u32 };
                    let idx = j * 64 + f;
                    mat[4 + idx / 16] |= wc << ((idx % 16) * 2);
                }
            }
            let mat_off = base_offset + (packed_buf.len() as u32);
            packed_buf.extend_from_slice(&mat);
            mats_map.insert((did, klo, khi), mat);
            slots.push(((klo, khi), did, mat_off));
        }
        (mats_map, slots, packed_buf)
    }
}

/// Streaming mistake-driven ternary perceptron fibre (no 128-sample cap; trains across all 27.5M+ transitions).
pub struct StreamingQuotientFibre {
    pub cands: [u32; 8],
    pub cand_counts: [u32; 8],
    pub weights: [i32; 512], // 8 x 64 signed accumulators
    pub total_seen: u32,
    pub val_f3_hits: u32,
    pub val_uni_hits: u32,
}

impl Default for StreamingQuotientFibre {
    fn default() -> Self {
        Self {
            cands: [u32::MAX; 8],
            cand_counts: [0; 8],
            weights: [0; 512],
            total_seen: 0,
            val_f3_hits: 0,
            val_uni_hits: 0,
        }
    }
}

impl StreamingQuotientFibre {
    #[inline]
    fn score_cands(&self, phi: &[u8; 64]) -> (usize, u32) {
        let mut best_m = 0usize;
        let mut best_tok = u32::MAX;
        let mut best_score = i32::MIN;
        for m in 0..8usize {
            let c = self.cands[m];
            if c == u32::MAX {
                continue;
            }
            let mut s = 0i32;
            let base = m * 64;
            for f in 0..64usize {
                let w = self.weights[base + f];
                let ws = if w > 1 { 1i32 } else if w < -1 { -1i32 } else { 0i32 };
                let pv = from_f3(phi[f]) as i32;
                s += ws * pv;
            }
            if s > best_score {
                best_score = s;
                best_tok = c;
                best_m = m;
            }
        }
        (best_m, best_tok)
    }

    #[inline]
    pub fn update(&mut self, phi: &[u8; 64], y: u32) {
        // Space-saving / top-8 candidate tracking
        let mut y_m = None;
        let mut empty_m = None;
        let mut min_m = 0usize;
        for m in 0..8usize {
            if self.cands[m] == y {
                y_m = Some(m);
                break;
            }
            if self.cands[m] == u32::MAX && empty_m.is_none() {
                empty_m = Some(m);
            }
            if self.cand_counts[m] < self.cand_counts[min_m] {
                min_m = m;
            }
        }
        let slot_m = if let Some(m) = y_m {
            self.cand_counts[m] = self.cand_counts[m].saturating_add(1);
            Some(m)
        } else if let Some(m) = empty_m {
            self.cands[m] = y;
            self.cand_counts[m] = 1;
            Some(m)
        } else {
            // Replace weakest slot if it has <= 1 count, otherwise decrement
            if self.cand_counts[min_m] <= 1 {
                self.cands[min_m] = y;
                self.cand_counts[min_m] = 1;
                let base = min_m * 64;
                self.weights[base..base + 64].fill(0);
                Some(min_m)
            } else {
                self.cand_counts[min_m] -= 1;
                None
            }
        };

        // Find current unigram argmax
        let mut uni_tok = self.cands[0];
        let mut uni_cnt = self.cand_counts[0];
        for m in 1..8usize {
            if self.cands[m] != u32::MAX && self.cand_counts[m] > uni_cnt {
                uni_cnt = self.cand_counts[m];
                uni_tok = self.cands[m];
            }
        }

        let (pred_m, pred_tok) = self.score_cands(phi);
        self.total_seen = self.total_seen.saturating_add(1);
        if self.total_seen % 8 == 0 && self.total_seen >= 16 {
            if pred_tok == y {
                self.val_f3_hits += 1;
            }
            if uni_tok == y {
                self.val_uni_hits += 1;
            }
        } else if let Some(ym) = slot_m {
            if pred_tok != y {
                let ybase = ym * 64;
                let pbase = pred_m * 64;
                for f in 0..64usize {
                    let pv = from_f3(phi[f]) as i32;
                    if pv != 0 {
                        self.weights[ybase + f] = self.weights[ybase + f].saturating_add(pv);
                        if pred_tok != u32::MAX && pred_m != ym {
                            self.weights[pbase + f] = self.weights[pbase + f].saturating_sub(pv);
                        }
                    }
                }
            }
        }
    }
}

/// Compositional QuotientCode ternary classifier bank (streaming mistake-driven perceptron, unlimited samples).
pub struct F3QuotientReadoutBank {
    pub samples: HashMap<(u32, u32, u32), StreamingQuotientFibre>,
    pub max_fibres: usize,
    pub max_per_fibre: usize,
    pub min_samples: usize,
    pub min_margin: usize,
}

impl F3QuotientReadoutBank {
    pub fn new(max_fibres: usize, max_per_fibre: usize, min_samples: usize, min_margin: usize) -> Self {
        Self {
            samples: HashMap::new(),
            max_fibres,
            max_per_fibre,
            min_samples,
            min_margin,
        }
    }

    #[inline]
    pub fn observe(&mut self, domain_id: u32, k1: (u32, u32), h: &[i32; STATE_WIDTH], y: u32) {
        let key = (domain_id, k1.0, k1.1);
        let phi = phi64_f3(h);
        if let Some(fibre) = self.samples.get_mut(&key) {
            fibre.update(&phi, y);
        } else if self.samples.len() < self.max_fibres {
            let mut fibre = StreamingQuotientFibre::default();
            fibre.update(&phi, y);
            self.samples.insert(key, fibre);
        }
    }

    pub fn fit_and_pack(&self, base_offset: u32, _vocab: u32) -> (HashMap<(u32, u32, u32), [u32; 36]>, Vec<((u32, u32), u32, u32)>, Vec<u32>) {
        let mut mats_map = HashMap::new();
        let mut slots = Vec::new();
        let mut packed_buf = Vec::new();
        for (&(did, klo, khi), fibre) in &self.samples {
            if (fibre.total_seen as usize) < self.min_samples || fibre.cands[1] == u32::MAX {
                continue;
            }
            if self.min_margin > 1 && (fibre.val_f3_hits as usize) < (fibre.val_uni_hits as usize) + self.min_margin {
                continue;
            }
            let mut mat = [0u32; 36];
            mat[0] = 0xFFFF_FFFF;
            mat[1] = 0xFFFF_FFFF;
            mat[2] = 0xFFFF_FFFF;
            mat[3] = 0xFFFF_FFFF;
            // Sort candidates by frequency descending so tie-breaking always favors unigram argmax
            let mut order: Vec<usize> = (0..8usize).filter(|&m| fibre.cands[m] != u32::MAX).collect();
            order.sort_unstable_by(|&a, &b| fibre.cand_counts[b].cmp(&fibre.cand_counts[a]).then_with(|| a.cmp(&b)));
            for (out_m, &src_m) in order.iter().enumerate() {
                let cand = fibre.cands[src_m];
                let shift = (out_m % 2) * 16;
                mat[out_m / 2] = (mat[out_m / 2] & !(0xFFFFu32 << shift)) | ((cand & 0xFFFFu32) << shift);
                for f in 0..64usize {
                    let w = fibre.weights[src_m * 64 + f];
                    let w_code = if w > 1 { 1u32 } else if w < -1 { 2u32 } else { 0u32 };
                    let idx = out_m * 64 + f;
                    mat[4 + idx / 16] |= w_code << ((idx % 16) * 2);
                }
            }
            let mat_off = base_offset + (packed_buf.len() as u32);
            packed_buf.extend_from_slice(&mat);
            mats_map.insert((did, klo, khi), mat);
            slots.push(((klo, khi), did, mat_off));
        }
        (mats_map, slots, packed_buf)
    }
}

impl FibreSplitCounts {
    #[inline]
    pub fn predict_compositional_f3(
        &self,
        h: &[i32; STATE_WIDTH],
        domain_id: u32,
        mats_k2: &HashMap<(u32, u32, u32), [u32; 36]>,
        mats_k1: &HashMap<(u32, u32, u32), [u32; 36]>,
        vocab: u32,
    ) -> u32 {
        let empty_r9 = HashMap::new();
        self.predict_compositional_f3_r9(h, domain_id, &empty_r9, mats_k2, mats_k1, vocab)
    }

    #[inline]
    pub fn predict_compositional_f3_r9(
        &self,
        h: &[i32; STATE_WIDTH],
        domain_id: u32,
        mats_r9: &HashMap<(u32, u32, u32), [u32; 36]>,
        mats_k2: &HashMap<(u32, u32, u32), [u32; 36]>,
        mats_k1: &HashMap<(u32, u32, u32), [u32; 36]>,
        vocab: u32,
    ) -> u32 {
        let empty_k4 = HashMap::new();
        self.predict_compositional_f3_k4(h, domain_id, &empty_k4, mats_r9, mats_k2, mats_k1, vocab)
    }

    #[inline]
    pub fn predict_compositional_f3_k4(
        &self,
        h: &[i32; STATE_WIDTH],
        domain_id: u32,
        mats_k4: &HashMap<(u32, u32, u32), [u32; 36]>,
        mats_r9: &HashMap<(u32, u32, u32), [u32; 36]>,
        mats_k2: &HashMap<(u32, u32, u32), [u32; 36]>,
        mats_k1: &HashMap<(u32, u32, u32), [u32; 36]>,
        vocab: u32,
    ) -> u32 {
        let empty_addr = HashMap::new();
        let empty_masks = HashMap::new();
        self.predict_compositional_f3_addr(h, domain_id, mats_k4, mats_r9, mats_k2, &empty_addr, mats_k1, &empty_masks, vocab)
    }

    #[inline]
    pub fn predict_compositional_f3_addr(
        &self,
        h: &[i32; STATE_WIDTH],
        domain_id: u32,
        mats_k4: &HashMap<(u32, u32, u32), [u32; 36]>,
        mats_r9: &HashMap<(u32, u32, u32), [u32; 36]>,
        mats_k2: &HashMap<(u32, u32, u32), [u32; 36]>,
        mats_addr: &HashMap<(u32, u32, u32), [u32; 36]>,
        mats_k1: &HashMap<(u32, u32, u32), [u32; 36]>,
        dom_masks: &HashMap<u32, Vec<u16>>,
        vocab: u32,
    ) -> u32 {
        let _ks = Self::keys_u32(h);
        let k_lex = Self::key_lex_u32(h);
        let k2_lex = Self::key_k2_lex_u32(h);
        let k3_lex = Self::key_k3_lex_u32(h);
        let k4_lex = Self::key_k4_lex_u32(h);
        let phi = phi64_f3(h);
        let dm_slice = if domain_id != 0 { dom_masks.get(&domain_id).map(|v| v.as_slice()) } else { None };
        if domain_id != 0 {
            if let Some(mat) = mats_k4.get(&(domain_id, k4_lex.0, k4_lex.1)) {
                let tok = eval_packed_f3_mat64(&phi, mat, vocab);
                if tok < vocab {
                    return tok;
                }
            }
            if let Some(mat) = mats_r9.get(&(domain_id, k3_lex.0, k3_lex.1)) {
                let tok = eval_packed_f3_mat64(&phi, mat, vocab);
                if tok < vocab {
                    return tok;
                }
            }
            if let Some(mat) = mats_k2.get(&(domain_id, k2_lex.0, k2_lex.1)) {
                let tok = eval_packed_f3_mat64(&phi, mat, vocab);
                if tok < vocab {
                    return tok;
                }
            }
            if let Some(mat) = mats_addr.get(&(domain_id, k2_lex.0, k2_lex.1)) {
                let tok = eval_packed_f3_addr64(&phi, mat, vocab, dm_slice);
                if tok < vocab {
                    return tok;
                }
            }
            if let Some(mat) = mats_k1.get(&(domain_id, k_lex.0, k_lex.1)) {
                let tok = eval_packed_f3_mat64(&phi, mat, vocab);
                if tok < vocab {
                    return tok;
                }
            }
            if let Some(dm) = self.domain_maps.get(&domain_id) {
                if let Some(entry) = dm[0].get(&k_lex) {
                    return entry.counts.argmax();
                }
            }
        }
        if let Some(mat) = mats_k4.get(&(0, k4_lex.0, k4_lex.1)) {
            let tok = eval_packed_f3_mat64(&phi, mat, vocab);
            if tok < vocab {
                return tok;
            }
        }
        if let Some(mat) = mats_r9.get(&(0, k3_lex.0, k3_lex.1)) {
            let tok = eval_packed_f3_mat64(&phi, mat, vocab);
            if tok < vocab {
                return tok;
            }
        }
        if let Some(mat) = mats_k2.get(&(0, k2_lex.0, k2_lex.1)) {
            let tok = eval_packed_f3_mat64(&phi, mat, vocab);
            if tok < vocab {
                return tok;
            }
        }
        if let Some(mat) = mats_addr.get(&(0, k2_lex.0, k2_lex.1)) {
            let tok = eval_packed_f3_addr64(&phi, mat, vocab, dm_slice);
            if tok < vocab {
                return tok;
            }
        }
        if let Some(mat) = mats_k1.get(&(0, k_lex.0, k_lex.1)) {
            let tok = eval_packed_f3_mat64(&phi, mat, vocab);
            if tok < vocab {
                return tok;
            }
        }
        if let Some(entry) = self.maps[0].get(&k_lex) {
            return entry.counts.argmax();
        }
        Self::argmax_map(&self.mg)
    }

    pub fn export_gpu_compositional_f3(
        &self,
        overrides: &[((u32, u32), u32)],
        f3_k1: &F3QuotientReadoutBank,
        f3_k2: &F3QuotientReadoutBank,
        vocab: u32,
    ) -> (Vec<u32>, u32, u32, HashMap<(u32, u32, u32), [u32; 36]>, HashMap<(u32, u32, u32), [u32; 36]>) {
        let r9_empty = F3QuotientReadoutBank::new(0, 0, 16, 1);
        let (t, m, fb, mk1, mk2, _mr9) = self.export_gpu_compositional_f3_r9(overrides, f3_k1, f3_k2, &r9_empty, vocab);
        (t, m, fb, mk1, mk2)
    }

    pub fn export_gpu_compositional_f3_r9(
        &self,
        overrides: &[((u32, u32), u32)],
        f3_k1: &F3QuotientReadoutBank,
        f3_k2: &F3QuotientReadoutBank,
        f3_r9: &F3QuotientReadoutBank,
        vocab: u32,
    ) -> (Vec<u32>, u32, u32, HashMap<(u32, u32, u32), [u32; 36]>, HashMap<(u32, u32, u32), [u32; 36]>, HashMap<(u32, u32, u32), [u32; 36]>) {
        let k4_empty = F3QuotientReadoutBank::new(0, 0, 16, 1);
        let (t, m, fb, mk1, mk2, mr9, _mk4) = self.export_gpu_compositional_f3_k4(overrides, f3_k1, f3_k2, f3_r9, &k4_empty, vocab);
        (t, m, fb, mk1, mk2, mr9)
    }

    pub fn export_gpu_compositional_f3_k4(
        &self,
        overrides: &[((u32, u32), u32)],
        f3_k1: &F3QuotientReadoutBank,
        f3_k2: &F3QuotientReadoutBank,
        f3_r9: &F3QuotientReadoutBank,
        f3_k4: &F3QuotientReadoutBank,
        vocab: u32,
    ) -> (Vec<u32>, u32, u32, HashMap<(u32, u32, u32), [u32; 36]>, HashMap<(u32, u32, u32), [u32; 36]>, HashMap<(u32, u32, u32), [u32; 36]>, HashMap<(u32, u32, u32), [u32; 36]>) {
        let addr_empty = F3TernaryAddressBank::new(0, 16, 1);
        let (t, m, fb, mk1, mk2, mr9, mk4, _maddr, _dmasks) =
            self.export_gpu_compositional_f3_addr(overrides, f3_k1, f3_k2, f3_r9, f3_k4, &addr_empty, vocab);
        (t, m, fb, mk1, mk2, mr9, mk4)
    }

    pub fn export_gpu_compositional_f3_addr(
        &self,
        overrides: &[((u32, u32), u32)],
        f3_k1: &F3QuotientReadoutBank,
        f3_k2: &F3QuotientReadoutBank,
        f3_r9: &F3QuotientReadoutBank,
        f3_k4: &F3QuotientReadoutBank,
        f3_addr: &F3TernaryAddressBank,
        vocab: u32,
    ) -> (
        Vec<u32>,
        u32,
        u32,
        HashMap<(u32, u32, u32), [u32; 36]>,
        HashMap<(u32, u32, u32), [u32; 36]>,
        HashMap<(u32, u32, u32), [u32; 36]>,
        HashMap<(u32, u32, u32), [u32; 36]>,
        HashMap<(u32, u32, u32), [u32; 36]>,
        HashMap<u32, Vec<u16>>,
    ) {
        let dom_masks = self.domain_vocab_masks(vocab);
        let mask_entries: usize = dom_masks.values().map(|v| v.len()).sum();
        let k1_entries = self.maps[0].len() + self.domain_maps.values().map(|dm| dm[0].len()).sum::<usize>();
        let total_entries = k1_entries + overrides.len() + f3_k1.max_fibres + f3_k2.max_fibres + f3_r9.max_fibres + f3_k4.max_fibres + f3_addr.max_fibres + mask_entries;
        let cap = (total_entries * 2).next_power_of_two().max(1 << 20).min(1 << 26);
        let mask = (cap - 1) as u32;
        let (mats_k1, slots_k1, buf_k1) = f3_k1.fit_and_pack((cap * 4) as u32, vocab);
        let (mats_k2, slots_k2, buf_k2) = f3_k2.fit_and_pack((cap * 4 + buf_k1.len()) as u32, vocab);
        let (mats_r9, slots_r9, buf_r9) = f3_r9.fit_and_pack((cap * 4 + buf_k1.len() + buf_k2.len()) as u32, vocab);
        let (mats_k4, slots_k4, buf_k4) = f3_k4.fit_and_pack((cap * 4 + buf_k1.len() + buf_k2.len() + buf_r9.len()) as u32, vocab);
        let (mats_addr, slots_addr, buf_addr) = f3_addr.fit_and_pack((cap * 4 + buf_k1.len() + buf_k2.len() + buf_r9.len() + buf_k4.len()) as u32);
        let off_addr = cap * 4 + buf_k1.len() + buf_k2.len() + buf_r9.len() + buf_k4.len();
        let mut table = vec![0u32; off_addr + buf_addr.len()];
        table[cap * 4..cap * 4 + buf_k1.len()].copy_from_slice(&buf_k1);
        table[cap * 4 + buf_k1.len()..cap * 4 + buf_k1.len() + buf_k2.len()].copy_from_slice(&buf_k2);
        table[cap * 4 + buf_k1.len() + buf_k2.len()..cap * 4 + buf_k1.len() + buf_k2.len() + buf_r9.len()].copy_from_slice(&buf_r9);
        table[cap * 4 + buf_k1.len() + buf_k2.len() + buf_r9.len()..off_addr].copy_from_slice(&buf_k4);
        table[off_addr..].copy_from_slice(&buf_addr);
        let mut insert_raw = |klo: u32, khi: u32, raw_v: u32, tag: u32| {
            let mut slot = (klo ^ khi.wrapping_mul(2654435761u32)) & mask;
            for _ in 0..32 {
                let base = (slot as usize) * 4;
                if table[base + 2] == 0 {
                    table[base] = klo;
                    table[base + 1] = khi;
                    table[base + 2] = raw_v;
                    table[base + 3] = tag;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        };
        for &((klo, khi), val) in overrides {
            insert_raw(klo, khi, val + 1, 7u32);
        }
        for &((klo, khi), did, mat_off) in &slots_k1 {
            insert_raw(klo, khi, mat_off, 144u32 + did);
        }
        for &((klo, khi), did, mat_off) in &slots_k2 {
            insert_raw(klo, khi, mat_off, 176u32 + did);
        }
        for &((klo, khi), did, mat_off) in &slots_r9 {
            insert_raw(klo, khi, mat_off, 208u32 + did);
        }
        for &((klo, khi), did, mat_off) in &slots_k4 {
            insert_raw(klo, khi, mat_off, 224u32 + did);
        }
        for &((klo, khi), did, mat_off) in &slots_addr {
            insert_raw(klo, khi, mat_off, 240u32 + did);
        }
        for (&did, mvec) in &dom_masks {
            for (widx, &bits) in mvec.iter().enumerate() {
                insert_raw(widx as u32, did, (bits as u32) | 0x10000u32, 192u32);
            }
        }
        for (&(klo, khi), entry) in &self.maps[0] {
            let (v1, v2) = entry.counts.top2();
            insert_raw(klo, khi, (v1 + 1) | (v2.map(|v| (v + 1) << 12).unwrap_or(0)), 1u32);
        }
        for (&did, dm) in &self.domain_maps {
            let tag = did * 8 + 1u32;
            for (&(klo, khi), entry) in &dm[0] {
                let (v1, v2) = entry.counts.top2();
                insert_raw(klo, khi, (v1 + 1) | (v2.map(|v| (v + 1) << 12).unwrap_or(0)), tag);
            }
        }
        (table, mask, Self::argmax_map(&self.mg), mats_k1, mats_k2, mats_r9, mats_k4, mats_addr, dom_masks)
    }
}
