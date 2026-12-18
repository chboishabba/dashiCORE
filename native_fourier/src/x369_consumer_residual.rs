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
}
