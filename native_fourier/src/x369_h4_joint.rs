//! H4 GPU-resident joint whole-token, cross-digit nonlinear, and multi-step
//! recurrent ternary learner.
//!
//! Unlike the H2 423-class per-digit histogram quotient, H4 preserves joint
//! whole-token exactness, cross-digit nonlinear products (x_d * x_{(d+1)%D}),
//! and multi-step shifted recurrent state across full 64-token windows.
use std::fs;
use std::io::{Read, Write};
use std::path::Path;

pub const H4_CANDIDATES: usize = 2187; // 3^7 joint (c0..c6) configurations
pub const H4_DIGITS: usize = 7;        // 3^7 = 2187 >= 2048
pub const H45_ROUTES: usize = 256;     // context-routed per-(route, digit) coupled laws

#[inline]
pub fn bal(x: i32) -> i32 {
    (x + 1).rem_euclid(3) - 1
}

/// Decode candidate index `q in 0..2187` into 7 balanced trits `[c0..c6] in {-1,0,1}^7`:
/// F(x_d, x_nb, h_d) = bal(c0 + c1*x_d + c2*x_nb + c3*(x_d*x_nb) + c4*h_d)
/// T(h_shift, x_d)   = bal(c5*h_shift + c6*x_d)
#[inline]
pub fn decode_candidate(mut q: usize) -> [i32; 7] {
    let mut c = [0i32; 7];
    for v in &mut c {
        *v = (q % 3) as i32 - 1;
        q /= 3;
    }
    c
}

/// Encode token `id < 3^D` into balanced trits `{-1, 0, +1}^D` (LSB first, 0 -> -1, 1 -> 0, 2 -> +1).
#[inline]
pub fn encode_trits(mut id: u32, digits: usize) -> [i32; H4_DIGITS] {
    let mut out = [0i32; H4_DIGITS];
    for d in 0..digits.min(H4_DIGITS) {
        out[d] = (id % 3) as i32 - 1;
        id /= 3;
    }
    out
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct H4Metrics {
    pub tokens: u64,
    pub exact_tokens: u64,
    pub whole_token_loss: u64,
    pub trit_loss: u64,
}

/// Evaluate one 64-token window `[t_0 .. t_{L-1}]` for candidate `q` across all `L-1` transitions,
/// carrying multi-step shifted recurrent state `h[0..digits-1]` across the entire window.
pub fn eval_window_candidate(q: usize, window: &[u32], digits: usize) -> H4Metrics {
    let c = decode_candidate(q);
    let mut h = [0i32; H4_DIGITS];
    let mut m = H4Metrics::default();
    if window.len() < 2 {
        return m;
    }
    for pair in window.windows(2) {
        let x = encode_trits(pair[0], digits);
        let y = encode_trits(pair[1], digits);
        let mut all_match = true;
        let mut next_h = [0i32; H4_DIGITS];
        for d in 0..digits {
            let nb = (d + 1) % digits;
            let xd = x[d];
            let xnb = x[nb];
            let pred = bal(c[0] + c[1] * xd + c[2] * xnb + c[3] * (xd * xnb) + c[4] * h[d]);
            if pred != y[d] {
                all_match = false;
                m.trit_loss += 1;
            }
            let h_shift = h[(d + digits - 1) % digits];
            next_h[d] = bal(c[5] * h_shift + c[6] * xd);
        }
        h = next_h;
        m.tokens += 1;
        if all_match {
            m.exact_tokens += 1;
        } else {
            m.whole_token_loss += 1;
        }
    }
    m
}

pub fn eval_windows_candidate(q: usize, windows: &[&[u32]], digits: usize) -> H4Metrics {
    let mut total = H4Metrics::default();
    for w in windows {
        let m = eval_window_candidate(q, w, digits);
        total.tokens += m.tokens;
        total.exact_tokens += m.exact_tokens;
        total.whole_token_loss += m.whole_token_loss;
        total.trit_loss += m.trit_loss;
    }
    total
}

/// Select the best candidate from GPU-accumulated `[whole_token_loss, trit_loss, exact_tokens]` table.
/// Tie-break deterministically: lowest whole_token_loss, then lowest trit_loss, then lowest candidate index.
pub fn select_best(table: &[[u32; 3]]) -> Result<(usize, [u32; 3]), &'static str> {
    if table.len() != H4_CANDIDATES {
        return Err("h4 table candidate count");
    }
    let mut best_idx = 0usize;
    let mut best = table[0];
    for (i, &row) in table.iter().enumerate().skip(1) {
        if (row[0], row[1], i) < (best[0], best[1], best_idx) {
            best_idx = i;
            best = row;
        }
    }
    Ok((best_idx, best))
}

pub fn save_h4_checkpoint(path: &Path, id: &str, vocab: u32, digits: usize, windows: usize, transitions: u64, best_idx: usize, best_row: [u32; 3]) -> Result<(), String> {
    let c = decode_candidate(best_idx);
    let mut f = fs::OpenOptions::new().write(true).create(true).truncate(true).open(path).map_err(|e| e.to_string())?;
    writeln!(f, "X369H4M1 {id} {vocab} {digits} {windows} {transitions} {best_idx} {} {} {}", best_row[0], best_row[1], best_row[2]).map_err(|e| e.to_string())?;
    writeln!(f, "{} {} {} {} {} {} {}", c[0], c[1], c[2], c[3], c[4], c[5], c[6]).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn load_h4_checkpoint(path: &Path, expected_id: &str) -> Result<(u32, usize, usize, u64, usize, [u32; 3]), String> {
    let mut raw = String::new();
    fs::File::open(path).map_err(|e| e.to_string())?.read_to_string(&mut raw).map_err(|e| e.to_string())?;
    let mut lines = raw.lines();
    let hdr = lines.next().ok_or("empty h4 checkpoint")?;
    let mut it = hdr.split_whitespace();
    if it.next() != Some("X369H4M1") || it.next() != Some(expected_id) {
        return Err("h4 checkpoint header/identity".into());
    }
    let vocab: u32 = it.next().ok_or("vocab")?.parse().map_err(|_| "vocab")?;
    let digits: usize = it.next().ok_or("digits")?.parse().map_err(|_| "digits")?;
    let windows: usize = it.next().ok_or("windows")?.parse().map_err(|_| "windows")?;
    let transitions: u64 = it.next().ok_or("transitions")?.parse().map_err(|_| "transitions")?;
    let best_idx: usize = it.next().ok_or("best_idx")?.parse().map_err(|_| "best_idx")?;
    let wloss: u32 = it.next().ok_or("wloss")?.parse().map_err(|_| "wloss")?;
    let tloss: u32 = it.next().ok_or("tloss")?.parse().map_err(|_| "tloss")?;
    let exact: u32 = it.next().ok_or("exact")?.parse().map_err(|_| "exact")?;
    Ok((vocab, digits, windows, transitions, best_idx, [wloss, tloss, exact]))
}

#[inline]
pub fn h45_route_of(prev2_tok: u32, prev_tok: u32) -> usize {
    let h = prev2_tok.wrapping_mul(2654435761u32) ^ prev_tok.wrapping_mul(2246822519u32);
    ((h >> 24) & 255) as usize
}

/// Evaluate assembled H4.5 model `best_q` (`H45_ROUTES * digits` entries) on one window.
pub fn eval_h45_window(best_q: &[u32], window: &[u32], digits: usize) -> H4Metrics {
    let mut h = [0i32; H4_DIGITS];
    let mut m = H4Metrics::default();
    if window.len() < 2 {
        return m;
    }
    let mut prev2_tok = 0u32;
    let mut prev_tok = window[0];
    for &cur_tok in &window[1..] {
        let r = h45_route_of(prev2_tok, prev_tok);
        let x = encode_trits(prev_tok, digits);
        let y = encode_trits(cur_tok, digits);
        let mut all_match = true;
        let mut next_h = [0i32; H4_DIGITS];
        for d in 0..digits {
            let q = best_q[r * digits + d] as usize;
            let c = decode_candidate(q);
            let nb = (d + 1) % digits;
            let xd = x[d];
            let xnb = x[nb];
            let pred = bal(c[0] + c[1] * xd + c[2] * xnb + c[3] * (xd * xnb) + c[4] * h[d]);
            if pred != y[d] {
                all_match = false;
                m.trit_loss += 1;
            }
            let h_shift = h[(d + digits - 1) % digits];
            next_h[d] = bal(c[5] * h_shift + c[6] * xd);
        }
        h = next_h;
        m.tokens += 1;
        if all_match {
            m.exact_tokens += 1;
        } else {
            m.whole_token_loss += 1;
        }
        prev2_tok = prev_tok;
        prev_tok = cur_tok;
    }
    m
}

/// H4.8 autoregressive generation reference matching `x369_ternary_h45_gen.comp`.
pub fn generate_h45(best_q: &[u32], prompt: &[u32], gen_steps: usize, digits: usize, vocab: u32) -> Vec<u32> {
    let mut h = [0i32; H4_DIGITS];
    let mut prev2_tok = 0u32;
    let mut prev_tok = if prompt.is_empty() { 0u32 } else { prompt[0] };
    for &tok in prompt.iter().skip(1) {
        let r = h45_route_of(prev2_tok, prev_tok);
        let x = encode_trits(prev_tok, digits);
        let mut next_h = [0i32; H4_DIGITS];
        for d in 0..digits {
            let q = best_q[r * digits + d] as usize;
            let c = decode_candidate(q);
            let h_shift = h[(d + digits - 1) % digits];
            next_h[d] = bal(c[5] * h_shift + c[6] * x[d]);
        }
        h = next_h;
        prev2_tok = prev_tok;
        prev_tok = tok;
    }
    let mut out = Vec::with_capacity(gen_steps);
    for _ in 0..gen_steps {
        let r = h45_route_of(prev2_tok, prev_tok);
        let x = encode_trits(prev_tok, digits);
        let mut next_h = [0i32; H4_DIGITS];
        let mut tok = 0u32;
        let mut p3 = 1u32;
        for d in 0..digits {
            let q = best_q[r * digits + d] as usize;
            let c = decode_candidate(q);
            let nb = (d + 1) % digits;
            let xd = x[d];
            let xnb = x[nb];
            let pred = bal(c[0] + c[1] * xd + c[2] * xnb + c[3] * (xd * xnb) + c[4] * h[d]);
            tok += ((pred + 1) as u32) * p3;
            p3 *= 3;
            let h_shift = h[(d + digits - 1) % digits];
            next_h[d] = bal(c[5] * h_shift + c[6] * xd);
        }
        h = next_h;
        if tok >= vocab {
            tok %= vocab;
        }
        out.push(tok);
        prev2_tok = prev_tok;
        prev_tok = tok;
    }
    out
}

pub fn save_h45_checkpoint(path: &Path, id: &str, vocab: u32, digits: usize, windows: usize, transitions: u64, best_q: &[u32]) -> Result<(), String> {
    if best_q.len() != H45_ROUTES * digits {
        return Err("h45 best_q len".into());
    }
    let mut f = fs::OpenOptions::new().write(true).create(true).truncate(true).open(path).map_err(|e| e.to_string())?;
    writeln!(f, "X369H45M1 {id} {vocab} {digits} {} {windows} {transitions}", H45_ROUTES).map_err(|e| e.to_string())?;
    for (i, &q) in best_q.iter().enumerate() {
        if i > 0 { write!(f, " ").map_err(|e| e.to_string())?; }
        write!(f, "{q}").map_err(|e| e.to_string())?;
    }
    writeln!(f).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn load_h45_checkpoint(path: &Path, expected_id: &str) -> Result<(u32, usize, usize, u64, Vec<u32>), String> {
    let mut raw = String::new();
    fs::File::open(path).map_err(|e| e.to_string())?.read_to_string(&mut raw).map_err(|e| e.to_string())?;
    let mut lines = raw.lines();
    let hdr = lines.next().ok_or("empty h45 checkpoint")?;
    let mut it = hdr.split_whitespace();
    if it.next() != Some("X369H45M1") || it.next() != Some(expected_id) {
        return Err("h45 checkpoint header/identity".into());
    }
    let vocab: u32 = it.next().ok_or("vocab")?.parse().map_err(|_| "vocab")?;
    let digits: usize = it.next().ok_or("digits")?.parse().map_err(|_| "digits")?;
    let routes: usize = it.next().ok_or("routes")?.parse().map_err(|_| "routes")?;
    let windows: usize = it.next().ok_or("windows")?.parse().map_err(|_| "windows")?;
    let transitions: u64 = it.next().ok_or("transitions")?.parse().map_err(|_| "transitions")?;
    if routes != H45_ROUTES {
        return Err("h45 routes mismatch".into());
    }
    let body = lines.next().ok_or("missing h45 weights")?;
    let best_q: Vec<u32> = body.split_whitespace().map(|s| s.parse::<u32>().map_err(|_| "h45 weight")).collect::<Result<Vec<_>, _>>()?;
    if best_q.len() != routes * digits {
        return Err("h45 weight count".into());
    }
    Ok((vocab, digits, windows, transitions, best_q))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h4_distinguishes_correlated_vs_independent_digits() {
        // Correlated 2-digit pattern: target y = (x_0, x_0) -> y_1 = x_0, y_0 = x_0
        // Independent-digit H2 cannot see x_0 when predicting digit 1; H4 cross-digit sees x_{(d+1)%2}!
        let digits = 2;
        let w = [0u32, 4u32, 8u32, 0u32, 4u32]; // (0->4->8->0): (00 -> 11 -> 22 -> 00) in base 3
        let mut best_q = 0;
        let mut best_loss = u64::MAX;
        for q in 0..H4_CANDIDATES {
            let m = eval_window_candidate(q, &w, digits);
            if m.whole_token_loss < best_loss {
                best_loss = m.whole_token_loss;
                best_q = q;
            }
        }
        assert_eq!(best_loss, 0, "H4 cross-digit should solve correlated cyclic digits with 0 loss (best_q={best_q})");
    }

    #[test]
    fn h45_per_route_digit_and_gen_roundtrip() {
        let digits = 2;
        let mut best_q = vec![1093u32; H45_ROUTES * digits]; // 1093 = all-zero balanced trits
        // Route for (prev2=0, prev=1) sets digit 0 to +1 (c0 = +1 -> q = 1094)
        let r = h45_route_of(0, 1);
        best_q[r * digits] = 1094;
        let w = [1u32, 5u32]; // x=1 -> (-1+1, 0+1) = (0, 1) -> pred (c0=+1 -> +1 => 2, c0=0 -> 0 => 1) => 2 + 1*3 = 5
        let m = eval_h45_window(&best_q, &w, digits);
        assert_eq!(m.exact_tokens, 1);
        let gen = generate_h45(&best_q, &[1u32], 1, digits, 9);
        assert_eq!(gen, vec![5u32]);
    }
}
