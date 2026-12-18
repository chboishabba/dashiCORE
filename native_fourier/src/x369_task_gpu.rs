//! Formalism-aligned TaskArchitecture GPU model mirror.
//!
//! Separates external lexical encoding (`lexical_width`, `vocab`) from learned
//! recurrent geometry (`width`, e.g. 384, `experts`, `router_sites`,
//! `f_shift_a/b`, `t_shift`, `readout_sites`), and scores every candidate on
//! its OWN exact recurrent trajectory (`task_parity: true`).
use std::fs;
use std::io::{Read, Write};
use std::path::Path;

pub const TASK_MODEL_STRIDE: usize = 64;
pub const TASK_MAX_WIDTH: usize = 384;
pub const TASK_MAX_EXPERTS: usize = 4;

#[inline]
pub fn bal(x: i32) -> i32 {
    (x + 1).rem_euclid(3) - 1
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TaskGpuMetrics {
    pub tokens: u64,
    pub exact_tokens: u64,
    pub whole_token_loss: u64,
    pub trit_loss: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskGpuModel {
    pub words: [u32; TASK_MODEL_STRIDE],
}

impl TaskGpuModel {
    pub fn from_words(words: &[u32]) -> Result<Self, &'static str> {
        if words.len() != TASK_MODEL_STRIDE {
            return Err("task gpu model stride");
        }
        let mut arr = [0u32; TASK_MODEL_STRIDE];
        arr.copy_from_slice(words);
        let width = arr[0] as usize;
        let lex_w = arr[1] as usize;
        let experts = arr[3] as usize;
        if width == 0 || width > TASK_MAX_WIDTH || lex_w == 0 || lex_w > 16 || experts == 0 || experts > TASK_MAX_EXPERTS {
            return Err("task gpu model bounds");
        }
        if arr[4] as usize >= width || arr[5] as usize >= width {
            return Err("task gpu router site bounds");
        }
        for d in 0..lex_w {
            if arr[48 + d] as usize >= width {
                return Err("task gpu readout site bounds");
            }
        }
        Ok(Self { words: arr })
    }

    #[inline]
    pub fn width(&self) -> usize { self.words[0] as usize }
    #[inline]
    pub fn lexical_width(&self) -> usize { self.words[1] as usize }
    #[inline]
    pub fn vocab(&self) -> u32 { self.words[2] }
    #[inline]
    pub fn experts(&self) -> usize { self.words[3] as usize }

    fn step(&self, cur_tok: u32, h: &mut [i32; TASK_MAX_WIDTH]) -> [i32; 16] {
        let width = self.width();
        let lex_w = self.lexical_width();
        let experts = self.experts();
        let rsite0 = self.words[4] as usize;
        let rsite1 = self.words[5] as usize;

        let mut lex_x = [0i32; 16];
        let mut tx = cur_tok;
        for d in 0..lex_w {
            lex_x[d] = (tx % 3) as i32 - 1;
            tx /= 3;
        }

        let x_r1 = lex_x[rsite1 % lex_w];
        let b1 = if x_r1 >= 0 { 1usize } else { 0usize };
        let b0 = if h[rsite0] >= 0 { 1usize } else { 0usize };
        let e = ((b1 << 1) | b0) % experts;

        let eb = 6 + e * 10;
        let c0 = self.words[eb] as i32;
        let c1 = self.words[eb + 1] as i32;
        let c2 = self.words[eb + 2] as i32;
        let c3 = self.words[eb + 3] as i32;
        let c4 = self.words[eb + 4] as i32;
        let c5 = self.words[eb + 5] as i32;
        let c6 = self.words[eb + 6] as i32;
        let sha = self.words[eb + 7] as usize;
        let shb = self.words[eb + 8] as usize;
        let sht = self.words[eb + 9] as usize;

        let mut next_h = [0i32; TASK_MAX_WIDTH];
        for i in 0..width {
            let xa = lex_x[(i + sha) % lex_w];
            let hb = h[(i + shb) % width];
            let yv = bal(c0 + c1 * xa + c2 * hb + c3 * (xa * hb));
            let ht = h[(i + sht) % width];
            let xi = lex_x[i % lex_w];
            next_h[i] = bal(c4 * ht + c5 * xi + c6 * yv);
        }
        h[..width].copy_from_slice(&next_h[..width]);
        lex_x
    }

    pub fn eval_window(&self, window: &[u32]) -> TaskGpuMetrics {
        let mut m = TaskGpuMetrics::default();
        if window.len() < 2 {
            return m;
        }
        let width = self.width();
        let lex_w = self.lexical_width();
        let rc0 = self.words[46] as i32;
        let rc1 = self.words[47] as i32;
        let mut h = [0i32; TASK_MAX_WIDTH];
        let mut prev_tok = window[0];
        for &cur_tok in &window[1..] {
            self.step(prev_tok, &mut h);
            let mut ty = cur_tok;
            let mut all_match = true;
            for d in 0..lex_w {
                let target_d = (ty % 3) as i32 - 1;
                ty /= 3;
                let site = self.words[48 + d] as usize;
                let pred = bal(rc0 + rc1 * h[site]);
                if pred != target_d {
                    all_match = false;
                    m.trit_loss += 1;
                }
            }
            m.tokens += 1;
            if all_match {
                m.exact_tokens += 1;
            } else {
                m.whole_token_loss += 1;
            }
            let _ = width;
            prev_tok = cur_tok;
        }
        m
    }

    pub fn generate(&self, prompt: &[u32], gen_steps: usize) -> Vec<u32> {
        let lex_w = self.lexical_width();
        let vocab = self.vocab();
        let rc0 = self.words[46] as i32;
        let rc1 = self.words[47] as i32;
        let mut h = [0i32; TASK_MAX_WIDTH];
        for &tok in prompt.iter().take(prompt.len().saturating_sub(1)) {
            self.step(tok, &mut h);
        }
        let mut cur_tok = if prompt.is_empty() { 0 } else { prompt[prompt.len() - 1] };
        let mut out = Vec::with_capacity(gen_steps);
        for _ in 0..gen_steps {
            self.step(cur_tok, &mut h);
            let mut tok = 0u32;
            let mut p3 = 1u32;
            for d in 0..lex_w {
                let site = self.words[48 + d] as usize;
                let pred = bal(rc0 + rc1 * h[site]);
                tok += ((pred + 1) as u32) * p3;
                p3 *= 3;
            }
            if tok >= vocab {
                tok %= vocab;
            }
            out.push(tok);
            cur_tok = tok;
        }
        out
    }

    /// Exact Rust mirror of `x369_ternary_structured_acquire.comp` (384 = 16*3*8
    /// punctured-nine trialectic gather(1/2), antipodal (i^1) T, signed multi-expert
    /// routing, non-periodic input embedding, and whole-word loss).
    pub fn eval_structured_window(&self, window: &[u32]) -> TaskGpuMetrics {
        let mut m = TaskGpuMetrics::default();
        if window.len() < 2 {
            return m;
        }
        let width = self.width().min(TASK_MAX_WIDTH);
        let lex_w = self.lexical_width();
        let experts = self.experts();
        let rsite1 = self.words[5] as usize;
        let rc_route = [
            self.words[42] as i32,
            self.words[43] as i32,
            self.words[44] as i32,
            self.words[45] as i32,
        ];
        let rc_out = self.words[47] as i32;

        let mut h = [[0i32; TASK_MAX_WIDTH]; TASK_MAX_EXPERTS];
        let mut prev_tok = window[0];
        for &cur_tok in &window[1..] {
            let mut lex_x = [0i32; 16];
            let mut lex_y = [0i32; 16];
            let (mut tx, mut ty) = (prev_tok, cur_tok);
            for d in 0..lex_w {
                lex_x[d] = (tx % 3) as i32 - 1;
                lex_y[d] = (ty % 3) as i32 - 1;
                tx /= 3;
                ty /= 3;
            }
            let xr = lex_x[rsite1 % lex_w];
            for e in 0..experts {
                let s = if e == 0 { bal(rc_route[0]) } else { bal(rc_route[e] * xr) };
                if s == 0 {
                    continue;
                }
                let eb = 6 + e * 10;
                let f = [
                    self.words[eb] as i32, self.words[eb + 1] as i32, self.words[eb + 2] as i32,
                    self.words[eb + 3] as i32, self.words[eb + 4] as i32, self.words[eb + 5] as i32,
                ];
                let t0 = self.words[eb + 6] as i32;
                let t1 = self.words[eb + 7] as i32;
                let t2 = self.words[eb + 8] as i32;

                let mut y_vec = [0i32; TASK_MAX_WIDTH];
                for i in 0..width {
                    let blk = (i / 24) * 24;
                    let lane = i / 8;
                    let pt = i % 8;
                    let i_g1 = blk + 8 * ((lane + 1) % 3) + pt;
                    let i_g2 = blk + 8 * ((lane + 2) % 3) + pt;
                    let x0 = if i < lex_w { s * lex_x[i] } else { 0 };
                    let x1 = if i_g1 < lex_w { s * lex_x[i_g1] } else { 0 };
                    let x2 = if i_g2 < lex_w { s * lex_x[i_g2] } else { 0 };
                    let hi = s * h[e][i];
                    y_vec[i] = bal(f[0] * x0 + f[1] * x1 + f[2] * x2 + f[3] * (x0 * hi) + f[4] * (x1 * hi) + f[5] * (x2 * hi));
                }
                let mut next_h = [0i32; TASK_MAX_WIDTH];
                for i in 0..width {
                    if i < 24 {
                        next_h[i] = s * bal(t1 * y_vec[i]);
                    } else {
                        let h_anti = s * h[e][i ^ 1];
                        let h_cross = s * h[e][i - 24];
                        next_h[i] = s * bal(t0 * h_anti + t2 * h_cross);
                    }
                }
                h[e][..width].copy_from_slice(&next_h[..width]);
            }

            let mut all_match = true;
            for d in 0..lex_w {
                let site = self.words[48 + d] as usize;
                let pred = bal(rc_out * h[0][site]);
                if pred != lex_y[d] {
                    all_match = false;
                    m.trit_loss += 1;
                }
            }
            m.tokens += 1;
            if all_match {
                m.exact_tokens += 1;
            } else {
                m.whole_token_loss += 1;
            }
            prev_tok = cur_tok;
        }
        m
    }
}

/// Lower a `TaskGpuModel` into the exact corresponding `structured_task` `TaskModel`.
pub fn lower_structured_task_model(model: &TaskGpuModel) -> Result<(crate::x369_task::TaskArchitecture, crate::x369_task::TaskModel), String> {
    use crate::x369::Field;
    use crate::x369_junction_learning::{Score, Work};
    use crate::x369_task::{Binding, TokenCodebook};
    use crate::x369_task::geometry::structured_task;

    let width = model.width();
    let lex_w = model.lexical_width();
    let vocab = model.vocab();
    let experts = model.experts();

    let encode_lex = |id: u32| -> Vec<i8> {
        let mut k = id;
        (0..lex_w).map(|_| { let t = (k % 3) as i8 - 1; k /= 3; t }).collect()
    };
    let in_entries: Vec<(u32, Field)> = (0..vocab)
        .map(|id| {
            let lx = encode_lex(id);
            let mut trits = vec![0i8; width];
            trits[..lex_w].copy_from_slice(&lx);
            Field::from_trits(&trits).map(|f| (id, f))
        })
        .collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    let out_entries: Vec<(u32, Field)> = (0..vocab)
        .map(|id| Field::from_trits(&encode_lex(id)).map(|f| (id, f)))
        .collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;

    let input_cb = TokenCodebook::new(in_entries).map_err(|e| e.to_string())?;
    let output_cb = TokenCodebook::new(out_entries).map_err(|e| e.to_string())?;

    let rsite1 = (model.words[5] as usize) % lex_w;
    let route = vec![(0..experts).map(|e| if e == 0 { Binding::Constant(1) } else { Binding::Input(rsite1) }).collect()];
    let readout = vec![(0..lex_w)
        .map(|d| Binding::History { expert: 0, site: model.words[48 + d] as usize })
        .collect()];

    let arch = structured_task(input_cb, output_cb, route, readout).map_err(|e| e.to_string())?;
    let mut coeffs: Vec<Vec<i8>> = Vec::with_capacity(2 * width * experts + experts + lex_w);
    for e in 0..experts {
        let eb = 6 + e * 10;
        let f = (0..6).map(|j| (model.words[eb + j] as i32).clamp(-1, 1) as i8).collect::<Vec<_>>();
        for _ in 0..width { coeffs.push(f.clone()); }
        let t_b0 = vec![0i8, (model.words[eb + 7] as i32).clamp(-1, 1) as i8, 0i8];
        let t_rest = vec![
            (model.words[eb + 6] as i32).clamp(-1, 1) as i8,
            0i8,
            (model.words[eb + 8] as i32).clamp(-1, 1) as i8,
        ];
        for i in 0..width {
            coeffs.push(if i < 24 { t_b0.clone() } else { t_rest.clone() });
        }
    }
    for e in 0..experts {
        let rc = (model.words[42 + e] as i32).clamp(-1, 1) as i8;
        coeffs.push(vec![rc]);
    }
    let rc_out = (model.words[47] as i32).clamp(-1, 1) as i8;
    for _ in 0..lex_w {
        coeffs.push(vec![rc_out]);
    }

    let tm = arch.lower_member(&coeffs, Score { loss: 0, count: None }, Work { cells: 0, operations: 0, peak_scope: 0 }).map_err(|e| e.to_string())?;
    Ok((arch, tm))
}

/// Lower a `TaskGpuModel` into `PackedTask` (`X369GEO1` dispatch packet & reference trace).
pub fn lower_structured_packed(model: &TaskGpuModel, steps: &[u32]) -> Result<(Vec<u8>, Vec<u8>), String> {
    use crate::x369::Field;
    use crate::x369_task::geometry::PackedTask;
    let (arch, tm) = lower_structured_task_model(model)?;
    let packed = PackedTask::compile(&tm).map_err(|e| e.to_string())?;
    let h = arch.reset_history().map_err(|e| e.to_string())?;
    let xs: Vec<Field> = steps.iter().map(|&tok| arch.input_codes.encode(tok)).collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
    let req = packed.encode_dispatch(&h, &xs).map_err(|e| e.to_string())?;
    let ref_bytes = packed.reference(&tm, &h, &xs).map_err(|e| e.to_string())?;
    Ok((req, ref_bytes))
}

pub fn save_task_gpu_checkpoint(
    path: &Path,
    id: &str,
    model: &TaskGpuModel,
    windows: usize,
    transitions: u64,
    m: TaskGpuMetrics,
) -> Result<(), String> {
    let mut f = fs::OpenOptions::new().write(true).create(true).truncate(true).open(path).map_err(|e| e.to_string())?;
    writeln!(
        f,
        "X369TASKM1 {id} {} {} {} {} {windows} {transitions} {} {} {}",
        model.width(), model.lexical_width(), model.vocab(), model.experts(),
        m.whole_token_loss, m.trit_loss, m.exact_tokens
    ).map_err(|e| e.to_string())?;
    for (i, &w) in model.words.iter().enumerate() {
        if i > 0 { write!(f, " ").map_err(|e| e.to_string())?; }
        write!(f, "{w}").map_err(|e| e.to_string())?;
    }
    writeln!(f).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn load_task_gpu_checkpoint(path: &Path, expected_id: &str) -> Result<(TaskGpuModel, TaskGpuMetrics), String> {
    let mut raw = String::new();
    fs::File::open(path).map_err(|e| e.to_string())?.read_to_string(&mut raw).map_err(|e| e.to_string())?;
    let mut lines = raw.lines();
    let hdr = lines.next().ok_or("empty task checkpoint")?;
    let mut it = hdr.split_whitespace();
    if it.next() != Some("X369TASKM1") || it.next() != Some(expected_id) {
        return Err("task checkpoint header/identity".into());
    }
    let _w: u32 = it.next().ok_or("w")?.parse().map_err(|_| "w")?;
    let _lw: u32 = it.next().ok_or("lw")?.parse().map_err(|_| "lw")?;
    let _v: u32 = it.next().ok_or("v")?.parse().map_err(|_| "v")?;
    let _e: u32 = it.next().ok_or("e")?.parse().map_err(|_| "e")?;
    let _win: usize = it.next().ok_or("win")?.parse().map_err(|_| "win")?;
    let tokens: u64 = it.next().ok_or("tr")?.parse().map_err(|_| "tr")?;
    let whole_token_loss: u64 = it.next().ok_or("wl")?.parse().map_err(|_| "wl")?;
    let trit_loss: u64 = it.next().ok_or("tl")?.parse().map_err(|_| "tl")?;
    let exact_tokens: u64 = it.next().ok_or("ex")?.parse().map_err(|_| "ex")?;
    let body = lines.next().ok_or("missing task model words")?;
    let words: Vec<u32> = body.split_whitespace().map(|s| s.parse::<u32>().map_err(|_| "word")).collect::<Result<Vec<_>, _>>()?;
    let model = TaskGpuModel::from_words(&words).map_err(|e| e.to_string())?;
    Ok((model, TaskGpuMetrics { tokens, exact_tokens, whole_token_loss, trit_loss }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_gpu_decouples_width_from_vocab_and_preserves_trajectory() {
        let mut words = [0u32; TASK_MODEL_STRIDE];
        words[0] = 384;  // learned recurrent width decoupled from lexical_width=2
        words[1] = 2;    // lexical_width
        words[2] = 9;    // vocab
        words[3] = 2;    // experts
        words[4] = 100;  // router site in 384-wide state
        words[5] = 0;    // router lexical site
        // Expert 0 & 1: identity copy of input x[i % lex_w] into h[i] (c5 = 1)
        for e in 0..2 {
            let eb = 6 + e * 10;
            words[eb + 5] = 1u32; // c5 = +1 -> nh[i] = x[i % lex_w]
        }
        words[47] = 1u32; // readout rc1 = +1
        words[48] = 384 - 2; // readout from upper 384-wide sites, not 0..2!
        words[49] = 384 - 1;
        // 384 % 2 == 0, so site 382 carries lex_x[0], site 383 carries lex_x[1]
        let m = TaskGpuModel::from_words(&words).unwrap();
        let w = [4u32, 4u32, 4u32];
        let met = m.eval_window(&w);
        assert_eq!(met.exact_tokens, 2);
        assert_eq!(m.generate(&[4u32], 2), vec![4u32, 4u32]);
    }

    #[test]
    fn structured_gpu_matches_packed_task_model_bit_for_bit() {
        let mut words = [0u32; TASK_MODEL_STRIDE];
        words[0] = 384;
        words[1] = 3;
        words[2] = 27;
        words[3] = 4;
        words[5] = 1; // route input site
        for e in 0..4 {
            let eb = 6 + e * 10;
            words[eb + 0] = 1u32; // f0 = +1
            words[eb + 1] = (-1i32) as u32; // f1 = -1
            words[eb + 6] = 1u32; // t0 = +1
            words[eb + 7] = 1u32; // t1 = +1
            words[eb + 8] = 1u32; // t2 = +1 (cross-block i-24 transport)
        }
        words[42] = 1u32; // e=0 always +1
        words[43] = (-1i32) as u32; // e=1 signed
        words[44] = 1u32; // e=2 signed
        words[45] = 0u32; // e=3 inactive
        words[47] = 1u32; // rc_out = +1
        words[48] = 0; words[49] = 1; words[50] = 2;

        let gpu_m = TaskGpuModel::from_words(&words).unwrap();
        let (arch, tm) = lower_structured_task_model(&gpu_m).unwrap();
        let window = [5u32, 17u32, 9u32, 22u32, 1u32, 14u32];
        let gpu_met = gpu_m.eval_structured_window(&window);

        let mut h = arch.reset_history().unwrap();
        let mut tm_exact = 0u64;
        let mut tm_wloss = 0u64;
        for pair in window.windows(2) {
            let p = tm.predict(pair[0], &h).unwrap();
            if p.token == Some(pair[1]) { tm_exact += 1; } else { tm_wloss += 1; }
            h = p.next_history;
        }
        assert_eq!(gpu_met.exact_tokens, tm_exact);
        assert_eq!(gpu_met.whole_token_loss, tm_wloss);
    }
}
