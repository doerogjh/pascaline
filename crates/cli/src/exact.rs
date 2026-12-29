//! The same models once more, written down as directly as possible: FP32 on the CPU, nothing cached, nothing rounded to int8. Slow, and
//! only there to say who is right when the engine and llama.cpp differ, because both round their activations.
use engine::net::{Choice, Kind, Spec, Way};
use engine::Result;
use gguf::{Gguf, Tensor, quant::dequantize};
use kernels::net::Curve;

const THREADS: usize = 4;

#[target_feature(enable = "avx2,fma")]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len()) / 16 * 16;
    let mut v = [0f32; 8];
    // the pointers stay below n
    unsafe {
        let (mut s, mut r) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for i in (0..n).step_by(16) {
            s = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), s);
            r = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i + 8)), _mm256_loadu_ps(b.as_ptr().add(i + 8)), r);
        }
        _mm256_storeu_ps(v.as_mut_ptr(), _mm256_add_ps(s, r));
    }
    v.iter().sum::<f32>() + a[n..].iter().zip(&b[n..]).map(|(a, b)| a * b).sum::<f32>()
}

/// W x for every row of `x`.
fn product(g: &Gguf, t: &Tensor, x: &[f32]) -> Result<Vec<f32>> {
    Ok(multiply(t.ty, t.cols(), &g.read_all(t)?, x))
}

fn multiply(ty: gguf::Ty, cols: usize, raw: &[u8], x: &[f32]) -> Vec<f32> {
    let bytes = ty.row_bytes(cols);
    let (rows, tokens) = (raw.len() / bytes, x.len() / cols);
    let mut by_row = vec![0f32; rows * tokens];
    let part = rows.div_ceil(THREADS);
    std::thread::scope(|s| {
        for (raw, out) in raw.chunks(part * bytes).zip(by_row.chunks_mut(part * tokens)) {
            s.spawn(move || {
                let mut w = vec![0f32; cols];
                for (raw, out) in raw.chunks_exact(bytes).zip(out.chunks_exact_mut(tokens)) {
                    dequantize(ty, raw, &mut w);
                    // AVX2 was checked by the caller
                    out.iter_mut().zip(x.chunks_exact(cols)).for_each(|(o, x)| *o = unsafe { dot(&w, x) });
                }
            });
        }
    });
    let mut y = vec![0f32; rows * tokens];
    (0..rows).for_each(|r| (0..tokens).for_each(|t| y[t * rows + r] = by_row[r * tokens + t]));
    y
}

/// The sum of the chosen experts of layer `l` for every row of `x`. `r`: the same rows as the router wants them.
fn experts(g: &Gguf, l: usize, c: &Choice, curve: &dyn Fn(f32) -> f32, r: &[f32], x: &[f32]) -> Result<Vec<f32>> {
    let list = |t: &str| floats(g, &format!("blk.{l}.{t}"));
    let logits = product(g, g.tensor(&format!("blk.{l}.ffn_gate_inp.weight"))?, r)?;
    let (bias, scale) = (list("exp_probs_b.bias")?, list("ffn_down_exps.scale")?);
    let n = x.len() / (logits.len() / c.count);
    let mut of = vec![vec![]; c.count];
    for (t, v) in logits.chunks_exact(c.count).enumerate() {
        let sigmoid = |e: usize| 1.0 / (1.0 + (-v[e] as f64).exp());
        let key = |e: usize| if c.way == Way::Sigmoid { sigmoid(e) + bias.as_ref().map_or(0.0, |b| b[e] as f64) } else { v[e] as f64 };
        let mut best: Vec<usize> = (0..c.count).collect();
        best.sort_by(|&a, &b| key(b).total_cmp(&key(a)));
        let most = key(best[0]);
        let share = |e: usize| if c.way == Way::Sigmoid { sigmoid(e) } else { (v[e] as f64 - most).exp() };
        let sum: f64 = best[..if c.way == Way::All { c.count } else { c.per }].iter().map(|&e| share(e)).sum();
        best[..c.per].iter().for_each(|&e| of[e].push((t, (share(e) / sum) as f32 * c.factor * scale.as_ref().map_or(1.0, |s| s[e]))));
    }
    let mut y = vec![0f32; x.len()];
    for (e, of) in of.iter().enumerate().filter(|(_, of)| !of.is_empty()) {
        let x: Vec<f32> = of.iter().flat_map(|&(t, _)| &x[t * n..][..n]).copied().collect();
        let part = |t: &str, x: &[f32]| -> Result<Option<Vec<f32>>> {
            let Some(t) = g.tensors.get(&format!("blk.{l}.{t}.weight")) else { return Ok(None) };
            let mut raw = vec![0u8; t.bytes / c.count];
            g.read(t, e * raw.len(), &mut raw, false)?;
            Ok(Some(multiply(t.ty, t.cols(), &raw, x)))
        };
        // [gate | up] of every token
        let h: Vec<f32> = match part("ffn_gate_up_exps", &x)? {
            Some(v) => v.chunks_exact(2 * c.ff).flat_map(|v| (0..c.ff).map(|i| curve(v[i]) * v[c.ff + i]).collect::<Vec<_>>()).collect(),
            None => {
                let up = part("ffn_up_exps", &x)?.ok_or("ffn_up_exps is missing")?;
                match part("ffn_gate_exps", &x)? {
                    Some(gate) => gate.iter().zip(&up).map(|(g, u)| curve(*g) * u).collect(),
                    None => up.iter().map(|&u| curve(u)).collect(),
                }
            }
        };
        let out = part("ffn_down_exps", &h)?.ok_or("ffn_down_exps is missing")?;
        for (&(t, w), o) in of.iter().zip(out.chunks_exact(n)) {
            y[t * n..][..n].iter_mut().zip(o).for_each(|(y, o)| *y += w * o);
        }
    }
    Ok(y)
}

fn floats(g: &Gguf, name: &str) -> Result<Option<Vec<f32>>> {
    let Some(t) = g.tensors.get(name) else { return Ok(None) };
    let mut v = vec![0f32; t.cols() * t.rows()];
    let raw = g.read_all(t)?;
    raw.chunks_exact(t.ty.row_bytes(t.cols())).zip(v.chunks_exact_mut(t.cols())).for_each(|(r, v)| dequantize(t.ty, r, v));
    Ok(Some(v))
}

fn norm(x: &mut [f32], n: usize, eps: f32, w: Option<&[f32]>) {
    for x in x.chunks_exact_mut(n) {
        let f = 1.0 / (x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / n as f64 + eps as f64).sqrt() as f32;
        x.iter_mut().enumerate().for_each(|(i, v)| *v *= f * w.map_or(1.0, |w| w[i]));
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

/// The state after every layer and the logits of all tokens.
pub fn run(g: &Gguf, s: &Spec, ids: &[u32]) -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
    if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
        return Err("this check needs AVX2".into());
    }
    let (n, tokens) = (s.n, ids.len());
    let rows = |name: &str, scale: f32| -> Result<Vec<f32>> {
        let t = g.tensor(name)?;
        let (row, mut x) = (t.ty.row_bytes(t.cols()), vec![0f32; tokens * t.cols()]);
        for (&id, x) in ids.iter().zip(x.chunks_exact_mut(t.cols())) {
            let mut b = vec![0u8; row];
            g.read(t, id as usize * row, &mut b, false)?;
            dequantize(t.ty, &b, x);
            x.iter_mut().for_each(|v| *v *= scale);
        }
        Ok(x)
    };
    let mut x = rows("token_embd.weight", s.embed_scale)?;
    if s.embed_norm {
        norm(&mut x, n, s.eps, None);
    }
    let own = if s.own {
        let mut p = product(g, g.tensor("per_layer_model_proj.weight")?, &x)?;
        norm(&mut p, 256, s.eps * n as f32, floats(g, "per_layer_proj_norm.weight")?.as_deref());
        add(&mut p, &rows("per_layer_token_embd.weight", 16.0)?);
        p.iter_mut().for_each(|v| *v /= 2f32.sqrt());
        p
    } else {
        vec![]
    };
    let curve = |v: f32| match s.curve {
        Curve::Silu => v / (1.0 + (-v).exp()),
        Curve::Gelu => 0.5 * v * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (v + 0.044715 * v * v * v)).tanh()),
        Curve::Relu2 => v.max(0.0) * v.max(0.0),
    };
    let mut states = vec![];
    let mut kept: Vec<(Vec<f32>, Vec<f32>)> = vec![];
    for (l, y) in s.layers.iter().enumerate() {
        let name = |t: &str| format!("blk.{l}.{t}.weight");
        let mul = |t: &str, x: &[f32]| product(g, g.tensor(&name(t))?, x);
        let with = |t: &str, x: &[f32]| -> Result<Vec<f32>> {
            let (mut v, b) = (mul(t, x)?, floats(g, &format!("blk.{l}.{t}.bias"))?);
            if let Some(b) = b {
                v.chunks_exact_mut(b.len()).for_each(|v| add(v, &b));
            }
            Ok(v)
        };
        let normed = |x: &[f32], w: &str, eps: f32| -> Result<Vec<f32>> {
            let mut v = x.to_vec();
            if let Some(w) = floats(g, &name(w))? {
                norm(&mut v, w.len(), eps, Some(&w));
            }
            Ok(v)
        };
        let d = y.d;
        let turn = |v: &mut [f32], heads: usize| {
            let Some(f) = y.turns.map(|i| &s.turns[i]) else { return };
            for (i, v) in v.chunks_exact_mut(d).enumerate() {
                for (j, f) in f.iter().enumerate() {
                    let (sin, cos) = ((i / heads) as f64 * *f as f64 * std::f64::consts::TAU).sin_cos();
                    let (a, b) = if s.pairs { (2 * j, 2 * j + 1) } else { (j, j + d / 2) };
                    let (p, q) = (v[a] as f64, v[b] as f64);
                    (v[a], v[b]) = ((p * cos - q * sin) as f32, (p * sin + q * cos) as f32);
                }
            }
        };
        let h = normed(&x, "attn_norm", s.eps)?;
        if let (Kind::States, Some(z)) = (y.kind, s.states) {
            let a = mul("ssm_in", &h)?;
            let all = |t: &str| floats(g, &format!("blk.{l}.{t}"))?.ok_or(format!("blk.{l}.{t} is missing"));
            let (w, b, decay, skip, dtb) = (all("ssm_conv1d.weight")?, all("ssm_conv1d.bias")?, all("ssm_a")?, all("ssm_d")?, all("ssm_dt.bias")?);
            let (ch, row, group) = (z.channels(), a.len() / tokens, z.groups * 128);
            let mut state = vec![0f64; z.inner * 128];
            let mut out = vec![0f32; tokens * z.inner];
            for t in 0..tokens {
                let c: Vec<f64> = (0..ch)
                    .map(|i| {
                        let v = b[i] as f64 + (0..4).filter(|k| t + k >= 3).map(|k| w[i * 4 + k] as f64 * a[(t + k - 3) * row + z.inner + i] as f64).sum::<f64>();
                        v / (1.0 + (-v).exp())
                    })
                    .collect();
                for i in 0..z.inner {
                    let h = i / (z.inner / z.heads);
                    let at = z.inner + h / (z.heads / z.groups) * 128;
                    let dt = (a[t * row + z.inner + ch + h] as f64 + dtb[h] as f64).exp().ln_1p();
                    let keep = (dt * decay[h] as f64).exp();
                    let mut v = c[i] * skip[h] as f64;
                    for (j, s) in state[i * 128..][..128].iter_mut().enumerate() {
                        *s = *s * keep + c[at + j] * c[i] * dt;
                        v += *s * c[at + group + j];
                    }
                    let gate = a[t * row + i] as f64;
                    out[t * z.inner + i] = (v * gate / (1.0 + (-gate).exp())) as f32;
                }
            }
            norm(&mut out, z.inner / z.groups, s.eps, None);
            let w = all("ssm_norm.weight")?;
            out.iter_mut().enumerate().for_each(|(i, v)| *v *= w[i % z.inner]);
            add(&mut x, &mul("ssm_out", &out)?);
        }
        let chosen = s.experts.as_ref().filter(|_| g.tensors.contains_key(&name("ffn_gate_inp")));
        if y.kind == Kind::FeedForward {
            let end = if chosen.is_some() { "_shexp" } else { "" };
            let mut f = mul(&format!("ffn_up{end}"), &h)?;
            f.iter_mut().for_each(|v| *v = curve(*v));
            let mut f = mul(&format!("ffn_down{end}"), &f)?;
            if let Some(c) = chosen {
                add(&mut f, &experts(g, l, c, &curve, &h, &h)?);
            }
            add(&mut x, &f);
        }
        if !y.kind.attends() {
            kept.push(Default::default());
            states.push(x.clone());
            continue;
        }
        let mut q = normed(&with("attn_q", &h)?, "attn_q_norm", s.eps)?;
        turn(&mut q, y.heads);
        if y.source == l {
            let k = with("attn_k", &h)?;
            let mut v = if g.tensors.contains_key(&name("attn_v")) { with("attn_v", &h)? } else { k.clone() };
            if s.value_norm {
                norm(&mut v, d, s.eps, None);
            }
            let mut k = normed(&k, "attn_k_norm", s.eps)?;
            turn(&mut k, y.kv);
            kept.push((k, v));
        } else {
            kept.push(Default::default());
        }
        let (k, v) = &kept[y.source];
        let mut a = vec![0f32; tokens * y.heads * d];
        for (i, a) in a.chunks_exact_mut(d).enumerate() {
            let (t, h) = (i / y.heads, i % y.heads);
            let at = |c: usize| (c * y.kv + h / (y.heads / y.kv)) * d;
            let from = (t + 1).saturating_sub(y.window);
            let scale = y.scale as f64 * t.checked_div(s.orig).map_or(1.0, |r| 1.0 + 0.1 * ((r + 1) as f64).ln());
            let e: Vec<f64> = (from..=t).map(|c| unsafe { dot(&q[i * d..][..d], &k[at(c)..][..d]) } as f64 * scale).collect();
            let m = e.iter().cloned().fold(f64::MIN, f64::max);
            let sum: f64 = e.iter().map(|e| (e - m).exp()).sum();
            for (c, e) in e.iter().enumerate() {
                let p = ((e - m).exp() / sum) as f32;
                a.iter_mut().zip(&v[at(from + c)..][..d]).for_each(|(a, v)| *a += p * v);
            }
        }
        if g.tensors.contains_key(&name("attn_gate")) {
            a.iter_mut().zip(mul("attn_gate", &h)?).for_each(|(a, g)| *a /= 1.0 + (-g).exp());
        }
        add(&mut x, &normed(&mul("attn_output", &a)?, "post_attention_norm", s.eps_post)?);
        if !y.kind.feeds() {
            states.push(x.clone());
            continue;
        }
        let h = normed(&x, "ffn_norm", s.eps)?;
        let (mut f, up) = (mul("ffn_gate", &h)?, mul("ffn_up", &h)?);
        f.iter_mut().zip(&up).for_each(|(g, u)| *g = curve(*g) * u);
        let mut f = mul("ffn_down", &f)?;
        if let Some(c) = chosen {
            if s.arch != "gemma4" {
                return Err("the experts of this architecture are not written down yet".into());
            }
            let w = floats(g, &format!("blk.{l}.ffn_gate_inp.scale"))?.ok_or("ffn_gate_inp.scale is missing")?;
            let mut r = x.clone();
            norm(&mut r, n, s.eps, Some(&w));
            r.iter_mut().for_each(|v| *v /= (n as f32).sqrt());
            let e = experts(g, l, c, &curve, &r, &normed(&x, "pre_ffw_norm_2", s.eps)?)?;
            f = normed(&f, "post_ffw_norm_1", s.eps)?;
            add(&mut f, &normed(&e, "post_ffw_norm_2", s.eps)?);
        }
        add(&mut x, &normed(&f, "post_ffw_norm", s.eps_post)?);
        if s.own {
            let mut f = mul("inp_gate", &x)?;
            let row = s.layers.len() * 256;
            f.iter_mut().enumerate().for_each(|(i, v)| *v = curve(*v) * own[i / 256 * row + l * 256 + i % 256]);
            add(&mut x, &normed(&mul("proj", &f)?, "post_norm", s.eps)?);
        }
        if let Some(f) = floats(g, &name("layer_output_scale"))? {
            x.iter_mut().for_each(|v| *v *= f[0]);
        }
        states.push(x.clone());
    }
    norm(&mut x, n, s.eps, floats(g, "output_norm.weight")?.as_deref());
    let mut o = product(g, g.tensor(if g.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" })?, &x)?;
    if s.cap > 0.0 {
        o.iter_mut().for_each(|v| *v = s.cap * (*v * s.logit_scale / s.cap).tanh());
    }
    Ok((states, o))
}
