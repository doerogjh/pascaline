//! What the header of a file says about its model, as numbers for the kernels. Nothing here needs a GPU.
use crate::Result;
use gguf::{Gguf, Value};
use kernels::net::Curve;

/// The architectures that `Net` runs.
pub const ARCHS: [&str; 10] = ["llama", "mistral3", "qwen2", "qwen3", "muse-glimmer", "gemma4", "nemotron_h", "nemotron_h_moe", "deepseek2", "dory2"];

/// No sliding window: every token sees all before it.
pub const ALL: usize = 1 << 28;

/// The halves of a layer.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Both,
    Attention,
    FeedForward,
    /// Mamba-2.
    States,
    /// The delta net of Dory 2.
    Delta,
}

impl Kind {
    pub fn attends(self) -> bool {
        matches!(self, Kind::Both | Kind::Attention)
    }
    pub fn feeds(self) -> bool {
        matches!(self, Kind::Both | Kind::FeedForward)
    }
}

/// How the experts of a token are chosen and weighted, as in `net_route`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Way {
    /// Softmax over the chosen ones, or over all.
    Chosen,
    All,
    /// A sigmoid for each, divided by the sum of the chosen ones.
    Sigmoid,
}

#[derive(Clone, Copy, Debug)]
pub struct Choice {
    pub count: usize,
    /// Experts that a token uses.
    pub per: usize,
    /// Hidden values of one.
    pub ff: usize,
    pub way: Way,
    pub factor: f32,
}

/// The sizes of the layers with a state. Mamba-2: a channel has 128 numbers of it. Dory 2: every head has 64 x 32 of them, takes three
/// steps per token, and `groups` heads of keys and queries serve all.
#[derive(Clone, Copy, Debug)]
pub struct States {
    pub inner: usize,
    pub heads: usize,
    pub groups: usize,
    pub delta: bool,
}

impl States {
    /// Channels of the convolution.
    pub fn channels(&self) -> usize {
        if self.delta { 3 * self.inner + 4 * self.groups * 64 } else { self.inner + 2 * self.groups * 128 }
    }
    /// Numbers of state of all channels.
    pub fn numbers(&self) -> usize {
        self.inner * if self.delta { 64 } else { 128 }
    }
}

/// Dory 2: the layers `first..first + per` run `count` times, each time with a cache and a state of their own.
#[derive(Clone, Copy, Debug)]
pub struct Loops {
    pub first: usize,
    pub per: usize,
    pub count: usize,
}

#[derive(Clone, Debug)]
pub struct Layer {
    /// Its number in the file. Layers that run several times are in `Spec::layers` as often.
    pub from: usize,
    pub kind: Kind,
    pub heads: usize,
    pub kv: usize,
    /// Channels of a head, of the queries if keys are latent.
    pub d: usize,
    /// How many positions a token sees, itself included.
    pub window: usize,
    pub ff: usize,
    /// Which of `Spec::turns` rotates queries and keys.
    pub turns: Option<usize>,
    /// Factor of the attention scores.
    pub scale: f32,
    /// The layer whose keys and values are used, usually this one.
    pub source: usize,
}

#[derive(Clone, Debug)]
pub struct Spec {
    pub arch: String,
    pub n: usize,
    pub vocab: usize,
    pub train_ctx: usize,
    pub eps: f32,
    /// For the norms after a half of a layer.
    pub eps_post: f32,
    pub curve: Curve,
    pub layers: Vec<Layer>,
    /// Frequencies over 2 pi, one list for each kind of layer.
    pub turns: Vec<Vec<f32>>,
    /// The file has the two channels that rotate together side by side; the kernels want them half a head apart.
    pub pairs: bool,
    /// Scores grow with every so many positions (Ministral 3), or 0.
    pub orig: usize,
    pub embed_scale: f32,
    /// The embeddings are normed before the first layer.
    pub embed_norm: bool,
    pub logit_scale: f32,
    /// Logits are bent so that none passes this value, or 0.
    pub cap: f32,
    /// Values are normed like keys, but without weights.
    pub value_norm: bool,
    /// Every layer gets values of its own about each token (Gemma 4 E).
    pub own: bool,
    /// From this layer on no keys are written, so only tokens whose logits are wanted have to pass.
    pub free: usize,
    pub states: Option<States>,
    pub loops: Option<Loops>,
    pub experts: Option<Choice>,
    /// DeepSeek: a cache of 576 channels for all heads together, see net_attn.cu.
    pub latent: bool,
}

/// One entry per layer, from a list or from one number for all.
fn each(g: &Gguf, key: &str, layers: usize) -> Option<Vec<usize>> {
    let one = |v: &Value| match v {
        Value::U64(v) => Some(*v as usize),
        Value::I64(v) => Some(*v as usize),
        Value::Bool(v) => Some(*v as usize),
        _ => None,
    };
    match g.get(key)? {
        Value::Arr(a) => a.iter().map(one).collect::<Option<Vec<_>>>().filter(|a| a.len() >= layers),
        v => one(v).map(|v| vec![v; layers]),
    }
}

fn count_of(g: &Gguf) -> usize {
    g.s("general.architecture").and_then(|a| g.u(&format!("{a}.block_count"))).unwrap_or(0) as usize
}

/// Angle per position of every pair of channels, as llama.cpp computes it: YaRN between `original` positions and `factor` times
/// as many, or the factors that come with the file.
fn frequencies(d: usize, base: f64, yarn: Option<(f64, usize, f64, f64)>, factors: Option<&[f32]>) -> Vec<f64> {
    let plain = |i: usize| base.powf(-2.0 * i as f64 / d as f64) / factors.map_or(1.0, |f| f[i] as f64);
    let Some((factor, original, fast, slow)) = yarn else { return (0..d / 2).map(plain).collect() };
    let corner = |beta: f64| d as f64 * (original as f64 / (beta * std::f64::consts::TAU)).ln() / (2.0 * base.ln());
    let (low, high) = (corner(fast).floor().max(0.0), corner(slow).ceil().min(d as f64 - 1.0));
    (0..d / 2)
        .map(|i| {
            let mix = 1.0 - ((i as f64 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
            plain(i) / factor * (1.0 - mix) + plain(i) * mix
        })
        .collect()
}

impl Spec {
    pub fn new(g: &Gguf) -> Result<Spec> {
        let arch = g.s("general.architecture").ok_or("general.architecture is missing")?.to_string();
        if !ARCHS.contains(&&arch[..]) {
            return Err(format!("architecture \"{arch}\" is not supported"));
        }
        let k = |s: &str| format!("{arch}.{s}");
        let u = |s: &str| g.u(&k(s)).map(|v| v as usize).ok_or(format!("{arch}.{s} is missing"));
        let f = |s: &str| g.f(&k(s));
        let (count, n) = (u("block_count")?, u("embedding_length")?);
        if !(1..=1024).contains(&count) || !(1..=1 << 14).contains(&n) || u("context_length").is_ok_and(|c| c == 0) {
            return Err(format!("{count} layers with {n} channels: the header is corrupt"));
        }
        let experts = match u("expert_count").unwrap_or(0) {
            0 => None,
            count => {
                let per = u("expert_used_count")?;
                // the first layers may have none
                let down = (0..count_of(g)).find_map(|l| g.tensors.get(&format!("blk.{l}.ffn_down_exps.weight"))).ok_or("no layer has experts")?;
                let normed = arch == "gemma4" || matches!(g.get(&k("expert_weights_norm")), Some(Value::Bool(true)));
                let sigmoid = match u("expert_gating_func") {
                    Ok(v) => v == 2,
                    Err(_) => arch == "nemotron_h_moe",
                };
                let way = match (sigmoid, normed) {
                    (false, true) => Way::Chosen,
                    (false, false) => Way::All,
                    (true, true) => Way::Sigmoid,
                    _ => return Err("experts with sigmoids that are not divided by their sum are not supported".into()),
                };
                if count > 256 || !(1..=8).contains(&per) || n > 3072 || down.cols() > 2048 || u("expert_group_count").unwrap_or(1) > 1 {
                    return Err(format!("{per} of {count} experts with {n} channels and {} hidden values are not supported", down.cols()));
                }
                let factor = f("expert_weights_scale").filter(|&s| s != 0.0).unwrap_or(1.0) as f32;
                Some(Choice { count, per, ff: down.cols(), way, factor })
            }
        };
        let own = u("embedding_length_per_layer_input").unwrap_or(0);
        if ![0, 256].contains(&own) {
            return Err(format!("{own} values per layer and token are not supported, only 256"));
        }
        let lists = |s: &str| each(g, &k(s), count);
        let heads = lists("attention.head_count").ok_or(format!("{arch}.attention.head_count is missing"))?;
        let kv = lists("attention.head_count_kv").unwrap_or(heads.clone());
        let ff = lists("feed_forward_length").ok_or(format!("{arch}.feed_forward_length is missing"))?;
        let window = u("attention.sliding_window").ok().filter(|&w| w > 0);
        let slides = match window {
            Some(_) => lists("attention.sliding_window_pattern").ok_or(format!("{arch}.attention.sliding_window_pattern is missing"))?,
            None => vec![0; count],
        };
        let (gemma, glimmer, latent) = (arch == "gemma4", arch == "muse-glimmer", arch == "deepseek2");
        let base = f("rope.freq_base").unwrap_or(10000.0);
        let yarn = match g.s(&k("rope.scaling.type")) {
            None | Some("none") => None,
            Some("yarn") => Some((
                f("rope.scaling.factor").ok_or("rope.scaling.factor is missing")?,
                u("rope.scaling.original_context_length").or(u("context_length"))?,
                f("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
                f("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
            )),
            Some(s) => return Err(format!("{arch}.rope.scaling.type = {s} is not supported")),
        };
        // both queries and keys grow by this
        let grow = |m: f64| yarn.map_or(1.0, |y| 1.0 + 0.1 * m * y.0.ln());
        let long = match f("rope.scaling.yarn_log_multiplier").filter(|&m| m != 0.0) {
            Some(m) => grow(1.0) / grow(m),
            None => grow(1.0),
        } * f("rope.scaling.attn_factor").unwrap_or(1.0);
        // there the file has a tenth of the number, and the rotation itself changes no size
        let long = if latent { grow(f("rope.scaling.yarn_log_multiplier").unwrap_or(0.0) * 10.0) } else { long };
        let factors: Option<Vec<f32>> = match g.tensors.get("rope_freqs.weight") {
            Some(t) => Some(g.read_all(t)?.as_chunks().0.iter().map(|c| f32::from_le_bytes(*c)).collect()),
            None => None,
        };
        let shared = u("attention.shared_kv_layers").unwrap_or(0);
        if shared >= count {
            return Err(format!("{arch}.attention.shared_kv_layers = {shared} of {count} layers"));
        }
        let nemotron = arch.starts_with("nemotron_h");
        let dory = arch == "dory2";
        let pattern: Vec<char> = if dory { g.s(&k("layer_pattern")).ok_or("dory2.layer_pattern is missing")?.chars().collect() } else { vec![] };
        let loops = match dory {
            true => {
                let l = Loops { first: u("input_layer_count")?, per: u("recurrent_layer_count")?, count: u("num_loops")? };
                if pattern.len() != count || l.first == 0 || l.per == 0 || l.first + l.per + u("output_layer_count")? != count || !(1..=16).contains(&l.count) || g.s(&k("recurrent_kv_cache_mode")) != Some("per_loop") {
                    return Err(format!("this way to repeat layers is not supported: {l:?}, {count} layers"));
                }
                Some(l)
            }
            false => None,
        };
        if latent && (u("attention.kv_lora_rank")?, u("attention.key_length_mla").or(u("attention.key_length"))?, u("attention.value_length_mla").or(u("attention.value_length"))?, u("rope.dimension_count")?) != (512, 192, 128, 64) {
            return Err("latent attention of this size is not supported".into());
        }
        let states = (nemotron || dory)
            .then(|| -> Result<States> {
                let s = States { inner: u("ssm.inner_size")?, heads: u("ssm.time_step_rank")?, groups: u("ssm.group_count")?.max(1), delta: dory };
                let head = s.inner / s.heads.max(1);
                if dory {
                    if (u("ssm.state_size")?, u("ssm.conv_kernel")?, u("ssm.householder_count")?) != (64, 4, 3) || s.heads * 32 != s.inner || !s.heads.is_multiple_of(s.groups) || !(s.inner / s.groups).is_multiple_of(32) {
                        return Err(format!("delta nets of this size are not supported: {s:?}"));
                    }
                } else if u("ssm.state_size")? != 128 || u("ssm.conv_kernel")? != 4 || head * s.heads != s.inner || !head.is_multiple_of(16) || !s.heads.is_multiple_of(s.groups) || !(s.inner / s.groups).is_multiple_of(256) {
                    return Err(format!("Mamba layers of this size are not supported: {s:?}"));
                }
                Ok(s)
            })
            .transpose()?;
        let (mut turns, mut kinds): (Vec<Vec<f32>>, Vec<(usize, u64)>) = (vec![], vec![]);
        let mut layers = vec![];
        for l in 0..count {
            let kind = match (nemotron, kv[l], ff[l]) {
                _ if dory => match pattern[l] {
                    'M' => Kind::Delta,
                    '*' => Kind::Attention,
                    '-' => Kind::FeedForward,
                    c => return Err(format!("layer {l} is of the unknown kind {c}")),
                },
                (false, ..) => Kind::Both,
                (_, 0, 0) => Kind::States,
                (_, _, 0) => Kind::Attention,
                _ => Kind::FeedForward,
            };
            let slide = slides[l] != 0;
            let own = |s: &str| if slide && gemma { u(&format!("{s}_swa")).or(u(s)) } else { u(s) };
            let d = own("attention.key_length").unwrap_or(n / heads[l].max(1));
            if !latent && own("attention.value_length").unwrap_or(d) != d || !latent && ![128, 256, 512].contains(&d) {
                return Err(format!("layer {l}: heads of {d} channels are not supported"));
            }
            if kind.attends() && (heads[l] == 0 || kv[l] == 0 || heads[l] % kv[l] != 0 || !nemotron && !latent && own("rope.dimension_count").unwrap_or(d) != d) {
                return Err(format!("layer {l}: {} heads that share {} keys, or only part of the channels rotate", heads[l], kv[l]));
            }
            let base = if slide { f("rope.freq_base_swa").unwrap_or(base) } else { base };
            let turn = (!nemotron && !dory && (!glimmer || slide)).then(|| {
                let kind = (d, base.to_bits());
                kinds.iter().position(|&k| k == kind).unwrap_or_else(|| {
                    // Gemma: only layers without a window use the factors
                    let list = factors.as_deref().filter(|f| f.len() == d / 2 && !(gemma && slide));
                    turns.push(frequencies(if latent { 64 } else { d }, base, yarn, list).iter().map(|f| (f / std::f64::consts::TAU) as f32).collect());
                    kinds.push(kind);
                    kinds.len() - 1
                })
            });
            let source = if l + shared >= count {
                // the last layer of the same kind that has its own
                (0..count - shared).rev().find(|&s| (slides[s] != 0) == slide).ok_or("no layer has keys of its own")?
            } else {
                l
            };
            layers.push(Layer {
                from: l,
                kind,
                heads: heads[l],
                kv: if latent { 1 } else { kv[source] },
                d,
                window: if slide { window.unwrap() } else { ALL },
                ff: ff[l],
                turns: turn,
                scale: if gemma { 1.0 } else { ((long * long) / (d as f64).sqrt()) as f32 },
                source,
            });
        }
        if let Some(l) = loops {
            let again: Vec<Layer> = layers[l.first..l.first + l.per].to_vec();
            (1..l.count).for_each(|_| drop(layers.splice(l.first..l.first, again.clone())));
            layers.iter_mut().enumerate().for_each(|(i, l)| l.source = i);
        }
        let orig = match f("attention.temperature_scale").filter(|&t| t != 0.0) {
            // the kernel has this number built in
            Some(t) if (t - 0.1).abs() > 1e-6 => return Err(format!("{arch}.attention.temperature_scale = {t}, the kernels are built for 0.1")),
            Some(_) => yarn.ok_or("attention.temperature_scale without rope.scaling")?.1,
            None => 0,
        };
        let free = layers.len() - shared;
        let eps = f("attention.layer_norm_rms_epsilon").ok_or("layer_norm_rms_epsilon is missing")? as f32;
        Ok(Spec {
            n,
            vocab: g.tensor("token_embd.weight")?.rows(),
            train_ctx: u("context_length")?,
            eps,
            eps_post: if glimmer { 1e-8 } else { eps },
            curve: if gemma { Curve::Gelu } else if nemotron || dory { Curve::Relu2 } else { Curve::Silu },
            layers,
            turns,
            pairs: ["llama", "mistral3", "muse-glimmer"].contains(&&arch[..]),
            orig,
            embed_scale: if gemma { (n as f32).sqrt() } else { 1.0 },
            embed_norm: glimmer,
            logit_scale: f("logit_scale").unwrap_or(1.0) as f32,
            cap: f("final_logit_softcapping").unwrap_or(0.0) as f32,
            value_norm: gemma,
            own: own > 0,
            free,
            states,
            loops,
            latent,
            experts,
            arch,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_and_stretched() {
        let f = frequencies(128, 1e4, None, None);
        assert!((f[0] - 1.0).abs() < 1e-12 && (f[32] - 0.1f64.powi(2)).abs() < 1e-9);
        // the fastest pairs stay, the slowest turn `factor` times slower
        let y = frequencies(128, 1e6, Some((16.0, 16384, 32.0, 1.0)), None);
        let f = frequencies(128, 1e6, None, None);
        assert!((y[0] / f[0] - 1.0).abs() < 1e-9 && (y[63] / f[63] * 16.0 - 1.0).abs() < 1e-9);
        assert!(y.windows(2).all(|w| w[1] < w[0]));
    }
}
