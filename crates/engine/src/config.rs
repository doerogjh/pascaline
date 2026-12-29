use gguf::{Gguf, Result, Value};

/// Numbers from the GGUF header, checked against what the kernels are written for.
#[derive(Clone, Debug)]
pub struct Config {
    pub moe: bool,
    /// Qwen4: four residual streams, sparse attention and an n-gram memory at layer `ngram`.
    pub q4: bool,
    pub ngram: usize,
    pub layers: usize,
    /// The file has a prediction layer: one more layer after the main ones that guesses the token after the next.
    pub mtp: bool,
    pub n: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub eps: f32,
    pub rope_base: f64,
    /// Full attention instead of a gated delta net, one entry per layer and one for the prediction layer.
    pub full: Vec<bool>,
    pub ff: usize,
    pub shared_ff: usize,
    pub vocab: usize,
    pub train_ctx: usize,
}

impl Config {
    pub fn new(g: &Gguf) -> Result<Config> {
        let arch = g.s("general.architecture").ok_or("general.architecture is missing")?;
        if !["qwen35", "qwen35moe", "qwen4exp"].contains(&arch) {
            return Err(format!("architecture \"{arch}\" is not supported; this engine runs qwen35, qwen35moe, qwen4exp, {}", crate::net::ARCHS.join(", ")));
        }
        let (moe, q4) = (arch != "qwen35", arch == "qwen4exp");
        let k = |s: &str| format!("{arch}.{s}");
        let u = |s: &str| g.u(&k(s)).map(|v| v as usize).ok_or(format!("{arch}.{s} is missing"));
        let total = u("block_count")?;
        let mtp = g.u(&k("nextn_predict_layers")).unwrap_or(0) as usize;
        if mtp > 1 {
            return Err(format!("{mtp} prediction layers; this engine runs one"));
        }
        if !(1..=1024).contains(&total) || total == mtp {
            return Err(format!("{arch}.block_count = {total}: the header is corrupt"));
        }
        let layers = total - mtp;
        let mut full: Vec<bool> = match g.arr(&k("attention.recurrent_layers")) {
            Some(a) => a.iter().take(layers).map(|v| matches!(v, Value::Bool(false) | Value::U64(0) | Value::I64(0))).collect(),
            None => {
                let i = g.u(&k("full_attention_interval")).unwrap_or(4) as usize;
                if i == 0 {
                    return Err(format!("{arch}.full_attention_interval = 0: the header is corrupt"));
                }
                (0..layers).map(|l| (l + 1) % i == 0).collect()
            }
        };
        if full.len() != layers {
            return Err(format!("{arch}.attention.recurrent_layers names {} of {layers} layers", full.len()));
        }
        full.extend((0..mtp).map(|_| true));
        let expect = |s: &str, want: usize| match u(s)? {
            v if v == want => Ok(()),
            v => Err(format!("{arch}.{s} = {v}, the kernels are built for {want}")),
        };
        expect("attention.key_length", 256)?;
        expect("attention.value_length", 256)?;
        expect("rope.dimension_count", 64)?;
        expect("ssm.conv_kernel", 4)?;
        expect("ssm.state_size", 128)?;
        expect("ssm.group_count", 16)?;
        expect("ssm.time_step_rank", 32)?;
        expect("ssm.inner_size", 4096)?;
        if moe {
            expect("expert_count", 256)?;
            expect("expert_used_count", 8)?;
        }
        let mut ngram = usize::MAX;
        if q4 {
            expect("embedding_length", 2048)?;
            expect("hyper_connection.count", 4)?;
            expect("hyper_connection.low_rank", 256)?;
            expect("attention.indexer.head_count", 4)?;
            expect("attention.indexer.key_length", 128)?;
            expect("attention.indexer.top_k", kernels::PICKS * 4)?;
            expect("ple.ngram_size", 3)?;
            expect("ple.heads_per_ngram", 8)?;
            expect("ple.conv_kernel", 4)?;
            expect("embedding_length_per_layer_input", 128)?;
            let list = |s: &str| -> Vec<u64> {
                g.arr(&k(s)).unwrap_or(&[]).iter().filter_map(|v| match v { Value::U64(v) => Some(*v), Value::I64(v) => Some(*v as u64), _ => None }).collect()
            };
            if list("attention.compress_ratios") != full.iter().map(|&f| 4 * f as u64).collect::<Vec<_>>() {
                return Err(format!("{arch}.attention.compress_ratios: the kernels are built for blocks of 4 positions in every full attention layer"));
            }
            match list("ple.layers")[..] {
                [l] if (l as usize) < layers => ngram = l as usize,
                _ => return Err(format!("{arch}.ple.layers: this engine runs one n-gram layer")),
            }
        }
        let (n, heads, kv_heads) = (u("embedding_length")?, u("attention.head_count")?, u("attention.head_count_kv")?);
        if n == 0 || n > 1 << 14 || n % 256 != 0 || heads > 256 || ![4, 8].iter().any(|per| kv_heads > 0 && heads == kv_heads * per) {
            return Err(format!("{n} channels with {heads} heads and {kv_heads} key/value heads: there are kernels for 4 or 8 heads to a key/value head"));
        }
        let train_ctx = u("context_length")?;
        if train_ctx == 0 {
            return Err(format!("{arch}.context_length = 0: the header is corrupt"));
        }
        Ok(Config {
            moe,
            q4,
            ngram,
            layers,
            mtp: mtp == 1,
            n,
            heads,
            kv_heads,
            eps: g.f(&k("attention.layer_norm_rms_epsilon")).ok_or("layer_norm_rms_epsilon is missing")? as f32,
            rope_base: g.f(&k("rope.freq_base")).ok_or("rope.freq_base is missing")?,
            full,
            ff: u(if moe { "expert_feed_forward_length" } else { "feed_forward_length" })?,
            shared_ff: if moe { u("expert_shared_feed_forward_length")? } else { 0 },
            vocab: g.tensor("output.weight")?.rows(),
            train_ctx,
        })
    }

    /// Every matrix has the size that the kernels expect of it. They read as much as these numbers say, whatever the file holds.
    pub fn check(&self, g: &Gguf) -> Result<()> {
        let (n, wide) = (self.n, 4 * self.n);
        let expect = |name: String, dims: &[usize]| match g.tensor(&name)? {
            t if t.dims == dims => Ok(()),
            t => Err(format!("{name} is {:?}, expected {dims:?}", t.dims)),
        };
        // the streams of Qwen4 are mixed through 256 channels; four more rows say how much each stream gets back
        let mix = |b: &str, down: &str, up: &str, rows: usize| expect(format!("{b}{down}.weight"), &[wide, rows]).and_then(|_| expect(format!("{b}{up}.weight"), &[256, wide]));
        expect("token_embd.weight".into(), &[n, self.vocab])?;
        expect("output.weight".into(), &[n, self.vocab])?;
        for l in 0..self.layers + self.mtp as usize {
            let e = |s: &str, dims: &[usize]| expect(format!("blk.{l}.{s}.weight"), dims);
            if self.full[l] {
                // half of the queries' rows are the gate
                e("attn_q", &[n, self.heads * 512])?;
                e("attn_k", &[n, self.kv_heads * 256])?;
                e("attn_v", &[n, self.kv_heads * 256])?;
                e("attn_output", &[self.heads * 256, n])?;
                if self.q4 {
                    e("indexer.k_proj", &[n, 128])?;
                    e("indexer.q_proj", &[n, 512])?;
                }
            } else {
                if self.q4 {
                    e("attn_qkv_gate", &[n, 12288])?;
                    e("ssm_beta_alpha", &[n, 64])?;
                } else {
                    e("attn_qkv", &[n, 8192])?;
                    e("attn_gate", &[n, 4096])?;
                    e("ssm_alpha", &[n, 32])?;
                    e("ssm_beta", &[n, 32])?;
                }
                e("ssm_out", &[4096, n])?;
            }
            if self.moe {
                for s in ["ffn_gate", "ffn_up"] {
                    e(&format!("{s}_exps"), &[n, self.ff, 256])?;
                    e(&format!("{s}_shexp"), &[n, self.shared_ff])?;
                }
                e("ffn_down_exps", &[self.ff, n, 256])?;
                e("ffn_down_shexp", &[self.shared_ff, n])?;
            } else {
                e("ffn_gate", &[n, self.ff])?;
                e("ffn_up", &[n, self.ff])?;
                e("ffn_down", &[self.ff, n])?;
            }
            if self.q4 {
                let b = format!("blk.{l}.");
                mix(&b, "hc_attn_down_inject", "hc_attn_up", 260)?;
                mix(&b, "hc_ffn_down_inject", "hc_ffn_up", 260)?;
            }
        }
        if self.mtp {
            let b = format!("blk.{}.nextn.", self.layers);
            expect(format!("{b}eh_proj.weight"), &[2 * n, n])?;
            if self.q4 {
                mix(&b, "hc_head_down", "hc_head_up", 256)?;
            }
        }
        if self.q4 {
            mix("", "output_hc_down", "output_hc_up", 256)?;
            expect(format!("blk.{}.ple_key.weight", self.ngram), &[n, wide])?;
            expect(format!("blk.{}.ple_value.weight", self.ngram), &[n, n])?;
        }
        Ok(())
    }
}
