//! `chonkmetal` CLI entry point (`serve`, `inspect`, `generate`, `bench`, `parity`).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand};
use para_core::{RawChatMessage, ReasoningEffort};
use serde_json::Value;

use chonkmetal::chat_protocol::{render_mistral_v15_prompt, ThinkBudgetStream};
use chonkmetal::dflash2::{default_drafter_adapter_path, DFlash2Config};
use chonkmetal::drafter::LearnedDrafterState;
use chonkmetal::lane_drafter::LaneDrafterMode;
use chonkmetal::model::ChonkEngine;
use chonkmetal::scheduler::{SchedulerHandle, PREFILL_CHUNK};
use chonkmetal::server::{build_chonk_router, ChonkBackend};
use chonkmetal::speculate::{verify_tree_greedy, StaticCodingTrie};
use chonkmetal::tekken::TekkenTokenizer;
use chonkmetal::weights::{inspect_checkpoint_cpu, ShortlistSpec};

#[derive(Parser)]
#[command(
    name = "chonkmetal",
    version,
    about = "Pure Rust + Metal 3.2 inference engine for Mistral 5 Nano (NemoChonk-Nano-95B-A7B) on para-core"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the Paracode + OpenAI HTTP server (`para-core` + `/v1/fork_batch` + `/v1/prefixes`).
    Serve {
        /// Path to NemoChonk MLX checkpoint directory (`config.json`, `*.safetensors`, `tekken.json`).
        #[arg(long)]
        model: PathBuf,
        /// Optional model ID advertised by `/health` and `/v1/models`.
        #[arg(long)]
        model_id: Option<String>,
        /// Optional Para Instincts LoRA adapter directory.
        #[arg(long)]
        adapters: Option<PathBuf>,
        /// Bind host (default: 127.0.0.1).
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Bind port.
        #[arg(long, default_value_t = 29500)]
        port: u16,
        /// Maximum concurrent Para slots (1..=8).
        #[arg(long, default_value_t = 8)]
        slots: usize,
        /// Maximum KV context window per slot.
        #[arg(long, default_value_t = 32768)]
        context: usize,
        /// Default max output tokens.
        #[arg(long, default_value_t = 2048)]
        max_tokens: usize,
        /// Maximum native MTP draft depth for solo lane (0..=6).
        #[arg(long, default_value_t = 3)]
        mtp_depth: usize,
        /// Optional distilled BF16/F32 MTP weight override safetensors (keeps base MXFP4 experts).
        #[arg(long)]
        mtp_weights: Option<PathBuf>,
        /// Default reasoning effort (`off`, `low`, `high`, `xhigh`).
        #[arg(long, default_value = "high")]
        reasoning_effort: String,
        /// Optional Bearer / x-api-key authentication token (falls back to CHONKMETAL_API_KEY env).
        #[arg(long)]
        api_key: Option<String>,
        /// Optional learned DFlash2-Nano block drafter path (file or directory).
        #[arg(long)]
        drafter: Option<PathBuf>,
        /// Optional KV-invariant DFlash2 LoRA `.safetensors` patch folded in-place on load.
        #[arg(long)]
        drafter_lora: Option<PathBuf>,
        /// Optional JSONL path for online speculative acceptance trace capture (Para Dreaming).
        #[arg(long)]
        trace_out: Option<PathBuf>,
        /// Optional directory for `.df2span` tap replay capture (enables recording immediately).
        #[arg(long)]
        replay_dir: Option<PathBuf>,
        /// Disable 8-node branching tree speculation (fall back to linear MTP chain).
        #[arg(long, default_value_t = false)]
        no_tree_spec: bool,
        /// Optional cross-session CKTRIE01 static coding trie (~1.5 MB) for free extra AL.
        #[arg(long)]
        suffix_trie: Option<PathBuf>,
        /// Optional CMSHORT1 coding-vocabulary shortlist for SLC-hot lossless MTP drafting.
        #[arg(long)]
        mtp_shortlist: Option<PathBuf>,
        /// Disable automatic MTP vocabulary shortlist discovery.
        #[arg(long, default_value_t = false)]
        no_mtp_shortlist: bool,
        /// Opt-in SafeHighK draft routing (`10/4/3/2` on draft rows, exact top-10 on anchor).
        #[arg(long, default_value_t = false)]
        turbo: bool,
    },
    /// Pure-CPU checkpoint inspection (config, shards, MXFP4 experts, MTP, Tekken) — ZERO GPU calls!
    Inspect {
        /// Path to NemoChonk MLX checkpoint directory.
        #[arg(long)]
        model: PathBuf,
    },
    /// Run a local greedy/sampled Metal generation from the command line.
    Generate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        #[arg(long, default_value_t = 3)]
        mtp_depth: usize,
        /// Optional distilled BF16/F32 MTP weight override safetensors.
        #[arg(long)]
        mtp_weights: Option<PathBuf>,
        #[arg(long, default_value = "high")]
        reasoning_effort: String,
        /// Optional CMSHORT1 coding-vocabulary shortlist for SLC-hot lossless MTP drafting.
        #[arg(long)]
        mtp_shortlist: Option<PathBuf>,
        /// Disable automatic MTP vocabulary shortlist discovery.
        #[arg(long, default_value_t = false)]
        no_mtp_shortlist: bool,
        /// Opt-in SafeHighK draft routing (`10/4/3/2` on draft rows, exact top-10 on anchor).
        #[arg(long, default_value_t = false)]
        turbo: bool,
    },
    /// Benchmark prefill, single-lane SpecTree/MTP decode, multi-lane batch decode, and <1ms GPU prefix fork.
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = 512)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 128)]
        gen_tokens: usize,
        #[arg(long, default_value_t = 1)]
        lanes: usize,
        #[arg(long, default_value_t = 3)]
        mtp_depth: usize,
        /// Optional distilled BF16/F32 MTP weight override safetensors.
        #[arg(long)]
        mtp_weights: Option<PathBuf>,
        /// Disable 8-node branching tree speculation (use linear chain MTP).
        #[arg(long, default_value_t = false)]
        no_tree_spec: bool,
        /// Run all 5 modes (ar, mtp_chain, tree8, 4-lane, 8-lane) in ONE single model load!
        #[arg(long, default_value_t = false)]
        all: bool,
        /// Optional CMSHORT1 coding-vocabulary shortlist for SLC-hot lossless MTP drafting.
        #[arg(long)]
        mtp_shortlist: Option<PathBuf>,
        /// Disable automatic MTP vocabulary shortlist discovery.
        #[arg(long, default_value_t = false)]
        no_mtp_shortlist: bool,
        /// Opt-in SafeHighK draft routing (`10/4/3/2` on draft rows, exact top-10 on anchor).
        #[arg(long, default_value_t = false)]
        turbo: bool,
    },
    /// Build a lossless CMSHORT1 coding-vocabulary shortlist from JSONL traces using native Tekken.
    BuildShortlist {
        /// Path to NemoChonk MLX checkpoint directory (reads tekken.json).
        #[arg(long)]
        model: PathBuf,
        /// Training corpus JSONL files (`{"text":...}` or `{"messages":[...]}`).
        #[arg(long, required = true)]
        corpus: Vec<PathBuf>,
        /// Output CMSHORT1 binary path.
        #[arg(long)]
        out: PathBuf,
        /// Number of vocabulary rows to retain (e.g. 8192, 16384, 32768).
        #[arg(long, default_value_t = 16384)]
        size: usize,
        /// Optional held-out eval JSONL to report exact token coverage.
        #[arg(long)]
        eval: Option<PathBuf>,
    },
    /// Deterministic greedy token-ID dump for parity comparison against oMLX / llama.cpp.
    Parity {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect { model } => cmd_inspect(model),
        Commands::Serve {
            model,
            model_id,
            adapters,
            host,
            port,
            slots,
            context,
            max_tokens,
            mtp_depth,
            mtp_weights,
            reasoning_effort,
            api_key,
            drafter,
            drafter_lora,
            trace_out,
            replay_dir,
            no_tree_spec,
            suffix_trie,
            mtp_shortlist,
            no_mtp_shortlist,
            turbo,
        } => {
            if turbo && std::env::var_os("CHONKMETAL_SAFE_HIGH_K").is_none() {
                std::env::set_var("CHONKMETAL_SAFE_HIGH_K", "10,4,3,2");
                eprintln!("[chonkmetal] --turbo enabled: SafeHighK 10/4/3/2 on draft rows (anchor token exact)");
            }
            cmd_serve(
                model,
                model_id,
                adapters,
                host,
                port,
                slots,
                context,
                max_tokens,
                mtp_depth,
                mtp_weights,
                reasoning_effort,
                api_key.or_else(|| std::env::var("CHONKMETAL_API_KEY").ok()),
                drafter,
                drafter_lora,
                trace_out,
                replay_dir,
                !no_tree_spec,
                suffix_trie,
                mtp_shortlist,
                no_mtp_shortlist,
            )
            .await
        }
        Commands::Generate {
            model,
            prompt,
            max_tokens,
            mtp_depth,
            mtp_weights,
            reasoning_effort,
            mtp_shortlist,
            no_mtp_shortlist,
            turbo,
        } => {
            if turbo && std::env::var_os("CHONKMETAL_SAFE_HIGH_K").is_none() {
                std::env::set_var("CHONKMETAL_SAFE_HIGH_K", "10,4,3,2");
                eprintln!("[chonkmetal] --turbo enabled: SafeHighK 10/4/3/2 on draft rows (anchor token exact)");
            }
            cmd_generate(
            model,
            prompt,
            max_tokens,
            mtp_depth,
            mtp_weights,
            reasoning_effort,
            mtp_shortlist,
            no_mtp_shortlist,
        )
        },
        Commands::Bench {
            model,
            prompt_tokens,
            gen_tokens,
            lanes,
            mtp_depth,
            mtp_weights,
            no_tree_spec,
            all,
            mtp_shortlist,
            no_mtp_shortlist,
            turbo,
        } => {
            if turbo && std::env::var_os("CHONKMETAL_SAFE_HIGH_K").is_none() {
                std::env::set_var("CHONKMETAL_SAFE_HIGH_K", "10,4,3,2");
                eprintln!("[chonkmetal] --turbo enabled: SafeHighK 10/4/3/2 on draft rows (anchor token exact)");
            }
            cmd_bench(
            model,
            prompt_tokens,
            gen_tokens,
            lanes,
            mtp_depth,
            mtp_weights,
            !no_tree_spec,
            all,
            mtp_shortlist,
            no_mtp_shortlist,
        )
        },
        Commands::BuildShortlist {
            model,
            corpus,
            out,
            size,
            eval,
        } => cmd_build_shortlist(model, corpus, out, size, eval),
        Commands::Parity {
            model,
            prompt,
            max_tokens,
        } => cmd_parity(model, prompt, max_tokens),
    }
}

fn cmd_inspect(model: PathBuf) -> Result<()> {
    let (cfg, summary) = inspect_checkpoint_cpu(&model)?;
    println!("=== chonkmetal CPU Checkpoint Inspect ===");
    println!("Directory:      {}", summary.model_dir);
    println!("Architecture:   {}", cfg.architecture_summary());
    println!("Shards:         {} ({:.2} GiB)", summary.shard_count, summary.total_gib);
    println!("Tensors:        {}", summary.tensor_count);
    println!("Trunk quant:    {}", summary.trunk_quant_summary);
    println!(
        "MXFP4 experts:  {} tensors (E={}, top_k={}, latent={}, hidden={})",
        summary.mxfp4_expert_tensors,
        summary.detected_num_experts,
        cfg.moe.num_experts_per_tok,
        cfg.moe.expert_latent_dim,
        cfg.moe.expert_hidden_dim
    );
    println!("Native MTP:     {} (depth={})", summary.has_mtp_weights, cfg.max_mtp_depth());
    if let Ok(tok) = TekkenTokenizer::from_dir(&model) {
        println!(
            "Tokenizer:      Tekken {} (vocab={}, specials={}, eos={})",
            tok.version, tok.vocab_size, tok.num_special_tokens, tok.special.eos
        );
    }
    if summary.missing_required.is_empty() {
        println!("Integrity:      OK (all required trunk + MXFP4 tensors present)");
    } else {
        println!("Missing ({}):   {:?}", summary.missing_required.len(), summary.missing_required);
    }
    Ok(())
}

fn resolve_mtp_shortlist(
    model_dir: &std::path::Path,
    explicit: Option<PathBuf>,
    disabled: bool,
) -> Option<PathBuf> {
    if disabled {
        return None;
    }
    if let Some(p) = explicit {
        return Some(p);
    }
    let model_local = model_dir.join("lm_shortlist.bin");
    if model_local.exists() {
        return Some(model_local);
    }
    if let Ok(home) = std::env::var("HOME") {
        let default_hmlx = PathBuf::from(home).join(".hmlx/nano_lm_shortlist_16384.bin");
        if default_hmlx.exists() {
            return Some(default_hmlx);
        }
    }
    None
}

fn cmd_build_shortlist(
    model: PathBuf,
    corpus: Vec<PathBuf>,
    out: PathBuf,
    size: usize,
    eval: Option<PathBuf>,
) -> Result<()> {
    let t0 = Instant::now();
    let tok = TekkenTokenizer::from_dir(&model)?;
    let refs: Vec<&std::path::Path> = corpus.iter().map(|p| p.as_path()).collect();
    let (spec, total_train_toks) = ShortlistSpec::build_from_jsonl(&tok, &refs, size)?;
    spec.to_file(&out)?;
    println!(
        "[chonkmetal] built CMSHORT1 shortlist {} ({} / {} tokens) from {} training tokens in {:.2}s",
        out.display(),
        spec.token_ids.len(),
        spec.vocab_size,
        total_train_toks,
        t0.elapsed().as_secs_f64()
    );
    if let Some(eval_path) = eval {
        let (hits, total) = spec.evaluate_jsonl_coverage(&tok, &eval_path)?;
        let pct = if total > 0 {
            100.0 * hits as f64 / total as f64
        } else {
            0.0
        };
        println!(
            "[chonkmetal] held-out coverage on {}: {:.3}% ({} / {} tokens)",
            eval_path.display(),
            pct,
            hits,
            total
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_serve(
    model: PathBuf,
    model_id: Option<String>,
    adapters: Option<PathBuf>,
    host: String,
    port: u16,
    slots: usize,
    context: usize,
    max_tokens: usize,
    mtp_depth: usize,
    mtp_weights: Option<PathBuf>,
    reasoning_effort: String,
    api_key: Option<String>,
    drafter: Option<PathBuf>,
    drafter_lora: Option<PathBuf>,
    trace_out: Option<PathBuf>,
    replay_dir: Option<PathBuf>,
    tree_spec_active: bool,
    suffix_trie: Option<PathBuf>,
    mtp_shortlist: Option<PathBuf>,
    no_mtp_shortlist: bool,
) -> Result<()> {
    let static_trie = match suffix_trie {
        Some(ref p) => {
            let tr = StaticCodingTrie::from_file(p)
                .with_context(|| format!("failed to load static coding trie {}", p.display()))?;
            eprintln!("[chonkmetal] loaded static coding trie {} ({} entries)", p.display(), tr.len());
            Some(Arc::new(tr))
        }
        None => None,
    };
    let name = model_id.unwrap_or_else(|| {
        model
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("NemoChonk-Nano-95B-A7B-Preview")
            .to_string()
    });
    let tok = Arc::new(TekkenTokenizer::from_dir(&model)?);
    let t0 = Instant::now();
    // Hashes the whole drafter file, so it runs beside the weight read.
    let drafter_state = std::thread::spawn({
        let drafter = drafter.clone();
        move || {
            let mut state = LearnedDrafterState::native(tree_spec_active);
            if let Some(ref p) = drafter {
                let _ = state.reload(Some(p));
            }
            state
        }
    });
    let dflash2_dir = drafter.as_deref().filter(|d| DFlash2Config::is_dflash2_dir(d));
    let skip_mtp_kv_pool = dflash2_dir.is_some()
        && std::env::var_os("CHONKMETAL_PRIME_MTP_WITH_DF2").is_none();
    let adapters_dir = adapters.or_else(|| {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".chonkmetal").join("adapters"))
    });
    if let Some(ref adir) = adapters_dir {
        let _ = std::fs::create_dir_all(adir);
    }
    let mut engine = ChonkEngine::load_with_options(
        &model,
        adapters_dir.as_deref(),
        slots,
        context,
        skip_mtp_kv_pool,
        dflash2_dir,
    )?;
    if let Some(ref mp) = mtp_weights {
        let n = engine.apply_mtp_override(mp)?;
        eprintln!(
            "[chonkmetal] applied distilled MTP override {} ({n} tensors)",
            mp.display()
        );
    }
    if let Some(ref sp) = resolve_mtp_shortlist(&model, mtp_shortlist, no_mtp_shortlist) {
        let n = engine.load_mtp_shortlist(sp)?;
        eprintln!(
            "[chonkmetal] loaded lossless MTP lm_head shortlist {} ({n} / {} vocab rows, SLC-resident)",
            sp.display(),
            engine.config().vocab_size
        );
    }
    if engine.has_dflash2() {
        let auto_lora = drafter_lora.or_else(default_drafter_adapter_path);
        if let Some(ref lp) = auto_lora {
            engine.apply_dflash2_lora(Some(lp))?;
        }
    }
    let eff_mtp = if engine.weights.mtp.is_some() {
        mtp_depth.min(6)
    } else {
        0
    };
    engine.configure_lane_drafter(LaneDrafterMode::from_env()?, eff_mtp);
    // 1-token GPU warmup wires unified memory pages into the Metal MMU before serving live traffic!
    {
        let empty: Vec<&[(usize, f32)]> = vec![&[]; 1];
        let _ = engine.forward_trunk(&[1], &[0], 1, false, &empty);
        if engine.weights.mtp.is_some() && !engine.dflash2_replaces_mtp() {
            let _ = engine.forward_mtp_prime_one_from_last_h(0, 1);
        } else if engine.mtp_rides_dflash2() {
            let _ = engine.forward_mtp_batch(&[0], &[1], true);
        }
        let _ = engine.reset_slot_all(0);
    }
    eprintln!(
        "[chonkmetal] loaded {} in {:.2}s on {} (Apple{}) — {}",
        name,
        t0.elapsed().as_secs_f64(),
        engine.ctx.device_name(),
        engine.ctx.apple_gpu_family(),
        engine.config().architecture_summary(),
    );

    let effort = ReasoningEffort::parse(&reasoning_effort).unwrap_or(ReasoningEffort::High);
    let sched = Arc::new(SchedulerHandle::spawn_live(
        engine,
        tok,
        slots,
        context,
        eff_mtp,
        tree_spec_active,
        drafter_state
            .join()
            .map_err(|_| anyhow!("drafter metadata thread panicked"))?,
        trace_out,
        replay_dir,
        static_trie,
    ));
    let backend = Arc::new(ChonkBackend::new(
        name,
        max_tokens,
        effort,
        api_key.clone(),
        sched,
    ));
    let app = build_chonk_router(backend, api_key);
    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .with_context(|| format!("invalid bind address {host}:{port}"))?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!("[chonkmetal] listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_generate(
    model: PathBuf,
    prompt: String,
    max_tokens: usize,
    mtp_depth: usize,
    mtp_weights: Option<PathBuf>,
    reasoning_effort: String,
    mtp_shortlist: Option<PathBuf>,
    no_mtp_shortlist: bool,
) -> Result<()> {
    let tok = TekkenTokenizer::from_dir(&model)?;
    let mut engine = ChonkEngine::load(&model, None, 1, 8192)?;
    if let Some(ref mp) = mtp_weights {
        let n = engine.apply_mtp_override(mp)?;
        eprintln!(
            "[chonkmetal] applied distilled MTP override {} ({n} tensors)",
            mp.display()
        );
    }
    if let Some(ref sp) = resolve_mtp_shortlist(&model, mtp_shortlist, no_mtp_shortlist) {
        let n = engine.load_mtp_shortlist(sp)?;
        eprintln!("[chonkmetal] loaded lossless MTP shortlist {} ({n} rows)", sp.display());
    }
    let effort = ReasoningEffort::parse(&reasoning_effort).unwrap_or(ReasoningEffort::High);
    let msgs = vec![RawChatMessage {
        role: "user".into(),
        content: Some(Value::String(prompt)),
        reasoning_content: None,
        reasoning: None,
        tool_calls: None,
        tool_call_id: None,
        id: None,
        name: None,
    }];
    let prompt_ids = render_mistral_v15_prompt(&tok, &msgs, None, effort, true);
    let t_pf = Instant::now();
    let mut next_tok = 2u32;
    let mut pos = 0usize;
    let has_mtp = engine.weights.mtp.is_some();
    while pos < prompt_ids.len() {
        let end = (pos + PREFILL_CHUNK).min(prompt_ids.len());
        let chunk = &prompt_ids[pos..end];
        let empty: Vec<&[(usize, f32)]> = vec![&[]; chunk.len()];
        if has_mtp && pos > 0 {
            engine.forward_mtp_prime_one_from_last_h(0, chunk[0])?;
        }
        let ids = engine.forward_trunk(chunk, &[0], chunk.len(), false, &empty)?;
        next_tok = *ids.last().unwrap();
        if has_mtp && chunk.len() > 1 {
            let cur_rows: Vec<u32> = (0..(chunk.len() - 1) as u32).collect();
            engine.forward_mtp_prime_from_cur(0, &chunk[1..], &cur_rows)?;
        }
        pos = end;
    }
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

    let t_dec = Instant::now();
    let mut emitted = vec![next_tok];
    let mut stream = ThinkBudgetStream::new(&tok, None, effort == ReasoningEffort::Off);
    let _ = stream.push_token(&tok, next_tok);
    let eff_mtp = if engine.weights.mtp.is_some() {
        mtp_depth.min(6)
    } else {
        0
    };

    while emitted.len() < max_tokens && !tok.is_eos(next_tok) {
        if eff_mtp > 0 && engine.weights.mtp.is_some() {
            let mut drafts = Vec::with_capacity(eff_mtp);
            let mut cur = next_tok;
            for d in 0..eff_mtp {
                cur = engine.forward_mtp_single(0, cur, d == 0)?;
                drafts.push(cur);
            }
            let mut v = vec![next_tok];
            v.extend_from_slice(&drafts);
            let adp: Vec<&[(usize, f32)]> = vec![&[]; v.len()];
            let preds = engine.forward_trunk(&v, &[0], v.len(), true, &adp)?;
            let mut acc = 0;
            for (di, &dt) in drafts.iter().enumerate() {
                if preds[di] == dt {
                    acc += 1;
                    emitted.push(dt);
                    let _ = stream.push_token(&tok, dt);
                    if tok.is_eos(dt) || emitted.len() >= max_tokens {
                        break;
                    }
                } else {
                    break;
                }
            }
            let bonus = preds[acc];
            if !tok.is_eos(*emitted.last().unwrap()) && emitted.len() < max_tokens {
                emitted.push(bonus);
                let _ = stream.push_token(&tok, bonus);
            }
            engine.rollback_mtp_verify(0, 0, 1, acc, drafts.len())?;
            if drafts.len() > 1 {
                engine.state.mgr.mtp_seq[0]
                    .trim_tail(&mut engine.state.mgr.pool, drafts.len() - 1);
            }
            if acc > 0 {
                let cur_rows: Vec<u32> = (0..acc as u32).collect();
                engine.forward_mtp_prime_from_cur(0, &drafts[..acc], &cur_rows)?;
            }
            next_tok = *emitted.last().unwrap();
        } else {
            let adp: Vec<&[(usize, f32)]> = vec![&[]; 1];
            next_tok = engine.forward_trunk(&[next_tok], &[0], 1, false, &adp)?[0];
            emitted.push(next_tok);
            let _ = stream.push_token(&tok, next_tok);
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
    let (content, reasoning, _) = stream.finish();
    if !reasoning.is_empty() {
        println!("[THINK]\n{reasoning}\n[/THINK]");
    }
    println!("{content}");
    eprintln!(
        "[chonkmetal] prefill={} tok ({:.1} ms, {:.1} tok/s) | decode={} tok ({:.2} tok/s)",
        prompt_ids.len(),
        pf_ms,
        prompt_ids.len() as f64 / (pf_ms / 1000.0),
        emitted.len(),
        emitted.len().saturating_sub(1) as f64 / dec_s,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_bench(
    model: PathBuf,
    prompt_tokens: usize,
    gen_tokens: usize,
    lanes: usize,
    mtp_depth: usize,
    mtp_weights: Option<PathBuf>,
    tree_spec: bool,
    run_all: bool,
    mtp_shortlist: Option<PathBuf>,
    no_mtp_shortlist: bool,
) -> Result<()> {
    let max_lanes = if run_all { 8 } else { lanes.max(2) };
    let mut engine = ChonkEngine::load(&model, None, max_lanes, prompt_tokens + gen_tokens + 256)?;
    if let Some(ref mp) = mtp_weights {
        let n = engine.apply_mtp_override(mp)?;
        eprintln!(
            "[chonkmetal] applied distilled MTP override {} ({n} tensors)",
            mp.display()
        );
    }
    if let Some(ref sp) = resolve_mtp_shortlist(&model, mtp_shortlist, no_mtp_shortlist) {
        let n = engine.load_mtp_shortlist(sp)?;
        eprintln!("[chonkmetal] loaded lossless MTP shortlist {} ({n} rows)", sp.display());
    }
    let has_mtp = engine.weights.mtp.is_some();
    let max_mtp = if has_mtp { 6 } else { 0 };

    // 0. 1-token GPU warmup wires unified memory pages into the Metal MMU before timing!
    {
        let empty1: Vec<&[(usize, f32)]> = vec![&[]; 1];
        let _ = engine.forward_trunk(&[1], &[0], 1, false, &empty1)?;
        if has_mtp {
            let _ = engine.forward_mtp_prime_one_from_last_h(0, 1)?;
        }
        engine.state.reset_slot(&engine.ctx, 0)?;
    }

    let cases: Vec<(usize, usize, bool)> = if run_all {
        vec![
            (1, 0, false),
            (1, 3.min(max_mtp), false),
            (1, 4.min(max_mtp), false),
            (1, 5.min(max_mtp), false),
            (1, 3.min(max_mtp), true),
            (4, 0, false),
            (8, 0, false),
        ]
    } else {
        vec![(lanes, mtp_depth.min(max_mtp), tree_spec)]
    };

    for (c_lanes, eff_mtp, c_tree) in cases {
        for s in 0..max_lanes {
            engine.state.reset_slot(&engine.ctx, s)?;
        }
        run_single_bench_case(&mut engine, prompt_tokens, gen_tokens, c_lanes, eff_mtp, c_tree)?;
    }
    Ok(())
}

fn run_single_bench_case(
    engine: &mut ChonkEngine,
    prompt_tokens: usize,
    gen_tokens: usize,
    lanes: usize,
    eff_mtp: usize,
    tree_spec: bool,
) -> Result<()> {
    let prompt: Vec<u32> = (0..prompt_tokens).map(|i| 1050 + (i as u32 % 4096)).collect();
    let has_mtp = engine.weights.mtp.is_some();

    // 1. Prime prefix in slot 0 using 1-CB fused PREFILL_CHUNK WITH KV-only MTP prompt priming
    let t_pf = Instant::now();
    let empty: Vec<&[(usize, f32)]> = vec![&[]; PREFILL_CHUNK];
    let mut pos = 0;
    let mut last_tok = 1050u32;
    while pos < prompt.len() {
        let end = (pos + PREFILL_CHUNK).min(prompt.len());
        let chunk = &prompt[pos..end];
        let is_last = end == prompt.len();
        let (tok_opt, _) = engine.forward_prefill_chunk_with_mtp(
            0,
            chunk,
            pos > 0,
            is_last,
            &empty[..chunk.len()],
        )?;
        if let Some(t) = tok_opt {
            last_tok = t;
        }
        pos = end;
    }
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

    // 2. Measure zero-copy GPU prefix fork to lanes 1..lanes
    let t_fork = Instant::now();
    for s in 1..lanes {
        engine.state.fork_slot(&engine.ctx, 0, s)?;
    }
    let fork_ms = t_fork.elapsed().as_secs_f64() * 1000.0;

    // 3. Decode benchmark (SpecTree / Chain MTP / AR / Multi-lane)
    let mut total_gen = 0usize;
    let mut rounds = 0usize;
    let mode_label: &str;
    let t_dec = Instant::now();

    if lanes == 1 && has_mtp && eff_mtp >= 2 && tree_spec {
        mode_label = "tree8";
        let mut next_tok = last_tok;
        let adps: Vec<&[(usize, f32)]> = vec![&[]; 8];
        while total_gen < gen_tokens {
            let tree = engine.forward_mtp_tree(0, next_tok)?;
            let (base_pos, argmax) = engine.forward_trunk_tree(0, &tree, &adps[..tree.num_nodes()])?;
            let outcome = verify_tree_greedy(&tree, &argmax);
            engine.commit_tree_verify(0, base_pos, &outcome)?;
            let accepted = outcome.accepted_tokens.len();
            if accepted > 0 {
                let cur_rows: Vec<u32> = outcome.winning_path[..accepted].iter().map(|&n| n as u32).collect();
                engine.forward_mtp_prime_from_cur(0, &outcome.accepted_tokens, &cur_rows)?;
            }
            next_tok = outcome.bonus_token;
            total_gen += 1 + accepted;
            rounds += 1;
        }
    } else if lanes == 1 && has_mtp && eff_mtp >= 1 {
        mode_label = "mtp_chain_fused";
        let mut next_tok = last_tok;
        let mut cur_depth = 3.min(eff_mtp);
        let mut miss_streak = 0u8;
        let adp: Vec<&[(usize, f32)]> = vec![&[]; 1 + eff_mtp];
        while total_gen < gen_tokens {
            let base_pos = engine.state.mgr.trunk_seq[0].seq_len;
            let (drafts, preds, branch_b_active) = engine.forward_mtp_chain_and_verify_ex(
                0,
                next_tok,
                cur_depth,
                cur_depth == 3,
                &adp[..1 + cur_depth],
            )?;
            let mut acc_toks: Vec<u32> = Vec::with_capacity(drafts.len());
            let mut branch_b_hit = false;
            let bonus = if !drafts.is_empty() && preds[0] == drafts[0] {
                let lim = if branch_b_active { 2.min(drafts.len()) } else { drafts.len() };
                for (di, &dt) in drafts[..lim].iter().enumerate() {
                    if preds[di] == dt {
                        acc_toks.push(dt);
                    } else {
                        break;
                    }
                }
                preds[acc_toks.len()]
            } else if branch_b_active && drafts.len() == 3 && preds[0] == drafts[2] {
                branch_b_hit = true;
                acc_toks.push(drafts[2]);
                preds[3]
            } else {
                preds[0]
            };
            let acc = acc_toks.len();
            if drafts.len() > 1 {
                engine.state.mgr.mtp_seq[0].trim_tail(&mut engine.state.mgr.pool, drafts.len() - 1);
                engine.state.sync_page_tables(0);
            }
            next_tok = bonus;
            total_gen += 1 + acc;
            rounds += 1;
            let do_prime = acc > 0 && total_gen < gen_tokens;
            let cur_rows: Vec<u32> = if do_prime { (0..acc as u32).collect() } else { Vec::new() };
            let prime_toks: &[u32] = if do_prime { &acc_toks } else { &[] };
            engine.commit_and_prime_mtp_async(
                0,
                base_pos,
                acc,
                drafts.len(),
                branch_b_hit,
                prime_toks,
                &cur_rows,
            )?;
            cur_depth = chonkmetal::model::next_solo_mtp_depth(
                cur_depth,
                eff_mtp,
                acc,
                drafts.len(),
                &mut miss_streak,
            );
        }
        engine.wait_pending_async();
    } else {
        mode_label = if lanes == 1 { "ar" } else { "batched" };
        let slots: Vec<u32> = (0..lanes as u32).collect();
        let mut toks = vec![last_tok; lanes];
        let adps: Vec<&[(usize, f32)]> = vec![&[]; lanes];
        for _ in 0..gen_tokens {
            toks = engine.forward_trunk(&toks, &slots, 1, false, &adps)?;
            total_gen += lanes;
            rounds += 1;
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
    let agg_tps = total_gen as f64 / dec_s;
    let al = if rounds > 0 && lanes == 1 {
        total_gen as f64 / rounds as f64
    } else {
        1.0
    };

    println!(
        "=== chonkmetal Bench (mode={}, lanes={}, mtp_cfg={}, prompt={}, gen={}) ===",
        mode_label, lanes, eff_mtp, prompt_tokens, total_gen
    );
    println!("Prefill:       {:.1} ms ({:.1} tok/s)", pf_ms, prompt_tokens as f64 / (pf_ms / 1000.0));
    if lanes > 1 {
        println!(
            "Prefix fork:   {:.3} ms total ({:.3} ms/lane)",
            fork_ms,
            fork_ms / (lanes - 1) as f64
        );
    }
    println!(
        "Decode:        {:.2} agg tok/s ({:.2} tok/s/lane, AL={:.2}, rounds={})",
        agg_tps,
        agg_tps / lanes as f64,
        al,
        rounds
    );
    Ok(())
}

fn cmd_parity(model: PathBuf, prompt: String, max_tokens: usize) -> Result<()> {
    let tok = TekkenTokenizer::from_dir(&model)?;
    let mut engine = ChonkEngine::load(&model, None, 1, 4096)?;
    let prompt_ids = tok.encode_with_specials(&prompt, true);
    let mut cur = 2u32;
    let mut pos = 0usize;
    while pos < prompt_ids.len() {
        let end = (pos + PREFILL_CHUNK).min(prompt_ids.len());
        let chunk = &prompt_ids[pos..end];
        let empty: Vec<&[(usize, f32)]> = vec![&[]; chunk.len()];
        let ids = engine.forward_trunk(chunk, &[0], chunk.len(), false, &empty)?;
        cur = *ids.last().unwrap();
        pos = end;
    }
    let mut out = vec![cur];
    let adp: Vec<&[(usize, f32)]> = vec![&[]; 1];
    while out.len() < max_tokens && !tok.is_eos(cur) {
        cur = engine.forward_trunk(&[cur], &[0], 1, false, &adp)?[0];
        out.push(cur);
    }
    println!(
        "{}",
        serde_json::json!({
            "prompt_ids": prompt_ids,
            "generated_ids": out,
            "text": tok.decode(&out, true),
        })
    );
    Ok(())
}
