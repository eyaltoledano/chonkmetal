//! 8-node branching speculative tree (`SpecTree`), lossless greedy & stochastic
//! verification, and pure-CPU reference implementations for Tree-GDP, Tree-DSA,
//! KV compaction, and unique-expert coalesced MXFP4 MoE.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{ensure, Result};

use crate::model::{
    gdp_householder_step_cpu, sample_from_logits, squared_relu_tanh_clamp, SampleParams,
};
use crate::weights::dequant_mxfp4_block;

pub const MAX_TREE_NODES: usize = 16;
pub const MAX_VERIFY_T: usize = 32;
pub const MAX_SUFFIX_DRAFT: usize = 31;

/// Static tree topology for up to 8 speculative nodes (root = node 0).
#[derive(Debug, Clone)]
pub struct SpecTreeTopology {
    pub num_nodes: usize,
    /// `parent_idx[0] == -1`; for `i > 0`, `0 <= parent_idx[i] < i` (topological order).
    pub parent_idx: [i32; MAX_TREE_NODES],
    /// Distance from root (`depths[0] == 0`).
    pub depths: [u32; MAX_TREE_NODES],
    /// Bitmask of ancestors of node `i` (including `i` itself). Bit `j` set <=> `j` is ancestor of `i`.
    pub anc_mask: [u32; MAX_TREE_NODES],
    /// Direct children list for each node.
    pub children: [Vec<usize>; MAX_TREE_NODES],
}

impl SpecTreeTopology {
    /// Default balanced width-2/3 8-node topology verified in ONE `M=8` trunk pass:
    /// ```text
    ///          0 (root)
    ///        /   \
    ///       1     2      (depth 1: top-2)
    ///      / \     \
    ///     3   4     5    (depth 2: top-2 under 1, top-1 under 2)
    ///    /     \
    ///   6       7        (depth 3: top-1 under 3, top-1 under 4)
    /// ```
    pub fn default_8node() -> Self {
        Self::from_parents(&[-1, 0, 0, 1, 1, 2, 3, 4]).expect("default 8-node topology is valid")
    }

    /// Linear chain topology of length `len` (`1..=8`): `[-1, 0, 1, 2, ...]`.
    pub fn chain(len: usize) -> Result<Self> {
        ensure!((1..=MAX_TREE_NODES).contains(&len), "chain len must be 1..={MAX_TREE_NODES}");
        let mut p = Vec::with_capacity(len);
        p.push(-1);
        for i in 1..len {
            p.push((i - 1) as i32);
        }
        Self::from_parents(&p)
    }

    pub fn from_parents(parents: &[i32]) -> Result<Self> {
        let n = parents.len();
        ensure!((1..=MAX_TREE_NODES).contains(&n), "tree nodes must be 1..={MAX_TREE_NODES}");
        ensure!(parents[0] == -1, "root node 0 must have parent_idx == -1");

        let mut parent_idx = [-1i32; MAX_TREE_NODES];
        let mut depths = [0u32; MAX_TREE_NODES];
        let mut anc_mask = [0u32; MAX_TREE_NODES];
        let mut children: [Vec<usize>; MAX_TREE_NODES] = std::array::from_fn(|_| Vec::new());

        anc_mask[0] = 1u32;
        for i in 1..n {
            let p = parents[i];
            ensure!(
                p >= 0 && (p as usize) < i,
                "parent_idx[{i}]={p} violates topological order"
            );
            let pu = p as usize;
            parent_idx[i] = p;
            depths[i] = depths[pu] + 1;
            anc_mask[i] = anc_mask[pu] | (1u32 << i);
            children[pu].push(i);
        }

        Ok(Self {
            num_nodes: n,
            parent_idx,
            depths,
            anc_mask,
            children,
        })
    }

    /// Exact path from root `0` down to `leaf` (inclusive, strictly increasing node indices).
    pub fn path_to(&self, leaf: usize) -> Vec<usize> {
        let mut rev = Vec::new();
        let mut cur = leaf;
        loop {
            rev.push(cur);
            let p = self.parent_idx[cur];
            if p < 0 {
                break;
            }
            cur = p as usize;
        }
        rev.reverse();
        rev
    }
}

/// Concrete speculative draft tree ready for single-pass `M=num_nodes` verification.
#[derive(Debug, Clone)]
pub struct SpecTree {
    pub topology: SpecTreeTopology,
    pub tokens: [u32; MAX_TREE_NODES],
    /// Draft probability `q(tokens[i])` for lossless stochastic rejection sampling (`draft_probs[0] = 1.0`).
    pub draft_probs: [f32; MAX_TREE_NODES],
}

impl SpecTree {
    pub fn new(topology: SpecTreeTopology, tokens: &[u32], draft_probs: &[f32]) -> Result<Self> {
        ensure!(tokens.len() == topology.num_nodes, "tokens len mismatch");
        ensure!(draft_probs.len() == topology.num_nodes, "draft_probs len mismatch");
        let mut t = [0u32; MAX_TREE_NODES];
        let mut q = [1.0f32; MAX_TREE_NODES];
        t[..topology.num_nodes].copy_from_slice(tokens);
        q[..topology.num_nodes].copy_from_slice(draft_probs);
        Ok(Self {
            topology,
            tokens: t,
            draft_probs: q,
        })
    }

    pub fn num_nodes(&self) -> usize {
        self.topology.num_nodes
    }

    pub fn active_tokens(&self) -> &[u32] {
        &self.tokens[..self.topology.num_nodes]
    }
}

/// Result of lossless verification of a `SpecTree` against target trunk outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeVerifyOutcome {
    /// Strictly increasing node indices from root `0` to `winning_leaf` (len `1..=max_depth+1`).
    pub winning_path: Vec<usize>,
    /// Final accepted node index in `0..num_nodes`.
    pub winning_leaf: usize,
    /// Accepted drafted tokens along `winning_path[1..]` (`0..=max_depth` tokens).
    pub accepted_tokens: Vec<u32>,
    /// Target bonus/resampled token emitted after `winning_leaf`.
    pub bonus_token: u32,
    /// Full sequence emitted by this step (`accepted_tokens` followed by `bonus_token`).
    pub emitted_tokens: Vec<u32>,
}

impl TreeVerifyOutcome {
    /// Keep only the first `keep` accepted tokens, so that committing this outcome leaves nothing
    /// after them in KV or recurrent state. The bonus token no longer follows and is not emitted.
    pub fn truncate_accepted(&mut self, keep: usize) {
        if keep < self.accepted_tokens.len() {
            self.accepted_tokens.truncate(keep);
            self.winning_path.truncate(1 + keep);
            self.winning_leaf = *self.winning_path.last().unwrap_or(&0);
            self.emitted_tokens.truncate(keep);
        }
    }
}

/// Compact cross-session static coding/tool-call n-gram trie (`CKTRIE01`, ~1.5 MB).
///
/// Mined offline from training traces and loaded once into RAM for O(1) zero-neural
/// continuation drafting on recurring tool-call JSON wrappers, imports, and code idioms.
#[derive(Debug, Clone)]
pub struct StaticCodingTrie {
    max_order: usize,
    entries: HashMap<u64, (u32, u8)>,
}

impl StaticCodingTrie {
    #[inline]
    pub fn fnv1a_ctx(order: usize, ctx: &[u32]) -> u64 {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        h ^= (order as u8) as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        for &t in ctx {
            for b in t.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        h
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        ensure!(data.len() >= 16, "CKTRIE01 file truncated (< 16 bytes)");
        ensure!(&data[0..8] == b"CKTRIE01", "invalid CKTRIE01 magic header");
        let num_entries = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let max_order = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        ensure!(
            data.len() >= 16 + num_entries * 16,
            "CKTRIE01 truncated: expected {} bytes, got {}",
            16 + num_entries * 16,
            data.len()
        );
        let mut entries = HashMap::with_capacity(num_entries);
        for i in 0..num_entries {
            let off = 16 + i * 16;
            let hv = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
            let tok = u32::from_le_bytes(data[off + 8..off + 12].try_into().unwrap());
            let prob_q8 = data[off + 13];
            entries.insert(hv, (tok, prob_q8));
        }
        Ok(Self {
            max_order: max_order.clamp(2, 8),
            entries,
        })
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)?;
        Self::from_bytes(&data)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up the highest-order continuation with probability >= `min_prob_q8 / 255`.
    pub fn predict_next(&self, history: &[u32], min_prob_q8: u8) -> Option<u32> {
        let n = history.len();
        for o in (2..=self.max_order).rev() {
            if n < o {
                continue;
            }
            let hv = Self::fnv1a_ctx(o, &history[n - o..n]);
            if let Some(&(tok, pq8)) = self.entries.get(&hv) {
                if pq8 >= min_prob_q8 {
                    return Some(tok);
                }
            }
        }
        None
    }

    /// Roll out up to `max_draft` high-confidence tokens; returns `Some` only if at least `min_len`
    /// tokens match so short hits never displace the 8-node MTP tree!
    pub fn try_draft(
        &self,
        history: &[u32],
        max_draft: usize,
        min_prob_q8: u8,
        min_len: usize,
    ) -> Option<Vec<u32>> {
        if history.len() < 2 || max_draft < min_len {
            return None;
        }
        let keep = history.len().min(self.max_order);
        let mut buf = Vec::with_capacity(keep + max_draft);
        buf.extend_from_slice(&history[history.len() - keep..]);
        let mut out = Vec::with_capacity(max_draft);
        for _ in 0..max_draft {
            if let Some(t) = self.predict_next(&buf, min_prob_q8) {
                out.push(t);
                buf.push(t);
            } else {
                break;
            }
        }
        (out.len() >= min_len).then_some(out)
    }
}

/// Exact bit-identical greedy tree verification (`temperature == 0`).
///
/// Walks from root `0`: at each node `cur`, checks if any child `c` matches `target_argmax[cur]`.
/// Guaranteed 100% mathematically identical to autoregressive greedy decoding.
pub fn verify_tree_greedy(tree: &SpecTree, target_argmax: &[u32]) -> TreeVerifyOutcome {
    let mut winning_path = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut cur = 0usize;

    loop {
        let pred = target_argmax[cur];
        let matched = tree.topology.children[cur]
            .iter()
            .copied()
            .find(|&c| tree.tokens[c] == pred);
        match matched {
            Some(child) => {
                winning_path.push(child);
                accepted_tokens.push(pred);
                cur = child;
            }
            None => {
                let mut emitted = accepted_tokens.clone();
                emitted.push(pred);
                return TreeVerifyOutcome {
                    winning_path,
                    winning_leaf: cur,
                    accepted_tokens,
                    bonus_token: pred,
                    emitted_tokens: emitted,
                };
            }
        }
    }
}

/// Compute normalized target probability distribution matching `SampleParams` (for lossless T > 0 verify).
pub fn target_distribution(logits: &[f32], params: &SampleParams) -> Vec<f32> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    if params.temperature <= 1e-6 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        let mut out = vec![0.0f32; n];
        out[best_i] = 1.0;
        return out;
    }

    let mut max_raw = f32::NEG_INFINITY;
    let mut best_i = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_raw {
            max_raw = v;
            best_i = i;
        }
    }
    if !max_raw.is_finite() {
        let mut out = vec![0.0f32; n];
        out[best_i] = 1.0;
        return out;
    }
    let inv_t = 1.0 / params.temperature;
    let thresh = max_raw - 17.0 * params.temperature;
    let mut pairs: Vec<(usize, f32)> = Vec::with_capacity(256);
    for (i, &v) in logits.iter().enumerate() {
        if v >= thresh {
            pairs.push((i, v * inv_t));
        }
    }
    if params.top_k > 0 && params.top_k < pairs.len() {
        pairs.select_nth_unstable_by(params.top_k, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(params.top_k);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let max_l = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = pairs.into_iter().map(|(i, l)| (i, (l - max_l).exp())).collect();
    if params.min_p > 0.0 {
        let cut = probs[0].1 * params.min_p;
        probs.retain(|&(_, p)| p >= cut);
    }
    let total: f32 = probs.iter().map(|&(_, p)| p).sum();
    let limit = params.top_p.clamp(0.01, 1.0) * total;
    let mut cum = 0.0f32;
    let mut keep = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p;
        if cum >= limit {
            keep = idx + 1;
            break;
        }
    }
    probs.truncate(keep);
    let kept_sum: f32 = probs.iter().map(|&(_, p)| p).sum();
    let inv = if kept_sum > 0.0 && kept_sum.is_finite() {
        1.0 / kept_sum
    } else {
        0.0
    };
    let mut out = vec![0.0f32; n];
    for (idx, p) in probs {
        out[idx] = p * inv;
    }
    out
}

#[inline]
fn next_uniform_f32(rng_state: &mut u64) -> f32 {
    let mut x = (*rng_state).max(1);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32)
}

fn sample_from_probs(probs: &[f32], rng_state: &mut u64) -> u32 {
    let sum: f32 = probs.iter().sum();
    if !(sum > 0.0) || !sum.is_finite() {
        return 0;
    }
    let mut target = next_uniform_f32(rng_state) * sum;
    for (i, &p) in probs.iter().enumerate() {
        target -= p;
        if target <= 0.0 {
            return i as u32;
        }
    }
    (probs.len().saturating_sub(1)) as u32
}

/// Exact lossless stochastic verification over a deterministic candidate branching tree (`T > 0`).
///
/// Because `forward_mtp_tree` builds deterministic top-k candidates (independent of the target RNG
/// draw at each depth), drawing `pred ~ p_target(. | history)` directly from the target distribution
/// and accepting child `c` iff `tree.tokens[c] == pred` is:
/// - **100% mathematically lossless**: the joint distribution of emitted tokens is identical to
///   pure autoregressive target sampling for any `(temperature, top_p, top_k, min_p)`.
/// - **Acceptance-optimal**: achieves the information-theoretic upper bound
///   `P(accept at cur) = sum_{c in children(cur)} p_target(tok[c])` (strictly higher than single-chain
///   verification whenever a secondary branch carries target mass).
pub fn verify_tree_stochastic(
    tree: &SpecTree,
    target_logits: &[&[f32]],
    params: &SampleParams,
    rng_state: &mut u64,
) -> TreeVerifyOutcome {
    if params.is_greedy() {
        let argmax: Vec<u32> = target_logits
            .iter()
            .map(|row| sample_from_logits(row, params, &[], rng_state))
            .collect();
        return verify_tree_greedy(tree, &argmax);
    }

    let mut winning_path = vec![0usize];
    let mut accepted_tokens = Vec::new();
    let mut cur = 0usize;

    loop {
        let pred = sample_from_logits(target_logits[cur], params, &[], rng_state);
        let matched_child = tree.topology.children[cur]
            .iter()
            .copied()
            .find(|&c| tree.tokens[c] == pred);

        if let Some(child) = matched_child {
            winning_path.push(child);
            accepted_tokens.push(pred);
            cur = child;
        } else {
            let mut emitted = accepted_tokens.clone();
            emitted.push(pred);
            return TreeVerifyOutcome {
                winning_path,
                winning_leaf: cur,
                accepted_tokens,
                bonus_token: pred,
                emitted_tokens: emitted,
            };
        }
    }
}

/// Exact lossless stochastic verification for a deterministic linear chain (`[root, d0, d1, ...]`)
/// with `T > 0` (covers `SuffixDrafter`, `Hybrid`, and argmax MTP chains).
pub fn verify_chain_stochastic(
    root_tok: u32,
    drafts: &[u32],
    draft_probs: &[f32],
    target_logits: &[&[f32]],
    params: &SampleParams,
    rng_state: &mut u64,
) -> (usize, u32) {
    let _ = (root_tok, draft_probs);
    let mut accepted = 0usize;
    if params.is_greedy() {
        for (i, &dt) in drafts.iter().enumerate() {
            let pred = sample_from_logits(target_logits[i], params, &[], rng_state);
            if pred == dt {
                accepted += 1;
            } else {
                return (accepted, pred);
            }
        }
        let bonus = sample_from_logits(target_logits[drafts.len()], params, &[], rng_state);
        return (accepted, bonus);
    }

    for (i, &dt) in drafts.iter().enumerate() {
        let pred = sample_from_logits(target_logits[i], params, &[], rng_state);
        if pred == dt {
            accepted += 1;
        } else {
            return (accepted, pred);
        }
    }
    let bonus = sample_from_logits(target_logits[drafts.len()], params, &[], rng_state);
    (accepted, bonus)
}

/// Exact Leviathan et al. (2023) single-step stochastic rejection sampling for a token `draft_tok`
/// that was randomly sampled from `draft_probs` (`draft_tok ~ q`).
/// Returns `(accepted, emitted_token)` with marginal distribution identically equal to `target_probs`.
pub fn verify_leviathan_step(
    target_probs: &[f32],
    draft_probs: &[f32],
    draft_tok: u32,
    rng_state: &mut u64,
) -> (bool, u32) {
    let d = draft_tok as usize;
    let p = target_probs.get(d).copied().unwrap_or(0.0);
    let q = draft_probs.get(d).copied().unwrap_or(1e-8).max(1e-8);
    if next_uniform_f32(rng_state) < (p / q).min(1.0) {
        return (true, draft_tok);
    }
    let residual: Vec<f32> = target_probs
        .iter()
        .zip(draft_probs.iter())
        .map(|(&pt, &qt)| (pt - qt).max(0.0))
        .collect();
    (false, sample_from_probs(&residual, rng_state))
}

// ============================================================================
// Pure-CPU Reference Kernels for Tree-GDP, Tree-DSA, KV Compaction & Coalesced MoE
// ============================================================================

/// Pure-CPU reference for `gdp_recurrent_h3_tree`: walks tree nodes `0..N` in topological order,
/// starting each node from `parent < 0 ? init_state : node_states[parent]`.
#[allow(clippy::too_many_arguments)]
pub fn gdp_tree_step_cpu(
    init_state: &[f32],
    dv: usize,
    dk: usize,
    q_nodes: &[&[f32]],
    k_nodes: &[Vec<&[f32]>],
    v_nodes: &[Vec<&[f32]>],
    g_nodes: &[f32],
    beta_nodes: &[&[f32]],
    parent_idx: &[i32],
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let n = parent_idx.len();
    let mut node_outputs = Vec::with_capacity(n);
    let mut node_states: Vec<Vec<f32>> = Vec::with_capacity(n);

    for i in 0..n {
        let p = parent_idx[i];
        let mut st = if p < 0 {
            init_state.to_vec()
        } else {
            node_states[p as usize].clone()
        };
        let out = gdp_householder_step_cpu(
            &mut st,
            dv,
            dk,
            q_nodes[i],
            &k_nodes[i],
            &v_nodes[i],
            g_nodes[i],
            beta_nodes[i],
        );
        node_outputs.push(out);
        node_states.push(st);
    }
    (node_outputs, node_states)
}

/// Pure-CPU reference for `dsa_paged_attention_tree`: node `i` attends to all prefix tokens
/// `0..prefix_len` PLUS only tree nodes `j` where `(anc_mask[i] >> j) & 1 != 0`.
pub fn dsa_tree_attention_cpu(
    q_nodes: &[&[f32]],
    prefix_k: &[&[f32]],
    prefix_v: &[&[f32]],
    tree_k: &[&[f32]],
    tree_v: &[&[f32]],
    anc_mask: &[u32],
    scale: f32,
) -> Vec<Vec<f32>> {
    let d = q_nodes[0].len();
    let mut outs = Vec::with_capacity(q_nodes.len());

    for (i, q) in q_nodes.iter().enumerate() {
        let mut keys: Vec<&[f32]> = prefix_k.to_vec();
        let mut vals: Vec<&[f32]> = prefix_v.to_vec();
        for j in 0..tree_k.len() {
            if ((anc_mask[i] >> j) & 1) != 0 {
                keys.push(tree_k[j]);
                vals.push(tree_v[j]);
            }
        }
        let mut scores = Vec::with_capacity(keys.len());
        let mut max_s = f32::NEG_INFINITY;
        for k in &keys {
            let s = q.iter().zip(k.iter()).map(|(&a, &b)| a * b).sum::<f32>() * scale;
            max_s = max_s.max(s);
            scores.push(s);
        }
        let mut exps = Vec::with_capacity(scores.len());
        let mut sum_e = 0.0f32;
        for s in scores {
            let e = (s - max_s).exp();
            sum_e += e;
            exps.push(e);
        }
        let mut o = vec![0.0f32; d];
        for (e, v) in exps.iter().zip(vals.iter()) {
            let w = e / sum_e;
            for dim in 0..d {
                o[dim] += w * v[dim];
            }
        }
        outs.push(o);
    }
    outs
}

/// Pure-CPU reference for `dsa_compact_tree_kv`: packs `winning_path` in-place contiguously
/// into `base_pos .. base_pos + winning_path.len()`.
pub fn dsa_compact_tree_kv_cpu<T: Copy>(kv: &mut Vec<T>, base_pos: usize, winning_path: &[usize]) {
    for (k, &node_idx) in winning_path.iter().enumerate() {
        debug_assert!(node_idx >= k, "topological winning path satisfies node_idx >= k");
        kv[base_pos + k] = kv[base_pos + node_idx];
    }
    kv.truncate(base_pos + winning_path.len());
}

/// Compact unique-expert bucket produced by `moe_coalesce_experts`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertBucketCpu {
    pub expert_id: u32,
    pub rows: Vec<usize>,
    pub k_slots: Vec<usize>,
    pub weights: Vec<f32>,
}

/// Pure-CPU reference for `moe_coalesce_experts`: groups duplicate `(row, k_slot)` hits per expert.
pub fn coalesce_experts_cpu(
    topk_ids: &[Vec<u32>],
    topk_weights: &[Vec<f32>],
) -> Vec<ExpertBucketCpu> {
    let mut buckets: Vec<ExpertBucketCpu> = Vec::new();
    for (m, (ids, ws)) in topk_ids.iter().zip(topk_weights.iter()).enumerate() {
        for (k, (&eid, &w)) in ids.iter().zip(ws.iter()).enumerate() {
            if let Some(b) = buckets.iter_mut().find(|b| b.expert_id == eid) {
                b.rows.push(m);
                b.k_slots.push(k);
                b.weights.push(w);
            } else {
                buckets.push(ExpertBucketCpu {
                    expert_id: eid,
                    rows: vec![m],
                    k_slots: vec![k],
                    weights: vec![w],
                });
            }
        }
    }
    buckets
}

/// Pure-CPU reference comparing naive per-(m, k) MXFP4 MoE vs unique-expert coalesced MXFP4 MoE.
/// `w1_words`: `[E][hidden][latent/8]`, `w1_scales`: `[E][hidden][latent/32]`,
/// `w2_words`: `[E][latent][hidden/8]`, `w2_scales`: `[E][latent][hidden/32]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_mxfp4_coalesced_cpu(
    latent_in: &[Vec<f32>],
    w1_words: &[Vec<Vec<u32>>],
    w1_scales: &[Vec<Vec<u8>>],
    w2_words: &[Vec<Vec<u32>>],
    w2_scales: &[Vec<Vec<u8>>],
    topk_ids: &[Vec<u32>],
    topk_weights: &[Vec<f32>],
    clamp_lim: f32,
) -> (Vec<Vec<f32>>, usize) {
    let m_cnt = latent_in.len();
    let latent_dim = latent_in[0].len();
    let hidden_dim = w1_words[0].len();
    let top_k = topk_ids[0].len();
    let buckets = coalesce_experts_cpu(topk_ids, topk_weights);

    let mut expert_hid = vec![vec![vec![0.0f32; hidden_dim]; top_k]; m_cnt];
    let mut expert_out = vec![vec![vec![0.0f32; latent_dim]; top_k]; m_cnt];

    // Stage 1: load each unique expert's W1 ONCE and dot against all matching token rows!
    for b in &buckets {
        let e = b.expert_id as usize;
        for h in 0..hidden_dim {
            let mut row_w = vec![0.0f32; latent_dim];
            for blk in 0..(latent_dim / 32) {
                let words: [u32; 4] = w1_words[e][h][blk * 4..blk * 4 + 4].try_into().unwrap();
                let deq = dequant_mxfp4_block(&words, w1_scales[e][h][blk]);
                row_w[blk * 32..(blk + 1) * 32].copy_from_slice(&deq);
            }
            for (&row, &ks) in b.rows.iter().zip(b.k_slots.iter()) {
                let dot: f32 = row_w.iter().zip(latent_in[row].iter()).map(|(&a, &x)| a * x).sum();
                expert_hid[row][ks][h] = squared_relu_tanh_clamp(dot, clamp_lim);
            }
        }
    }

    // Stage 2: load each unique expert's W2 ONCE and dot against all matching hidden vectors!
    for b in &buckets {
        let e = b.expert_id as usize;
        for n in 0..latent_dim {
            let mut row_w = vec![0.0f32; hidden_dim];
            for blk in 0..(hidden_dim / 32) {
                let words: [u32; 4] = w2_words[e][n][blk * 4..blk * 4 + 4].try_into().unwrap();
                let deq = dequant_mxfp4_block(&words, w2_scales[e][n][blk]);
                row_w[blk * 32..(blk + 1) * 32].copy_from_slice(&deq);
            }
            for ((&row, &ks), &rw) in b.rows.iter().zip(b.k_slots.iter()).zip(b.weights.iter()) {
                let dot: f32 = row_w
                    .iter()
                    .zip(expert_hid[row][ks].iter())
                    .map(|(&a, &x)| a * x)
                    .sum();
                expert_out[row][ks][n] = rw * dot;
            }
        }
    }

    // Stage 3: deterministic sum over k = 0..top_k
    let mut out = vec![vec![0.0f32; latent_dim]; m_cnt];
    for m in 0..m_cnt {
        for k in 0..top_k {
            for n in 0..latent_dim {
                out[m][n] += expert_out[m][k][n];
            }
        }
    }
    (out, buckets.len())
}

#[allow(clippy::too_many_arguments)]
pub fn moe_mxfp4_naive_cpu(
    latent_in: &[Vec<f32>],
    w1_words: &[Vec<Vec<u32>>],
    w1_scales: &[Vec<Vec<u8>>],
    w2_words: &[Vec<Vec<u32>>],
    w2_scales: &[Vec<Vec<u8>>],
    topk_ids: &[Vec<u32>],
    topk_weights: &[Vec<f32>],
    clamp_lim: f32,
) -> Vec<Vec<f32>> {
    let m_cnt = latent_in.len();
    let latent_dim = latent_in[0].len();
    let hidden_dim = w1_words[0].len();
    let mut out = vec![vec![0.0f32; latent_dim]; m_cnt];

    for m in 0..m_cnt {
        for (&eid, &rw) in topk_ids[m].iter().zip(topk_weights[m].iter()) {
            let e = eid as usize;
            let mut hid = vec![0.0f32; hidden_dim];
            for h in 0..hidden_dim {
                let mut dot = 0.0f32;
                for blk in 0..(latent_dim / 32) {
                    let words: [u32; 4] = w1_words[e][h][blk * 4..blk * 4 + 4].try_into().unwrap();
                    let deq = dequant_mxfp4_block(&words, w1_scales[e][h][blk]);
                    for i in 0..32 {
                        dot += deq[i] * latent_in[m][blk * 32 + i];
                    }
                }
                hid[h] = squared_relu_tanh_clamp(dot, clamp_lim);
            }
            for n in 0..latent_dim {
                let mut dot = 0.0f32;
                for blk in 0..(hidden_dim / 32) {
                    let words: [u32; 4] = w2_words[e][n][blk * 4..blk * 4 + 4].try_into().unwrap();
                    let deq = dequant_mxfp4_block(&words, w2_scales[e][n][blk]);
                    for i in 0..32 {
                        dot += deq[i] * hid[blk * 32 + i];
                    }
                }
                out[m][n] += rw * dot;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::pack_mxfp4_nibbles;

    #[test]
    fn tree_gdp_matches_autoregressive_linear_gdp_bit_for_bit() {
        let topo = SpecTreeTopology::default_8node();
        let dv = 2;
        let dk = 4;
        let init_state = vec![0.25, -0.5, 0.75, 0.1, -0.3, 0.4, 0.2, -0.8];

        // Deterministic per-node GDP inputs
        let qs: Vec<[f32; 4]> = (0..8)
            .map(|i| [0.1 * (i + 1) as f32, -0.2, 0.3, 0.05 * i as f32])
            .collect();
        let ks: Vec<[[f32; 4]; 3]> = (0..8)
            .map(|i| {
                [
                    [0.5, 0.5, 0.0, 0.1 * i as f32],
                    [0.0, 0.6, 0.4, -0.1 * i as f32],
                    [0.3, -0.3, 0.5, 0.2],
                ]
            })
            .collect();
        let vs: Vec<[[f32; 2]; 3]> = (0..8)
            .map(|i| {
                [
                    [1.0 + 0.1 * i as f32, -0.5],
                    [0.2, 0.8 + 0.1 * i as f32],
                    [-0.4, 0.3 * i as f32],
                ]
            })
            .collect();
        let gs: Vec<f32> = (0..8).map(|i| 0.85 + 0.01 * i as f32).collect();
        let betas: Vec<[f32; 3]> = (0..8).map(|i| [0.3, 0.5, 0.2 + 0.05 * i as f32]).collect();

        let q_refs: Vec<&[f32]> = qs.iter().map(|a| a.as_slice()).collect();
        let k_refs: Vec<Vec<&[f32]>> = ks
            .iter()
            .map(|r| r.iter().map(|a| a.as_slice()).collect())
            .collect();
        let v_refs: Vec<Vec<&[f32]>> = vs
            .iter()
            .map(|r| r.iter().map(|a| a.as_slice()).collect())
            .collect();
        let b_refs: Vec<&[f32]> = betas.iter().map(|a| a.as_slice()).collect();

        let (tree_outs, tree_states) = gdp_tree_step_cpu(
            &init_state,
            dv,
            dk,
            &q_refs,
            &k_refs,
            &v_refs,
            &gs,
            &b_refs,
            &topo.parent_idx[..topo.num_nodes],
        );

        // Verify EVERY single node 0..8 matches running its exact root-to-node path sequentially!
        for leaf in 0..topo.num_nodes {
            let path = topo.path_to(leaf);
            let mut lin_state = init_state.clone();
            let mut last_out = Vec::new();
            for &node in &path {
                last_out = gdp_householder_step_cpu(
                    &mut lin_state,
                    dv,
                    dk,
                    &qs[node],
                    &k_refs[node],
                    &v_refs[node],
                    gs[node],
                    &betas[node],
                );
            }
            for d in 0..dv {
                assert_eq!(
                    tree_outs[leaf][d].to_bits(),
                    last_out[d].to_bits(),
                    "Tree-GDP output mismatch at leaf {leaf} dim {d}"
                );
            }
            for idx in 0..(dv * dk) {
                assert_eq!(
                    tree_states[leaf][idx].to_bits(),
                    lin_state[idx].to_bits(),
                    "Tree-GDP final state mismatch at leaf {leaf} idx {idx}"
                );
            }
        }
    }

    #[test]
    fn tree_dsa_ancestor_mask_zero_cross_branch_leakage_and_compaction() {
        let topo = SpecTreeTopology::default_8node();
        let pref_k = [[1.0f32, 0.0], [0.0, 1.0]];
        let pref_v = [[10.0f32, 0.0], [0.0, 10.0]];
        let q_nodes = [[1.0f32, 1.0]; 8];
        let mut tree_k = [[0.5f32, 0.5]; 8];
        let mut tree_v = [[1.0f32, 2.0]; 8];
        // Poison branch 2 (nodes 2 and 5) with huge values — branch 1 (nodes 1, 3, 4, 6, 7) MUST NOT see them!
        tree_k[2] = [100.0, 100.0];
        tree_v[2] = [9999.0, -9999.0];
        tree_k[5] = [100.0, 100.0];
        tree_v[5] = [8888.0, -8888.0];

        let q_r: Vec<&[f32]> = q_nodes.iter().map(|x| x.as_slice()).collect();
        let pk_r: Vec<&[f32]> = pref_k.iter().map(|x| x.as_slice()).collect();
        let pv_r: Vec<&[f32]> = pref_v.iter().map(|x| x.as_slice()).collect();
        let tk_r: Vec<&[f32]> = tree_k.iter().map(|x| x.as_slice()).collect();
        let tv_r: Vec<&[f32]> = tree_v.iter().map(|x| x.as_slice()).collect();

        let outs = dsa_tree_attention_cpu(&q_r, &pk_r, &pv_r, &tk_r, &tv_r, &topo.anc_mask, 0.5);
        for &node in &[0usize, 1, 3, 4, 6, 7] {
            assert!(
                outs[node][0].abs() < 20.0 && outs[node][1].abs() < 20.0,
                "branch 1 node {node} leaked poisoned branch 2 KV: {:?}",
                outs[node]
            );
        }
        // Nodes 2 and 5 DO attend to node 2
        assert!(outs[2][0] > 1000.0);
        assert!(outs[5][0] > 1000.0);

        // Verify in-place KV compaction along winning path [0, 1, 4, 7]
        let mut kv: Vec<u32> = vec![100, 101, 200, 201, 202, 203, 204, 205, 206, 207];
        let path = topo.path_to(7);
        assert_eq!(path, vec![0, 1, 4, 7]);
        dsa_compact_tree_kv_cpu(&mut kv, 2, &path);
        assert_eq!(kv, vec![100, 101, 200, 201, 204, 207]);
    }

    #[test]
    fn greedy_and_stochastic_tree_verify_are_lossless() {
        let topo = SpecTreeTopology::default_8node();
        // Tokens: root=10, children of 0: (1->20, 2->30), children of 1: (3->40, 4->50), child of 2: (5->60), leaves: (6->70, 7->80)
        let tree = SpecTree::new(
            topo,
            &[10, 20, 30, 40, 50, 60, 70, 80],
            &[1.0, 0.6, 0.3, 0.5, 0.4, 0.7, 0.8, 0.9],
        )
        .unwrap();

        // Case A: greedy matches branch 0 -> 1 -> 4 -> 7 -> bonus 99
        let target_argmax = [20, 50, 99, 99, 80, 99, 99, 99];
        let res = verify_tree_greedy(&tree, &target_argmax);
        assert_eq!(res.winning_path, vec![0, 1, 4, 7]);
        assert_eq!(res.winning_leaf, 7);
        assert_eq!(res.accepted_tokens, vec![20, 50, 80]);
        assert_eq!(res.bonus_token, 99);
        assert_eq!(res.emitted_tokens, vec![20, 50, 80, 99]);

        // Case B: greedy takes secondary branch 0 -> 2 -> 5 -> bonus 123
        let target_argmax_b = [30, 99, 60, 99, 99, 123, 99, 99];
        let res_b = verify_tree_greedy(&tree, &target_argmax_b);
        assert_eq!(res_b.winning_path, vec![0, 2, 5]);
        assert_eq!(res_b.emitted_tokens, vec![30, 60, 123]);

        // Case C: greedy mismatches immediately at root -> emits only bonus 777
        let target_argmax_c = [777, 0, 0, 0, 0, 0, 0, 0];
        let res_c = verify_tree_greedy(&tree, &target_argmax_c);
        assert_eq!(res_c.winning_path, vec![0]);
        assert_eq!(res_c.emitted_tokens, vec![777]);

        // Truncation ends the path at the last kept node; keeping everything changes nothing.
        let mut cut = res.clone();
        cut.truncate_accepted(3);
        assert_eq!(cut, res);
        cut.truncate_accepted(1);
        assert_eq!((cut.winning_path.as_slice(), cut.winning_leaf), (&[0, 1][..], 1));
        assert_eq!((cut.accepted_tokens, cut.emitted_tokens), (vec![20], vec![20]));
        let mut none = res.clone();
        none.truncate_accepted(0);
        assert_eq!((none.winning_path, none.winning_leaf), (vec![0], 0));
        assert!(none.accepted_tokens.is_empty());
        assert!(none.emitted_tokens.is_empty());

        // Case D: Stochastic tree verification preserves exact target distribution AND achieves optimal 0.80 acceptance!
        // 4-token vocab: target logits give known probabilities p = [0.1, 0.5, 0.3, 0.1]
        let chain_topo = SpecTreeTopology::from_parents(&[-1, 0, 0]).unwrap();
        let stoch_tree = SpecTree::new(chain_topo, &[0, 1, 2], &[1.0, 0.7, 0.2]).unwrap();
        let target_p = [0.1f32, 0.5, 0.3, 0.1];
        let child1_p = [0.2f32, 0.2, 0.4, 0.2];
        let logits_root: Vec<f32> = target_p.iter().map(|&p| p.ln()).collect();
        let logits_c1: Vec<f32> = child1_p.iter().map(|&p| p.ln()).collect();
        let logits_c2 = vec![0.0f32; 4];
        let rows: Vec<&[f32]> = vec![&logits_root, &logits_c1, &logits_c2];
        let params = SampleParams {
            temperature: 1.0,
            ..Default::default()
        };
        let mut counts = [0usize; 4];
        let mut c1_next_counts = [0usize; 4];
        let mut accepted_sum = 0usize;
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let trials = 20_000usize;
        for _ in 0..trials {
            let out = verify_tree_stochastic(&stoch_tree, &rows, &params, &mut rng);
            let first_tok = out.emitted_tokens[0] as usize;
            counts[first_tok] += 1;
            accepted_sum += out.accepted_tokens.len();
            if first_tok == 1 {
                assert_eq!(out.emitted_tokens.len(), 2);
                c1_next_counts[out.emitted_tokens[1] as usize] += 1;
            }
        }
        for tok in 0..4 {
            let empirical = counts[tok] as f32 / trials as f32;
            assert!(
                (empirical - target_p[tok]).abs() < 0.015,
                "stochastic tree verify violated target prob for tok {tok}: emp={empirical} expected={}",
                target_p[tok]
            );
        }
        let c1_total = c1_next_counts.iter().sum::<usize>() as f32;
        for tok in 0..4 {
            let emp2 = c1_next_counts[tok] as f32 / c1_total;
            assert!(
                (emp2 - child1_p[tok]).abs() < 0.02,
                "depth-2 conditional prob violated for tok {tok}: emp={emp2} expected={}",
                child1_p[tok]
            );
        }
        let accept_rate = accepted_sum as f32 / trials as f32;
        assert!(
            (accept_rate - 0.80).abs() < 0.015,
            "tree depth-1 acceptance rate should match p(1)+p(2)=0.80, got {accept_rate}"
        );

        // Case E: Leviathan stochastic-drafter step preserves exact target distribution when draft ~ q
        let draft_q = [0.05f32, 0.70, 0.20, 0.05];
        let mut lev_counts = [0usize; 4];
        for _ in 0..trials {
            let draft_tok = sample_from_probs(&draft_q, &mut rng);
            let (_acc, emitted) = verify_leviathan_step(&target_p, &draft_q, draft_tok, &mut rng);
            lev_counts[emitted as usize] += 1;
        }
        for tok in 0..4 {
            let emp = lev_counts[tok] as f32 / trials as f32;
            assert!(
                (emp - target_p[tok]).abs() < 0.015,
                "Leviathan step violated target prob for tok {tok}: emp={emp} expected={}",
                target_p[tok]
            );
        }
    }

    #[test]
    fn expert_coalesced_mxfp4_moe_matches_naive_within_1e5() {
        let num_experts = 6;
        let latent_dim = 32;
        let hidden_dim = 64;
        let m_cnt = 8;

        // Build deterministic MXFP4 W1 [6, 64, 4] and W2 [6, 32, 8]
        let mut w1_words = vec![vec![vec![0u32; latent_dim / 8]; hidden_dim]; num_experts];
        let mut w1_scales = vec![vec![vec![127u8; latent_dim / 32]; hidden_dim]; num_experts];
        let mut w2_words = vec![vec![vec![0u32; hidden_dim / 8]; latent_dim]; num_experts];
        let mut w2_scales = vec![vec![vec![126u8; hidden_dim / 32]; latent_dim]; num_experts];

        for e in 0..num_experts {
            for h in 0..hidden_dim {
                let mut codes = [0u8; 32];
                for i in 0..32 {
                    codes[i] = ((e * 7 + h * 3 + i) % 16) as u8;
                }
                w1_words[e][h] = pack_mxfp4_nibbles(&codes).to_vec();
                w1_scales[e][h][0] = 125 + ((e + h) % 4) as u8;
            }
            for n in 0..latent_dim {
                let mut row_w = Vec::new();
                for blk in 0..(hidden_dim / 32) {
                    let mut codes = [0u8; 32];
                    for i in 0..32 {
                        codes[i] = ((e * 5 + n * 11 + blk * 3 + i) % 16) as u8;
                    }
                    row_w.extend_from_slice(&pack_mxfp4_nibbles(&codes));
                    w2_scales[e][n][blk] = 124 + ((e + n + blk) % 3) as u8;
                }
                w2_words[e][n] = row_w;
            }
        }

        let latent_in: Vec<Vec<f32>> = (0..m_cnt)
            .map(|m| (0..latent_dim).map(|i| ((m + i) as f32 - 16.0) * 0.04).collect())
            .collect();
        // Heavy expert overlap across the 8 tree/batch rows -> tests coalescing!
        let topk_ids = vec![
            vec![0, 1, 2],
            vec![0, 1, 3],
            vec![0, 2, 3],
            vec![1, 2, 4],
            vec![0, 1, 2],
            vec![0, 2, 5],
            vec![1, 3, 4],
            vec![0, 1, 5],
        ];
        let topk_weights = vec![vec![1.2, 1.0, 0.96]; m_cnt];

        let (coalesced, unique_cnt) = moe_mxfp4_coalesced_cpu(
            &latent_in,
            &w1_words,
            &w1_scales,
            &w2_words,
            &w2_scales,
            &topk_ids,
            &topk_weights,
            16.0,
        );
        let naive = moe_mxfp4_naive_cpu(
            &latent_in,
            &w1_words,
            &w1_scales,
            &w2_words,
            &w2_scales,
            &topk_ids,
            &topk_weights,
            16.0,
        );
        // 8 rows * 3 experts = 24 expert calls coalesced into only 6 unique experts (4x reduction)!
        assert_eq!(unique_cnt, 6);
        for m in 0..m_cnt {
            for n in 0..latent_dim {
                assert!(
                    (coalesced[m][n] - naive[m][n]).abs() < 1e-5,
                    "coalesced vs naive MoE mismatch at [{m}][{n}]: {} vs {}",
                    coalesced[m][n],
                    naive[m][n]
                );
            }
        }
    }

    #[test]
    fn static_coding_trie_cktrie01_binary_roundtrip_and_rollout() {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"CKTRIE01");
        raw.extend_from_slice(&3u32.to_le_bytes()); // 3 entries
        raw.extend_from_slice(&5u32.to_le_bytes()); // max_order=5
        // Chain: [10, 20] -> 30 -> 40 -> 50
        let pairs: &[(usize, &[u32], u32, u8)] = &[
            (2, &[10, 20], 30, 220),
            (3, &[10, 20, 30], 40, 210),
            (4, &[10, 20, 30, 40], 50, 200),
        ];
        for &(order, ctx, next_tok, pq8) in pairs {
            raw.extend_from_slice(&StaticCodingTrie::fnv1a_ctx(order, ctx).to_le_bytes());
            raw.extend_from_slice(&next_tok.to_le_bytes());
            raw.push(order as u8);
            raw.push(pq8);
            raw.extend_from_slice(&0u16.to_le_bytes());
        }

        let trie = StaticCodingTrie::from_bytes(&raw).unwrap();
        assert_eq!(trie.len(), 3);
        let draft = trie.try_draft(&[99, 10, 20], 8, 140, 3).unwrap();
        assert_eq!(draft, vec![30, 40, 50]);
        assert!(trie.try_draft(&[99, 10, 20], 8, 140, 4).is_none());
        assert!(trie.try_draft(&[99, 10, 20], 8, 250, 1).is_none());
    }
}
