//! Model-agnostic CPU lossless suffix-match drafter and greedy cross-request isolation.
//!
//! Uses a Fibonacci golden-ratio hashed 4-gram ring buffer to propose exact verbatim
//! continuations in microseconds with zero GPU cost, respecting isolated segment
//! boundaries (`draft_hints`, per-request records) and disabling cross-request lookups
//! for greedy decoding (`stochastic = false`) in both single-lane and batched decode.

use std::collections::HashMap;

const GOLDEN_HASH: u64 = 0x9E37_79B9_7F4A_7C15;

/// Inline 8-slot ring buffer of 4-gram end positions (zero per-bucket heap allocation).
#[derive(Clone, Copy, Default)]
struct PosRing {
    slots: [u32; 8],
    len: u8,
    head: u8,
}

impl PosRing {
    #[inline]
    fn push(&mut self, pos: u32) {
        self.slots[self.head as usize] = pos;
        self.head = (self.head + 1) & 7;
        if self.len < 8 {
            self.len += 1;
        }
    }
}

/// Zero-cost CPU Suffix-Match Drafter (Fibonacci Golden-Ratio hashed 4-gram multi-candidate
/// longest-suffix index). Stores up to 8 occurrences per 4-gram and scores candidates by
/// longest exact suffix match (up to 32 tokens back), proposing 4-15 verbatim continuation
/// tokens in <2 us with 0.0 ms GPU draft cost.
pub struct SuffixDrafter {
    tokens: Vec<u32>,
    // Start offsets of independent records after the first one. Empty for a single stream.
    boundaries: Vec<usize>,
    index: HashMap<u64, PosRing>,
}

/// Unrelated prior requests change speculative batch shapes and can flip near-tied
/// greedy logits. Ignore cross-request suffix candidates for greedy decoding while
/// keeping per-request local copies and local draft hints active.
#[inline]
pub fn shared_draft_tail<'a>(suffix: &'a SuffixDrafter, stochastic: bool) -> Option<&'a [u32]> {
    if stochastic {
        suffix.tail5()
    } else {
        None
    }
}

/// Batched counterpart of [`shared_draft_tail`]: resolves cross-request draft tails per
/// active lane so greedy lanes in a mixed batch never consult cross-request history while
/// stochastic peer lanes still can.
pub fn batch_shared_draft_tails<'a>(
    lanes: &[(&'a SuffixDrafter, bool)],
) -> Vec<Option<&'a [u32]>> {
    lanes
        .iter()
        .map(|(suffix, stochastic)| shared_draft_tail(suffix, *stochastic))
        .collect()
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixDrafter {
    pub fn new() -> Self {
        Self {
            tokens: Vec::with_capacity(4096),
            boundaries: Vec::new(),
            index: HashMap::with_capacity(4096),
        }
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.boundaries.clear();
        self.index.clear();
    }

    #[inline]
    fn hash4(t: &[u32]) -> u64 {
        let mut h = (t[0] as u64).wrapping_mul(GOLDEN_HASH);
        h = (h ^ (t[1] as u64)).wrapping_mul(GOLDEN_HASH);
        h = (h ^ (t[2] as u64)).wrapping_mul(GOLDEN_HASH);
        (h ^ (t[3] as u64)).wrapping_mul(GOLDEN_HASH)
    }

    pub fn push_tokens(&mut self, toks: &[u32]) {
        for &tok in toks {
            self.tokens.push(tok);
            let n = self.tokens.len();
            if n >= 4 {
                let h = Self::hash4(&self.tokens[n - 4..n]);
                self.index.entry(h).or_default().push(n as u32);
            }
        }
    }

    /// Append an isolated token segment (e.g. a `draft_hint` file or the active prompt).
    /// Boundaries prevent backward n-gram matches or forward continuations from crossing segments.
    pub fn push_segment(&mut self, toks: &[u32]) {
        if toks.is_empty() {
            return;
        }
        if !self.tokens.is_empty() {
            self.boundaries.push(self.tokens.len());
        }
        self.push_tokens(toks);
    }

    #[inline]
    fn segment_bounds(&self, pos: usize) -> (usize, usize) {
        let next = self.boundaries.partition_point(|&offset| offset < pos);
        let start = if next == 0 { 0 } else { self.boundaries[next - 1] };
        let end = self.boundaries.get(next).copied().unwrap_or(self.tokens.len());
        (start, end)
    }

    /// Append one complete prompt or answer. Neither the match nor its suggested
    /// continuation may extend into another request.
    pub fn push_record(&mut self, tokens: &[u32], limit: usize) {
        if tokens.is_empty() {
            return;
        }
        if !self.tokens.is_empty() {
            self.boundaries.push(self.tokens.len());
        }
        self.push_tokens_bounded(tokens, limit);
    }

    /// Trim in chunks to amortize index rebuilds across requests.
    pub fn push_tokens_bounded(&mut self, toks: &[u32], max_tokens: usize) {
        if toks.len() >= max_tokens {
            self.reset();
            self.push_tokens(&toks[toks.len() - max_tokens..]);
            return;
        }
        if self.tokens.len() > max_tokens - toks.len() {
            let keep = (max_tokens / 2).min(max_tokens - toks.len());
            let start = self.tokens.len().saturating_sub(keep);
            let tail: Vec<u32> = self.tokens[start..].to_vec();
            self.boundaries.retain_mut(|offset| {
                *offset = offset.saturating_sub(start);
                *offset > 0
            });
            self.tokens.clear();
            self.index.clear();
            self.push_tokens(&tail);
        }
        self.push_tokens(toks);
    }

    /// Returns up to the last 32 tokens of this stream for longest-suffix cross-request matching.
    #[inline]
    pub fn tail5(&self) -> Option<&[u32]> {
        let n = self.tokens.len();
        let last_start = self.boundaries.last().copied().unwrap_or(0);
        let cur_len = n.saturating_sub(last_start);
        if cur_len >= 4 {
            let k = cur_len.min(32);
            Some(&self.tokens[n - k..n])
        } else {
            None
        }
    }

    /// Searches prior history for an occurrence whose backward suffix matches at least
    /// `min_ngram` tokens and whose continuation agrees with `min_agree` leading tokens
    /// of `draft_spine`, yielding `>= min_copy` tokens up to `max_draft`.
    pub fn match_long_ngram_verified_for_tail(
        &self,
        tail: &[u32],
        draft_spine: &[u32],
        min_ngram: usize,
        min_agree: usize,
        min_copy: usize,
        max_draft: usize,
    ) -> Option<Vec<u32>> {
        let tl = tail.len();
        if tl < min_ngram.max(4) || self.tokens.len() < min_ngram + min_copy || max_draft < min_copy {
            return None;
        }
        if draft_spine.len() < min_agree {
            return None;
        }
        let h = Self::hash4(&tail[tl - 4..tl]);
        let ring = self.index.get(&h)?;
        let mut best_pos = 0usize;
        let mut best_back = 0usize;
        let mut best_agree = 0usize;
        let mut best_avail = 0usize;
        let n = self.tokens.len();
        for &p_u32 in &ring.slots[..ring.len as usize] {
            let pos = p_u32 as usize;
            if pos < min_ngram || pos >= n {
                continue;
            }
            let next = self.boundaries.partition_point(|&offset| offset < pos);
            let end = self.boundaries.get(next).copied().unwrap_or(n);
            let avail = (end - pos).min(max_draft);
            if avail < min_copy {
                continue;
            }
            let start = if next == 0 { 0 } else { self.boundaries[next - 1] };
            let max_cmp = tl.min(pos - start).min(32);
            let mut back = 0usize;
            while back < max_cmp && self.tokens[pos - 1 - back] == tail[tl - 1 - back] {
                back += 1;
            }
            if back < min_ngram {
                continue;
            }
            let mut agree = 0usize;
            let max_ag = draft_spine.len().min(avail);
            while agree < max_ag && self.tokens[pos + agree] == draft_spine[agree] {
                agree += 1;
            }
            if agree < min_agree {
                continue;
            }
            let better = back > best_back
                || (back == best_back
                    && (agree > best_agree
                        || (agree == best_agree && (avail > best_avail || (avail == best_avail && pos > best_pos)))));
            if better {
                best_back = back;
                best_agree = agree;
                best_avail = avail;
                best_pos = pos;
            }
        }
        if best_avail >= min_copy {
            Some(self.tokens[best_pos..best_pos + best_avail].to_vec())
        } else {
            None
        }
    }

    pub fn try_escalate_with_draft(&self, draft_spine: &[u32], max_draft: usize) -> Option<Vec<u32>> {
        self.try_escalate_with_draft_min(draft_spine, 9, 3, max_draft)
    }

    pub fn try_escalate_with_draft_min(
        &self,
        draft_spine: &[u32],
        min_copy: usize,
        min_agree_4gram: usize,
        max_draft: usize,
    ) -> Option<Vec<u32>> {
        let n = self.tokens.len();
        let last_start = self.boundaries.last().copied().unwrap_or(0);
        let cur_len = n.saturating_sub(last_start);
        if cur_len < 4 || n < 8 + min_copy || max_draft < min_copy || draft_spine.is_empty() {
            return None;
        }
        let tail_len = cur_len.min(32);
        let tail = &self.tokens[n - tail_len..n];
        self.match_long_ngram_verified_self(tail, draft_spine, 6, 1, min_copy, max_draft)
            .or_else(|| {
                self.match_long_ngram_verified_self(
                    tail,
                    draft_spine,
                    4,
                    min_agree_4gram,
                    min_copy,
                    max_draft,
                )
            })
    }

    fn match_long_ngram_verified_self(
        &self,
        tail: &[u32],
        draft_spine: &[u32],
        min_ngram: usize,
        min_agree: usize,
        min_copy: usize,
        max_draft: usize,
    ) -> Option<Vec<u32>> {
        let tl = tail.len();
        let n = self.tokens.len();
        if tl < min_ngram.max(4) || n < min_ngram + min_copy || draft_spine.len() < min_agree {
            return None;
        }
        let h = Self::hash4(&tail[tl - 4..tl]);
        let ring = self.index.get(&h)?;
        let mut best_pos = 0usize;
        let mut best_back = 0usize;
        let mut best_agree = 0usize;
        let mut best_avail = 0usize;
        for &p_u32 in &ring.slots[..ring.len as usize] {
            let pos = p_u32 as usize;
            let (seg_start, seg_end) = self.segment_bounds(pos);
            if pos < seg_start + min_ngram || pos + min_copy > seg_end {
                continue;
            }
            let avail = (seg_end - pos).min(max_draft);
            let max_cmp = tl.min(pos - seg_start).min(n - pos).min(32);
            let mut back = 0usize;
            while back < max_cmp && self.tokens[pos - 1 - back] == tail[tl - 1 - back] {
                back += 1;
            }
            if back < min_ngram {
                continue;
            }
            let mut agree = 0usize;
            let max_ag = draft_spine.len().min(avail);
            while agree < max_ag && self.tokens[pos + agree] == draft_spine[agree] {
                agree += 1;
            }
            if agree < min_agree {
                continue;
            }
            let better = back > best_back
                || (back == best_back
                    && (agree > best_agree
                        || (agree == best_agree && (avail > best_avail || (avail == best_avail && pos > best_pos)))));
            if better {
                best_back = back;
                best_agree = agree;
                best_avail = avail;
                best_pos = pos;
            }
        }
        if best_avail >= min_copy {
            Some(self.tokens[best_pos..best_pos + best_avail].to_vec())
        } else {
            None
        }
    }

    pub fn try_draft_gated(&self, max_draft: usize, min_ngram: usize, min_copy: usize) -> Option<Vec<u32>> {
        let n = self.tokens.len();
        let last_start = self.boundaries.last().copied().unwrap_or(0);
        let cur_len = n.saturating_sub(last_start);
        if cur_len < min_ngram.max(4) || n < min_ngram + min_copy || max_draft < min_copy {
            return None;
        }
        let h = Self::hash4(&self.tokens[n - 4..n]);
        let ring = self.index.get(&h)?;
        let mut best_pos = 0usize;
        let mut best_end = 0usize;
        let mut best_match = 0usize;
        for &p_u32 in &ring.slots[..ring.len as usize] {
            let pos = p_u32 as usize;
            let (seg_start, seg_end) = self.segment_bounds(pos);
            if pos < seg_start + min_ngram || pos + min_copy > seg_end {
                continue;
            }
            let max_cmp = cur_len.min(pos - seg_start).min(n - pos).min(32);
            let mut mlen = 0usize;
            while mlen < max_cmp && self.tokens[pos - 1 - mlen] == self.tokens[n - 1 - mlen] {
                mlen += 1;
            }
            if mlen >= min_ngram && (mlen > best_match || (mlen == best_match && pos > best_pos)) {
                best_match = mlen;
                best_pos = pos;
                best_end = seg_end;
            }
        }
        if best_match < min_ngram {
            return None;
        }
        let avail = (best_end - best_pos).min(max_draft);
        if avail < min_copy {
            return None;
        }
        Some(self.tokens[best_pos..best_pos + avail].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_isolation_holds_for_single_and_batched_decode() {
        let mut repo_history = SuffixDrafter::new();
        repo_history.push_record(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 128);

        let mut greedy_slot = SuffixDrafter::new();
        greedy_slot.push_segment(&[500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511]);
        greedy_slot.push_segment(&[1, 2, 3, 4, 5, 6]);

        let mut stochastic_slot = SuffixDrafter::new();
        stochastic_slot.push_segment(&[1, 2, 3, 4, 5, 6]);

        // Single-lane greedy ignores cross-request history even when repo_history has an exact match.
        assert!(shared_draft_tail(&greedy_slot, false).is_none());
        let stoch_tail = shared_draft_tail(&stochastic_slot, true).expect("stochastic tail");
        assert_eq!(
            repo_history.match_long_ngram_verified_for_tail(stoch_tail, &[], 6, 0, 4, 15),
            Some(vec![7, 8, 9, 10, 11, 12])
        );

        // Local draft hints still work for greedy slots.
        let mut greedy_with_local = SuffixDrafter::new();
        greedy_with_local.push_segment(&[100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111]);
        greedy_with_local.push_segment(&[100, 101, 102, 103, 104, 105]);
        assert!(shared_draft_tail(&greedy_with_local, false).is_none());
        assert_eq!(
            greedy_with_local.try_draft_gated(15, 6, 6),
            Some(vec![106, 107, 108, 109, 110, 111])
        );

        // Batched mixed decode: greedy lanes stay isolated while stochastic peer lanes use shared history.
        let tails = batch_shared_draft_tails(&[
            (&greedy_slot, false),
            (&stochastic_slot, true),
            (&greedy_with_local, false),
        ]);
        assert!(tails[0].is_none());
        assert_eq!(tails[1], stochastic_slot.tail5());
        assert!(tails[2].is_none());
    }

    #[test]
    fn shared_drafts_stop_at_request_boundaries_even_after_eviction() {
        let mut history = SuffixDrafter::new();
        let lookup = |h: &SuffixDrafter, tail: &[u32]| {
            h.match_long_ngram_verified_for_tail(tail, &[], 4, 0, 2, 15)
        };
        history.push_record(&[1, 2, 3, 4, 5, 6], 20);
        history.push_record(&[7, 8, 9, 10, 11, 12], 20);
        assert_eq!(lookup(&history, &[1, 2, 3, 4]), Some(vec![5, 6]));
        assert_eq!(lookup(&history, &[3, 4, 5, 6]), None);
        assert_eq!(lookup(&history, &[5, 6, 7, 8]), None);
        history.push_record(&[13; 9], 20);
        assert_eq!(lookup(&history, &[5, 6, 7, 8]), None);
        assert_eq!(lookup(&history, &[7, 8, 9, 10]), Some(vec![11, 12]));
        assert_eq!(lookup(&history, &[9, 10, 11, 12]), None);
        history.push_record(&[99; 30], 20);
        assert!(history.boundaries.is_empty());
    }

    #[test]
    fn bounded_suffix_retains_only_the_indexed_tail() {
        let mut history = SuffixDrafter::new();
        history.push_tokens_bounded(&[9, 9, 9, 9], 8);
        history.push_tokens_bounded(&(0..12).collect::<Vec<_>>(), 8);
        assert_eq!(history.tokens, [4, 5, 6, 7, 8, 9, 10, 11]);
        assert_eq!(history.index.len(), 5);
        history.push_tokens_bounded(&[12, 13, 14, 15, 16, 17], 8);
        assert_eq!(history.tokens, [10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(
            history.match_long_ngram_verified_for_tail(&[10, 11, 12, 13], &[], 4, 0, 4, 4),
            Some(vec![14, 15, 16, 17])
        );
        history.push_tokens_bounded(&[42], 0);
        assert!(history.tokens.is_empty() && history.index.is_empty());
    }

    #[test]
    fn draft_hint_segment_matches_verbatim_continuation_without_bleeding_across_boundaries() {
        let mut suf = SuffixDrafter::new();
        let file_a: Vec<u32> = (100..118).collect();
        let file_b: Vec<u32> = (200..216).collect();
        suf.push_segment(&file_a);
        suf.push_segment(&file_b);
        suf.push_segment(&[901, 902, 903, 904, 100, 101, 102, 103, 104, 105]);

        let got = suf.try_draft_gated(15, 6, 6).expect("expected hint suffix hit");
        assert_eq!(got, (106..118).collect::<Vec<u32>>());
        assert!(!got.contains(&200));

        let esc = suf
            .try_escalate_with_draft_min(&[106, 107, 999], 5, 2, 15)
            .expect("expected hybrid hint escalation");
        assert_eq!(esc, (106..118).collect::<Vec<u32>>());

        let mut suf2 = SuffixDrafter::new();
        suf2.push_segment(&[10, 11, 12, 13, 14, 15]);
        suf2.push_segment(&[20, 21, 22, 23, 24, 25, 26, 27, 28, 29]);
        suf2.push_segment(&[90, 91, 13, 14, 15, 20, 21, 22]);
        assert!(suf2.try_draft_gated(10, 6, 4).is_none());
    }
}
