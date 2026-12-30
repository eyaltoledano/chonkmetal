//! When the server closes `[THINK]` on the model's behalf.
//!
//! Three pure pieces, none of which touch the GPU:
//! - [`ThinkPhase`]: the lifecycle of one reasoning block, with illegal transitions rejected.
//! - [`RepeatDetector`]: opt-in detector that reports the third sighting of a 10-token sequence.
//! - [`emit_accepted`]: walks a verified speculative batch and stops at the token that closes
//!   `[THINK]`, so nothing after it is emitted or kept in KV and recurrent state.

use std::collections::HashMap;

/// Length, in token ids, of the sequence that has to recur.
pub const REPEAT_GRAM_TOKENS: usize = 10;
/// Sightings (the first one included) that close `[THINK]`. Two was measured and cost answers.
pub const REPEAT_SIGHTINGS: u8 = 3;
/// Sequences shorter than this once trimmed are layout (indentation, blank lines), not reasoning.
pub const REPEAT_MIN_CHARS: usize = 12;
/// Distinct sequences remembered per lane: one per token of the longest supported reasoning
/// block. Beyond it, new sequences are not remembered; ones already known still count.
pub const REPEAT_MAX_TRACKED: usize = 1 << 17;

/// Which limit asked for `[/THINK]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseReason {
    /// The request's explicit reasoning token budget ran out.
    Budget,
    /// The reasoning repeated itself ([`RepeatDetector`]).
    Repeat,
}

/// Lifecycle of the reasoning block in one response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkPhase {
    /// No `[THINK]` seen yet.
    NotStarted,
    /// Inside `[THINK]`.
    Open,
    /// Still inside `[THINK]`; the scheduler must feed `[/THINK]` next.
    CloseRequested(CloseReason),
    /// Reasoning is over. A response never reopens it.
    Closed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkEvent {
    /// The model emitted `[THINK]`.
    Start,
    /// A limit was reached.
    Limit(CloseReason),
    /// `[/THINK]` was fed (by the model or the scheduler), or a tool call began.
    End,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IllegalThinkTransition {
    pub from: ThinkPhase,
    pub event: ThinkEvent,
}

impl ThinkPhase {
    /// The only place phases change. An illegal event is an error and leaves `self` as it was.
    pub fn next(self, event: ThinkEvent) -> Result<ThinkPhase, IllegalThinkTransition> {
        match (self, event) {
            (ThinkPhase::NotStarted, ThinkEvent::Start) => Ok(ThinkPhase::Open),
            (ThinkPhase::Open, ThinkEvent::Limit(why)) => Ok(ThinkPhase::CloseRequested(why)),
            (
                ThinkPhase::NotStarted | ThinkPhase::Open | ThinkPhase::CloseRequested(_),
                ThinkEvent::End,
            ) => Ok(ThinkPhase::Closed),
            (from, event) => Err(IllegalThinkTransition { from, event }),
        }
    }

    pub fn is_in_think(self) -> bool {
        matches!(self, ThinkPhase::Open | ThinkPhase::CloseRequested(_))
    }

    pub fn close_reason(self) -> Option<CloseReason> {
        match self {
            ThinkPhase::CloseRequested(why) => Some(why),
            _ => None,
        }
    }
}

/// One window of [`REPEAT_GRAM_TOKENS`] consecutive token ids.
pub type Gram = [u32; REPEAT_GRAM_TOKENS];

/// Reports the third sighting of any run of [`REPEAT_GRAM_TOKENS`] token ids.
///
/// The map is keyed by the token ids themselves, so two sequences that share a hash are still
/// compared id by id: a collision costs a probe and can never count as a repeat. Each token does
/// one map update. Sightings may overlap, so a tight loop fires as soon as it is one.
#[derive(Debug, Default)]
pub struct RepeatDetector {
    window: Gram,
    filled: usize,
    sightings: HashMap<Gram, u8>,
}

impl RepeatDetector {
    /// Record one reasoning token. `is_text` says whether a sequence is more than layout; it is
    /// asked only once a sequence has been seen often enough to fire.
    pub fn observe(&mut self, token: u32, is_text: impl FnOnce(&Gram) -> bool) -> bool {
        self.window.rotate_left(1);
        self.window[REPEAT_GRAM_TOKENS - 1] = token;
        self.filled = (self.filled + 1).min(REPEAT_GRAM_TOKENS);
        if self.filled < REPEAT_GRAM_TOKENS {
            return false;
        }
        let seen = if let Some(n) = self.sightings.get_mut(&self.window) {
            *n = n.saturating_add(1);
            *n
        } else {
            if self.sightings.len() < REPEAT_MAX_TRACKED {
                self.sightings.insert(self.window, 1);
            }
            1
        };
        seen >= REPEAT_SIGHTINGS && is_text(&self.window)
    }
}

/// What the lane reported after taking one token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Emitted {
    /// The request is finished (end of text, stop string or `max_tokens`).
    pub done: bool,
    /// This token closed `[THINK]`; `[/THINK]` must follow it directly.
    pub close: bool,
}

/// Emit the accepted tokens of one speculative batch in order.
///
/// Returns `(keep, done)`. `keep` is how many leading tokens the caller may commit: everything up
/// to and including a token that closed `[THINK]`, otherwise the whole batch.
pub fn emit_accepted(accepted: &[u32], mut emit: impl FnMut(u32) -> Emitted) -> (usize, bool) {
    for (i, &token) in accepted.iter().enumerate() {
        let out = emit(token);
        if out.close {
            return (i + 1, out.done);
        }
        if out.done {
            return (accepted.len(), true);
        }
    }
    (accepted.len(), false)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ANY: fn(&Gram) -> bool = |_| true;

    /// 1-based position at which the detector fires, like the budget that would cut there.
    fn fire(tokens: impl IntoIterator<Item = u32>) -> Option<usize> {
        let mut det = RepeatDetector::default();
        tokens.into_iter().position(|t| det.observe(t, ANY)).map(|i| i + 1)
    }

    /// `n` ids that occur nowhere else in the test.
    fn filler(seed: u32, n: u32) -> impl Iterator<Item = u32> {
        (0..n).map(move |i| 1_000_000 + seed * 10_000 + i)
    }

    #[test]
    fn every_phase_and_event_pair_is_either_the_documented_transition_or_rejected() {
        use CloseReason::*;
        use ThinkEvent::*;
        use ThinkPhase::*;
        let legal = [
            (NotStarted, Start, Open),
            (NotStarted, End, Closed),
            (Open, Limit(Budget), CloseRequested(Budget)),
            (Open, Limit(Repeat), CloseRequested(Repeat)),
            (Open, End, Closed),
            (CloseRequested(Budget), End, Closed),
            (CloseRequested(Repeat), End, Closed),
        ];
        let phases = [NotStarted, Open, CloseRequested(Budget), CloseRequested(Repeat), Closed];
        let events = [Start, Limit(Budget), Limit(Repeat), End];
        let mut accepted = 0;
        for from in phases {
            for event in events {
                match legal.iter().find(|(f, e, _)| (*f, *e) == (from, event)) {
                    Some(&(_, _, to)) => {
                        accepted += 1;
                        assert_eq!(from.next(event), Ok(to));
                    }
                    None => assert_eq!(
                        from.next(event),
                        Err(IllegalThinkTransition { from, event }),
                        "{from:?} must reject {event:?}"
                    ),
                }
            }
        }
        assert_eq!(accepted, legal.len());
        assert!(Open.is_in_think() && CloseRequested(Repeat).is_in_think());
        assert!(!NotStarted.is_in_think() && !Closed.is_in_think());
    }

    #[test]
    fn fires_on_the_last_token_of_the_third_sighting_and_not_before() {
        let phrase: Vec<u32> = (1..=10).collect();
        let twice = || {
            filler(1, 40)
                .chain(phrase.clone())
                .chain(filler(2, 40))
                .chain(phrase.clone())
                .chain(filler(3, 40))
        };
        assert_eq!(fire(twice().chain(filler(4, 500))), None);
        assert_eq!(fire(twice().chain(phrase.clone())), Some(40 * 3 + 10 * 3));
        assert_eq!(fire(twice().chain(phrase[..9].to_vec())), None);
    }

    #[test]
    fn near_repeats_never_fire() {
        // The same 9 tokens a hundred times over, each followed by a different one.
        let nine = (0..100u32).flat_map(|i| (1..=9).chain([500 + i]));
        assert_eq!(fire(nine), None);
        // The same 20-token sentence with its middle and last words changed each time.
        let edited = (0..100u32)
            .flat_map(|i| (1..=9).chain([500 + i]).chain(11..=19).chain([700 + i]));
        assert_eq!(fire(edited), None);
        // The same ten tokens in a different order each time.
        let rotated = (0..10u32).flat_map(|r| {
            (0..10).map(move |i| 1 + (i + r) % 10).chain(filler(r, 5))
        });
        assert_eq!(fire(rotated), None);
        assert_eq!(fire(filler(0, 9_999)), None);
    }

    #[test]
    fn overlapping_sightings_count() {
        // One token over and over: windows ending at 10, 11 and 12 are the same sequence.
        assert_eq!(fire(std::iter::repeat(7).take(50)), Some(12));
        // A loop of period p shows its first window again after p and 2p tokens.
        for period in [2usize, 3, 7, 10, 25] {
            let looped = (0..200).map(|i| (i % period) as u32);
            assert_eq!(fire(looped), Some(10 + 2 * period), "period {period}");
        }
    }

    #[test]
    fn layout_is_ignored_until_the_repeated_sequence_carries_text() {
        let mut det = RepeatDetector::default();
        // Token 0 stands for indentation; only a sequence with something else in it is text.
        let is_text = |g: &Gram| g.iter().any(|&t| t != 0);
        assert!(!(0..5_000).any(|_| det.observe(0, is_text)));
        let phrase = 1..=10u32;
        let fired: Vec<bool> = phrase.clone().chain(phrase.clone()).chain(phrase)
            .map(|t| det.observe(t, is_text))
            .collect();
        assert_eq!(fired.iter().position(|&f| f), Some(20 + 9));
    }

    #[test]
    fn a_full_table_stops_learning_but_keeps_counting_what_it_knows() {
        let phrase: Vec<u32> = (1..=10).collect();
        let mut det = RepeatDetector::default();
        for &t in &phrase {
            assert!(!det.observe(t, ANY));
        }
        for i in 0..(REPEAT_MAX_TRACKED as u32 + 5_000) {
            assert!(!det.observe(1_000_000 + i, ANY));
        }
        assert_eq!(det.sightings.len(), REPEAT_MAX_TRACKED);
        // First seen after the table filled up: never remembered, so it cannot fire.
        for _ in 0..5 {
            assert!(!(20..=29).any(|t| det.observe(t, ANY)));
            assert!(!filler(0, 10).any(|t| det.observe(t + 9_000_000, ANY)));
        }
        // Known since the start: sightings two and three still count.
        assert!(!phrase.iter().any(|&t| det.observe(t, ANY)));
        assert_eq!(phrase.iter().position(|&t| det.observe(t, ANY)), Some(9));
        assert_eq!(det.sightings.len(), REPEAT_MAX_TRACKED);
    }

    #[test]
    fn a_batch_is_kept_whole_unless_a_token_inside_it_closed_thinking() {
        let batch = [1u32, 2, 3, 4];
        let run = |close_at: Option<u32>, done_at: Option<u32>| {
            let mut sent = Vec::new();
            let r = emit_accepted(&batch, |t| {
                sent.push(t);
                Emitted { done: Some(t) == done_at, close: Some(t) == close_at }
            });
            (r, sent)
        };
        assert_eq!(run(None, None), ((4, false), batch.to_vec()));
        for at in 1..=4u32 {
            let upto = batch[..at as usize].to_vec();
            assert_eq!(run(Some(at), None), ((at as usize, false), upto.clone()));
            // Closing and finishing on the same token still drops the rest of the batch.
            assert_eq!(run(Some(at), Some(at)), ((at as usize, true), upto.clone()));
            // Finishing alone keeps today's behaviour: the verified batch stays committed.
            assert_eq!(run(None, Some(at)), ((4, true), upto));
        }
        assert_eq!(emit_accepted(&[], |_| unreachable!()), (0, false));
    }
}
