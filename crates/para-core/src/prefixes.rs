//! Opt-in local fork history handles (`x-q4-prefix`).
//!
//! An opaque UUID handle denotes immutable plain-text messages, never a GPU KV
//! state. Every lane still runs normal templating, routing, and prefix caching.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use uuid::Uuid;

use crate::protocol::RawChatMessage;

pub const PREFIX_HEADER: &str = "x-q4-prefix";

#[derive(Default)]
pub struct Prefixes(VecDeque<(Instant, Uuid, Vec<RawChatMessage>)>);

impl Prefixes {
    pub fn save(&mut self, messages: &[RawChatMessage]) -> Option<Uuid> {
        Self::prepare(messages).map(|messages| self.insert(messages))
    }

    pub(crate) fn prepare(messages: &[RawChatMessage]) -> Option<Vec<RawChatMessage>> {
        if messages.is_empty()
            || messages.len() > 256
            || messages.iter().any(|m| {
                m.content.as_ref().is_some_and(|v| !v.is_string())
                    || m.reasoning_content.is_some()
                    || m.reasoning.is_some()
                    || m.tool_calls.is_some()
            })
        {
            return None;
        }
        let size: usize = messages
            .iter()
            .map(|m| {
                m.role.len()
                    + m.content
                        .as_ref()
                        .and_then(|v| v.as_str())
                        .map_or(0, str::len)
                    + [&m.name, &m.tool_call_id, &m.id]
                        .iter()
                        .filter_map(|s| s.as_ref())
                        .map(String::len)
                        .sum::<usize>()
            })
            .sum();
        if !(512..=512 * 1024).contains(&size) {
            return None;
        }
        Some(messages.to_vec())
    }

    pub(crate) fn insert(&mut self, messages: Vec<RawChatMessage>) -> Uuid {
        if self.0.len() == 8 {
            self.0.pop_front();
        }
        let id = Uuid::new_v4();
        self.0.push_back((Instant::now(), id, messages));
        id
    }

    pub fn get(&mut self, id: Uuid) -> Option<Vec<RawChatMessage>> {
        self.0
            .retain(|(t, _, _)| t.elapsed() < Duration::from_secs(300));
        self.0
            .iter()
            .find(|(_, key, _)| *key == id)
            .map(|(_, _, messages)| messages.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_are_immutable_expire_and_have_a_bound() {
        let mut cache = Prefixes::default();
        let mut source: Vec<RawChatMessage> = serde_json::from_value(serde_json::json!([
            {"role":"user","content":"x".repeat(512)}
        ]))
        .unwrap();
        let first = cache.save(&source).unwrap();
        cache.get(first).unwrap().clear();
        assert_eq!(cache.get(first).unwrap().len(), 1);
        for _ in 0..8 {
            cache.save(&source).unwrap();
        }
        assert!(cache.get(first).is_none());
        let last = cache.0.back_mut().unwrap();
        last.0 -= Duration::from_secs(301);
        let key = last.1;
        assert!(cache.get(key).is_none());
        source[0].content = Some(serde_json::json!([{"type":"image_url"}]));
        assert!(cache.save(&source).is_none());
    }
}
