//! Fault injection for test builds (`--features fault-injection`). A normal build contains none of
//! it: every function here is then a constant.
//!
//! `CHONKMETAL_FAULT_FILE` names a file of `name` or `name=value` words, read again at each check so
//! a bench can switch faults between requests. `CHONKMETAL_FAULT_KV_PAGES` hides part of the KV pool.

#[cfg(feature = "fault-injection")]
pub fn value(name: &str) -> Option<usize> {
    let path = std::env::var_os("CHONKMETAL_FAULT_FILE")?;
    std::fs::read_to_string(path).ok()?.split_whitespace().find_map(|word| {
        let (key, value) = word.split_once('=').unwrap_or((word, "1"));
        (key == name).then(|| value.parse().ok()).flatten()
    })
}

#[cfg(not(feature = "fault-injection"))]
#[inline(always)]
pub const fn value(_name: &str) -> Option<usize> {
    None
}

#[inline(always)]
pub fn on(name: &str) -> bool {
    value(name).is_some()
}

/// Pages to leave in the KV pool, when a test asks for a small one.
pub fn kv_pages() -> Option<usize> {
    if cfg!(feature = "fault-injection") {
        std::env::var("CHONKMETAL_FAULT_KV_PAGES").ok()?.parse().ok()
    } else {
        None
    }
}
