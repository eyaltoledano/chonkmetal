//! Keeps model memory wired for the GPU between requests.
//!
//! macOS unwires a process's GPU memory 1 to 2 s after its last GPU use, and the next command
//! buffer pays to wire all of it again. An `MTLResidencySet` alone does not change that: attached
//! to the queue, or requested once, it decays on the same schedule. Only re-issuing
//! `requestResidency` holds the memory, so a parked thread does that every [`BEAT`] while the
//! policy says to hold.
//!
//! Wired memory cannot be compressed or swapped, so the hold is bounded: it ends after an idle
//! window, or on the first beat that sees memory pressure. [`HoldPolicy`] is the pure state machine
//! that decides; [`GpuResidency`] owns the Metal objects and the thread.

use std::fmt;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use objc2::rc::{Retained, Weak};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor};
use serde_json::{json, Value};

/// Re-request period. On an M4 Max, 1250 ms held the memory and 1500 ms lost it.
pub const BEAT: Duration = Duration::from_millis(500);
const DEFAULT_WINDOW: Duration = Duration::from_secs(180);
const WINDOW_ENV: &str = "CHONKMETAL_GPU_HOLD_SECS";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReleaseReason {
    NoWorkYet,
    IdleWindow,
    NoHeadroom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldState {
    /// Nothing is requested; macOS may unwire at will and the thread is parked.
    Released(ReleaseReason),
    /// The engine is serving; kept wired across CPU-only gaps.
    Active,
    /// Idle, still held until `deadline`.
    Holding { deadline: Duration },
    Stopped,
}

/// `now` is time since the manager started. `can_hold` is false under memory pressure or when the
/// model is too large to pin on this Mac.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldEvent {
    WorkStarted { can_hold: bool },
    WorkFinished { now: Duration, can_hold: bool },
    Beat { now: Duration, can_hold: bool },
    Shutdown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldAction {
    Nothing,
    Request,
    Release,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IllegalTransition {
    pub from: HoldState,
    pub event: HoldEvent,
}

impl fmt::Display for IllegalTransition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "illegal residency transition: {:?} on {:?}", self.event, self.from)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HoldPolicy {
    pub window: Duration,
}

impl HoldPolicy {
    /// `None` when the hold is disabled with `CHONKMETAL_GPU_HOLD_SECS=0`.
    fn from_env() -> Option<Self> {
        Self::parse(std::env::var(WINDOW_ENV).ok().as_deref())
    }

    fn parse(raw: Option<&str>) -> Option<Self> {
        let window = match raw.map(str::trim) {
            None | Some("") => DEFAULT_WINDOW,
            Some(s) => match s.parse::<u64>() {
                Ok(secs) => Duration::from_secs(secs),
                Err(_) => {
                    eprintln!(
                        "[chonkmetal] ignoring {WINDOW_ENV}={s:?} (want whole seconds, 0 = off); using {}",
                        DEFAULT_WINDOW.as_secs()
                    );
                    DEFAULT_WINDOW
                }
            },
        };
        (!window.is_zero()).then_some(Self { window })
    }

    pub fn next(
        &self,
        from: HoldState,
        event: HoldEvent,
    ) -> Result<(HoldState, HoldAction), IllegalTransition> {
        use HoldAction::*;
        use HoldEvent::*;
        use HoldState::*;
        Ok(match (from, event) {
            (Released(_) | Holding { .. }, WorkStarted { can_hold }) => {
                (Active, if can_hold { Request } else { Nothing })
            }
            (Active, WorkFinished { can_hold: false, .. }) => {
                (Released(ReleaseReason::NoHeadroom), Release)
            }
            (Active, WorkFinished { now, .. }) => {
                (Holding { deadline: now.saturating_add(self.window) }, Request)
            }
            // Running command buffers keep their own memory wired, so pressure only stops the beat.
            (Active, Beat { can_hold, .. }) => (Active, if can_hold { Request } else { Nothing }),
            (Holding { .. }, Beat { can_hold: false, .. }) => {
                (Released(ReleaseReason::NoHeadroom), Release)
            }
            (Holding { deadline }, Beat { now, .. }) if now >= deadline => {
                (Released(ReleaseReason::IdleWindow), Release)
            }
            (Holding { deadline }, Beat { .. }) => (Holding { deadline }, Request),
            // The state can change while a beat is on its way.
            (Released(_) | Stopped, Beat { .. }) => (from, Nothing),
            (Released(_), Shutdown) => (Stopped, Nothing),
            (Active | Holding { .. }, Shutdown) => (Stopped, Release),
            (Active, WorkStarted { .. })
            | (Released(_) | Holding { .. }, WorkFinished { .. })
            | (Stopped, WorkStarted { .. } | WorkFinished { .. } | Shutdown) => return Err(IllegalTransition { from, event }),
        })
    }
}

/// Buffers that are replaced together, so a hot reload touches only its own set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidentGroup {
    Engine,
    Adapters,
    Drafter,
}

/// Weak, so a staging buffer dropped during loading never joins a set.
pub(crate) type TrackedBuffer = Weak<ProtocolObject<dyn MTLBuffer>>;

struct Group {
    id: ResidentGroup,
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    members: Vec<TrackedBuffer>,
}

// MTLBuffer and MTLResidencySet have no thread affinity, and every use goes through
// `Shared::groups`.
unsafe impl Send for Group {}

struct Status {
    state: HoldState,
    pinned_bytes: u64,
    idle_releases: u64,
    pressure_releases: u64,
}

struct Shared {
    policy: HoldPolicy,
    max_pinned_bytes: u64,
    under_pressure: fn() -> bool,
    epoch: Instant,
    /// Held across Metal calls, so transitions and their requests happen in one order. Lock it
    /// before `status`.
    groups: Mutex<Vec<Group>>,
    /// Never held across a Metal call: requesting unwired memory blocks until it is all wired.
    status: Mutex<Status>,
    wake: Condvar,
}

/// Owns the residency sets and the thread that keeps them requested.
pub struct GpuResidency {
    shared: Arc<Shared>,
    thread: OnceLock<thread::JoinHandle<()>>,
}

impl GpuResidency {
    /// `None` when disabled by the environment or on macOS before 15, which has no residency sets.
    pub(crate) fn from_env(device: &ProtocolObject<dyn MTLDevice>) -> Option<Arc<Self>> {
        if !objc2::available!(macos = 15.0) {
            return None;
        }
        // 90% leaves the rest of the GPU working set for transient buffers and other apps.
        let max_pinned = device.recommendedMaxWorkingSetSize() / 10 * 9;
        Some(Self::new(HoldPolicy::from_env()?, max_pinned, under_memory_pressure))
    }

    fn new(policy: HoldPolicy, max_pinned_bytes: u64, under_pressure: fn() -> bool) -> Arc<Self> {
        Arc::new(Self {
            shared: Arc::new(Shared {
                policy,
                max_pinned_bytes,
                under_pressure,
                epoch: Instant::now(),
                groups: Mutex::new(Vec::new()),
                status: Mutex::new(Status {
                    state: HoldState::Released(ReleaseReason::NoWorkYet),
                    pinned_bytes: 0,
                    idle_releases: 0,
                    pressure_releases: 0,
                }),
                wake: Condvar::new(),
            }),
            thread: OnceLock::new(),
        })
    }

    /// Add `new` buffers to `id` and forget members whose owner has dropped them.
    pub(crate) fn update_group(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        id: ResidentGroup,
        new: Vec<TrackedBuffer>,
    ) {
        let mut groups = lock(&self.shared.groups);
        let idx = match groups.iter().position(|g| g.id == id) {
            Some(i) => i,
            None => {
                let desc = MTLResidencySetDescriptor::new();
                desc.setLabel(Some(&NSString::from_str(&format!("chonkmetal {id:?}"))));
                let set = match device.newResidencySetWithDescriptor_error(&desc) {
                    Ok(set) => set,
                    Err(e) => {
                        eprintln!("[chonkmetal] {id:?} memory will not be held for the GPU: {e:?}");
                        return;
                    }
                };
                groups.push(Group { id, set, members: Vec::new() });
                groups.len() - 1
            }
        };
        let group = &mut groups[idx];
        // The set holds strong references. Emptying it first lets replaced buffers go, so the weak
        // members that still load afterwards are exactly the ones in use.
        group.set.removeAllAllocations();
        group.set.commit();
        group.members.extend(new);
        group.members.retain(|weak| match weak.load() {
            Some(buf) => {
                group.set.addAllocation(ProtocolObject::from_ref(&*buf));
                true
            }
            None => false,
        });
        group.set.commit();
        lock(&self.shared.status).pinned_bytes = groups.iter().map(|g| g.set.allocatedSize()).sum();
    }

    /// Hold model memory from now until the idle window after the returned guard drops.
    pub fn begin_work(self: &Arc<Self>) -> WorkGuard {
        self.thread.get_or_init(|| {
            let shared = self.shared.clone();
            thread::Builder::new()
                .name("chonkmetal-residency".into())
                .spawn(move || shared.run())
                .expect("failed to spawn residency thread")
        });
        self.shared.apply(|_, can_hold| HoldEvent::WorkStarted { can_hold });
        WorkGuard(self.clone())
    }

    pub fn snapshot(&self) -> Value {
        let status = lock(&self.shared.status);
        let (state, reason) = match status.state {
            HoldState::Released(ReleaseReason::NoWorkYet) => ("released", Some("no_work_yet")),
            HoldState::Released(ReleaseReason::IdleWindow) => ("released", Some("idle_window")),
            HoldState::Released(ReleaseReason::NoHeadroom) => ("released", Some("no_headroom")),
            HoldState::Active => ("active", None),
            HoldState::Holding { .. } => ("holding", None),
            HoldState::Stopped => ("stopped", None),
        };
        json!({
            "state": state,
            "release_reason": reason,
            "hold_secs": self.shared.policy.window.as_secs(),
            "pinned_bytes": status.pinned_bytes,
            "max_pinned_bytes": self.shared.max_pinned_bytes,
            "idle_releases": status.idle_releases,
            "pressure_releases": status.pressure_releases,
        })
    }
}

impl Drop for GpuResidency {
    fn drop(&mut self) {
        self.shared.apply(|_, _| HoldEvent::Shutdown);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Marks the engine busy; dropping it starts the idle window.
pub struct WorkGuard(Arc<GpuResidency>);

impl Drop for WorkGuard {
    fn drop(&mut self) {
        self.0
            .shared
            .apply(|now, can_hold| HoldEvent::WorkFinished { now, can_hold });
    }
}

impl Shared {
    fn apply(&self, event: impl FnOnce(Duration, bool) -> HoldEvent) {
        let groups = lock(&self.groups);
        let action = self.transition(event);
        self.wake.notify_one();
        for group in groups.iter() {
            match action {
                HoldAction::Nothing => {}
                HoldAction::Request => group.set.requestResidency(),
                HoldAction::Release => group.set.endResidency(),
            }
        }
    }

    fn transition(&self, event: impl FnOnce(Duration, bool) -> HoldEvent) -> HoldAction {
        let mut status = lock(&self.status);
        let can_hold = status.pinned_bytes <= self.max_pinned_bytes && !(self.under_pressure)();
        let event = event(self.epoch.elapsed(), can_hold);
        let (next, action) = match self.policy.next(status.state, event) {
            Ok(step) => step,
            Err(illegal) => {
                debug_assert!(false, "{illegal}");
                eprintln!("[chonkmetal] {illegal}");
                return HoldAction::Nothing;
            }
        };
        if next != status.state {
            match next {
                HoldState::Released(ReleaseReason::IdleWindow) => status.idle_releases += 1,
                HoldState::Released(ReleaseReason::NoHeadroom) => status.pressure_releases += 1,
                _ => {}
            }
        }
        status.state = next;
        action
    }

    fn run(&self) {
        loop {
            let status = lock(&self.status);
            let beat_due = match status.state {
                HoldState::Stopped => return,
                HoldState::Released(_) => {
                    drop(self.wake.wait(status));
                    false
                }
                HoldState::Active | HoldState::Holding { .. } => self
                    .wake
                    .wait_timeout(status, BEAT)
                    .is_ok_and(|(_, timeout)| timeout.timed_out()),
            };
            if beat_due {
                self.apply(|now, can_hold| HoldEvent::Beat { now, can_hold });
            }
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// macOS reports 1 = normal, 2 = warning, 4 = critical. An unreadable level counts as pressure:
/// without it there would be nothing to end the hold early.
fn under_memory_pressure() -> bool {
    let mut level: libc::c_int = 0;
    let mut len = std::mem::size_of_val(&level);
    let rc = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            (&raw mut level).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    rc != 0 || level != 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    const POLICY: HoldPolicy = HoldPolicy { window: Duration::from_secs(180) };

    const fn at(secs: u64) -> Duration {
        Duration::from_secs(secs)
    }

    #[test]
    fn holds_through_the_idle_window_then_releases() {
        let start = HoldState::Released(ReleaseReason::NoWorkYet);
        let holding = HoldState::Holding { deadline: at(190) };
        let steps = [
            (HoldEvent::WorkStarted { can_hold: true }, HoldState::Active, HoldAction::Request),
            (HoldEvent::Beat { now: at(5), can_hold: true }, HoldState::Active, HoldAction::Request),
            (HoldEvent::WorkFinished { now: at(10), can_hold: true }, holding, HoldAction::Request),
            (HoldEvent::Beat { now: at(189), can_hold: true }, holding, HoldAction::Request),
            (
                HoldEvent::Beat { now: at(190), can_hold: true },
                HoldState::Released(ReleaseReason::IdleWindow),
                HoldAction::Release,
            ),
            (HoldEvent::WorkStarted { can_hold: true }, HoldState::Active, HoldAction::Request),
            (HoldEvent::Shutdown, HoldState::Stopped, HoldAction::Release),
        ];
        let mut state = start;
        for (event, want_state, want_action) in steps {
            let got = POLICY.next(state, event).unwrap();
            assert_eq!(got, (want_state, want_action), "{event:?} on {state:?}");
            state = want_state;
        }
    }

    #[test]
    fn missing_headroom_releases_when_idle_and_only_pauses_while_active() {
        let released = HoldState::Released(ReleaseReason::NoHeadroom);
        let holding = HoldState::Holding { deadline: at(180) };
        for (from, event, want) in [
            (released, HoldEvent::WorkStarted { can_hold: false }, (HoldState::Active, HoldAction::Nothing)),
            (HoldState::Active, HoldEvent::Beat { now: at(1), can_hold: false }, (HoldState::Active, HoldAction::Nothing)),
            (HoldState::Active, HoldEvent::WorkFinished { now: at(1), can_hold: false }, (released, HoldAction::Release)),
            (holding, HoldEvent::Beat { now: at(1), can_hold: false }, (released, HoldAction::Release)),
            // Headroom coming back does not re-pin an idle server; the next request does.
            (released, HoldEvent::Beat { now: at(2), can_hold: true }, (released, HoldAction::Nothing)),
            (HoldState::Stopped, HoldEvent::Beat { now: at(2), can_hold: true }, (HoldState::Stopped, HoldAction::Nothing)),
        ] {
            assert_eq!(POLICY.next(from, event), Ok(want), "{event:?} on {from:?}");
        }
    }

    #[test]
    fn illegal_transitions_are_rejected() {
        let released = HoldState::Released(ReleaseReason::IdleWindow);
        let holding = HoldState::Holding { deadline: at(180) };
        let start = HoldEvent::WorkStarted { can_hold: true };
        let finish = HoldEvent::WorkFinished { now: at(1), can_hold: true };
        for (from, event) in [
            (HoldState::Active, start),
            (released, finish),
            (holding, finish),
            (HoldState::Stopped, start),
            (HoldState::Stopped, finish),
            (HoldState::Stopped, HoldEvent::Shutdown),
        ] {
            assert_eq!(POLICY.next(from, event), Err(IllegalTransition { from, event }));
        }
    }

    #[test]
    fn window_setting_parses_and_zero_disables() {
        let window = |raw| HoldPolicy::parse(raw).map(|p| p.window);
        assert_eq!(window(None), Some(DEFAULT_WINDOW));
        assert_eq!(window(Some("  ")), Some(DEFAULT_WINDOW));
        assert_eq!(window(Some("45")), Some(at(45)));
        assert_eq!(window(Some("0")), None);
        assert_eq!(window(Some("soon")), Some(DEFAULT_WINDOW));
        assert_eq!(window(Some("-1")), Some(DEFAULT_WINDOW));
    }

    fn wait_for_state(r: &GpuResidency, want: HoldState) {
        let deadline = Instant::now() + at(20);
        while lock(&r.shared.status).state != want {
            assert!(Instant::now() < deadline, "never reached {want:?}: {}", r.snapshot());
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn thread_releases_after_the_window_and_rearms_on_the_next_request() {
        let policy = HoldPolicy { window: Duration::from_millis(1) };
        let r = GpuResidency::new(policy, u64::MAX, || false);
        for releases in 1..=2 {
            let work = r.begin_work();
            assert_eq!(r.snapshot()["state"], "active");
            drop(work);
            wait_for_state(&r, HoldState::Released(ReleaseReason::IdleWindow));
            assert_eq!(r.snapshot()["idle_releases"], releases);
        }
        assert_eq!(r.snapshot()["pressure_releases"], 0);
    }

    #[test]
    fn thread_releases_an_idle_hold_when_pressure_starts() {
        static PRESSURE: AtomicBool = AtomicBool::new(false);
        let r = GpuResidency::new(POLICY, u64::MAX, || PRESSURE.load(Ordering::Relaxed));
        drop(r.begin_work());
        assert_eq!(r.snapshot()["state"], "holding");
        PRESSURE.store(true, Ordering::Relaxed);
        wait_for_state(&r, HoldState::Released(ReleaseReason::NoHeadroom));
        assert_eq!(r.snapshot()["pressure_releases"], 1);
    }

    #[test]
    fn a_model_over_the_pin_limit_is_never_held_idle() {
        let r = GpuResidency::new(POLICY, 1 << 30, || false);
        lock(&r.shared.status).pinned_bytes = (1 << 30) + 1;
        drop(r.begin_work());
        assert_eq!(r.snapshot()["release_reason"], "no_headroom");
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU"]
    fn sets_keep_live_buffers_and_let_go_of_dropped_ones() {
        const LEN: usize = 64 << 20;
        let ctx = crate::metal::MetalContext::new().unwrap();
        let r = ctx.residency().expect("macOS 15 or newer").clone();
        let pinned = || lock(&r.shared.status).pinned_bytes;
        let mut kept = ctx.keep_resident(ResidentGroup::Drafter, || {
            let stage = ctx.alloc_shared_bytes(&vec![7u8; LEN]).unwrap();
            let kept = ctx.alloc_private(LEN).unwrap();
            ctx.blit_copy_many(&[(&stage, &kept, LEN)]).unwrap();
            kept
        });
        assert_eq!(pinned(), LEN as u64, "the staging buffer must not be kept");

        // A hot reload replaces the buffer: the old one is freed, not leaked by the set.
        let before = ctx.current_allocated_bytes();
        ctx.keep_resident(ResidentGroup::Drafter, || kept = ctx.alloc_private(LEN / 2).unwrap());
        assert_eq!(pinned(), LEN as u64 / 2);
        assert!(ctx.current_allocated_bytes() <= before - LEN / 2);

        // A running hold and its release leave the buffers usable.
        drop(r.begin_work());
        lock(&r.shared.groups).iter().for_each(|g| g.set.endResidency());
        ctx.blit_zero_many(&[(&kept, 0, LEN / 2)]).unwrap();
        ctx.keep_resident(ResidentGroup::Drafter, || drop(kept));
        assert_eq!(pinned(), 0);
    }
}
