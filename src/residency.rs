//! Keeps model memory wired for the GPU between requests.
//!
//! macOS unwires a process's GPU memory 1 to 2 s after its last GPU use, and the next command
//! buffer pays to wire all of it again. An `MTLResidencySet` alone does not change that: attached
//! to the queue, or requested once, it decays on the same schedule. Only re-issuing
//! `requestResidency` holds the memory, so a parked thread does that every [`BEAT`] while the
//! policy says to hold.
//!
//! Wired memory cannot be compressed or swapped, so holding it is a favour the Mac must be able to
//! afford. Every beat takes a [`Reading`]; [`MemoryGate`] turns it into a reason not to hold, and
//! [`held`] checks that the memory really is still wired, because nothing Apple documents promises
//! it. [`HoldPolicy`] is the pure state machine that decides; [`GpuResidency`] owns the Metal
//! objects and the thread. Every way out leads to the behaviour without this module.

use std::fmt;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::Duration;

use objc2::rc::{Retained, Weak};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor};
use serde_json::{json, Value};

/// Re-request period. On an M4 Max, 1250 ms held the memory and 1500 ms lost it.
pub const BEAT: Duration = Duration::from_millis(500);
/// Losing the memory after a longer gap than this says nothing about macOS: the beat was late, for
/// example because the Mac slept.
const ON_TIME: Duration = Duration::from_secs(1);
/// How long the Mac must have been fine before memory is held again.
const COOLDOWN: Duration = Duration::from_secs(60);
const DEFAULT_WINDOW: Duration = Duration::from_secs(60);
const WINDOW_ENV: &str = "CHONKMETAL_GPU_HOLD_SECS";
const MIN_FREE_ENV: &str = "CHONKMETAL_GPU_HOLD_MIN_FREE_GB";
const GIB: u64 = 1 << 30;

/// Why memory is not held although the server would like to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Block {
    /// Over 90% of the GPU's recommended working set.
    TooLarge,
    /// macOS reports memory pressure.
    Pressure,
    /// Free plus reclaimable memory is under the floor.
    LowMemory,
    /// The Mac is writing memory to swap.
    SwapOut,
}

impl Block {
    fn name(self) -> &'static str {
        match self {
            Self::TooLarge => "too_large",
            Self::Pressure => "pressure",
            Self::LowMemory => "low_memory",
            Self::SwapOut => "swap_out",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReleaseReason {
    NoWorkYet,
    IdleWindow,
    Blocked(Block),
    /// A late beat found the memory gone.
    Overslept,
}

impl ReleaseReason {
    fn name(self) -> &'static str {
        match self {
            Self::NoWorkYet => "no_work_yet",
            Self::IdleWindow => "idle_window",
            Self::Blocked(block) => block.name(),
            Self::Overslept => "overslept",
        }
    }
}

/// Whether the memory was still wired when a beat looked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Held {
    Yes,
    LostWhileLate,
    LostOnTime,
}

/// `since_request` is the age of the last residency request, `wired` what this process has wired.
pub fn held(since_request: Duration, wired: u64, pinned: u64) -> Held {
    if wired >= pinned / 2 {
        Held::Yes
    } else if since_request > ON_TIME {
        Held::LostWhileLate
    } else {
        Held::LostOnTime
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldState {
    /// Nothing is requested; macOS may unwire at will and the thread is parked.
    Released(ReleaseReason),
    /// The engine is serving; kept wired across CPU-only gaps.
    Active,
    /// Idle, still held until `deadline`.
    Holding { deadline: Duration },
    /// Re-requesting on time did not keep the memory wired, so this server stops trying.
    Ineffective,
    Stopped,
}

/// `now` is time since the manager started, sleep included.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldEvent {
    WorkStarted { block: Option<Block> },
    WorkFinished { now: Duration, block: Option<Block> },
    Beat { now: Duration, block: Option<Block>, held: Held },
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
        let window = Duration::from_secs(whole_number(WINDOW_ENV, raw, DEFAULT_WINDOW.as_secs()));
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
            (Released(_) | Holding { .. }, WorkStarted { block }) => {
                (Active, if block.is_none() { Request } else { Nothing })
            }
            (Active, WorkFinished { block: Some(b), .. }) => {
                (Released(ReleaseReason::Blocked(b)), Release)
            }
            (Active, WorkFinished { now, block: None }) => {
                (Holding { deadline: now.saturating_add(self.window) }, Request)
            }
            // Running command buffers keep their own memory wired, so a block only stops the beat.
            (Active, Beat { block, .. }) => (Active, if block.is_none() { Request } else { Nothing }),
            (Holding { .. }, Beat { block: Some(b), .. }) => {
                (Released(ReleaseReason::Blocked(b)), Release)
            }
            (Holding { .. }, Beat { held: Held::LostOnTime, .. }) => (Ineffective, Release),
            (Holding { deadline }, Beat { now, .. }) if now >= deadline => {
                (Released(ReleaseReason::IdleWindow), Release)
            }
            (Holding { .. }, Beat { held: Held::LostWhileLate, .. }) => {
                (Released(ReleaseReason::Overslept), Release)
            }
            (Holding { deadline }, Beat { .. }) => (Holding { deadline }, Request),
            // The state can change while a beat is on its way.
            (Released(_) | Stopped, Beat { .. }) => (from, Nothing),
            (Ineffective, WorkStarted { .. } | WorkFinished { .. } | Beat { .. }) => {
                (Ineffective, Nothing)
            }
            (Released(_) | Ineffective, Shutdown) => (Stopped, Nothing),
            (Active | Holding { .. }, Shutdown) => (Stopped, Release),
            (Active, WorkStarted { .. })
            | (Released(_) | Holding { .. }, WorkFinished { .. })
            | (Stopped, WorkStarted { .. } | WorkFinished { .. } | Shutdown) => return Err(IllegalTransition { from, event }),
        })
    }
}

fn whole_number(name: &str, raw: Option<&str>, default: u64) -> u64 {
    match raw.map(str::trim) {
        None | Some("") => default,
        Some(s) => s.parse().unwrap_or_else(|_| {
            eprintln!("[chonkmetal] ignoring {name}={s:?} (want a whole number); using {default}");
            default
        }),
    }
}

/// One look at the Mac and at this process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reading {
    pub pressure: bool,
    /// Free, file-backed and purgeable memory: what other apps can get without swapping.
    pub headroom: u64,
    /// Bytes swapped out since boot.
    pub swapped_out: u64,
    /// Memory this process has wired, which includes its wired GPU buffers.
    pub wired: u64,
}

/// Remembers recent shortage, so a Mac hovering around the limit is left alone.
#[derive(Debug, Clone, Copy)]
pub struct MemoryGate {
    min_headroom: u64,
    last_swap: Option<(Duration, u64)>,
    short: Option<(Duration, Block)>,
}

impl MemoryGate {
    pub fn new(min_headroom: u64) -> Self {
        Self { min_headroom, last_swap: None, short: None }
    }

    /// A tenth of the Mac's memory, at least 8 GiB. One thread was measured taking 15 GiB/s, so an
    /// app can claim about 7.6 GiB before the next beat sees it.
    fn default_min_headroom(ram: u64) -> u64 {
        (ram / 10).max(8 * GIB)
    }

    fn from_env() -> Self {
        let raw = std::env::var(MIN_FREE_ENV).ok();
        let default = Self::default_min_headroom(sysctl(c"hw.memsize").unwrap_or(0));
        Self::new(match raw {
            Some(raw) => whole_number(MIN_FREE_ENV, Some(&raw), default / GIB).saturating_mul(GIB),
            None => default,
        })
    }

    pub fn check(&mut self, now: Duration, r: &Reading) -> Option<Block> {
        // Nothing looks while memory is released, so an old count does not date the swapping.
        let swapping = self
            .last_swap
            .is_some_and(|(at, count)| now.saturating_sub(at) <= ON_TIME && r.swapped_out > count);
        self.last_swap = Some((now, r.swapped_out));
        let block = if r.pressure {
            Some(Block::Pressure)
        } else if r.headroom < self.min_headroom {
            Some(Block::LowMemory)
        } else if swapping {
            Some(Block::SwapOut)
        } else {
            None
        };
        if let Some(block) = block {
            self.short = Some((now.saturating_add(COOLDOWN), block));
        }
        self.short.filter(|&(until, _)| now < until).map(|(_, block)| block)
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
    gate: MemoryGate,
    /// What the last look at the Mac said, for `/health`.
    headroom: u64,
    pinned_bytes: u64,
    last_request: Duration,
    idle_releases: u64,
    blocked_releases: u64,
    /// Already logged, so a Mac that stays short of memory does not fill the log.
    logged: Option<Block>,
}

type Reader = Box<dyn Fn() -> Reading + Send + Sync>;

struct Shared {
    policy: HoldPolicy,
    max_pinned_bytes: u64,
    read: Reader,
    epoch: Duration,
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
        let policy = HoldPolicy::from_env()?;
        Some(Self::new(policy, max_pinned, MemoryGate::from_env(), Box::new(read_machine)))
    }

    fn new(policy: HoldPolicy, max_pinned_bytes: u64, gate: MemoryGate, read: Reader) -> Arc<Self> {
        Arc::new(Self {
            shared: Arc::new(Shared {
                policy,
                max_pinned_bytes,
                read,
                epoch: continuous_time(),
                groups: Mutex::new(Vec::new()),
                status: Mutex::new(Status {
                    state: HoldState::Released(ReleaseReason::NoWorkYet),
                    gate,
                    headroom: 0,
                    pinned_bytes: 0,
                    last_request: Duration::ZERO,
                    idle_releases: 0,
                    blocked_releases: 0,
                    logged: None,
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
        self.shared.apply(|_, block, _| HoldEvent::WorkStarted { block });
        WorkGuard(self.clone())
    }

    /// `allocated` is all GPU memory of the process; whatever is not pinned is not held.
    pub fn log_start(&self, allocated: usize) {
        let status = lock(&self.shared.status);
        eprintln!(
            "[chonkmetal] holding {:.1} of {:.1} GiB GPU memory for {} s after each request while {:.1} GiB stay available to other apps",
            gib(status.pinned_bytes),
            gib(allocated as u64),
            self.shared.policy.window.as_secs(),
            gib(status.gate.min_headroom)
        );
    }

    pub fn snapshot(&self) -> Value {
        let status = lock(&self.shared.status);
        let (state, reason) = match status.state {
            HoldState::Released(reason) => ("released", Some(reason.name())),
            HoldState::Active => ("active", None),
            HoldState::Holding { .. } => ("holding", None),
            HoldState::Ineffective => ("ineffective", None),
            HoldState::Stopped => ("stopped", None),
        };
        json!({
            "state": state,
            "release_reason": reason,
            "hold_secs": self.shared.policy.window.as_secs(),
            "pinned_bytes": status.pinned_bytes,
            "max_pinned_bytes": self.shared.max_pinned_bytes,
            "headroom_bytes": status.headroom,
            "min_headroom_bytes": status.gate.min_headroom,
            "idle_releases": status.idle_releases,
            "blocked_releases": status.blocked_releases,
        })
    }
}

impl Drop for GpuResidency {
    fn drop(&mut self) {
        self.shared.apply(|_, _, _| HoldEvent::Shutdown);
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
            .apply(|now, block, _| HoldEvent::WorkFinished { now, block });
    }
}

impl Shared {
    fn apply(&self, event: impl FnOnce(Duration, Option<Block>, Held) -> HoldEvent) {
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

    fn transition(&self, event: impl FnOnce(Duration, Option<Block>, Held) -> HoldEvent) -> HoldAction {
        let mut status = lock(&self.status);
        let reading = (self.read)();
        // After the reading, so a thread held up in between counts as late, not as a lost hold.
        let now = continuous_time().saturating_sub(self.epoch);
        status.headroom = reading.headroom;
        let gate = status.gate.check(now, &reading);
        let block = if status.pinned_bytes > self.max_pinned_bytes { Some(Block::TooLarge) } else { gate };
        let held = held(now.saturating_sub(status.last_request), reading.wired, status.pinned_bytes);
        let event = event(now, block, held);
        let (next, action) = match self.policy.next(status.state, event) {
            Ok(step) => step,
            Err(illegal) => {
                debug_assert!(false, "{illegal}");
                eprintln!("[chonkmetal] {illegal}");
                return HoldAction::Nothing;
            }
        };
        if action == HoldAction::Request {
            status.last_request = now;
        }
        if next != status.state {
            match next {
                HoldState::Released(ReleaseReason::IdleWindow) => status.idle_releases += 1,
                HoldState::Released(ReleaseReason::Blocked(block)) => {
                    status.blocked_releases += 1;
                    if status.logged.replace(block) != Some(block) {
                        eprintln!(
                            "[chonkmetal] not holding GPU memory between requests: {} ({:.1} GiB available, {:.1} needed)",
                            block.name(),
                            gib(reading.headroom),
                            gib(status.gate.min_headroom)
                        );
                    }
                }
                HoldState::Holding { .. } => status.logged = None,
                HoldState::Ineffective => eprintln!(
                    "[chonkmetal] macOS did not keep GPU memory wired ({:.1} of {:.1} GiB left); no longer holding it, first requests after a pause will be slower",
                    gib(reading.wired),
                    gib(status.pinned_bytes)
                ),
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
                HoldState::Released(_) | HoldState::Ineffective => {
                    drop(self.wake.wait(status));
                    false
                }
                HoldState::Active | HoldState::Holding { .. } => self
                    .wake
                    .wait_timeout(status, BEAT)
                    .is_ok_and(|(_, timeout)| timeout.timed_out()),
            };
            if beat_due {
                self.apply(|now, block, held| HoldEvent::Beat { now, block, held });
            }
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

/// Unlike `Instant`, this keeps counting while the Mac sleeps, and sleep unwires GPU memory.
fn continuous_time() -> Duration {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC_RAW, &mut ts) };
    Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
}

fn sysctl<T: Default>(name: &std::ffi::CStr) -> Option<T> {
    let mut value = T::default();
    let mut len = std::mem::size_of::<T>();
    let rc = unsafe {
        libc::sysctlbyname(name.as_ptr(), (&raw mut value).cast(), &mut len, std::ptr::null_mut(), 0)
    };
    (rc == 0 && len == std::mem::size_of::<T>()).then_some(value)
}

/// Every value that cannot be read counts as a reason not to hold.
fn read_machine() -> Reading {
    // 1 = normal, 2 = warning, 4 = critical.
    let level: Option<libc::c_int> = sysctl(c"kern.memorystatus_vm_pressure_level");
    let vm = vm_statistics();
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
    Reading {
        pressure: level != Some(1),
        headroom: vm.map_or(0, |vm| {
            let pages = u64::from(vm.free_count) + u64::from(vm.external_page_count)
                + u64::from(vm.purgeable_count);
            // Speculative pages are file-backed and also counted as free.
            pages.saturating_sub(u64::from(vm.speculative_count)) * page
        }),
        swapped_out: vm.map_or(0, |vm| vm.swapouts * page),
        wired: own_wired_bytes(),
    }
}

#[allow(deprecated)] // libc points to the mach2 crate for `mach_host_self`.
fn vm_statistics() -> Option<libc::vm_statistics64> {
    static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();
    let host = *HOST.get_or_init(|| unsafe { libc::mach_host_self() });
    let mut vm: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    let rc = unsafe {
        libc::host_statistics64(host, libc::HOST_VM_INFO64, (&raw mut vm).cast(), &mut count)
    };
    (rc == libc::KERN_SUCCESS).then_some(vm)
}

fn own_wired_bytes() -> u64 {
    let mut usage: libc::rusage_info_v0 = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V0, (&raw mut usage).cast())
    };
    if rc == 0 {
        usage.ri_wired_size
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    const POLICY: HoldPolicy = HoldPolicy { window: Duration::from_secs(60) };
    const FINE: Reading = Reading { pressure: false, headroom: 30 * GIB, swapped_out: 7, wired: u64::MAX };

    const fn at(secs: u64) -> Duration {
        Duration::from_secs(secs)
    }

    const fn start(block: Option<Block>) -> HoldEvent {
        HoldEvent::WorkStarted { block }
    }

    const fn finish(secs: u64, block: Option<Block>) -> HoldEvent {
        HoldEvent::WorkFinished { now: at(secs), block }
    }

    const fn beat(secs: u64, block: Option<Block>, held: Held) -> HoldEvent {
        HoldEvent::Beat { now: at(secs), block, held }
    }

    #[test]
    fn holds_through_the_idle_window_then_releases() {
        let holding = HoldState::Holding { deadline: at(70) };
        let steps = [
            (start(None), HoldState::Active, HoldAction::Request),
            (beat(5, None, Held::Yes), HoldState::Active, HoldAction::Request),
            (finish(10, None), holding, HoldAction::Request),
            (beat(69, None, Held::Yes), holding, HoldAction::Request),
            (beat(70, None, Held::Yes), HoldState::Released(ReleaseReason::IdleWindow), HoldAction::Release),
            (start(None), HoldState::Active, HoldAction::Request),
            (HoldEvent::Shutdown, HoldState::Stopped, HoldAction::Release),
        ];
        let mut state = HoldState::Released(ReleaseReason::NoWorkYet);
        for (event, want_state, want_action) in steps {
            let got = POLICY.next(state, event).unwrap();
            assert_eq!(got, (want_state, want_action), "{event:?} on {state:?}");
            state = want_state;
        }
    }

    #[test]
    fn a_short_mac_releases_when_idle_and_only_pauses_while_active() {
        let holding = HoldState::Holding { deadline: at(60) };
        for block in [Block::TooLarge, Block::Pressure, Block::LowMemory, Block::SwapOut] {
            let released = HoldState::Released(ReleaseReason::Blocked(block));
            let short = Some(block);
            for (from, event, want) in [
                (released, start(short), (HoldState::Active, HoldAction::Nothing)),
                (HoldState::Active, beat(1, short, Held::Yes), (HoldState::Active, HoldAction::Nothing)),
                (HoldState::Active, finish(1, short), (released, HoldAction::Release)),
                // Losing the memory while the Mac is short is expected, not a broken hold.
                (holding, beat(1, short, Held::LostOnTime), (released, HoldAction::Release)),
                // Memory coming back does not re-pin an idle server; the next request does.
                (released, beat(2, None, Held::Yes), (released, HoldAction::Nothing)),
            ] {
                assert_eq!(POLICY.next(from, event), Ok(want), "{event:?} on {from:?}");
            }
        }
    }

    #[test]
    fn a_hold_that_does_not_work_is_given_up_for_good() {
        let holding = HoldState::Holding { deadline: at(60) };
        let give_up = (HoldState::Ineffective, HoldAction::Release);
        assert_eq!(POLICY.next(holding, beat(1, None, Held::LostOnTime)), Ok(give_up));
        for event in [start(None), finish(2, None), beat(3, None, Held::Yes)] {
            let same = (HoldState::Ineffective, HoldAction::Nothing);
            assert_eq!(POLICY.next(HoldState::Ineffective, event), Ok(same));
        }
        // A late beat, for example after sleep, proves nothing: the next request holds again.
        let overslept = HoldState::Released(ReleaseReason::Overslept);
        assert_eq!(
            POLICY.next(holding, beat(9, None, Held::LostWhileLate)),
            Ok((overslept, HoldAction::Release))
        );
        assert_eq!(POLICY.next(overslept, start(None)), Ok((HoldState::Active, HoldAction::Request)));
    }

    #[test]
    fn losing_half_the_memory_is_judged_by_how_late_the_beat_was() {
        assert_eq!(held(at(9), 50, 100), Held::Yes);
        assert_eq!(held(BEAT, 49, 100), Held::LostOnTime);
        assert_eq!(held(ON_TIME, 0, 100), Held::LostOnTime);
        assert_eq!(held(ON_TIME + Duration::from_millis(1), 0, 100), Held::LostWhileLate);
        assert_eq!(held(BEAT, 0, 0), Held::Yes, "nothing pinned, nothing lost");
    }

    #[test]
    fn illegal_transitions_are_rejected() {
        let released = HoldState::Released(ReleaseReason::IdleWindow);
        let holding = HoldState::Holding { deadline: at(60) };
        for (from, event) in [
            (HoldState::Active, start(None)),
            (released, finish(1, None)),
            (holding, finish(1, None)),
            (HoldState::Stopped, start(None)),
            (HoldState::Stopped, finish(1, None)),
            (HoldState::Stopped, HoldEvent::Shutdown),
        ] {
            assert_eq!(POLICY.next(from, event), Err(IllegalTransition { from, event }));
        }
    }

    #[test]
    fn the_gate_blocks_a_short_mac_until_it_has_been_fine_for_the_cooldown() {
        for (bad, block) in [
            (Reading { pressure: true, ..FINE }, Block::Pressure),
            (Reading { headroom: 13 * GIB - 1, ..FINE }, Block::LowMemory),
            (Reading { swapped_out: FINE.swapped_out + 1, ..FINE }, Block::SwapOut),
        ] {
            let mut gate = MemoryGate::new(13 * GIB);
            assert_eq!(gate.check(at(100), &FINE), None);
            assert_eq!(gate.check(at(101), &bad), Some(block));
            let after = Reading { swapped_out: bad.swapped_out, ..FINE };
            assert_eq!(gate.check(at(160), &after), Some(block), "still cooling down");
            assert_eq!(gate.check(at(161), &after), None);
        }
    }

    #[test]
    fn swapping_that_happened_while_nobody_looked_does_not_block() {
        let mut gate = MemoryGate::new(13 * GIB);
        assert_eq!(gate.check(at(100), &FINE), None);
        let later = Reading { swapped_out: 99, ..FINE };
        assert_eq!(gate.check(at(700), &later), None);
        assert_eq!(gate.check(at(701), &Reading { swapped_out: 100, ..FINE }), Some(Block::SwapOut));
    }

    #[test]
    fn settings_parse_and_zero_seconds_disables() {
        let window = |raw| HoldPolicy::parse(raw).map(|p| p.window);
        assert_eq!(window(None), Some(DEFAULT_WINDOW));
        assert_eq!(window(Some("  ")), Some(DEFAULT_WINDOW));
        assert_eq!(window(Some("45")), Some(at(45)));
        assert_eq!(window(Some("0")), None);
        assert_eq!(window(Some("soon")), Some(DEFAULT_WINDOW));
        assert_eq!(window(Some("-1")), Some(DEFAULT_WINDOW));
        assert_eq!(MemoryGate::default_min_headroom(128 * GIB), 128 * GIB / 10);
        assert_eq!(MemoryGate::default_min_headroom(64 * GIB), 8 * GIB);
    }

    #[test]
    fn this_mac_can_be_read() {
        let r = read_machine();
        let ram: u64 = sysctl(c"hw.memsize").unwrap();
        assert!(r.headroom > 0 && r.headroom < ram, "{r:?}");
        assert!(r.wired < ram, "{r:?}");
        assert!(continuous_time() > Duration::ZERO);
        assert_eq!(sysctl::<u32>(c"kern.no_such_name"), None);
    }

    fn fake(window: Duration, max_pinned: u64) -> (Arc<GpuResidency>, Arc<Mutex<Reading>>) {
        let mac = Arc::new(Mutex::new(FINE));
        let reader = mac.clone();
        let read = Box::new(move || *lock(&reader));
        (GpuResidency::new(HoldPolicy { window }, max_pinned, MemoryGate::new(13 * GIB), read), mac)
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
        let (r, _mac) = fake(Duration::from_millis(1), u64::MAX);
        for releases in 1..=2 {
            let work = r.begin_work();
            assert_eq!(r.snapshot()["state"], "active");
            drop(work);
            wait_for_state(&r, HoldState::Released(ReleaseReason::IdleWindow));
            assert_eq!(r.snapshot()["idle_releases"], releases);
        }
        assert_eq!(r.snapshot()["blocked_releases"], 0);
    }

    #[test]
    fn thread_releases_an_idle_hold_when_the_mac_runs_short() {
        for (bad, block) in [
            (Reading { pressure: true, ..FINE }, Block::Pressure),
            (Reading { headroom: GIB, ..FINE }, Block::LowMemory),
            (Reading { swapped_out: 8, ..FINE }, Block::SwapOut),
        ] {
            let (r, mac) = fake(at(60), u64::MAX);
            drop(r.begin_work());
            assert_eq!(r.snapshot()["state"], "holding");
            *lock(&mac) = bad;
            wait_for_state(&r, HoldState::Released(ReleaseReason::Blocked(block)));
            assert_eq!(r.snapshot()["blocked_releases"], 1);
            // The next request runs, and is not held afterwards.
            drop(r.begin_work());
            assert_eq!(r.snapshot()["release_reason"], block.name());
        }
    }

    #[test]
    fn thread_gives_up_when_macos_does_not_keep_the_memory() {
        let (r, mac) = fake(at(60), u64::MAX);
        lock(&r.shared.status).pinned_bytes = GIB;
        drop(r.begin_work());
        lock(&mac).wired = 0;
        let deadline = Instant::now() + at(20);
        while r.snapshot()["state"] == "holding" {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(10));
        }
        // A machine loaded enough to delay the beat by a second reports it as late instead.
        if r.snapshot()["release_reason"] != "overslept" {
            assert_eq!(r.snapshot()["state"], "ineffective");
            drop(r.begin_work());
            assert_eq!(r.snapshot()["state"], "ineffective");
        }
    }

    #[test]
    fn a_model_over_the_pin_limit_is_never_held_idle() {
        let (r, _mac) = fake(at(60), GIB);
        lock(&r.shared.status).pinned_bytes = GIB + 1;
        drop(r.begin_work());
        assert_eq!(r.snapshot()["release_reason"], "too_large");
    }

    fn pinned(r: &GpuResidency) -> u64 {
        lock(&r.shared.status).pinned_bytes
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU"]
    fn sets_keep_live_buffers_and_let_go_of_dropped_ones() {
        const LEN: usize = 64 << 20;
        let ctx = crate::metal::MetalContext::new().unwrap();
        let r = ctx.residency().expect("macOS 15 or newer").clone();
        let mut kept = ctx.keep_resident(ResidentGroup::Drafter, || {
            let stage = ctx.alloc_shared_bytes(&vec![7u8; LEN]).unwrap();
            let kept = ctx.alloc_private(LEN).unwrap();
            ctx.blit_copy_many(&[(&stage, &kept, LEN)]).unwrap();
            kept
        });
        assert_eq!(pinned(&r), LEN as u64, "the staging buffer must not be kept");

        // A hot reload replaces the buffer: the old one is freed, not leaked by the set.
        let before = ctx.current_allocated_bytes();
        ctx.keep_resident(ResidentGroup::Drafter, || kept = ctx.alloc_private(LEN / 2).unwrap());
        assert_eq!(pinned(&r), LEN as u64 / 2);
        assert!(ctx.current_allocated_bytes() <= before - LEN / 2);

        // A running hold and its release leave the buffers usable.
        drop(r.begin_work());
        lock(&r.shared.groups).iter().for_each(|g| g.set.endResidency());
        ctx.blit_zero_many(&[(&kept, 0, LEN / 2)]).unwrap();
        ctx.keep_resident(ResidentGroup::Drafter, || drop(kept));
        assert_eq!(pinned(&r), 0);
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU"]
    fn threads_loading_side_by_side_each_keep_their_own_buffers() {
        use std::sync::Barrier;
        const LEN: usize = 1 << 20;
        /// Metal objects are thread-safe; `Retained` just does not say so.
        struct Loaded(#[allow(dead_code)] Vec<crate::metal::Buffer>);
        unsafe impl Send for Loaded {}

        let ctx = crate::metal::MetalContext::new().unwrap();
        let r = ctx.residency().expect("macOS 15 or newer").clone();
        let both_inside = Barrier::new(3);
        let load = |group, buffers: usize| {
            ctx.keep_resident(group, || {
                both_inside.wait();
                Loaded((0..buffers).map(|_| ctx.alloc_private(LEN).unwrap()).collect())
            })
        };
        let (engine, more_engine, drafter) = thread::scope(|s| {
            let engine = s.spawn(|| load(ResidentGroup::Engine, 40));
            let more = s.spawn(|| load(ResidentGroup::Engine, 20));
            let drafter = s.spawn(|| load(ResidentGroup::Drafter, 10));
            (engine.join().unwrap(), more.join().unwrap(), drafter.join().unwrap())
        });
        assert_eq!(pinned(&r), 70 * LEN as u64, "no buffer may be lost");
        // Dropping the drafter frees exactly its own buffers.
        ctx.keep_resident(ResidentGroup::Drafter, || drop(drafter));
        assert_eq!(pinned(&r), 60 * LEN as u64, "no buffer may land in another thread's group");
        // A scope inside another one keeps its own buffers too.
        let nested = ctx.keep_resident(ResidentGroup::Engine, || {
            let outer = ctx.alloc_private(LEN).unwrap();
            let inner = ctx.keep_resident(ResidentGroup::Drafter, || ctx.alloc_private(LEN).unwrap());
            (outer, inner, ctx.alloc_private(LEN).unwrap())
        });
        let sizes = |id| lock(&r.shared.groups).iter().find(|g| g.id == id).unwrap().set.allocationCount();
        assert_eq!((sizes(ResidentGroup::Engine), sizes(ResidentGroup::Drafter)), (62, 1));
        drop((engine, more_engine, nested));
    }

    /// The real thing on 2 GiB: real beats, real counters, and a hold that macOS lets lapse.
    #[test]
    #[ignore = "requires Apple Silicon Metal 3.2 GPU"]
    fn wired_counter_tells_a_working_hold_from_a_lost_one() {
        let ctx = crate::metal::MetalContext::new().unwrap();
        let r = ctx.residency().expect("macOS 15 or newer").clone();
        let buf = ctx.keep_resident(ResidentGroup::Engine, || ctx.alloc_private(2 << 30).unwrap());
        ctx.blit_zero_many(&[(&buf, 0, 2 << 30)]).unwrap();
        drop(r.begin_work());
        thread::sleep(at(4));
        assert_eq!(held(BEAT, own_wired_bytes(), pinned(&r)), Held::Yes, "{}", r.snapshot());
        assert_eq!(r.snapshot()["state"], "holding", "{}", r.snapshot());
        // Without beats the memory goes, and the counter shows it.
        let paused = lock(&r.shared.groups);
        thread::sleep(at(4));
        assert_eq!(held(BEAT, own_wired_bytes(), GIB * 2), Held::LostOnTime);
        drop(paused);
        wait_for_state(&r, HoldState::Released(ReleaseReason::Overslept));
        drop(r.begin_work());
        assert_eq!(r.snapshot()["state"], "holding");
        assert!(own_wired_bytes() >= 2 << 30);
    }
}
