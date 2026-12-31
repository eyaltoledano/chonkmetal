//! Block-parallel direct-I/O weight loader.
//!
//! A fixed pool of workers pulls page-aligned file blocks off a precomputed job list, reads each
//! one with `pread` into its own bounce buffer (`F_NOCACHE`: pages already cached are used, but
//! ~49 GiB of weights are never added to the page cache), and copies the tensor bytes to their
//! aligned Metal offsets. Extra memory is `WORKERS * BLOCK_BYTES`, however slow the disk is.
//!
//! Jobs marked `early` are read first, so startup work that only needs those tensors can overlap
//! the rest of the read. [`LoadPhase`] is the whole lifecycle; every transition goes through
//! [`LoadPhase::on`].

use std::fs::File;
use std::ops::Range;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Context, Result};
use memmap2::MmapMut;
use objc2_metal::MTLBuffer;

use crate::metal::Buffer;

/// Direct reads need page-aligned offsets, lengths, and memory (16 KiB on Apple Silicon).
const PAGE: usize = 16 * 1024;
/// Segments closer than this are read together; the gap bytes are cheaper than another request.
const MERGE_GAP: usize = 64 * 1024;
pub const BLOCK_BYTES: usize = 4 * 1024 * 1024;
pub const WORKERS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadPhase {
    /// Reading the tensors that other startup work waits for.
    Early,
    /// Early tensors are in place; the remaining tensors are still being read.
    Rest,
    /// Every byte is in place.
    Complete,
    /// A read failed. Buffers hold partial data and must not be used.
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadEvent {
    EarlyDone,
    AllDone,
    WorkerFailed,
}

impl LoadPhase {
    pub fn on(self, event: LoadEvent) -> Result<Self> {
        use {LoadEvent as E, LoadPhase as P};
        match (self, event) {
            (P::Early, E::EarlyDone) => Ok(P::Rest),
            (P::Rest, E::AllDone) => Ok(P::Complete),
            (P::Early | P::Rest, E::WorkerFailed) => Ok(P::Failed),
            _ => bail!("illegal weight-load transition: {event:?} in phase {self:?}"),
        }
    }
}

/// One tensor's trip from a shard file to a destination buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    pub src_off: usize,
    pub dst: usize,
    pub dst_off: usize,
    pub len: usize,
    pub early: bool,
}

impl Segment {
    fn src_end(&self) -> usize {
        self.src_off + self.len
    }
}

/// Destination memory for [`ShardLoad::start`], kept alive until the workers have exited.
pub struct Dst {
    addr: *mut u8,
    len: usize,
    _keep: Option<Buffer>,
}

// Workers write disjoint ranges (checked in `start`), and Metal buffers may be retained, released,
// and written through `contents()` from any thread.
unsafe impl Send for Dst {}
unsafe impl Sync for Dst {}

impl Dst {
    pub fn from_buffer(buf: &Buffer) -> Self {
        Self {
            addr: buf.contents().as_ptr().cast(),
            len: buf.length(),
            _keep: Some(buf.clone()),
        }
    }

    #[cfg(test)]
    fn from_slice(s: &mut [u8]) -> Self {
        Self {
            addr: s.as_mut_ptr(),
            len: s.len(),
            _keep: None,
        }
    }
}

/// A shard file and the segments to read from it.
pub struct Source<R> {
    pub name: String,
    pub reader: R,
    pub file_len: usize,
    pub segments: Vec<Segment>,
}

/// Open a shard for uncached reads, refusing one whose size changed since its header was parsed.
pub fn open_direct(path: &Path, expected_len: usize) -> Result<File> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let len = file.metadata()?.len();
    ensure!(
        len == expected_len as u64,
        "{} changed size while loading ({len} bytes, expected {expected_len})",
        path.display()
    );
    // Best effort: on a filesystem that refuses these the reads are merely cached.
    unsafe {
        libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
        libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0);
    }
    Ok(file)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Job {
    source: usize,
    off: usize,
    len: usize,
    segs: Range<usize>,
    early: bool,
}

/// Split `segs` (sorted by `src_off`, non-overlapping) into page-aligned reads of `<= block` bytes.
fn plan_blocks(segs: &[Segment], file_len: usize, block: usize) -> Vec<(usize, usize, Range<usize>)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < segs.len() {
        let mut j = i + 1;
        while j < segs.len() && segs[j].src_off - segs[j - 1].src_end() <= MERGE_GAP {
            j += 1;
        }
        let run = &segs[i..j];
        let stop = run[run.len() - 1].src_end().next_multiple_of(PAGE).min(file_len);
        let mut off = run[0].src_off / PAGE * PAGE;
        while off < stop {
            let len = block.min(stop - off);
            let first = i + run.partition_point(|s| s.src_end() <= off);
            let last = i + run.partition_point(|s| s.src_off < off + len);
            if first < last {
                out.push((off, len, first..last));
            }
            off += len;
        }
        i = j;
    }
    out
}

struct Progress {
    phase: LoadPhase,
    early_left: usize,
    left: usize,
    error: Option<String>,
    completed_at: Option<Instant>,
}

impl Progress {
    /// Fire the events that are due. The initial call covers loads with no early (or no) jobs.
    fn advance(&mut self) -> Result<()> {
        if self.phase == LoadPhase::Early && self.early_left == 0 {
            self.phase = self.phase.on(LoadEvent::EarlyDone)?;
        }
        if self.phase == LoadPhase::Rest && self.left == 0 {
            self.phase = self.phase.on(LoadEvent::AllDone)?;
            self.completed_at = Some(Instant::now());
        }
        Ok(())
    }
}

struct Status {
    progress: Mutex<Progress>,
    changed: Condvar,
    abort: AtomicBool,
}

impl Status {
    fn job_done(&self, early: bool) -> Result<()> {
        let mut p = self.progress.lock().unwrap();
        p.left -= 1;
        p.early_left -= usize::from(early);
        let before = p.phase;
        p.advance()?;
        if p.phase != before {
            self.changed.notify_all();
        }
        Ok(())
    }

    /// The first failure wins; workers that fail after it have nothing to add.
    fn fail(&self, error: String) {
        self.abort.store(true, Ordering::Relaxed);
        let mut p = self.progress.lock().unwrap();
        if let Ok(next) = p.phase.on(LoadEvent::WorkerFailed) {
            p.phase = next;
            p.error = Some(error);
        }
        self.changed.notify_all();
    }

    fn wait(&self, done: impl Fn(LoadPhase) -> bool) -> Result<()> {
        let mut p = self.progress.lock().unwrap();
        while p.phase != LoadPhase::Failed && !done(p.phase) {
            p = self.changed.wait(p).unwrap();
        }
        match &p.error {
            Some(e) => Err(anyhow!("weight load failed: {e}")),
            None => Ok(()),
        }
    }
}

struct Work<R> {
    sources: Vec<Source<R>>,
    /// Per source: `[rest, early]` segments, each sorted by `src_off`.
    segs: Vec<[Vec<Segment>; 2]>,
    dsts: Vec<Dst>,
    jobs: Vec<Job>,
    next: AtomicUsize,
    block: usize,
}

impl<R: FileExt> Work<R> {
    fn run(&self, status: &Status) -> Result<()> {
        let mut bounce = MmapMut::map_anon(self.block).context("failed to map a read buffer")?;
        while !status.abort.load(Ordering::Relaxed) {
            let Some(job) = self.jobs.get(self.next.fetch_add(1, Ordering::Relaxed)) else {
                break;
            };
            let src = &self.sources[job.source];
            let block = &mut bounce[..job.len];
            // Retries short reads and EINTR; end-of-file before `job.len` bytes is an error.
            src.reader
                .read_exact_at(block, job.off as u64)
                .with_context(|| {
                    format!("{}: reading {} bytes at offset {}", src.name, job.len, job.off)
                })?;
            for s in &self.segs[job.source][usize::from(job.early)][job.segs.clone()] {
                let from = s.src_off.max(job.off);
                let to = s.src_end().min(job.off + job.len);
                let part = &block[from - job.off..to - job.off];
                // In bounds and disjoint from every other segment: checked in `start`.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        part.as_ptr(),
                        self.dsts[s.dst].addr.add(s.dst_off + (from - s.src_off)),
                        part.len(),
                    );
                }
            }
            status.job_done(job.early)?;
        }
        Ok(())
    }
}

/// Handle to a load in progress. Dropping it cancels the remaining reads and joins the workers.
pub struct ShardLoad {
    status: Arc<Status>,
    workers: Vec<JoinHandle<()>>,
    started: Instant,
    bytes: usize,
}

impl ShardLoad {
    pub fn start<R: FileExt + Send + Sync + 'static>(
        mut sources: Vec<Source<R>>,
        dsts: Vec<Dst>,
        workers: usize,
        block: usize,
    ) -> Result<Self> {
        ensure!(
            workers > 0 && block > 0 && block % PAGE == 0,
            "invalid load configuration: {workers} workers, {block}-byte blocks"
        );
        let mut segs = Vec::with_capacity(sources.len());
        let mut jobs = Vec::new();
        let mut written: Vec<(usize, usize, usize)> = Vec::new();
        for (source, src) in sources.iter_mut().enumerate() {
            src.segments.retain(|s| s.len > 0);
            src.segments.sort_by_key(|s| s.src_off);
            for s in &src.segments {
                ensure!(
                    s.src_end() <= src.file_len && s.dst_off + s.len <= dsts[s.dst].len,
                    "{}: tensor range {s:?} is out of bounds",
                    src.name
                );
                written.push((s.dst, s.dst_off, s.len));
            }
            for w in src.segments.windows(2) {
                ensure!(
                    w[0].src_end() <= w[1].src_off,
                    "{}: overlapping tensors in header ({:?} and {:?})",
                    src.name,
                    w[0],
                    w[1]
                );
            }
            let (early, rest): (Vec<_>, Vec<_>) = src.segments.iter().partition(|s| s.early);
            let classes = [rest, early];
            for (class, list) in classes.iter().enumerate() {
                for (off, len, range) in plan_blocks(list, src.file_len, block) {
                    jobs.push(Job { source, off, len, segs: range, early: class == 1 });
                }
            }
            segs.push(classes);
        }
        written.sort_unstable();
        ensure!(
            written.windows(2).all(|w| w[0].0 != w[1].0 || w[0].1 + w[0].2 <= w[1].1),
            "overlapping destination ranges in load plan"
        );
        jobs.sort_by_key(|j| !j.early);

        let mut progress = Progress {
            phase: LoadPhase::Early,
            early_left: jobs.iter().filter(|j| j.early).count(),
            left: jobs.len(),
            error: None,
            completed_at: None,
        };
        progress.advance()?;
        let mut load = Self {
            status: Arc::new(Status {
                progress: Mutex::new(progress),
                changed: Condvar::new(),
                abort: AtomicBool::new(false),
            }),
            workers: Vec::with_capacity(workers),
            started: Instant::now(),
            bytes: written.iter().map(|w| w.2).sum(),
        };
        let work = Arc::new(Work { sources, segs, dsts, jobs, next: AtomicUsize::new(0), block });
        for i in 0..workers {
            let (work, status) = (work.clone(), load.status.clone());
            let handle = std::thread::Builder::new()
                .name(format!("chonkmetal-load-{i}"))
                .spawn(move || {
                    let run = std::panic::AssertUnwindSafe(|| work.run(&status));
                    match std::panic::catch_unwind(run) {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => status.fail(format!("{e:#}")),
                        Err(_) => status.fail("a load worker panicked".to_string()),
                    }
                })
                .context("failed to spawn a load worker")?;
            load.workers.push(handle);
        }
        Ok(load)
    }

    /// Block until every `early` segment is in place.
    pub fn wait_early(&self) -> Result<()> {
        self.status.wait(|p| p != LoadPhase::Early)
    }

    /// Block until every byte is in place. Returns the bytes read and how long that took, which
    /// is less than the time since `start` if the read finished before this call.
    pub fn finish(self) -> Result<(usize, Duration)> {
        self.status.wait(|p| p == LoadPhase::Complete)?;
        let done = self.status.progress.lock().unwrap().completed_at;
        let took = done.map_or(Duration::ZERO, |t| t.saturating_duration_since(self.started));
        Ok((self.bytes, took))
    }
}

impl Drop for ShardLoad {
    fn drop(&mut self) {
        self.status.abort.store(true, Ordering::Relaxed);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    #[test]
    fn phase_machine_accepts_only_the_listed_transitions() {
        use {LoadEvent::*, LoadPhase::*};
        for phase in [Early, Rest, Complete, Failed] {
            for event in [EarlyDone, AllDone, WorkerFailed] {
                let want = match (phase, event) {
                    (Early, EarlyDone) => Some(Rest),
                    (Rest, AllDone) => Some(Complete),
                    (Early | Rest, WorkerFailed) => Some(Failed),
                    _ => None,
                };
                assert_eq!(phase.on(event).ok(), want, "{phase:?} + {event:?}");
            }
        }
    }

    /// In-memory file with injectable misbehaviour.
    #[derive(Default)]
    struct FakeFile {
        data: Vec<u8>,
        /// Every read returns at most this many bytes, and every third one fails with EINTR.
        max_read: Option<usize>,
        /// Reads at or past this offset wait until the flag is set.
        gate: Option<(u64, Arc<AtomicBool>)>,
        reads: Arc<AtomicUsize>,
    }

    impl FileExt for FakeFile {
        fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
            let n = self.reads.fetch_add(1, Ordering::Relaxed);
            if let Some((from, open)) = &self.gate {
                while offset >= *from && !open.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            if self.max_read.is_some() && n % 3 == 0 {
                return Err(io::ErrorKind::Interrupted.into());
            }
            let rest = &self.data[(offset as usize).min(self.data.len())..];
            let len = rest.len().min(buf.len()).min(self.max_read.unwrap_or(usize::MAX));
            buf[..len].copy_from_slice(&rest[..len]);
            Ok(len)
        }

        fn write_at(&self, _: &[u8], _: u64) -> io::Result<usize> {
            unreachable!()
        }
    }

    fn pattern(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 2654435761 >> 7) as u8).collect()
    }

    fn source(reader: FakeFile, segments: &[Segment]) -> Source<FakeFile> {
        let file_len = reader.data.len();
        Source { name: "shard".into(), reader, file_len, segments: segments.to_vec() }
    }

    fn seg(src_off: usize, dst: usize, dst_off: usize, len: usize, early: bool) -> Segment {
        Segment { src_off, dst, dst_off, len, early }
    }

    #[test]
    fn every_byte_lands_despite_odd_offsets_short_reads_and_eintr() {
        // Odd header, tensors of awkward sizes, every third one early.
        let sizes = [1, 5, 300_000, 0, 17, PAGE, 3 * PAGE + 1, 90_001, 2, 700_000];
        let mut segs = Vec::new();
        let (mut src_off, mut cursor) = (20_461, [0usize; 2]);
        for (i, &len) in sizes.iter().enumerate() {
            let early = i % 3 == 0;
            let dst = usize::from(early);
            segs.push(seg(src_off, dst, cursor[dst], len, early));
            cursor[dst] = (cursor[dst] + len).next_multiple_of(256);
            src_off += len;
        }
        for max_read in [None, Some(4097)] {
            for (workers, block) in [(1, PAGE), (5, 4 * PAGE), (3, 1 << 20)] {
                let data = pattern(src_off);
                let file = FakeFile { data: data.clone(), max_read, ..Default::default() };
                let mut out = [vec![0u8; cursor[0]], vec![0u8; cursor[1]]];
                let dsts = out.iter_mut().map(|v| Dst::from_slice(v)).collect();
                let load =
                    ShardLoad::start(vec![source(file, &segs)], dsts, workers, block).unwrap();
                let (bytes, _) = load.finish().unwrap();
                assert_eq!(bytes, sizes.iter().sum::<usize>());
                for s in &segs {
                    assert!(
                        out[s.dst][s.dst_off..s.dst_off + s.len] == data[s.src_off..s.src_end()],
                        "{s:?} workers={workers} block={block} max_read={max_read:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn early_tensors_are_ready_while_the_rest_is_still_blocked() {
        let gate = Arc::new(AtomicBool::new(false));
        let data = pattern(40 * PAGE);
        let file = FakeFile {
            data: data.clone(),
            gate: Some((20 * PAGE as u64, gate.clone())),
            ..Default::default()
        };
        let segs = [seg(20 * PAGE, 0, 0, 20 * PAGE, false), seg(7, 1, 0, PAGE, true)];
        let mut out = [vec![0u8; 20 * PAGE], vec![0u8; PAGE]];
        let dsts = out.iter_mut().map(|v| Dst::from_slice(v)).collect();
        let load = ShardLoad::start(vec![source(file, &segs)], dsts, 2, PAGE).unwrap();
        load.wait_early().unwrap();
        assert_eq!(load.status.progress.lock().unwrap().phase, LoadPhase::Rest);
        gate.store(true, Ordering::Relaxed);
        load.finish().unwrap();
        assert!(out[1] == data[7..7 + PAGE] && out[0] == data[20 * PAGE..]);
    }

    #[test]
    fn truncated_shard_fails_with_its_name_and_offset() {
        for early in [true, false] {
            let mut src = source(
                FakeFile { data: pattern(3 * PAGE), ..Default::default() },
                &[seg(0, 0, 0, 8 * PAGE, early)],
            );
            src.file_len = 8 * PAGE; // the size its header promised
            let mut out = vec![0u8; 8 * PAGE];
            let load =
                ShardLoad::start(vec![src], vec![Dst::from_slice(&mut out)], 4, PAGE).unwrap();
            if early {
                assert!(load.wait_early().is_err());
            }
            let err = load.finish().unwrap_err().to_string();
            assert!(err.contains("shard: reading 16384 bytes at offset"), "{err}");
        }
    }

    #[test]
    fn real_files_load_and_a_resized_shard_is_refused() {
        let path = std::env::temp_dir().join(format!("chonk-shard-{}", uuid::Uuid::new_v4()));
        let data = pattern(5 * PAGE + 123);
        std::fs::write(&path, &data).unwrap();
        let err = open_direct(&path, data.len() + 1).unwrap_err().to_string();
        assert!(err.contains("changed size while loading"), "{err}");

        let segment = seg(11, 0, 0, data.len() - 11, false);
        let src = Source {
            name: "file".into(),
            reader: open_direct(&path, data.len()).unwrap(),
            file_len: data.len(),
            segments: vec![segment],
        };
        let mut out = vec![0u8; segment.len];
        let dsts = vec![Dst::from_slice(&mut out)];
        ShardLoad::start(vec![src], dsts, 2, 2 * PAGE).unwrap().finish().unwrap();
        assert!(out == data[11..]);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn dropping_the_handle_cancels_outstanding_reads() {
        let gate = Arc::new(AtomicBool::new(false));
        let reads = Arc::new(AtomicUsize::new(0));
        let file = FakeFile {
            data: pattern(100 * PAGE),
            gate: Some((0, gate.clone())),
            reads: reads.clone(),
            ..Default::default()
        };
        let mut out = vec![0u8; 100 * PAGE];
        let dsts = vec![Dst::from_slice(&mut out)];
        let segs = [seg(0, 0, 0, 100 * PAGE, false)];
        let load = ShardLoad::start(vec![source(file, &segs)], dsts, 3, PAGE).unwrap();
        while reads.load(Ordering::Relaxed) < 3 {
            std::thread::sleep(Duration::from_millis(1));
        }
        // A stalled disk leaves one block per worker outstanding, never a growing queue.
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(reads.load(Ordering::Relaxed), 3);
        load.status.abort.store(true, Ordering::Relaxed);
        gate.store(true, Ordering::Relaxed);
        drop(load);
        assert_eq!(reads.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn rejects_overlapping_or_out_of_bounds_ranges() {
        let start = |segs: &[Segment]| {
            let mut out = vec![0u8; 4 * PAGE];
            let file = FakeFile { data: pattern(4 * PAGE), ..Default::default() };
            ShardLoad::start(vec![source(file, segs)], vec![Dst::from_slice(&mut out)], 1, PAGE)
                .and_then(|l| l.finish())
                .map(|_| ())
                .map_err(|e| e.to_string())
        };
        let err = start(&[seg(0, 0, 0, 100, false), seg(99, 0, 256, 100, false)]).unwrap_err();
        assert!(err.contains("overlapping tensors in header"), "{err}");
        let err = start(&[seg(0, 0, 0, 100, false), seg(100, 0, 99, 100, true)]).unwrap_err();
        assert!(err.contains("overlapping destination"), "{err}");
        let err = start(&[seg(4 * PAGE - 1, 0, 0, 2, false)]).unwrap_err();
        assert!(err.contains("out of bounds"), "{err}");
        let err = start(&[seg(0, 0, 4 * PAGE - 1, 2, false)]).unwrap_err();
        assert!(err.contains("out of bounds"), "{err}");
        start(&[]).unwrap();
    }
}
