//! Runs prompt encoding away from the async workers, a few jobs at a time.
//!
//! Encoding is CPU work whose length the client controls. Run inside a request handler it holds a
//! tokio worker, and once every worker is held nothing else on the server moves: no `/health`, no
//! live streams.

use std::sync::Arc;

use para_core::BackendError;
use tokio::sync::Semaphore;

use crate::tekken::TekkenTokenizer;

/// Jobs that may run at once. Further ones wait in arrival order, holding no thread.
const MAX_RUNNING: usize = 4;

/// Up to this much text is encoded in place, in about a millisecond. The hand-off to another thread
/// would be cheap; the point is that short requests do not queue behind huge ones.
const INLINE_MAX_BYTES: usize = 4096;

pub struct EncodePool {
    tokenizer: Arc<TekkenTokenizer>,
    pub(crate) running: Arc<Semaphore>,
}

impl EncodePool {
    pub fn new(tokenizer: Arc<TekkenTokenizer>) -> Self {
        Self {
            tokenizer,
            running: Arc::new(Semaphore::new(MAX_RUNNING)),
        }
    }

    /// Run `job`, which will encode about `text_bytes` of text.
    ///
    /// Dropping the returned future, as the server does when a client disconnects, means a job that
    /// is still waiting never starts. A job that has started cannot be interrupted: it finishes, its
    /// result is discarded, and it counts against the limit until then.
    pub async fn run<T: Send + 'static>(
        &self,
        text_bytes: usize,
        job: impl FnOnce(&TekkenTokenizer) -> T + Send + 'static,
    ) -> Result<T, BackendError> {
        if text_bytes <= INLINE_MAX_BYTES {
            return Ok(job(&self.tokenizer));
        }
        let permit = self
            .running
            .clone()
            .acquire_owned()
            .await
            .expect("the semaphore is never closed");
        let tokenizer = self.tokenizer.clone();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            job(&TekkenTokenizer::clone(&tokenizer))
        })
        .await
        .map_err(|_| BackendError::internal("prompt encoding failed"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    const LARGE: usize = INLINE_MAX_BYTES + 1;

    fn pool() -> Arc<EncodePool> {
        Arc::new(EncodePool::new(Arc::new(TekkenTokenizer::synthetic_v15())))
    }

    /// Occupy every running slot. Each job ends when its sender is used or dropped.
    async fn fill(pool: &Arc<EncodePool>) -> Vec<mpsc::Sender<()>> {
        let mut release = Vec::new();
        for _ in 0..MAX_RUNNING {
            let (tx, rx) = mpsc::channel::<()>();
            let (started_tx, started_rx) = tokio::sync::oneshot::channel();
            let pool = pool.clone();
            tokio::spawn(async move {
                pool.run(LARGE, move |_| {
                    let _ = started_tx.send(());
                    let _ = rx.recv();
                })
                .await
            });
            started_rx.await.unwrap();
            release.push(tx);
        }
        release
    }

    // These tests use tokio's single-threaded runtime, so a job on the async worker would hang them.

    #[tokio::test]
    async fn large_jobs_leave_the_async_worker_free_and_are_limited() {
        let pool = pool();
        let release = fill(&pool).await;
        let extra = pool.run(LARGE, |_| 7);
        tokio::pin!(extra);
        assert!(tokio::time::timeout(Duration::from_millis(50), &mut extra).await.is_err());
        drop(release);
        assert_eq!(extra.await.unwrap(), 7);
    }

    #[tokio::test]
    async fn small_jobs_do_not_wait_for_large_ones() {
        let pool = pool();
        let _release = fill(&pool).await;
        assert_eq!(pool.run(INLINE_MAX_BYTES, |_| 7).await.unwrap(), 7);
    }

    #[tokio::test]
    async fn job_never_starts_once_its_caller_has_gone() {
        let pool = pool();
        let release = fill(&pool).await;
        let runs = Arc::new(AtomicUsize::new(0));
        let job = |runs: &Arc<AtomicUsize>| {
            let runs = runs.clone();
            move |_: &TekkenTokenizer| runs.fetch_add(1, Ordering::SeqCst)
        };
        let gone = tokio::time::timeout(Duration::from_millis(20), pool.run(LARGE, job(&runs)));
        assert!(gone.await.is_err());
        drop(release);
        assert_eq!(pool.run(LARGE, job(&runs)).await.unwrap(), 0, "the abandoned job ran");
    }

    #[tokio::test]
    async fn abandoned_running_job_keeps_its_slot_until_it_ends() {
        let pool = pool();
        let mut release = fill(&pool).await;
        release.truncate(1);
        while pool.running.available_permits() < MAX_RUNNING - 1 {
            tokio::task::yield_now().await;
        }
        let (tx, rx) = mpsc::channel::<()>();
        let abandoned = pool.run(LARGE, move |_| rx.recv());
        assert!(tokio::time::timeout(Duration::from_millis(20), abandoned).await.is_err());
        assert_eq!(pool.running.available_permits(), MAX_RUNNING - 2);
        drop(tx);
        while pool.running.available_permits() < MAX_RUNNING - 1 {
            tokio::task::yield_now().await;
        }
    }

    #[tokio::test]
    async fn panicking_job_is_an_error_and_frees_its_slot() {
        let pool = pool();
        for _ in 0..MAX_RUNNING + 1 {
            let err = pool.run(LARGE, |_| panic!("expected by this test")).await.unwrap_err();
            assert_eq!(err.status.as_u16(), 500);
        }
        assert_eq!(pool.running.available_permits(), MAX_RUNNING);
    }
}
