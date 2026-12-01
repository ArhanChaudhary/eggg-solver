//! Minimal parallel helpers over std threads, with a one-thread fallback for targets that
//! cannot start threads (wasm32 without the `atomics` feature, e.g. `wasm32-wasip1`): there,
//! every worker pool runs its body once on the calling thread, and the solver's watchdog
//! (deadline and stop checks) is polled from the searches' abort checks instead of running on
//! a thread of its own.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

static THREADS: AtomicUsize = AtomicUsize::new(0);

/// Whether this build can start threads at all (false on wasm32 without threads, i.e.
/// `cfg(no_threads)`, set by build.rs).
pub const CAN_SPAWN: bool = !cfg!(no_threads);

thread_local! {
    /// Run everything on this thread, as on a target without threads (see [`force_inline`]).
    static INLINE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether worker pools start threads (see [`CAN_SPAWN`] and [`force_inline`]).
#[inline]
pub fn spawns() -> bool {
    CAN_SPAWN && !INLINE.with(|i| i.get())
}

/// Run the worker pools started from this thread on this thread, as on a target without
/// threads (for tests of that mode). The searches poll the watchdog (time limits, external
/// stops) only in builds without threads and in this crate's unit tests, so elsewhere a solve
/// in this mode stops only at `-l` or when its search ends.
#[doc(hidden)]
pub fn force_inline(on: bool) {
    INLINE.with(|i| i.set(on));
}

/// Number of worker threads (set from the command line; defaults to all available cores; 1
/// without threads).
pub fn threads() -> usize {
    if !spawns() {
        return 1;
    }
    match THREADS.load(Ordering::Relaxed) {
        0 => std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        n => n,
    }
}

pub fn set_threads(n: usize) {
    THREADS.store(n, Ordering::Relaxed);
}

/// Run `f` on `n` threads (at least one) and wait for them; without threads, run it once on
/// this thread. `f` must be a worker loop that claims its work from shared state until none
/// is left, so that one call does all of it.
pub fn workers<F>(n: usize, f: F)
where
    F: Fn() + Sync,
{
    if !spawns() {
        f();
        return;
    }
    std::thread::scope(|s| {
        for _ in 0..n.max(1) {
            s.spawn(&f);
        }
    });
}

/// Run each job on a thread of its own and wait for them all; without threads, one after
/// the other on this thread.
pub fn join_all<'a>(jobs: Vec<Box<dyn FnOnce() + Send + 'a>>) {
    if !spawns() {
        jobs.into_iter().for_each(|j| j());
        return;
    }
    std::thread::scope(|s| {
        for j in jobs {
            s.spawn(j);
        }
    });
}

/// A result computed on a thread of its own ([`spawn`]), or already (without threads).
pub enum Task<T> {
    Thread(std::thread::JoinHandle<T>),
    Done(T),
}

/// Start computing `f()` on a new thread; without threads, compute it now.
pub fn spawn<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Task<T> {
    if spawns() {
        Task::Thread(std::thread::spawn(f))
    } else {
        Task::Done(f())
    }
}

impl<T> Task<T> {
    /// The result (`Err` if its thread panicked).
    pub fn join(self) -> std::thread::Result<T> {
        match self {
            Task::Thread(h) => h.join(),
            Task::Done(x) => Ok(x),
        }
    }
}

/// Run `f` on chunks of `0..n` of size `chunk` across all threads.
pub fn for_chunks<F>(n: usize, chunk: usize, f: F)
where
    F: Fn(std::ops::Range<usize>) + Sync,
{
    let next = AtomicUsize::new(0);
    let t = threads().min(n.div_ceil(chunk)).max(1);
    workers(t, || {
        loop {
            let start = next.fetch_add(chunk, Ordering::Relaxed);
            if start >= n {
                break;
            }
            f(start..(start + chunk).min(n));
        }
    });
}

/// Run `body` while `tick` is called about once per millisecond, until it returns true or
/// `body` returns. With threads, `tick` runs on a thread of its own; without, it is called by
/// [`poll`] (every [`POLL_EVERY`] polls), which the searches call where they check their
/// abort flags ([`raised`]).
pub fn with_watchdog<R>(tick: impl Fn() -> bool + Sync, body: impl FnOnce() -> R) -> R {
    if spawns() {
        let done = AtomicBool::new(false);
        return std::thread::scope(|s| {
            s.spawn(|| {
                while !done.load(Ordering::Relaxed) {
                    if tick() {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            });
            let r = body();
            done.store(true, Ordering::Relaxed);
            r
        });
    }
    poll_impl::with(&tick, body)
}

/// Read an abort flag (raised by another thread, or, without threads, by the watchdog that
/// this call may [`poll`]).
#[inline(always)]
pub fn raised(flag: &AtomicBool) -> bool {
    poll();
    flag.load(Ordering::Relaxed)
}

/// Polls per watchdog tick without threads.
pub const POLL_EVERY: u32 = 256;

/// Give the watchdog of [`with_watchdog`] a chance to run: only in builds without threads,
/// and in this crate's unit tests (where [`force_inline`] simulates them); elsewhere nothing.
#[inline(always)]
pub fn poll() {
    #[cfg(any(test, no_threads))]
    poll_impl::poll();
}

#[cfg(any(test, no_threads))]
mod poll_impl {
    use std::cell::Cell;

    type Tick = *const (dyn Fn() -> bool + Sync);

    thread_local! {
        /// The installed tick (valid while its `with` call runs).
        static TICK: Cell<Option<Tick>> = const { Cell::new(None) };
        /// Polls since the last tick.
        static COUNT: Cell<u32> = const { Cell::new(0) };
    }

    /// Restores the previous tick when `with` ends (also when unwinding).
    struct Restore(Option<Tick>);

    impl Drop for Restore {
        fn drop(&mut self) {
            TICK.with(|t| t.set(self.0));
        }
    }

    pub fn with<R>(tick: &(dyn Fn() -> bool + Sync), body: impl FnOnce() -> R) -> R {
        // SAFETY: only the lifetime is erased; `Restore` removes the pointer before `tick`
        // goes out of scope.
        let p: Tick = unsafe {
            std::mem::transmute::<&(dyn Fn() -> bool + Sync), &'static (dyn Fn() -> bool + Sync)>(
                tick,
            )
        };
        let _restore = Restore(TICK.with(|t| t.replace(Some(p))));
        body()
    }

    #[inline]
    pub fn poll() {
        let n = COUNT.with(|c| {
            let n = c.get().wrapping_add(1);
            c.set(n);
            n
        });
        if n.is_multiple_of(super::POLL_EVERY) {
            tick();
        }
    }

    #[cold]
    fn tick() {
        if let Some(p) = TICK.with(|t| t.get()) {
            // SAFETY: see `with`.
            if unsafe { (*p)() } {
                // Done: no more ticks until `with` ends.
                TICK.with(|t| t.set(None));
            }
        }
    }
}

#[cfg(not(any(test, no_threads)))]
mod poll_impl {
    /// Threads disabled by [`super::force_inline`] in a build that does not poll: the tick
    /// runs once (an external stop raised before the start), then never.
    pub fn with<R>(tick: &(dyn Fn() -> bool + Sync), body: impl FnOnce() -> R) -> R {
        tick();
        body()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without threads, the watchdog ticks from the polls of `raised`.
    #[test]
    fn watchdog_ticks_from_polls() {
        force_inline(true);
        let flag = AtomicBool::new(false);
        let ticks = AtomicUsize::new(0);
        let n = with_watchdog(
            || {
                ticks.fetch_add(1, Ordering::Relaxed);
                flag.store(true, Ordering::Relaxed);
                true
            },
            || {
                let mut n = 0;
                while !raised(&flag) {
                    n += 1;
                }
                n
            },
        );
        assert!(n < POLL_EVERY as usize);
        assert_eq!(ticks.load(Ordering::Relaxed), 1);
        // Removed when `with` ends.
        for _ in 0..2 * POLL_EVERY {
            poll();
        }
        assert_eq!(ticks.into_inner(), 1);
        force_inline(false);
    }

    #[test]
    fn chunks_cover_the_range_once() {
        for inline in [false, true] {
            force_inline(inline);
            let hits: Vec<AtomicUsize> = (0..10_000).map(|_| AtomicUsize::new(0)).collect();
            for_chunks(hits.len(), 97, |r| {
                for i in r {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        }
        force_inline(false);
    }
}
