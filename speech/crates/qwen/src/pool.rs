//! Fork/join for repeated, short kernels. Caller runs lane 0. No mutex, queue or allocation
//! per fork. Workers spin while inference is active, then sleep until a caller wakes them.
mod prompt;
use std::{
    cell::{Cell, UnsafeCell},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::*},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

pub fn pin(core: usize) {
    // Synthetic unit tests can ask for more workers than there are allowed
    // CPUs. Do not widen the test runner's mask to reach nonexistent lanes.
    #[cfg(test)]
    if !crate::engine::cores::valid(core) {
        return;
    }
    #[cfg(windows)]
    std::mem::forget(crate::engine::cores::bind(core));
    #[cfg(target_os = "macos")]
    crate::apple::place(core);
    #[cfg(target_os = "linux")]
    unsafe {
        if core >= libc::CPU_SETSIZE as usize {
            return;
        }
        let mut mask: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(core, &mut mask);
        libc::sched_setaffinity(0, std::mem::size_of_val(&mask), &mask);
    }
}
#[repr(align(128))]
struct Flag(AtomicUsize);
struct Work {
    f: unsafe fn(usize, usize),
    ptr: usize,
}
struct Shared {
    work: UnsafeCell<Work>,
    // Each worker listens to exactly one doorbell. A fork signals the
    // bands within its current width, never waking any parked higher lanes.
    // Each entry contains the first worker ID in the band and its bell.
    bells: Vec<(usize, Flag)>,
    done: Vec<Flag>,
    // Do not bill inter-job spin against a visible container CPU quota.
    park_after_job: bool,
    sleep_from: Flag,
}
// Work is published by a release store on start. Only Pool::run writes work,
// and waits on every done flag (acquire) before reusing or dropping it.
unsafe impl Sync for Shared {}
const END: usize = usize::MAX;
const ASLEEP: usize = 1 << (usize::BITS - 1);
fn worker(i: usize, s: Arc<Shared>, band: usize) {
    let mut seen = 0;
    let done = &s.done[i].0;
    let start = &s.bells[band].1.0;
    loop {
        let t = Instant::now();
        let mut spins = 0;
        let seq = loop {
            let seq = start.load(Acquire);
            if seq != seen {
                break seq;
            }
            std::hint::spin_loop();
            spins += 1;
            if spins == 1024 {
                thread::yield_now()
            }
            if s.park_after_job || spins == 4096 {
                spins = 0;
                if s.park_after_job
                    || i >= s.sleep_from.0.load(Relaxed)
                    || t.elapsed() > Duration::from_millis(2)
                {
                    // SeqCst pairs with the sender's fence: either it sees ASLEEP or we see its new job.
                    done.store(seen | ASLEEP, SeqCst);
                    if start.load(SeqCst) == seen {
                        // No periodic wakeups. If the sender missed ASLEEP,
                        // the check above necessarily saw its job. Otherwise
                        // unpark supplies one token even if it runs first.
                        // Spurious returns recheck start; Drop also unparks.
                        thread::park();
                    }
                }
            }
        };
        if seq == END {
            break;
        }
        // Aborting on a panicking worker is preferable to a perpetual spin lock.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            let w = &*s.work.get();
            (w.f)(w.ptr, i);
        }))
        .is_err()
        {
            std::process::abort()
        }
        seen = seq;
        done.store(seen, Release);
    }
}
#[derive(Copy, Clone)]
pub(crate) struct Split {
    p: usize,
    e: usize,
    weight: usize,
}
impl Split {
    pub(crate) fn range(self, i: usize, total: usize) -> (usize, usize) {
        if total <= self.p {
            return (i.min(total), (i + 1).min(total));
        }
        let units = self.p * self.weight + self.e;
        let offset = if i < self.p {
            i * self.weight
        } else {
            self.p * self.weight + i - self.p
        };
        let end = offset + if i < self.p { self.weight } else { 1 };
        (offset * total / units, end * total / units)
    }
}
pub struct Pool {
    split: Split,
    wide: Cell<bool>,
    limit: Cell<usize>,
    prefill_weight: Cell<usize>,
    trial: Option<std::cell::RefCell<prompt::Calibration>>,
    pub(crate) library: bool,
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    seq: Cell<usize>,
}
impl Drop for Pool {
    fn drop(&mut self) {
        for (_, bell) in &self.shared.bells {
            bell.0.store(END, SeqCst);
        }
        for j in self.threads.drain(..) {
            j.thread().unpark();
            let _ = j.join();
        }
    }
}
pub(crate) fn balanced(base: usize) -> usize {
    base.div_ceil(2)
}
pub(crate) fn economy(base: usize) -> usize {
    (base / 3).max(1)
}
// Only the coordinator may hold this; Pool isn't Sync. Width changes
// occur between complete fork/join regions, never in worker closures.
pub(crate) struct Width<'a>(&'a Cell<usize>, usize);
impl Width<'_> {
    pub(crate) fn restore(&self) {
        self.0.set(self.1)
    }
}
impl Drop for Width<'_> {
    fn drop(&mut self) {
        self.restore()
    }
}
impl Pool {
    pub(crate) fn narrow(&self, n: usize) -> Width<'_> {
        let base = self.split.p;
        assert!((balanced(base)..=base).contains(&n) || n == economy(base));
        Width(
            &self.limit,
            self.limit.replace(if n == base { usize::MAX } else { n }),
        )
    }
    // Give up a core to the other phase while it has a competing job.
    pub(crate) fn sleep_from(&self, i: usize) {
        self.shared.sleep_from.0.store(i, Relaxed)
    }
    pub fn new(cpus: &[usize]) -> Self {
        let pool = Self::create(cpus, false, cpus.len()).expect("thread pool");
        pin(cpus[0]);
        pool
    }
    pub(crate) fn for_engine(cpus: &[usize]) -> Result<Self, String> {
        Self::create(cpus, true, cpus.len())
    }
    #[cfg(target_os = "macos")]
    pub(crate) fn default_apple(cpus: &[usize]) -> Result<Self, String> {
        let lanes = crate::apple::prefill_lanes(cpus.len());
        Self::create(&(0..lanes).collect::<Vec<_>>(), true, cpus.len())
    }
    pub(crate) fn create(cpus: &[usize], library: bool, base: usize) -> Result<Self, String> {
        Self::create_inner(cpus, library, base, crate::engine::cores::quota_bound())
    }
    fn create_inner(
        cpus: &[usize],
        library: bool,
        base: usize,
        park_after_job: bool,
    ) -> Result<Self, String> {
        Self::create_placed(cpus, library, base, park_after_job, None)
    }
    pub(crate) fn create_placed(
        cpus: &[usize],
        library: bool,
        base: usize,
        park_after_job: bool,
        groups: Option<&[Vec<usize>]>,
    ) -> Result<Self, String> {
        if cpus.is_empty() {
            return Err("empty core list".into());
        }
        assert!((1..=cpus.len()).contains(&base));
        let mut bands = vec![1, economy(base)];
        bands.extend(balanced(base)..=base);
        bands.dedup();
        let bells = bands
            .into_iter()
            .filter(|&id| id < cpus.len())
            .map(|id| (id, Flag(AtomicUsize::new(0))))
            .collect();
        let shared = Arc::new(Shared {
            work: UnsafeCell::new(Work {
                ptr: 0,
                f: |_, _| {},
            }),
            bells,
            done: cpus.iter().map(|_| Flag(AtomicUsize::new(0))).collect(),
            park_after_job,
            sleep_from: Flag(AtomicUsize::new(usize::MAX)),
        });
        let mut pool = Self {
            library,
            shared,
            wide: Cell::new(false),
            limit: Cell::new(usize::MAX),
            prefill_weight: Cell::new(1),
            trial: None,
            split: Split {
                p: base,
                e: 0,
                weight: 1,
            },
            threads: vec![],
            seq: Cell::new(0),
        };
        for (i, &cpu) in cpus.iter().enumerate().skip(1) {
            let s = pool.shared.clone();
            let group = groups.map(|groups| groups[i].clone());
            pool.threads.push(
                thread::Builder::new()
                    .spawn(move || {
                        let _guard = if let Some(group) = group {
                            Some(crate::engine::cores::bind_group(&group))
                        } else {
                            pin(cpu);
                            None
                        };
                        let band = s.bells.partition_point(|(start, _)| *start <= i) - 1;
                        worker(i, s, band)
                    })
                    .map_err(|e| e.to_string())?,
            );
        }
        Ok(pool)
    }
    /// Auto CLI placement, with one worker per allowed physical core.
    pub fn physical(ids: &[usize]) -> Self {
        #[cfg(any(target_os = "linux", windows))]
        {
            let groups = crate::engine::cores::sibling_groups(ids);
            let pool = Self::create_placed(
                ids,
                false,
                ids.len(),
                crate::engine::cores::quota_bound(),
                Some(&groups),
            )
            .expect("thread pool");
            std::mem::forget(crate::engine::cores::bind_group(&groups[0]));
            pool
        }
        #[cfg(not(any(target_os = "linux", windows)))]
        Self::new(ids)
    }
    /// Laboratory CLI pool. Extra workers wait on a separate doorbell.
    pub fn with_helpers(ids: &[usize], helpers: &[usize], weight: usize) -> Self {
        assert!(!ids.is_empty() && (1..=128).contains(&weight));
        let pool = Self::create(&[ids, helpers].concat(), false, ids.len()).expect("thread pool");
        pool.prefill_weight.set(weight);
        pin(ids[0]);
        pool
    }
    pub(crate) fn during_prefill<T>(&self, f: impl FnOnce() -> T) -> T {
        struct Restore<'a>(&'a Cell<bool>, bool);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let _restore = Restore(&self.wide, self.wide.replace(true));
        f()
    }
    #[inline]
    pub(crate) fn split(&self) -> Split {
        let limit = self.limit.get();
        if limit < self.split.p {
            return Split {
                p: limit,
                e: 0,
                weight: 1,
            };
        }
        if self.wide.get()
            && self.prefill_weight.get() > 0
            && self.split.p + self.split.e < self.threads.len() + 1
        {
            return Split {
                p: self.split.p,
                e: self.threads.len() + 1 - self.split.p,
                weight: self.prefill_weight.get(),
            };
        }
        self.split
    }
    pub fn n(&self) -> usize {
        let split = self.split();
        split.p + split.e
    }
    pub fn run<F: Fn(usize) + Sync>(&self, f: F) {
        let n = self.n();
        if n == 1 {
            return f(0);
        }
        unsafe fn call<F: Fn(usize)>(p: usize, i: usize) {
            unsafe { (&*(p as *const F))(i) }
        }
        let s = &self.shared;
        let seq = (self.seq.get() + 1) & (ASLEEP - 1);
        // A prefill-only worker can have a much older last sequence. Never
        // recycle its value, even after 2^63 forks on a 64-bit machine.
        assert_ne!(seq, 0, "exhausted pool sequence");
        self.seq.set(seq);
        unsafe {
            *s.work.get() = Work {
                f: call::<F>,
                ptr: &f as *const F as usize,
            }
        }
        for (start, bell) in &s.bells {
            if *start >= n {
                break;
            }
            bell.0.store(seq, SeqCst);
        }
        for (i, j) in self.threads[..n - 1].iter().enumerate() {
            if s.done[i + 1].0.load(SeqCst) & ASLEEP != 0 {
                j.thread().unpark();
            }
        }
        let status = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0)));
        for done in &s.done[1..n] {
            let mut spins = 0;
            while done.0.load(Acquire) & !ASLEEP != seq {
                std::hint::spin_loop();
                spins += 1;
                if s.park_after_job || spins == 1024 {
                    thread::yield_now();
                    spins = 0
                }
            }
        }
        if let Err(e) = status {
            std::panic::resume_unwind(e)
        }
    }
    pub fn chunks<T: Send, F: Fn(usize, &mut [T]) + Sync>(
        &self,
        buf: &mut [T],
        chunk: usize,
        f: F,
    ) {
        let len = buf.len();
        assert_eq!(len % chunk, 0);
        let num = len / chunk;
        let split = self.split();
        let p = buf.as_mut_ptr() as usize;
        self.run(|i| {
            let (a, b) = split.range(i, num);
            if a < b {
                f(a, unsafe {
                    std::slice::from_raw_parts_mut((p as *mut T).add(a * chunk), (b - a) * chunk)
                })
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_wake_and_drop() {
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = thread::spawn(move || {
            for round in 0..4 {
                let p = Pool::create_inner(&[0, 1, 2, 3], true, 2, round % 2 == 0).unwrap();
                let wait = || {
                    while p.shared.done[1..]
                        .iter()
                        .any(|d| d.0.load(Acquire) & ASLEEP == 0)
                    {
                        thread::sleep(Duration::from_micros(100));
                    }
                };
                for trial in 0..5 {
                    wait();
                    // A stale token or early return from park is legal.
                    if trial % 2 == 0 {
                        p.threads[trial % p.threads.len()].thread().unpark();
                    }
                    for i in 0..100 {
                        let visits = AtomicUsize::new(0);
                        let check = || {
                            p.run(|id| {
                                visits.fetch_or(1 << id, Relaxed);
                            })
                        };
                        if (round + i) % 2 == 0 {
                            p.during_prefill(check);
                            assert_eq!(visits.load(Relaxed), 0b1111);
                        } else {
                            check();
                            assert_eq!(visits.load(Relaxed), 0b0011);
                        }
                    }
                }
                wait();
                drop(p);
            }
            tx.send(()).unwrap();
        });
        rx.recv_timeout(Duration::from_secs(30))
            .expect("pool wake or drop stalled");
        handle.join().unwrap();
    }

    #[test]
    fn prefill_workers_stay_out_of_decode() {
        let pool = Pool::create(&[0, 1, 2, 3], true, 2).unwrap();
        let check = |lanes| {
            let visits = AtomicUsize::new(0);
            pool.run(|i| {
                visits.fetch_or(1 << i, Relaxed);
            });
            assert_eq!(visits.load(Relaxed), (1usize << lanes) - 1usize);
            let mut rows = [0; 45];
            pool.chunks(&mut rows, 3, |_, runs| runs.fill(1));
            assert_eq!(rows, [1; 45]);
        };
        for _ in 0..3 {
            for _ in 0..200 {
                check(2);
                pool.during_prefill(|| check(4));
            }
            thread::sleep(Duration::from_millis(6));
        }
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.during_prefill(|| panic!("test"))
        }));
        check(2);
    }
}
#[cfg(test)]
#[test]
fn narrow_wakes_exactly_active_lanes() {
    for base in [1, 2, 3, 4, 5, 6, 8, 12] {
        let n = base + 2;
        let p = Pool::create(&(0..n).collect::<Vec<_>>(), true, base).unwrap();
        let check = |want: usize| {
            let visits = AtomicUsize::new(0);
            p.run(|id| {
                visits.fetch_or(1 << id, Relaxed);
            });
            assert_eq!(p.n(), want);
            assert_eq!(visits.load(Relaxed), (1 << want) - 1);
        };
        for width in [economy(base), balanced(base), base, economy(base)] {
            let limited = p.narrow(width);
            check(width);
            p.during_prefill(|| check(if width == base { n } else { width }));
            limited.restore();
            check(base);
            p.during_prefill(|| check(n));
        }
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = p.narrow(economy(base));
            check(economy(base));
            panic!("test width restoration")
        }));
        check(base);
    }
}
