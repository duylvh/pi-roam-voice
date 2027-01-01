//! Used only for a bounded set of adjacent split/serial pairs on actual
//! generated speech. No timers in the pool and no process sampling at idle.
use std::time::{Duration, Instant};

#[cfg(unix)]
fn cpu() -> Option<Duration> {
    let mut u = std::mem::MaybeUninit::uninit();
    let r = unsafe { libc::getrusage(libc::RUSAGE_SELF, u.as_mut_ptr()) };
    if r != 0 {
        return None;
    }
    let u = unsafe { u.assume_init() };
    let time = |v: libc::timeval| Duration::new(v.tv_sec as u64, v.tv_usec as u32 * 1000);
    Some(time(u.ru_utime) + time(u.ru_stime))
}
#[cfg(windows)]
fn cpu() -> Option<Duration> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessTimes(
            p: *mut std::ffi::c_void,
            create: *mut u64,
            exit: *mut u64,
            kernel: *mut u64,
            user: *mut u64,
        ) -> i32;
    }
    let (mut c, mut x, mut k, mut u) = (0, 0, 0, 0);
    let r = unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut x, &mut k, &mut u) };
    (r != 0).then(|| Duration::from_nanos((u + k).saturating_mul(100)))
}
#[cfg(not(any(unix, windows)))]
fn cpu() -> Option<Duration> {
    None
}

pub(super) struct Stamp {
    at: Instant,
    cpu: Option<Duration>,
}
impl Stamp {
    pub(super) fn new(measure: bool) -> Self {
        Self {
            at: Instant::now(),
            cpu: if measure { cpu() } else { None },
        }
    }
    pub(super) fn elapsed(&self) -> Cost {
        Cost {
            wall: self.at.elapsed(),
            cpu: self.cpu.and_then(|start| cpu()?.checked_sub(start)),
        }
    }
}
#[derive(Copy, Clone)]
pub(super) struct Cost {
    pub wall: Duration,
    pub cpu: Option<Duration>,
}
impl std::ops::Add for Cost {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            wall: self.wall + other.wall,
            cpu: self.cpu.zip(other.cpu).map(|(a, b)| a + b),
        }
    }
}
