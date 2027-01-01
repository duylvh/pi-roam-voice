//! Darwin doesn't allow pinning. Lane numbers mark pool roles, not core IDs.
use libc::{qos_class_t, qos_class_t::*};

pub(crate) fn place(lane: usize) {
    let class = if lane >= 1024 {
        QOS_CLASS_UTILITY
    } else {
        QOS_CLASS_USER_INTERACTIVE
    };
    unsafe {
        libc::pthread_set_qos_class_self_np(class, 0);
    }
}

// A library caller can already be on an interactive thread or in a dispatch
// queue. Never lower priority and only set a class that can be restored.
pub(crate) struct Guard(Option<(qos_class_t, i32)>);
pub(crate) fn bind(_: usize) -> Guard {
    let mut class = QOS_CLASS_UNSPECIFIED;
    let mut priority = 0;
    unsafe {
        if libc::pthread_get_qos_class_np(libc::pthread_self(), &mut class, &mut priority) == 0
            && matches!(
                class,
                QOS_CLASS_BACKGROUND | QOS_CLASS_UTILITY | QOS_CLASS_DEFAULT
            )
            && libc::pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) == 0
        {
            return Guard(Some((class, priority)));
        }
    }
    Guard(None)
}
impl Drop for Guard {
    fn drop(&mut self) {
        if let Some((class, priority)) = self.0 {
            unsafe {
                libc::pthread_set_qos_class_self_np(class, priority);
            }
        }
    }
}

/// Apple scheduler lanes cannot be tied to individual logical IDs. Treat
/// perflevel 0 as the fastest tier; append other non-efficiency tiers for
/// prefill. There is no assumption about a chip model or number of levels.
#[derive(Clone, Copy)]
struct Level {
    physical: usize,
    per_l2: Option<usize>,
    eligible: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Widths {
    fast: usize,
    prompt: usize,
    clusters: usize,
}
impl Widths {
    fn from_levels(available: usize, physical: Option<usize>, levels: &[Level]) -> Self {
        let cap = available.max(1);
        let fast = levels
            .first()
            .map(|l| l.physical)
            .or(physical)
            .unwrap_or(1)
            .clamp(1, cap);
        let mut usable = 0;
        let mut clusters = 0;
        for level in levels.iter().filter(|l| l.eligible) {
            let cores = level.physical.min(cap - usable);
            if cores == 0 {
                continue;
            }
            // Approximate shared matrix capacity by L2-sharing domains.
            // No per-cluster report: conservatively share one for the tier.
            clusters += cores.div_ceil(level.per_l2.unwrap_or(cores).max(1));
            usable += cores;
        }
        // When expanding beyond the fastest tier leave a lane for UI/audio.
        Self {
            fast,
            prompt: usable.saturating_sub(1).max(fast),
            clusters: clusters.max(1),
        }
    }
}
fn read(name: &str, buf: &mut [u8]) -> Option<usize> {
    let key = std::ffi::CString::new(name).ok()?;
    let mut len = buf.len();
    let rc = unsafe {
        libc::sysctlbyname(
            key.as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && len <= buf.len()).then_some(len)
}
fn count(name: &str) -> Option<usize> {
    let mut buf = [0; 4];
    let len = read(name, &mut buf)?;
    let n = i32::from_ne_bytes(buf);
    (len == 4 && n > 0).then_some(n as usize)
}
fn widths() -> Widths {
    static CACHE: std::sync::OnceLock<Widths> = std::sync::OnceLock::new();
    *CACHE.get_or_init(|| {
        let available = std::thread::available_parallelism().map_or(1, usize::from);
        let physical = count("hw.physicalcpu");
        let mut levels = Vec::new();
        for i in 0..count("hw.nperflevels").unwrap_or(1).min(available) {
            let prefix = format!("hw.perflevel{i}");
            let Some(physical) = count(&format!("{prefix}.physicalcpu")) else {
                break;
            };
            let mut name = [0u8; 64];
            let eligible = i == 0
                || (read(&format!("{prefix}.name"), &mut name).is_some()
                    && name.starts_with(b"Performance\0"));
            levels.push(Level {
                physical,
                per_l2: count(&format!("{prefix}.cpusperl2")),
                eligible,
            });
        }
        Widths::from_levels(available, physical, &levels)
    })
}

pub(crate) fn fast_lanes() -> usize {
    widths().fast
}
pub(crate) fn prefill_lanes(base: usize) -> usize {
    widths().prompt.max(base)
}
#[cfg(target_arch = "aarch64")]
pub(crate) fn sme_lanes(pool_width: usize) -> usize {
    widths().clusters.min(pool_width)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn level(physical: usize, per_l2: usize, eligible: bool) -> Level {
        Level {
            physical,
            per_l2: (per_l2 > 0).then_some(per_l2),
            eligible,
        }
    }
    fn check(cap: usize, levels: &[Level], expected: (usize, usize, usize)) {
        let w = Widths::from_levels(cap, None, levels);
        assert_eq!((w.fast, w.prompt, w.clusters), expected);
    }
    #[test]
    fn hybrid_and_clustered() {
        for n in [4, 6, 8, 10, 12] {
            check(
                n + 4,
                &[level(n, 4, true), level(4, 4, false)],
                (n, n, n.div_ceil(4)),
            );
        }
        check(18, &[level(6, 6, true), level(12, 6, true)], (6, 17, 3));
        check(
            32,
            &[level(8, 4, true), level(16, 4, true), level(8, 4, false)],
            (8, 23, 6),
        );
        check(48, &[level(48, 4, true)], (48, 48, 12));
        check(32, &[level(32, 4, true)], (32, 32, 8));
    }
    #[test]
    fn limits_and_missing_sysctls() {
        check(3, &[level(8, 4, true), level(4, 4, false)], (3, 3, 1));
        check(8, &[level(6, 6, true), level(12, 6, true)], (6, 7, 2));
        check(8, &[level(4, 0, true)], (4, 4, 1));
        check(8, &[], (1, 1, 1));
        assert_eq!(
            Widths::from_levels(4, Some(8), &[]),
            Widths {
                fast: 4,
                prompt: 4,
                clusters: 1
            }
        );
    }
    #[test]
    fn native_widths() {
        let w = widths();
        eprintln!("native macOS widths {w:?}");
        assert!(w.fast > 0 && w.clusters > 0 && w.prompt >= w.fast);
        assert_eq!(w.fast, fast_lanes());
        assert_eq!(w.prompt, prefill_lanes(w.fast));
        assert_eq!(w.prompt + 1, prefill_lanes(w.prompt + 1));
        #[cfg(target_arch = "aarch64")]
        assert_eq!(sme_lanes(1), 1);
    }
}
