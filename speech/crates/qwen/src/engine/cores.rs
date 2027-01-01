//! Pick one worker per fast core; auto workers may use allowed siblings. Affinity is advisory; the public API
//! always restores the calling thread, even when the sink unwinds.
#[cfg(target_os = "linux")]
mod linux;
mod policy;
#[cfg(test)]
mod tests;
#[cfg(any(windows, test))]
mod windows;
#[cfg(target_os = "linux")]
mod platform {
    use std::mem;
    fn affinity() -> Option<libc::cpu_set_t> {
        unsafe {
            let mut set = mem::zeroed();
            (libc::sched_getaffinity(0, mem::size_of_val(&set), &mut set) == 0).then_some(set)
        }
    }
    pub(super) fn quota_bound() -> bool {
        let Some(set) = affinity() else {
            return false;
        };
        let allowed = unsafe { libc::CPU_COUNT(&set) } as usize;
        std::thread::available_parallelism().is_ok_and(|n| n.get() < allowed)
    }
    pub fn valid(i: usize) -> bool {
        i < (libc::CPU_SETSIZE as usize)
            && affinity().is_some_and(|s| unsafe { libc::CPU_ISSET(i, &s) })
    }
    pub fn candidates() -> Vec<super::policy::Cpu> {
        affinity().map(super::linux::topology).unwrap_or_default()
    }
    pub struct Guard(Option<libc::cpu_set_t>);
    pub fn bind_group(cpus: &[usize]) -> Guard {
        let prev = affinity();
        if prev.is_some() {
            unsafe {
                let mut mask: libc::cpu_set_t = mem::zeroed();
                for &cpu in cpus {
                    if cpu < libc::CPU_SETSIZE as usize {
                        libc::CPU_SET(cpu, &mut mask)
                    }
                }
                libc::sched_setaffinity(0, mem::size_of_val(&mask), &mask);
            }
        }
        Guard(prev)
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            if let Some(set) = self.0.as_ref() {
                unsafe {
                    libc::sched_setaffinity(0, mem::size_of_val(set), set);
                }
            }
        }
    }
}
#[cfg(windows)]
mod platform {
    use std::{ffi::c_void, ptr};
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn GetCurrentProcess() -> *mut c_void;
        fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize;
        fn GetProcessAffinityMask(
            process: *mut c_void,
            allowed: *mut usize,
            system: *mut usize,
        ) -> i32;
        fn GetLogicalProcessorInformationEx(relation: u32, buf: *mut u8, len: *mut u32) -> i32;
    }
    fn allowed() -> usize {
        let mut a = 0;
        let mut s = 0;
        unsafe {
            GetProcessAffinityMask(GetCurrentProcess(), &mut a, &mut s);
        }
        a
    }
    pub fn valid(i: usize) -> bool {
        i < (usize::BITS as usize) && allowed() & (1usize << i) != 0
    }
    fn topology(relation: u32) -> Vec<u8> {
        let mut size = 0u32;
        unsafe {
            GetLogicalProcessorInformationEx(relation, ptr::null_mut(), &mut size);
        }
        if size == 0 || size > 1 << 20 {
            return vec![];
        }
        let mut data = vec![0u8; size as usize];
        if unsafe { GetLogicalProcessorInformationEx(relation, data.as_mut_ptr(), &mut size) } == 0
        {
            return vec![];
        }
        data.truncate(size as usize);
        data
    }
    pub fn candidates() -> Vec<super::policy::Cpu> {
        super::windows::parse(allowed(), &topology(0), &topology(2))
    }
    pub struct Guard(usize);
    pub fn bind_group(cpus: &[usize]) -> Guard {
        let mut mask = 0;
        for &cpu in cpus {
            if cpu < usize::BITS as usize {
                mask |= 1usize << cpu
            }
        }
        Guard(if mask != 0 {
            unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) }
        } else {
            0
        })
    }
    pub fn bind(core: usize) -> Guard {
        bind_group(&[core])
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe {
                    SetThreadAffinityMask(GetCurrentThread(), self.0);
                }
            }
        }
    }
}
#[cfg(not(any(windows, target_os = "linux")))]
mod platform {
    pub fn valid(i: usize) -> bool {
        i < std::thread::available_parallelism().map_or(1, usize::from)
    }
    pub fn candidates() -> Vec<super::policy::Cpu> {
        #[cfg(target_os = "macos")]
        let count = crate::apple::fast_lanes();
        #[cfg(not(target_os = "macos"))]
        let count = std::thread::available_parallelism().map_or(1, usize::from);
        (0..count)
            .map(|id| super::policy::Cpu {
                id,
                core: id,
                tier: 0,
                l2: None,
                l3: None,
            })
            .collect()
    }
    pub fn bind_group(cpus: &[usize]) -> Guard {
        bind(cpus[0])
    }
    #[cfg(target_os = "macos")]
    pub(crate) use crate::apple::{Guard, bind};
    #[cfg(not(target_os = "macos"))]
    pub struct Guard;
    #[cfg(not(target_os = "macos"))]
    pub fn bind(_: usize) -> Guard {
        Guard
    }
}
#[cfg(windows)]
pub(crate) use platform::bind;
pub(crate) use platform::{bind_group, valid};
#[cfg(any(windows, target_os = "linux"))]
pub(crate) fn sibling_groups(ids: &[usize]) -> Vec<Vec<usize>> {
    policy::siblings(ids, &platform::candidates())
}
pub(crate) fn quota_bound() -> bool {
    #[cfg(target_os = "linux")]
    {
        platform::quota_bound()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}
pub(crate) fn discover() -> Vec<usize> {
    request(None, 0).0
}
pub(crate) fn request(width: Option<usize>, extra: usize) -> (Vec<usize>, Vec<usize>) {
    let candidates = platform::candidates();
    // std accounts for affinity and visible cgroup quota on Linux. Worker
    // placement is recomputed per load: callers can have different masks.
    let budget = std::thread::available_parallelism().map_or(1, usize::from);
    let mut work = policy::Work::predictor();
    work.heads = width.unwrap_or(work.heads).max(1);
    let ids = policy::select(work, &candidates, budget);
    if !ids.is_empty() {
        let count = extra.min(budget.saturating_sub(ids.len()));
        let mut spares = Vec::new();
        if count > 0 {
            let mut used = std::collections::BTreeSet::new();
            for cpu in &candidates {
                if ids.contains(&cpu.id) {
                    used.insert(cpu.core);
                }
            }
            let mut others = candidates;
            others.sort_unstable_by_key(|cpu| (std::cmp::Reverse(cpu.tier), cpu.id));
            for cpu in others {
                if used.insert(cpu.core) {
                    spares.push(cpu.id);
                }
                if spares.len() == count {
                    break;
                }
            }
        }
        return (ids, spares);
    }
    // Missing processor records: do not invent excluded CPU numbers.
    let valid = (0..usize::BITS as usize).find(|&id| platform::valid(id));
    (vec![valid.unwrap_or(0)], vec![])
}

/// Only trial slower helpers when the allowed fast tier cannot fill the
/// predictor, and the spare physical tier has more than a predictor-width
/// of additional lanes. Never infer heterogeneity from logical ID ordering.
#[cfg(not(target_os = "macos"))]
pub(crate) fn helper_width(ids: &[usize]) -> Option<usize> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if ids.len() < policy::Work::predictor().heads && !quota_bound() {
        let cpus = platform::candidates();
        let fastest = cpus.iter().map(|cpu| cpu.tier).max()?;
        let (base, helpers) = request(None, 128 - ids.len());
        if base == ids
            && helpers.len() > policy::Work::predictor().heads
            && ids
                .iter()
                .all(|id| cpus.iter().any(|c| c.id == *id && c.tier == fastest))
            && helpers
                .iter()
                .all(|id| cpus.iter().any(|c| c.id == *id && c.tier < fastest))
        {
            return Some(base.len() + helpers.len());
        }
    }
    let _ = ids;
    None
}
