use super::policy::Cpu;
use std::fs;
fn first(s: &str) -> Option<usize> {
    s.split([',', '-']).next()?.trim().parse().ok()
}
fn bytes(s: &str) -> Option<usize> {
    let (n, factor) = if let Some(n) = s.strip_suffix('K') {
        (n, 1024)
    } else if let Some(n) = s.strip_suffix('M') {
        (n, 1024 * 1024)
    } else {
        (s, 1)
    };
    n.parse::<usize>().ok()?.checked_mul(factor)
}
fn cache(dir: &str, level: &str) -> Option<(usize, usize)> {
    for entry in fs::read_dir(format!("{dir}/cache")).ok()?.flatten() {
        let path = entry.path();
        let read = |k: &str| fs::read_to_string(path.join(k)).ok();
        if !read("level").is_some_and(|s| s.trim() == level)
            || read("type").is_some_and(|v| v.trim() == "Instruction")
        {
            continue;
        }
        return Some((
            first(&read("shared_cpu_list")?)?,
            bytes(read("size")?.trim())?,
        ));
    }
    None
}
pub(super) fn topology(allowed: libc::cpu_set_t) -> Vec<Cpu> {
    let mut rows = vec![];
    for id in 0..libc::CPU_SETSIZE as usize {
        if !unsafe { libc::CPU_ISSET(id, &allowed) } {
            continue;
        }
        let dir = format!("/sys/devices/system/cpu/cpu{id}");
        let read = |k: &str| fs::read_to_string(format!("{dir}/{k}")).ok();
        let num = |k: &str| {
            read(k)
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or_default()
        };
        let siblings = read("topology/thread_siblings_list");
        let core = siblings.as_deref().and_then(first).unwrap_or(id);
        let smt = siblings.as_deref().map(|s| s.contains([',', '-']));
        rows.push((
            Cpu {
                id,
                core,
                tier: 0,
                l3: cache(&dir, "3"),
                l2: cache(&dir, "2"),
            },
            num("cpu_capacity"),
            smt,
            num("cpufreq/cpuinfo_max_freq"),
        ));
    }
    // Prefer kernel-defined performance classes. With mixed SMT widths,
    // distinguish physical core classes rather than individual turbo bins.
    // Read the topology *before* intersecting with allowed sibling IDs so a
    // masked P core does not look like a non-SMT core. Missing rank data on
    // any candidate disables that signal rather than penalizing this core.
    let capacity = rows.iter().all(|r| r.1 > 0);
    let smt = rows.iter().all(|r| r.2.is_some())
        && rows.iter().any(|r| r.2 == Some(true))
        && rows.iter().any(|r| r.2 == Some(false));
    let freq = rows.iter().all(|r| r.3 > 0);
    rows.into_iter()
        .map(|(cpu, cap, multi, mhz)| Cpu {
            tier: if capacity {
                cap
            } else if smt {
                u64::from(multi == Some(true))
            } else if freq {
                mhz
            } else {
                0
            },
            ..cpu
        })
        .collect()
}
