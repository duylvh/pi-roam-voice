//! OS-independent decode worker selection. All candidates are *allowed*
//! logical CPUs; sibling and LLC keys are arbitrary platform-local identities.
use std::collections::BTreeMap;
#[derive(Clone, Copy, Debug)]
pub(super) struct Cpu {
    pub id: usize,
    pub core: usize,
    pub tier: u64,
    pub l3: Option<(usize, usize)>, // identity, bytes
    pub l2: Option<(usize, usize)>,
}
#[derive(Clone, Copy)]
pub(super) struct Work {
    pub heads: usize,
    pub bytes: usize,
}
impl Work {
    // The pinned 1.7B archive, not hardware-specific constants. Attention
    // partitions one KV head per job, so extra decode workers would idle at
    // every attention barrier. CP loop reuses its 5-layer Q4 body 15 times.
    pub fn predictor() -> Self {
        let (width, query, heads, dim, hidden, layers) = (1024, 16, 8, 128, 3072, 5);
        let parameters = layers * width * (2 * dim * (query + heads) + 3 * hidden);
        Self {
            heads,
            bytes: parameters / 2 + parameters / 64 * size_of::<f32>(),
        }
    }
}
#[derive(Default)]
struct Group {
    ids: Vec<usize>,
    bytes: usize,
    used: usize,
}

/// Exploit locality if one cache can fit the CP loop. Otherwise spread the
/// fixed-size column slices, first across caches, then in proportion to
/// reported capacity. Prefer the fastest tier but do not strand a prompt on
/// a single prime core or a tiny performance island. Never stack SMT siblings.
pub(super) fn select(work: Work, cpus: &[Cpu], budget: usize) -> Vec<usize> {
    let mut physical = BTreeMap::<usize, Cpu>::new();
    for &cpu in cpus {
        let keep = physical.entry(cpu.core).or_insert(cpu);
        if cpu.id < keep.id {
            *keep = cpu;
        }
    }
    let mut tiers = BTreeMap::<u64, Vec<Cpu>>::new();
    for cpu in physical.into_values() {
        tiers.entry(cpu.tier).or_default().push(cpu);
    }
    let limit = budget.max(1).min(work.heads);
    let mut ids = vec![];
    for (_, tier) in tiers.into_iter().rev() {
        let n = tier.len().min(limit - ids.len());
        ids.extend(choose(work, &tier, n));
        // Heuristic: accept up to two KV groups per fast worker before
        // bringing in a lower tier. Avoid mixing cores for a small budget.
        if ids.len() == limit || ids.len() >= Work::predictor().heads.div_ceil(2) {
            break;
        }
    }
    ids
}
fn choose(work: Work, physical: &[Cpu], n: usize) -> Vec<usize> {
    let mut ids = physical.iter().map(|c| c.id).collect::<Vec<_>>();
    ids.sort_unstable();

    let mut caches = BTreeMap::<usize, Group>::new();
    // If last-level metadata is partial, spread on a complete view of
    // shared L2 clusters instead. Never mix keys from different levels.
    let l3 = physical.iter().all(|c| c.l3.is_some());
    for c in physical {
        let Some((key, size)) = (if l3 { c.l3 } else { c.l2 }) else {
            return ids[..n].to_vec();
        };
        let group = caches.entry(key).or_default();
        if size == 0 || (group.bytes != 0 && group.bytes != size) {
            return ids[..n].to_vec();
        }
        group.ids.push(c.id);
        group.bytes = size;
    }
    let mut groups = caches.into_values().collect::<Vec<_>>();
    for g in &mut groups {
        g.ids.sort_unstable()
    }
    groups.sort_by_key(|g| (std::cmp::Reverse(g.bytes), g.ids[0]));
    if let Some(g) = groups
        .iter()
        .find(|g| g.bytes >= work.bytes && g.ids.len() >= n)
    {
        return g.ids[..n].to_vec();
    }
    let mut chosen = Vec::with_capacity(n);
    for _ in 0..n {
        // Minimize CP slice pressure relative to capacity. Integer products
        // avoid rounding; a tie goes to the larger cache, then lowest ID.
        let g = groups
            .iter_mut()
            .filter(|g| g.used < g.ids.len())
            .min_by(|a, b| {
                (a.used as u128 * b.bytes as u128).cmp(&(b.used as u128 * a.bytes as u128))
            })
            .unwrap();
        chosen.push(g.ids[g.used]);
        g.used += 1;
    }
    // Keep this order: a narrowed batch takes a prefix and must still
    // reach all available cache groups before reusing one.
    chosen
}

/// In auto mode reserve one physical core per lane, not one particular
/// logical processor. The scheduler can move that lane to an idle sibling
/// if the original logical processor is occupied by a foreign thread.
#[cfg(any(windows, target_os = "linux", test))]
pub(super) fn siblings(ids: &[usize], candidates: &[Cpu]) -> Vec<Vec<usize>> {
    ids.iter()
        .map(|&id| {
            let mut lane = vec![id];
            if let Some(top) = candidates.iter().find(|c| c.id == id) {
                lane.extend(
                    candidates
                        .iter()
                        .filter(|c| c.id != id && c.core == top.core)
                        .map(|c| c.id),
                );
            }
            lane
        })
        .collect()
}
