use super::policy::{Cpu, Work, select};
const MB: usize = 1 << 20;
fn slots(groups: &[(usize, usize)], smt: usize) -> Vec<Cpu> {
    let mut cpus = vec![];
    for (group, &(n, cache)) in groups.iter().enumerate() {
        for _ in 0..n {
            let core = cpus.len();
            for _ in 0..smt {
                cpus.push(Cpu {
                    id: cpus.len(),
                    core,
                    tier: 1,
                    l2: None,
                    l3: (cache != 0).then_some((group, cache * MB)),
                });
            }
        }
    }
    cpus
}
fn pick(cpus: &[Cpu]) -> Vec<usize> {
    let mut ids = select(Work::predictor(), cpus, usize::MAX);
    ids.sort_unstable();
    ids
}
#[test]
fn cache_spread_and_fit() {
    for n in [1, 2, 4, 8, 12] {
        let cpus = slots(&vec![(8, 16); n], 2);
        let chosen = pick(&cpus);
        assert_eq!(chosen.len(), 8);
        let mut per = vec![0usize; n];
        for id in chosen {
            assert_eq!(id % 2, 0);
            per[id / 16] += 1;
        }
        assert!(per.iter().max().unwrap() - per.iter().min().unwrap() <= 1);
    }
    // Two 32 MiB L3s spread; one larger cache can hold all repeated reads.
    let dual = slots(&[(8, 32), (8, 32)], 2);
    assert_eq!(pick(&dual), [0, 2, 4, 6, 16, 18, 20, 22]);
    let mixed = slots(&[(8, 32), (8, 96)], 2);
    assert_eq!(pick(&mixed), [16, 18, 20, 22, 24, 26, 28, 30]);
    let uneven = slots(&[(10, 16), (10, 32)], 1);
    assert_eq!(pick(&uneven), [0, 1, 2, 10, 11, 12, 13, 14]);
    // Only three cores from the larger cache are actually eligible.
    assert_eq!(pick(&mixed[..22]), [0, 2, 4, 6, 8, 16, 18, 20]);
}
#[test]
fn hybrid_affinity_smt_and_quota() {
    let mut all = slots(&[(8, 36)], 2);
    all.extend((16..32).map(|id| Cpu {
        id,
        core: id,
        tier: 0,
        l2: None,
        l3: Some((0, 36 * MB)),
    }));
    assert_eq!(pick(&all[8..]), [8, 10, 12, 14]);
    assert_eq!(pick(&all[9..]), [9, 10, 12, 14]);
    assert_eq!(pick(&all[16..20]), [16, 17, 18, 19]);
    assert_eq!(select(Work::predictor(), &all[9..], 2), [9, 10]);
    assert_eq!(select(Work::predictor(), &all[9..], 1), [9]);
    let mut laptop = slots(&[(4, 0)], 2);
    laptop.reverse();
    assert_eq!(pick(&laptop), [0, 2, 4, 6]);
    for n in 4..=12 {
        // macOS: synthetic lanes without affinity or LLC identity
        assert_eq!(
            pick(&slots(&[(n, 0)], 1)),
            (0..n.min(8)).collect::<Vec<_>>()
        );
    }
}
#[test]
fn windows_topology_adapter() {
    let mut cores = vec![0u8; 56 * 12];
    let mut caches = vec![0u8; 56 * 4];
    for (i, p) in cores.chunks_exact_mut(56).enumerate() {
        p[4] = 56;
        p[32..32 + size_of::<usize>()].copy_from_slice(&(3usize << (2 * i)).to_ne_bytes());
    }
    for (i, p) in caches.chunks_exact_mut(56).enumerate() {
        p[0] = 2;
        p[4] = 56;
        p[8] = 3;
        p[12..16].copy_from_slice(&(16u32 << 20).to_ne_bytes());
        p[40..40 + size_of::<usize>()].copy_from_slice(&(63usize << (6 * i)).to_ne_bytes());
    }
    let parse = |allowed, cache| pick(&super::windows::parse(allowed, &cores, cache));
    assert_eq!(parse(!0, &caches), [0, 2, 6, 8, 12, 14, 18, 20]);
    let candidates = super::windows::parse(!0, &cores, &caches);
    assert_eq!(
        &select(Work::predictor(), &candidates, 8)[..4],
        &[0, 6, 12, 18]
    );
    assert_eq!(parse(!1, &caches), [1, 2, 6, 8, 12, 14, 18, 20]);
    assert_eq!(parse(!0, &caches[..70]), [0, 2, 4, 6, 8, 10, 12, 14]);
    assert!(parse(0, &caches).is_empty());
    cores[56 + 9] = 2;
    let ids = select(
        Work::predictor(),
        &super::windows::parse(!0, &cores, &caches),
        8,
    );
    assert_eq!(ids[0], 2);
    assert_eq!(ids.len(), 8);
}
#[test]
fn work_matches_archive() {
    let config: serde_json::Value = serde_json::from_str(include_str!("../base.json")).unwrap();
    let cp = &config["talker_config"]["code_predictor_config"];
    let n = |key: &str| cp[key].as_u64().unwrap() as usize;
    let work = Work::predictor();
    assert_eq!(work.heads, n("num_key_value_heads"));
    let qkv_o = (n("num_attention_heads") + work.heads) * n("head_dim") * 2;
    let count = n("num_hidden_layers") * n("hidden_size") * (qkv_o + 3 * n("intermediate_size"));
    assert_eq!(work.bytes, count / 64 * (32 + 4));
}
#[test]
fn actual_selection_is_available() {
    let ids = super::discover();
    assert!(!ids.is_empty());
    assert!(ids.iter().all(|&id| super::valid(id)));
    eprintln!("selected {ids:?}");
}
#[test]
fn tiny_fast_tiers_and_shared_l2() {
    let mut mobile = slots(&[(8, 0)], 1);
    for (c, &rank) in mobile
        .iter_mut()
        .zip(&[1024, 870, 870, 870, 500, 500, 500, 500])
    {
        c.tier = rank;
    }
    assert_eq!(pick(&mobile), [0, 1, 2, 3]);
    let mut laptop = slots(&[(2, 0)], 2);
    laptop.extend((4..12).map(|id| Cpu {
        id,
        core: id,
        tier: 0,
        l3: None,
        l2: Some((id / 4, 4 * MB)),
    }));
    assert_eq!(pick(&laptop), [0, 2, 4, 5, 6, 8, 9, 10]);
    assert_eq!(select(Work::predictor(), &laptop, 2), [0, 2]);
    let mut masked = slots(&[(8, 36)], 2);
    masked.extend((16..32).map(|id| Cpu {
        id,
        core: id,
        tier: 0,
        l3: Some((0, 36 * MB)),
        l2: Some((id / 4, 4 * MB)),
    }));
    assert_eq!(pick(&masked[8..]), [8, 10, 12, 14]);
    let mut only_e = masked[16..].to_vec();
    for c in &mut only_e {
        c.l3 = None;
    }
    assert_eq!(pick(&only_e), [16, 17, 20, 21, 24, 25, 28, 29]);
}

#[test]
fn groups_respect_affinity() {
    let mut cpus = slots(&[(8, 16)], 2);
    cpus.retain(|c| c.id >= 3 && c.id != 7);
    let ids = pick(&cpus);
    let groups = super::policy::siblings(&ids, &cpus);
    assert_eq!(&groups[..4], &[vec![3], vec![4, 5], vec![6], vec![8, 9]]);
    assert_eq!(groups.concat().len(), cpus.len());
}

#[cfg(target_os = "linux")]
#[test]
fn actual_sibling_placement_and_literal_override() {
    use crate::pool::Pool;
    use std::sync::Mutex;
    let read = || unsafe {
        let mut mask: libc::cpu_set_t = std::mem::zeroed();
        let n = std::mem::size_of_val(&mask);
        if libc::sched_getaffinity(0, n, &mut mask) != 0 {
            return vec![];
        }
        (0..libc::CPU_SETSIZE as usize)
            .filter(|&i| libc::CPU_ISSET(i, &mask))
            .collect::<Vec<_>>()
    };
    let original = read();
    if original.is_empty() {
        return;
    }
    let ids = super::discover();
    let groups = super::sibling_groups(&ids);
    for literal in [false, true] {
        let intended = if literal {
            ids.iter().map(|&id| vec![id]).collect::<Vec<_>>()
        } else {
            groups.clone()
        };
        for group in &intended {
            assert!(group.iter().all(|id| original.contains(id)));
        }
        let p = if literal {
            Pool::for_engine(&ids)
        } else {
            Pool::create_placed(&ids, true, ids.len(), false, Some(&groups))
        }
        .unwrap();
        let snapshots = Mutex::new(vec![Vec::new(); ids.len()]);
        {
            let _guard = super::bind_group(&intended[0]);
            p.run(|lane| snapshots.lock().unwrap()[lane] = read());
        }
        assert_eq!(read(), original, "caller affinity must be restored");
        assert_eq!(snapshots.into_inner().unwrap(), intended);
    }
}
