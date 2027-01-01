//! Parse GetLogicalProcessorInformationEx records. Only the current primary
//! processor group can be addressed by our usize-sized affinity masks.
use super::policy::Cpu;
fn records(
    mut data: &[u8],
    offset: usize,
    kind: u32,
    mut f: impl FnMut(&[u8], usize),
) -> Option<()> {
    let end = offset + size_of::<usize>();
    while !data.is_empty() {
        let head = data.get(..8)?;
        let size = u32::from_ne_bytes(head[4..8].try_into().ok()?) as usize;
        if size < end + 2 || head[..4] != kind.to_ne_bytes() {
            return None;
        }
        let record = data.get(..size)?;
        data = &data[size..];
        if record[end..end + 2] != [0, 0] {
            continue;
        }
        let bits = usize::from_ne_bytes(record[offset..end].try_into().ok()?);
        if bits != 0 {
            f(record, bits)
        }
    }
    Some(())
}
pub(super) fn parse(allowed: usize, physical: &[u8], caches: &[u8]) -> Vec<Cpu> {
    let mut out = vec![];
    // Header 8 + PROCESSOR_RELATIONSHIP (efficiency +1, mask +24).
    if records(physical, 32, 0, |p, bits| {
        let mut mask = bits & allowed;
        while mask != 0 {
            out.push(Cpu {
                id: mask.trailing_zeros() as usize,
                core: bits.trailing_zeros() as usize,
                tier: p[9] as u64,
                l3: None,
                l2: None,
            });
            mask &= mask - 1;
        }
    })
    .is_none()
    {
        return vec![];
    }
    // Header 8 + CACHE_RELATIONSHIP (level +0, size +4, mask +32).
    let mut seen = [0; 2];
    let mut disjoint = true;
    if records(caches, 40, 2, |p, bits| {
        if !matches!(p[8], 2 | 3) || u32::from_ne_bytes(p[16..20].try_into().unwrap()) == 1 {
            return;
        }
        let size = u32::from_ne_bytes(p[12..16].try_into().unwrap()) as usize;
        let seen = &mut seen[(p[8] - 2) as usize];
        if bits & *seen & allowed != 0 {
            disjoint = false;
        }
        *seen |= bits;
        for c in &mut out {
            if bits & (1 << c.id) != 0 {
                let slot = if p[8] == 3 { &mut c.l3 } else { &mut c.l2 };
                *slot = Some((bits.trailing_zeros() as usize, size));
            }
        }
    })
    .is_none()
        || !disjoint
    {
        for c in &mut out {
            c.l3 = None;
            c.l2 = None;
        }
    }
    out
}
