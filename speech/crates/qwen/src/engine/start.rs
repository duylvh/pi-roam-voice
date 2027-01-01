//! Prompt/first-packet scheduler for hosts with spare fast physical cores.
//! Keep the model, sampling order and original streaming decoder untouched.
use super::*;
use crate::pool::{Width, balanced};
use std::time::Duration;

// `all` is the same policy with the KV-head limit lifted, NOT all logical
// processors. In particular it still skips SMT duplicates and slower tiers.
fn spares(model: &[usize], all: &[usize]) -> Option<Vec<usize>> {
    if model.len() < 2 || !model.iter().all(|id| all.contains(id)) {
        return None;
    }
    let spare: Vec<_> = all
        .iter()
        .copied()
        .filter(|id| !model.contains(id))
        .collect();
    (spare.len() >= balanced(model.len())).then_some(spare)
}

impl Engine {
    /// Use all eligible physical cores for the prompt, then lend
    /// up to half as many workers as the predictor uses to the decoder.
    /// `adapt` may halve both pools after observing actual packet delivery.
    /// No implicit widening of any caller-supplied mask or worker list.
    #[doc(hidden)]
    pub fn diagnostic_start(dir: &Path, adapt: bool) -> Result<Self> {
        if !cfg!(all(
            target_arch = "x86_64",
            any(windows, target_os = "linux")
        )) || cores::quota_bound()
        {
            return Self::diagnostic_single_pool(dir);
        }
        let ids = cores::discover();
        let all = cores::request(Some(128), 0).0;
        let Some(spare) = spares(&ids, &all) else {
            return Self::diagnostic_single_pool(dir);
        };
        let decoder = &spare[..balanced(ids.len())];
        // Pre-existing prefill helpers have a separate doorbell. The extras
        // beyond the decoder slice sleep throughout single-row generation.
        let all = [ids.as_slice(), spare.as_slice()].concat();
        #[cfg(any(windows, target_os = "linux"))]
        let groups = cores::sibling_groups(&all);
        #[cfg(not(any(windows, target_os = "linux")))]
        let groups: Vec<_> = all.iter().map(|&id| vec![id]).collect();
        let mut engine = Self::load_inner(dir, Some(&ids), None, &spare, Some(&groups))?;
        let decode_groups = &groups[ids.len()..][..decoder.len()];
        let pool = Pool::create_placed(
            decoder,
            true,
            decoder.len(),
            cores::quota_bound(),
            Some(decode_groups),
        )?;
        engine.parallel_decoder = Some((pool, decode_groups[0].clone()));
        engine.adapt_start = adapt;
        Ok(engine)
    }
    /// Prompt, full model and full decoder lane counts, then number of
    /// frames the decoder actually ran with half width on the last `say`.
    #[doc(hidden)]
    pub fn diagnostic_start_profile(&self) -> [usize; 4] {
        [
            self.pool.during_prefill(|| self.pool.n()),
            self.pool.n(),
            self.parallel_decoder.as_ref().map_or(0, |(p, _)| p.n()),
            self.narrow_frames,
        ]
    }
}

// A packet contains 1,920 samples at 24 kHz. Count audio already submitted
// to the sink, never a speculative frame or the prompt generation time.
const FRAME: Duration = Duration::from_millis(80);
#[derive(Default)]
pub(super) struct Rate {
    gate: Option<crate::trim::StartGate>,
    until: Duration,
    previous: Option<Duration>,
    span: Duration,
    intervals: u32,
    compact: bool,
    restored: bool,
}
impl Rate {
    pub fn new(trimmed: bool) -> Self {
        // say_trimmed already calls us with the gated output. For raw say,
        // observe what the common playback gate would keep; never alter PCM.
        Self {
            gate: (!trimmed).then(crate::trim::StartGate::two_hit),
            ..Self::default()
        }
    }
    pub fn accept(&mut self, now: Duration, pcm: &[f32]) -> bool {
        if self.restored {
            return false;
        }
        let samples = if let Some(gate) = &mut self.gate {
            let buf = pcm
                .iter()
                .map(|&s| (32767. * s).round() as i16)
                .collect::<Vec<_>>();
            let kept = gate.push(&buf, false).len();
            if kept == 0 {
                return false;
            }
            self.gate = None;
            kept
        } else {
            pcm.len()
        };
        self.until = self.until.max(now) + Duration::from_secs_f64(samples as f64 / 24000.);
        let Some(last) = self.previous.replace(now) else {
            return false;
        };
        let gap = now - last;
        self.span += gap;
        self.intervals += 1;
        if self.compact {
            // Return to full speed at the first missed frame or when the
            // rolling rate no longer leaves at least 25% margin. Don't flap.
            if gap >= FRAME || (self.intervals >= 4 && self.span >= FRAME * 3) {
                self.restored = true;
                self.compact = false;
            }
        } else if self.until - now >= 3 * FRAME
            && self.intervals >= 2
            && self.span * 4 < FRAME * (3 * self.intervals)
            && gap < FRAME
        {
            self.compact = true;
            self.span = Duration::ZERO;
            self.intervals = 0;
        }
        if self.intervals >= 4 {
            self.span = Duration::ZERO;
            self.intervals = 0;
        }
        self.compact
    }
}

// Coordinator-local RAII only. The shared bit is advisory: each pool changes
// width *between* complete frames, and unwind always restores its full width.
pub(super) fn set<'a>(pool: &'a Pool, guard: &mut Option<Width<'a>>, compact: bool) {
    if !compact {
        *guard = None;
    } else if guard.is_none() {
        *guard = Some(pool.narrow(balanced(pool.n())));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn require_spare_physical_cores() {
        assert_eq!(
            spares(&[7, 3, 4, 0], &[7, 3, 4, 0, 9, 5, 11]),
            Some(vec![9, 5, 11])
        );
        assert_eq!(spares(&[7, 3, 4, 0], &[7, 3, 4, 0, 9]), None);
        assert_eq!(spares(&[7, 3, 4, 0], &[7, 3, 4, 9, 5, 11]), None);
    }
    #[test]
    fn discarded_silence_never_buys_a_smaller_pool() {
        let mut r = Rate::new(false);
        for ms in (0..440).step_by(40) {
            assert!(!r.accept(Duration::from_millis(ms), &[0.; 1920]));
        }
        assert_eq!(r.until, Duration::ZERO);
        // 40ms retained plus this packet, then 3 more at 40ms cadence.
        for ms in [440, 480, 520] {
            assert!(!r.accept(Duration::from_millis(ms), &[1.; 1920]));
        }
        assert!(r.accept(Duration::from_millis(560), &[1.; 1920]));
    }
    #[test]
    fn start_wide_and_restore_at_most_once() {
        let mut r = Rate::new(true);
        let mut packet = |ms| r.accept(Duration::from_millis(ms), &[0.; 1920]);
        for ms in [500, 530, 560, 590] {
            assert!(!packet(ms));
        }
        assert!(packet(620));
        assert!(packet(662));
        assert!(!packet(745));
        for ms in (775..1300).step_by(30) {
            assert!(!packet(ms));
        }
        let mut r = Rate::new(true);
        for ms in (500..2500).step_by(70) {
            assert!(!r.accept(Duration::from_millis(ms), &[0.; 1920]));
        }
        let mut r = Rate::new(true);
        for ms in [0, 30, 60, 90, 120, 185, 250, 315] {
            r.accept(Duration::from_millis(ms), &[0.; 1920]);
        }
        assert!(r.compact);
        assert!(!r.accept(Duration::from_millis(380), &[0.; 1920]));
    }
}
