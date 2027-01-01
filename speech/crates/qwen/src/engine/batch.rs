//! Bounded, ordered full-ICL generation. Share matrix reads, not histories.
use super::*;
use crate::trim::StartGate;
use std::{cell::Cell, time::Duration};

/// Scheduling preference for *buffered follow-up* batches. Never changes
/// model weights, RNG, voice, the caller's affinity mask, or initial speech.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Fast,
    /// Try about half the selected decode workers, targeting <0.5 wall s/s.
    Balanced,
    /// Try a third of the workers, accepting up to 0.75 wall s/s.
    Economy,
}
impl Mode {
    fn budget(self, base: usize, lead: Duration) -> (usize, f64) {
        if lead < Duration::from_secs(4) {
            return (base, 0.);
        }
        match self {
            Self::Fast => (base, 0.),
            Self::Balanced => (crate::pool::balanced(base), 0.50),
            Self::Economy => (crate::pool::economy(base), 0.75),
        }
    }
}
// Check between model steps. Start the throughput clock only when the
// last prompt joins: one-time prefill is not the sustained frame cost.
const MIN_BANK_MS: f64 = 3000.;
fn restore(reserve_ms: f64, ms: f64, frames: usize, target: f64) -> bool {
    reserve_ms < MIN_BANK_MS || (frames >= 32 && ms >= target * (frames as f64) * 80.)
}
#[derive(Debug, Default)]
pub struct BatchStats {
    /// Actual decode width at entry and before returning. May increase once
    /// if playback reserve drains or observed throughput misses the target.
    pub start_lanes: usize,
    pub end_lanes: usize,
    /// Per piece, in request order. Times are offsets from the batch start:
    /// first completed prefill, first callback, and ordered completion.
    pub pieces: Vec<Stats>,
    pub first_ms: f64,
    pub elapsed_ms: f64,
    pub cancelled: bool,
}

/// Shared with `say_trimmed`: detect on signed PCM, fade in float, do not
/// quantize the returned waveform. No allocation when the gate is disabled.
pub(super) struct Gate {
    detector: Option<StartGate>,
    pending: Vec<f32>,
}
impl Gate {
    pub(super) fn new(trim: bool) -> Self {
        Self {
            detector: trim.then(StartGate::two_hit),
            pending: vec![],
        }
    }
    pub(super) fn pass(&mut self, pcm: &[f32], last: bool, send: impl FnOnce(&[f32])) {
        let Some(g) = self.detector.as_mut() else {
            if !pcm.is_empty() {
                send(pcm)
            }
            return;
        };
        self.pending.extend_from_slice(pcm);
        let a = pcm
            .iter()
            .map(|&s| (32767. * s).round() as i16)
            .collect::<Vec<_>>();
        if g.push(&a, last).is_empty() {
            return;
        }
        let n = g.dropped();
        let active = &mut self.pending[n..];
        if n > 0 {
            for (i, v) in active.iter_mut().take(72).enumerate() {
                *v *= i as f32 / 72.
            }
        }
        send(active);
        self.detector = None;
        self.pending.clear();
    }
}

impl Engine {
    /// Advisory; only `say_batch_with_lead` with ≥4 seconds unplayed can
    /// narrow. All other methods and every new engine use full width.
    pub fn set_mode(&mut self, mode: Mode) {
        self.mode = mode;
    }

    /// Speak one to four independent pieces as if by repeated `say` calls.
    /// Each request is `(text, seed, max_frames)`; its own frame limit replaces
    /// the engine default for this call. Trim only piece zero if requested.
    /// Every callback runs on the caller, in piece order. Later pieces can be
    /// computed concurrently, but their PCM waits for all preceding pieces.
    /// Multiple pieces use the model pool for decoding, not a second pool.
    pub fn say_batch(
        &mut self,
        voice: &Voice,
        requests: &[(&str, u64, usize)],
        trim_first: bool,
        cancel: &AtomicBool,
        sink: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<BatchStats> {
        self.batch(voice, requests, trim_first, Duration::ZERO, cancel, sink)
    }
    /// A follow-up batch with an estimate of previously submitted audio
    /// that is *still unplayed*. Never count work merely queued for inference.
    /// No initial trimming: the preceding piece already started this answer.
    pub fn say_batch_with_lead(
        &mut self,
        voice: &Voice,
        requests: &[(&str, u64, usize)],
        lead: Duration,
        cancel: &AtomicBool,
        sink: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<BatchStats> {
        self.batch(voice, requests, false, lead, cancel, sink)
    }
    fn batch(
        &mut self,
        voice: &Voice,
        requests: &[(&str, u64, usize)],
        trim_first: bool,
        lead: Duration,
        cancel: &AtomicBool,
        sink: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<BatchStats> {
        let start = Instant::now();
        let n = requests.len();
        if !(1..=4).contains(&n) {
            return fail("expected 1 to 4 requests");
        }
        if requests
            .iter()
            .any(|&(_, _, max)| !(1..=4096).contains(&max))
        {
            return fail("max frames must be 1..=4096");
        }
        let full = self.pool.n();
        let (width, target) = self.mode.budget(full, lead);
        if let &[(text, seed, max)] = requests
            && width == full
        {
            let stats = self.render(
                voice,
                text,
                seed,
                cancel,
                &mut |pcm| sink(0, pcm),
                trim_first,
                max,
            )?;
            return Ok(BatchStats {
                start_lanes: full,
                end_lanes: full,
                pieces: vec![stats],
                first_ms: stats.first_ms,
                elapsed_ms: stats.elapsed_ms,
                cancelled: stats.cancelled,
            });
        }
        self.profile = [0.; 4];
        let stop = || cancel.load(Ordering::Acquire);
        let mut result = BatchStats {
            start_lanes: width,
            end_lanes: width,
            pieces: vec![Stats::default(); n],
            ..Default::default()
        };
        // Validate everything before the first callback. No partial answer
        // followed by a validation error in a later piece.
        for &(text, _, _) in requests {
            if stop() {
                result.cancelled = true;
                for piece in &mut result.pieces {
                    piece.cancelled = true
                }
                return Ok(result);
            }
            self.tokens(text)?;
        }
        let _guard = cores::bind_group(&self.lead);
        // Later pieces store 16 codec IDs per frame, not PCM. This needs one
        // decoder state and defers decoding secondary pieces until their turn.
        let mut state = None;
        let mut queue = vec![Vec::<model::Frame>::new(); n];
        let mut done = vec![false; n];
        let mut speaking = 0;
        let mut gate = Gate::new(trim_first);
        let (mut decoder, mut front) = (Duration::ZERO, Duration::ZERO);
        let ms = |t: Duration| t.as_secs_f64() * 1000.;
        let elapsed = || ms(start.elapsed());
        // Count only actual, already submitted samples. In particular a
        // buffered second sentence cannot create fictitious playback lead.
        let end = Cell::new(ms(lead));
        let limit = self.pool.narrow(width);
        // Coordinator-only cancellation checkpoints run between complete
        // fork/join regions, including every half-layer of a long prompt and
        // every decoder packet. Never stay narrow until the *end* of a long
        // prefill if the caller's reserve is already running out.
        let stop = || {
            if width < full && self.pool.n() < full && end.get() - elapsed() < MIN_BANK_MS {
                limit.restore();
            }
            cancel.load(Ordering::Acquire)
        };
        let first_frame = Cell::new(None::<f64>);
        let generated = Cell::new(0usize);
        let allowance = |_, _, _| {
            let t = elapsed();
            let ahead = end.get() - t;
            if width < full
                && restore(
                    ahead,
                    t - first_frame.get().unwrap_or(t),
                    generated.get(),
                    target,
                )
            {
                limit.restore();
            }
            // Three 80ms frames of reserve. Thin out to just the piece being
            // heard when the consumer catches up. Larger prompt slices only
            // once there is generous slack to amortize shared matrix reads.
            if ahead < 240. {
                None
            } else {
                // Spend at most eight secondary prompt rows per queued
                // 80-ms frame. Cap the layer size for bounded cancellation.
                Some(((ahead / 80.).floor() as usize).min(32) * 8)
            }
        };
        let mut completed = vec![0.; n];
        let mut send = |id: usize, pcm: &[f32]| {
            if stop() {
                return;
            }
            let now = elapsed();
            if result.first_ms == 0. {
                result.first_ms = now;
            }
            if result.pieces[id].first_ms == 0. {
                result.pieces[id].first_ms = now;
            }
            end.set(end.get().max(now) + pcm.len() as f64 / 24.);
            sink(id, pcm)
        };
        let offset = elapsed();
        let timing = self.model.scheduled(
            &self.pool,
            &voice.prompt,
            requests,
            n,
            1,
            true,
            allowance,
            &stop,
            |id, frame| {
                if stop() {
                    return;
                }
                if let Some(frame) = frame {
                    if first_frame.get().is_some() {
                        generated.set(generated.get() + 1);
                    } else if id + 1 == n {
                        // Requests are admitted in order; one pending prompt
                        // at a time means no earlier prefill is outstanding.
                        first_frame.set(Some(elapsed()));
                    }
                    queue[id].push(frame)
                } else {
                    done[id] = true;
                }
                if id != speaking {
                    return;
                }
                while speaking < n && !stop() {
                    let pending = &mut queue[speaking];
                    // Keep the first packets immediate. Once safely ahead,
                    // pair contiguous codes from the *same* piece. Always
                    // empty the last partial chunk before advancing.
                    let lead = end.get() - elapsed();
                    if !done[speaking] && state.is_some() && pending.len() == 1 && lead >= 240. {
                        break;
                    }
                    for chunk in pending.chunks(2) {
                        if stop() {
                            return;
                        }
                        let t = Instant::now();
                        let s = state.get_or_insert_with(|| voice.state.clone());
                        let (pcm, f) = self.voc.decode(&self.pool, s, chunk);
                        decoder += t.elapsed();
                        front += f;
                        for part in pcm.chunks(1920) {
                            if stop() {
                                return;
                            }
                            gate.pass(part, false, |row| send(speaking, row));
                        }
                    }
                    pending.clear();
                    if !done[speaking] {
                        break;
                    }
                    if speaking == 0 {
                        gate.pass(&[], true, |row| send(0, row));
                        gate = Gate::new(false);
                    }
                    state = None;
                    completed[speaking] = elapsed();
                    speaking += 1;
                }
            },
        );
        let frames = timing.frames.iter().sum::<usize>().max(1);
        self.profile = [timing.talk, timing.cp, decoder, front].map(|d| ms(d) / frames as f64);
        result.cancelled = stop();
        result.end_lanes = self.pool.n();
        result.elapsed_ms = elapsed();
        for (i, piece) in result.pieces.iter_mut().enumerate() {
            piece.frames = timing.frames[i];
            piece.elapsed_ms = completed[i];
            piece.hit_max = timing.limit.contains(&i);
            piece.stopped = done[i] && !piece.hit_max;
            piece.cancelled = result.cancelled && i >= speaking;
            if !timing.ready[i].is_zero() {
                piece.prefill_ms = offset + ms(timing.ready[i]);
            }
        }
        Ok(result)
    }
}
#[cfg(test)]
#[test]
fn reserve_and_throughput() {
    let safe = Duration::from_secs(5);
    assert_eq!(Mode::Balanced.budget(8, safe).0, 4);
    assert_eq!(Mode::Economy.budget(6, safe).0, 2);
    for mode in [Mode::Balanced, Mode::Economy, Mode::Fast] {
        assert_eq!(mode.budget(6, Duration::from_secs(3)).0, 6);
    }
    assert!(restore(2999., 0., 0, 0.5));
    assert!(!restore(3001., 3000., 31, 0.5));
    assert!(restore(4000., 1700., 40, 0.5));
    assert!(!restore(4000., 1700., 40, 0.75));
    assert!(restore(4000., 2500., 40, 0.75));
}
