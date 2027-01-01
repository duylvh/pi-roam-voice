//! Compare *real* prompt layers, without running any layer twice. Avoid
//! letting a last-query-only layer, short batch join or cancelled half-layer
//! enter the sample. No OS, CPU model or known clock-speed constants.
use super::Pool;
use std::{cell::RefCell, time::Instant};

const SCREEN: usize = 12;
const ORDER: [usize; SCREEN] = [0, 1, 2, 3, 3, 2, 1, 0, 2, 0, 3, 1];
const PAIRS: usize = 5;
const TRIALS: usize = SCREEN + 2 * PAIRS;

// 0 = base pool. Positive = full helper width, giving each base worker
// `weight` times the tile count of a helper. Screen equal through 3:1.
#[derive(Default)]
pub(super) struct Calibration {
    values: [f64; TRIALS],
    n: usize,
    candidate: usize,
    selected: Option<usize>,
    recheck: bool,
}
impl Calibration {
    fn pick(&self) -> usize {
        if let Some(w) = self.selected {
            return w;
        }
        if self.n < SCREEN {
            // Vary the order within each block. Fold warm-up, supply changes
            // and cold helper startup into the measurement, not a startup job.
            return ORDER[self.n];
        }
        if matches!((self.n - SCREEN) % 4, 0 | 3) {
            self.candidate
        } else {
            0
        }
    }
    fn note(&mut self, secs: f64) {
        let weight = self.pick();
        self.values[self.n] = secs.max(f64::MIN_POSITIVE);
        self.n += 1;
        if self.n == SCREEN {
            let mut projected = [0.; 4];
            // Median per-block ratios are robust to monotone clock changes.
            for i in 0..4 {
                let mut cost: [f64; 3] = std::array::from_fn(|b| {
                    let mut row = [0.; 4];
                    for col in 0..4 {
                        let idx = 4 * b + col;
                        row[ORDER[idx]] = self.values[idx];
                    }
                    row[i] / row[0]
                });
                cost.sort_unstable_by(f64::total_cmp);
                projected[i] = cost[1];
            }
            self.candidate = (1..4)
                .min_by(|&a, &b| projected[a].total_cmp(&projected[b]))
                .unwrap();
            // Never chase a large regression for another ten layers.
            if projected[self.candidate] >= 1.1 {
                self.selected = Some(0);
            }
        } else if self.n == TRIALS {
            let mut ratios: [f64; PAIRS] = std::array::from_fn(|i| {
                let first = SCREEN + 2 * i;
                self.values[first + i % 2] / self.values[first + 1 - i % 2]
            });
            ratios.sort_unstable_by(f64::total_cmp);
            self.recheck = false;
            self.selected = Some(if ratios[PAIRS / 2] < 0.9 {
                self.candidate
            } else {
                0
            });
        } else if self.n > 1 && weight > 0 && !self.recheck && secs > 3. * self.values[0] {
            // Gross contention: stop the experiment while still in this prompt.
            self.selected = Some(0);
        }
    }
}

pub(crate) struct Layer<'a> {
    trial: &'a RefCell<Calibration>,
    weight: &'a std::cell::Cell<usize>,
    start: Instant,
}
impl Layer<'_> {
    pub(crate) fn finish(self) {
        let mut state = self.trial.borrow_mut();
        state.note(self.start.elapsed().as_secs_f64());
        self.weight.set(state.selected.unwrap_or(0));
    }
}
impl Pool {
    pub(crate) fn measure_prompt(&mut self) {
        if self.threads.len() + 1 > self.split.p {
            self.trial = Some(RefCell::new(Calibration::default()));
            self.prefill_weight.set(0);
        }
    }
    pub(crate) fn selected_prompt(&self) -> Option<usize> {
        self.trial.as_ref()?.borrow().selected
    }
    pub(crate) fn trial_layer(&self, rows: usize, idx: usize) -> Option<Layer<'_>> {
        // Large only, and only on the prefix path. Never negotiate during
        // streaming, when the engine is narrowed or alongside a decoder.
        if rows < 64 || idx == 0 || !self.wide.get() || self.limit.get() != usize::MAX {
            return None;
        }
        let trial = self.trial.as_ref()?;
        let mut state = trial.borrow_mut();
        // A successful cold trial may be invalid after changes in system
        // load or power limits. Revalidate each subsequent large prompt
        // with five pairs, without repeating the 12-layer weight search.
        if idx == 1 {
            if state.selected.is_some_and(|weight| weight != 0) || state.recheck {
                state.n = SCREEN;
                state.recheck = true;
                state.selected = None;
            } else if state.selected.is_none() && state.n != 0 {
                *state = Calibration::default();
            }
        }
        if state.selected.is_some() {
            return None;
        }
        self.prefill_weight.set(state.pick());
        Some(Layer {
            trial,
            weight: &self.prefill_weight,
            start: Instant::now(),
        })
    }
}
impl Drop for Layer<'_> {
    fn drop(&mut self) {
        // A cancelled or panicking first prompt cannot accidentally leave a
        // single noisy trial's width in use for the next one.
        self.weight.set(self.trial.borrow().selected.unwrap_or(0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_a_repeated_win_earns_helpers() {
        for (cost, expected) in [
            ([1., 0.9, 0.8, 0.7], 3),
            ([1., 0.89, 0.6, 0.8], 2),
            ([1., 0.85, 1., 1.], 1),
            ([1., 0.97, 1., 1.], 0),
            ([1., 2., 2., 2.], 0),
        ] {
            let mut s = Calibration::default();
            while s.selected.is_none() {
                let n = s.n;
                let time = cost[s.pick()];
                s.note(if n == 4 || n == 13 { time * 1.6 } else { time });
            }
            assert_eq!(s.pick(), expected);
        }
        let mut s = Calibration::default();
        while s.selected.is_none() {
            let cost = if s.n < SCREEN && s.pick() == 2 {
                0.6
            } else {
                1.
            };
            s.note(cost);
        }
        assert_eq!(s.pick(), 0);
    }
}
