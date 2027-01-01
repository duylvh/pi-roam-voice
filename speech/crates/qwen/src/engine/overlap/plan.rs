//! Bounded on-the-job calibration. No synthetic speech or timed warmup at load.
//! Each observation is an actual generated frame, including the predictor
//! **after** the proposed overlap (which pays for waking borrowed workers).
use super::clock::Cost;
use std::time::Duration;

const PAIRS: usize = 5;
const WARM: usize = 3;
#[derive(Default)]
pub(crate) struct Plan {
    serial: [Option<(Duration, Duration)>; WARM],
    proposed: Option<usize>,
    trials: [Option<Cost>; 1 + 2 * PAIRS],
    final_choice: Option<usize>,
}
impl Plan {
    // Ages across utterances, but not across loads or engines. A known zero
    // is a deliberate decision to keep the serial implementation.
    pub(crate) fn width(&self) -> Option<usize> {
        self.final_choice.or(self.proposed)
    }
    pub(crate) fn choose(&self) -> bool {
        if let Some(width) = self.final_choice {
            return width != 0;
        }
        if self.proposed.is_none() {
            return false;
        }
        let n = self.trials.iter().take_while(|v| v.is_some()).count();
        // First overlap is untimed (thread startup); then alternate AB/BA.
        n == 0 || matches!((n - 1) % 4, 0 | 3)
    }
    pub(crate) fn baseline(&mut self, lanes: usize, talk: Duration, decoder: Duration) {
        if self.width().is_some() {
            return;
        }
        if lanes < 2 {
            self.final_choice = Some(0);
            return;
        }
        *self.serial.iter_mut().find(|r| r.is_none()).unwrap() = Some((talk, decoder));
        if self.serial.last().unwrap().is_none() {
            return;
        }
        // Coarse model only: equalize the two phases if their costs scaled
        // inversely with workers. Validate on real frames; DRAM contention,
        // wakeups and nonlinear scaling can wipe out an apparent gain.
        let mut widths = self.serial.map(|row| {
            let (t, d) = row.unwrap();
            let sum = (t + d).as_nanos().max(1);
            let k = (d.as_nanos() * lanes as u128 + sum / 2) / sum;
            (k as usize).clamp(1, lanes / 2)
        });
        widths.sort_unstable();
        self.proposed = Some(widths[WARM / 2]);
    }
    pub(crate) fn sampling(&self) -> bool {
        self.proposed.is_some() && self.final_choice.is_none()
    }
    pub(super) fn trial(&mut self, overlap: bool, cost: Cost) {
        if self.final_choice.is_some() || self.proposed.is_none() {
            return;
        }
        if overlap != self.choose() {
            return;
        }
        *self.trials.iter_mut().find(|r| r.is_none()).unwrap() = Some(cost);
        if self.trials.last().unwrap().is_none() {
            return;
        }
        let median = |field: fn(Cost) -> Option<Duration>| {
            let mut ratios: [f64; PAIRS] = std::array::from_fn(|pair| {
                let t = 1 + 2 * pair;
                let a = field(self.trials[t + pair % 2].unwrap());
                let b = field(self.trials[t + 1 - pair % 2].unwrap());
                match (a, b) {
                    (Some(a), Some(b)) if !a.is_zero() && !b.is_zero() => {
                        a.as_secs_f64() / b.as_secs_f64()
                    }
                    _ => f64::INFINITY,
                }
            });
            ratios.sort_unstable_by(f64::total_cmp);
            ratios[PAIRS / 2]
        };
        // Both elapsed and CPU must win. Process CPU can include unrelated
        // caller threads (or be coarse); be conservative on ambiguous data.
        let faster = median(|c| Some(c.wall)) < 0.98 && median(|c| c.cpu) < 0.98;
        self.final_choice = Some(if faster { self.proposed.unwrap() } else { 0 });
    }
    pub(crate) fn disable(&mut self) {
        self.final_choice = Some(0);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }
    #[test]
    fn split_depends_on_empirical_ratio() {
        for (n, t, d, k) in [
            (8, 15, 4, 2),
            (4, 19, 7, 1),
            (8, 20, 11, 3),
            (6, 2, 10, 3),
            (1, 8, 2, 0),
        ] {
            let mut plan = Plan::default();
            plan.baseline(n, ms(20), ms(200));
            plan.baseline(n, ms(t), ms(d));
            plan.baseline(n, ms(t), ms(d));
            assert_eq!(plan.width(), Some(k));
        }
    }
    #[test]
    fn pair_order_and_noise_rejection() {
        for (candidate, cpu, accepted) in [
            (90, 90, true),
            (90, 101, false),
            (101, 90, false),
            (99, 99, false),
            (90, 0, false),
        ] {
            let mut plan = Plan::default();
            for _ in 0..3 {
                plan.baseline(8, ms(15), ms(4))
            }
            assert!(plan.choose());
            plan.trial(
                true,
                Cost {
                    wall: ms(150),
                    cpu: None,
                },
            );
            for i in 0..10 {
                let a = matches!(i % 4, 0 | 3);
                assert_eq!(plan.choose(), a);
                plan.trial(
                    a,
                    Cost {
                        cpu: Some(ms(if a { cpu } else { 100 })),
                        wall: ms(if i == 0 {
                            900
                        } else if a {
                            candidate
                        } else {
                            100
                        }),
                    },
                );
            }
            assert_eq!(plan.choose(), accepted);
            assert_eq!(plan.width(), Some(if accepted { 2 } else { 0 }));
        }
    }
}
