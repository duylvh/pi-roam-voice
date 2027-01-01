//! Output-only, causal start gate. Generated codes and vocoder state are never
//! touched. Only examine leading quiet audio in the very first answer piece.
const WINDOW: usize = 120; // 5 ms at 24 kHz
const KEEP: usize = 8 * WINDOW; // preserve at least 40ms before a possible consonant
const FADE: usize = 3 * 24;
const MIN_PACKET: usize = 60 * 24;
const MAX_LOOK: usize = 24 * 1200;
#[derive(Default)]
pub struct StartGate {
    pending: Vec<i16>,
    inspected: usize,
    cut: Option<usize>,
    sent: bool,
    two_hit: bool,
    candidate: Option<usize>,
}
impl StartGate {
    /// Require confirmation for low-level energy. A peak still opens
    /// immediately. Keep preroll relative to the first block, not the hit
    /// that confirmed it. At most 15 ms of look-ahead inside our 60 ms packet.
    pub fn two_hit() -> Self {
        Self {
            two_hit: true,
            ..Self::default()
        }
    }
    pub fn dropped(&self) -> usize {
        self.cut.unwrap_or(0)
    }
    /// A single 5 ms block at -62 dBFS RMS, or peak at -50 dBFS,
    /// is enough to protect it and everything after it. Don't wait for
    /// vowel-like energy. Silence after the first piece is never trimmed.
    pub fn push(&mut self, chunk: &[i16], end: bool) -> Vec<i16> {
        if self.sent {
            return chunk.to_vec();
        }
        self.pending.extend_from_slice(chunk);
        while self.cut.is_none() && self.inspected + WINDOW <= self.pending.len() {
            let row = &self.pending[self.inspected..][..WINDOW];
            let energy = row.iter().map(|&s| (s as i64) * (s as i64)).sum::<i64>();
            let high = row.iter().any(|&s| s.unsigned_abs() >= 104);
            let quiet_hit = energy >= WINDOW as i64 * 26 * 26;
            if high || quiet_hit {
                let recent = self
                    .candidate
                    .filter(|&old| self.inspected - old <= 3 * WINDOW);
                if high || !self.two_hit || recent.is_some() {
                    self.cut = Some(recent.unwrap_or(self.inspected).saturating_sub(KEEP));
                    break;
                }
                self.candidate = Some(self.inspected);
            }
            self.inspected += WINDOW;
            if self.inspected >= MAX_LOOK {
                self.cut = Some(self.inspected - KEEP);
                break;
            }
        }
        if end && self.cut.is_none() {
            self.cut = Some(0)
        }
        let Some(n) = self.cut else { return vec![] };
        if !end && self.pending.len() - n < MIN_PACKET {
            return vec![];
        }
        self.sent = true;
        let mut y = self.pending.split_off(n);
        self.pending.clear();
        if n > 0 {
            for (i, s) in y.iter_mut().take(FADE).enumerate() {
                *s = (*s as i32 * i as i32 / FADE as i32) as i16;
            }
        }
        y
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn confirmation_and_peak() {
        let mut x = vec![0; 9600];
        x[1440..1560].fill(27); // one noise window
        x[6000..6120].fill(27); // quiet consonant with brief gap
        x[6360..6480].fill(27);
        for width in [1, 113, 1920, 4096] {
            let mut gate = StartGate::two_hit();
            let mut y = vec![];
            for input in x.chunks(width) {
                y.extend(gate.push(input, false))
            }
            assert_eq!(gate.dropped(), 6000 - KEEP);
            assert_eq!(&x[gate.dropped() + FADE..], &y[FADE..]);
        }
        x[2880] = 104;
        let mut gate = StartGate::two_hit();
        gate.push(&x, true);
        assert_eq!(gate.dropped(), 2880 - KEEP);
    }
    #[test]
    fn protect_quiet_leading_consonant() {
        let mut x = vec![2; 7200];
        x.extend(vec![27; 120]);
        x.extend(vec![3; 4800]);
        x.extend(vec![9000; 4800]);
        for width in [1, 113, 1920, 4096] {
            let mut g = StartGate::default();
            let mut y = Vec::new();
            for a in x.chunks(width) {
                y.extend(g.push(a, false))
            }
            y.extend(g.push(&[], true));
            assert_eq!(g.dropped(), 7200 - KEEP);
            assert_eq!(&x[g.dropped() + FADE..], &y[FADE..]);
            assert_eq!(y[0], 0);
        }
    }
}
