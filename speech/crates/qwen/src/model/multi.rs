//! Continuous (ragged) batching. The first request starts alone. While it
//! speaks, later prompts enter the *same* talker GEMM in bounded chunks.
//! Each request owns its RNG, KV, text and generated token history.
use super::*;

struct Job {
    id: usize,
    cache: Cache,
    pred: Cache,
    rng: Rng,
    used: Vec<usize>,
    x: Vec<f32>,
    offset: usize,
    trailing: Vec<f32>,
    h: Vec<f32>,
    frame: Frame,
    generated: usize,
    finish: bool,
}
#[derive(Default)]
pub struct MultiStats {
    pub first_prefill: Duration,
    pub ready: Vec<Duration>,
    pub first_sample: Duration,
    pub first_cp: Duration,
    pub talk: Duration,
    pub cp: Duration,
    pub frames: Vec<usize>,
    pub steps: usize,
    pub limit: Vec<usize>,
}
impl Model {
    fn batch_predict(&self, p: &Pool, ready: &mut [&mut Job], stop: &dyn Fn() -> bool) {
        let d = self.cp.dim;
        for job in &mut *ready {
            job.pred.clear();
        }
        for i in 0..15 {
            if stop() {
                return;
            }
            let m = if i == 0 { 2 } else { 1 };
            let mut x = Vec::with_capacity(ready.len() * self.talk.dim * m);
            for job in &*ready {
                if i == 0 {
                    x.extend_from_slice(&job.h)
                }
                x.extend(self.code(i, job.frame[i]));
            }
            if let Some(proj) = &self.project {
                x = proj.mul(p, &x)
            }
            let mut items = ready
                .iter_mut()
                .map(|job| (&mut job.pred, m))
                .collect::<Vec<_>>();
            let y = self.cp.many(p, &mut items, x);
            let h = if i == 0 {
                y.chunks_exact(2 * d)
                    .flat_map(|x| x[d..].iter().copied())
                    .collect()
            } else {
                y
            };
            let logits = self.heads[i].mul(p, &h);
            for (job, row) in ready.iter_mut().zip(logits.chunks_exact(2048)) {
                job.frame[i + 1] = job.rng.sample(row, false)
            }
        }
    }
    /// `join` is the maximum number of extra prompt rows per talker step while
    /// another sentence is playing. Zero fills the batch before playback (throughput mode).
    pub fn many(
        &self,
        p: &Pool,
        prompt: &Prompt,
        requests: &[(String, u64)],
        width: usize,
        join: usize,
        max: usize,
        emit: impl FnMut(usize, Option<Frame>),
    ) -> MultiStats {
        assert!((1..=16).contains(&width));
        assert!(max > 0);
        let guard = std::env::var("GUARD_MS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(200);
        let prompt_batch = std::env::var("PROMPTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, width);
        let hybrid_join = std::env::var_os("HYBRID_JOIN").is_some();
        let reqs = requests
            .iter()
            .map(|(text, seed)| (text.as_str(), *seed, max))
            .collect::<Vec<_>>();
        self.scheduled(
            p,
            prompt,
            &reqs,
            width,
            prompt_batch,
            hybrid_join,
            |id, generated, started| {
                let urgent = guard != 0
                    && id == 0
                    && started
                        .is_some_and(|t| generated * 80 < t.elapsed().as_millis() as usize + guard);
                (!urgent).then_some(join)
            },
            &|| false,
            emit,
        )
    }
    /// A step can admit unbounded prompt rows (Some(0)), bounded rows, or
    /// run only the first unfinished piece (None). Library callers base the
    /// decision on actually submitted samples, after trimming and queueing.
    pub(crate) fn scheduled(
        &self,
        p: &Pool,
        prompt: &Prompt,
        requests: &[(&str, u64, usize)],
        width: usize,
        prompt_batch: usize,
        hybrid_join: bool,
        allowance: impl Fn(usize, usize, Option<Instant>) -> Option<usize>,
        stop: &dyn Fn() -> bool,
        mut emit: impl FnMut(usize, Option<Frame>),
    ) -> MultiStats {
        let origin = Instant::now();
        let mut started = None;
        let d = self.talk.dim;
        let mut stats = MultiStats {
            ready: vec![Duration::ZERO; requests.len()],
            frames: vec![0; requests.len()],
            ..Default::default()
        };
        let mut jobs: Vec<Job> = vec![];
        let mut next = 0;
        while next < requests.len() || !jobs.is_empty() {
            if stop() {
                break;
            }
            let t = Instant::now();
            let idle = jobs.is_empty();
            let rows = if idle {
                allowance(next, 0, None)
            } else {
                allowance(jobs[0].id, jobs[0].generated, started)
            };
            let urgent = !idle && rows.is_none();
            let join = rows.unwrap_or(1);
            let mut entering = jobs.iter().filter(|j| j.x.len() - j.offset > d).count();
            while !urgent
                && next < requests.len()
                && jobs.len() < width
                && (join == 0 || entering < prompt_batch)
            {
                if stop() {
                    return stats;
                }
                let (text, seed, _) = requests[next];
                let mut cache = prompt.prefix.clone();
                let (x, trailing) = self.prepare_text(p, prompt, text, &mut cache);
                jobs.push(Job {
                    id: next,
                    cache,
                    pred: Cache::default(),
                    rng: Rng(seed),
                    used: vec![],
                    x,
                    offset: 0,
                    trailing,
                    h: vec![],
                    frame: [0; 16],
                    generated: 0,
                    finish: false,
                });
                next += 1;
                entering += 1;
                if join > 0 && idle {
                    break;
                }
            }
            // Spread JOIN new rows across all partial prompts, preserving
            // sequence-local KV and the exact operation order within each row.
            let quota = if entering == 0 {
                1
            } else {
                (join / entering).max(1)
            };
            let mut x = vec![];
            let mut ends = vec![];
            let mut items = vec![];
            let active = if urgent { 1 } else { jobs.len() };
            for job in jobs.iter_mut().take(active) {
                let rem = (job.x.len() - job.offset) / d;
                let rows = if idle || join == 0 {
                    rem
                } else {
                    rem.min(quota)
                };
                assert!(rows > 0);
                x.extend_from_slice(&job.x[job.offset..job.offset + rows * d]);
                job.offset += rows * d;
                ends.push(x.len());
                items.push((&mut job.cache, rows));
            }
            let single = items.len() == 1;
            let last = p.library
                && cfg!(any(
                    target_arch = "x86_64",
                    all(target_os = "macos", target_arch = "aarch64")
                ))
                && single;
            let forward = || self.talk.run_many(p, &mut items, x, last, stop);
            let y = if idle || (hybrid_join && ends.last().is_some_and(|&n| n >= d * 48)) {
                p.during_prefill(forward)
            } else {
                forward()
            };
            if y.is_empty() || stop() {
                break;
            }
            stats.steps += 1;
            if stats.steps == 1 {
                stats.first_prefill = t.elapsed()
            }
            let mut ready = Vec::with_capacity(jobs.len());
            let mut h = vec![];
            for (job, end) in jobs.iter_mut().zip(ends) {
                if job.offset == job.x.len() {
                    if job.generated == 0 {
                        stats.ready[job.id] = origin.elapsed();
                    }
                    job.h.clear();
                    let end = if last { d } else { end };
                    job.h.extend_from_slice(&y[end - d..end]);
                    h.extend_from_slice(&job.h);
                    ready.push(job)
                }
            }
            if ready.is_empty() {
                stats.talk += t.elapsed();
                continue;
            }
            let mut logits = self.head.mul(p, &h);
            for (job, row) in ready.iter_mut().zip(logits.chunks_exact_mut(self.head.n)) {
                for &id in &job.used {
                    let x = &mut row[id];
                    *x = if *x < 0. { *x * 1.05 } else { *x / 1.05 }
                }
                let id = job.rng.sample(row, job.generated >= 2);
                if id == 2150 {
                    job.finish = true;
                    emit(job.id, None);
                    continue;
                }
                if !job.used.contains(&id) {
                    job.used.push(id)
                }
                job.frame[0] = id;
            }
            stats.talk += t.elapsed();
            if stats.steps == 1 {
                stats.first_sample = t.elapsed() - stats.first_prefill
            }
            ready.retain(|job| !job.finish);
            if !ready.is_empty() {
                let t = Instant::now();
                self.batch_predict(p, &mut ready, stop);
                stats.cp += t.elapsed();
                if stats.steps == 1 {
                    stats.first_cp = t.elapsed()
                }
            }
            for job in ready {
                if stop() {
                    return stats;
                }
                emit(job.id, Some(job.frame));
                if job.id == 0 && started.is_none() {
                    started = Some(Instant::now())
                }
                let offset = job.generated * d;
                job.generated += 1;
                stats.frames[job.id] += 1;
                if job.generated == requests[job.id].2 {
                    job.finish = true;
                    stats.limit.push(job.id);
                    emit(job.id, None);
                    continue;
                }
                job.x = self.embed(&job.frame);
                plus(
                    &mut job.x,
                    job.trailing.get(offset..offset + d).unwrap_or(&prompt.pad),
                );
                job.offset = 0;
            }
            jobs.retain(|job| !job.finish);
        }
        stats
    }
}
