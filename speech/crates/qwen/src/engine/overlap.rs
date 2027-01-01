//! The predictor still uses the entire pool. Only the next talker's single
//! row runs beside the current frame's speech decoder, and they rejoin before
//! the next predictor call. The same cores alternate between the two phases.
use super::*;
use crate::model::{Frame, Timings};
use std::{sync::mpsc::sync_channel, time::Duration};
mod clock;
mod plan;
use clock::{Cost, Stamp};
pub(super) use plan::Plan;

// The current talk and decoder cost is available when next() returns. Wait
// for the next predictor before accounting for that particular schedule.
enum Sample {
    Baseline(Duration, Duration),
    Trial {
        parallel: bool,
        compute: Cost,
        resume: Stamp,
    },
}

pub(super) fn run(
    model: &Model,
    voc: &Voc,
    p: &Pool,
    groups: &[Vec<usize>],
    suffix: usize,
    mut auto: Option<&mut Plan>,
    state: State,
    voice: &Prompt,
    text: &str,
    seed: u64,
    max: usize,
    stop: &dyn Fn() -> bool,
    lead: &dyn Fn() -> f64,
    play: &mut dyn FnMut(&[f32], bool),
    decoder: &mut Duration,
    front: &mut Duration,
) -> Result<Timings> {
    let mut state = Some(state);
    std::thread::scope(|scope| {
        let (send, recv) = sync_channel::<(State, Frame, usize)>(1);
        let (reply, pcm) = sync_channel(1);
        // Construct the auxiliary pool only for a buffered noninitial frame.
        // A constrained host can refuse more workers; serial is always valid.
        let worker = move || {
            let mut aux = None;
            let mut _binding = None;
            while let Ok((mut state, frame, width)) = recv.recv() {
                if aux.is_none() {
                    let masks = &groups[width..];
                    let ids: Vec<_> = masks.iter().map(|g| g[0]).collect();
                    match Pool::create_placed(
                        &ids,
                        true,
                        ids.len(),
                        cores::quota_bound(),
                        Some(masks),
                    ) {
                        Ok(pool) => {
                            _binding = Some(cores::bind_group(&masks[0]));
                            aux = Some(pool);
                        }
                        Err(_) => {
                            let _ = reply.send((state, None));
                            break;
                        }
                    }
                }
                let pool = aux.as_ref().unwrap();
                debug_assert_eq!(pool.n(), groups.len() - width);
                pool.sleep_from(usize::MAX);
                let t = Instant::now();
                let (samples, f) = voc.decode(pool, &mut state, &[frame]);
                pool.sleep_from(1);
                if reply
                    .send((state, Some((samples, t.elapsed(), f))))
                    .is_err()
                {
                    break;
                }
            }
        };
        let mut init = Some(worker);
        let mut available = true;
        // This endpoint must drop before the scope joins the worker, even
        // when a blocking sink unwinds. At most one frame is ever in flight.
        let mut frames = 0usize;
        let mut pending = None;
        let timing = model.cooperative(p, voice, text, seed, max, stop, |frame, next| {
            if let Some(plan) = auto.as_deref_mut() {
                if let Some(previous) = pending.take() {
                    match previous {
                        Sample::Baseline(t, d) => plan.baseline(groups.len(), t, d),
                        Sample::Trial {
                            parallel,
                            compute,
                            resume,
                        } => plan.trial(parallel, compute + resume.elapsed()),
                    }
                }
            }
            frames += 1;
            let eligible = frames > 1 && frames < max && available && lead() >= 0.16;
            let split = if let Some(plan) = auto.as_deref() {
                if plan.choose() {
                    plan.width().unwrap_or(0)
                } else {
                    0
                }
            } else {
                suffix
            };
            if eligible
                && split > 0
                && let Some(worker) = init.take()
            {
                if std::thread::Builder::new()
                    .spawn_scoped(scope, worker)
                    .is_err()
                {
                    available = false;
                    if let Some(plan) = auto.as_deref_mut() {
                        plan.disable();
                    }
                }
            }
            let sampling = eligible && auto.as_deref().is_some_and(Plan::sampling);
            if eligible && available && split > 0 {
                let width = groups.len() - split;
                let start = Stamp::new(sampling);
                let narrow = p.narrow(width);
                p.sleep_from(width);
                send.send((state.take().unwrap(), frame, width)).unwrap();
                next();
                let (s, result) = pcm.recv().unwrap();
                p.sleep_from(usize::MAX);
                drop(narrow);
                state = Some(s);
                let (samples, d, f) = result.unwrap_or_else(|| {
                    available = false;
                    if let Some(plan) = auto.as_deref_mut() {
                        plan.disable();
                    }
                    let t = Instant::now();
                    let (samples, f) = voc.decode(p, state.as_mut().unwrap(), &[frame]);
                    (samples, t.elapsed(), f)
                });
                *front += f;
                *decoder += d;
                let compute = start.elapsed();
                play(&samples, false);
                if sampling {
                    pending = Some(Sample::Trial {
                        parallel: true,
                        compute,
                        resume: Stamp::new(true),
                    });
                }
            } else {
                let t = Stamp::new(sampling);
                let (samples, f) = voc.decode(p, state.as_mut().unwrap(), &[frame]);
                let d = t.elapsed();
                *decoder += d.wall;
                *front += f;
                play(&samples, false);
                let t = Stamp::new(sampling);
                next();
                let talk = t.elapsed();
                if eligible
                    && let Some(plan) = auto.as_deref()
                    && (sampling || plan.width().is_none())
                {
                    pending = Some(if plan.width().is_none() {
                        Sample::Baseline(talk.wall, d.wall)
                    } else {
                        Sample::Trial {
                            parallel: false,
                            compute: d + talk,
                            resume: Stamp::new(true),
                        }
                    });
                }
            }
        });
        drop(send);
        Ok(timing)
    })
}
