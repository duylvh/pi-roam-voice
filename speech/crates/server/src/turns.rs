//! Turns to speak with an engine: one utterance at a time, and of those waiting the one whose listeners run out of sound first. Someone who
//! hears nothing yet comes before someone with seconds in hand; whoever waits comes ahead of all who ask later, so nobody
//! waits forever.

use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::Notify;

struct Line<T> {
    /// What a turn is over: taken while somebody has it.
    held: Option<T>,
    /// When each who waits needs it, and its number.
    waiting: Vec<(Instant, u64)>,
    count: u64,
}

pub struct Turns<T> {
    line: Mutex<Line<T>>,
    changed: Notify,
}

/// Somebody's turn: over with it.
pub struct Turn<T> {
    turns: Arc<Turns<T>>,
    held: Option<T>,
}

/// Somebody who waits: out of the line when it is dropped, served or not.
struct Waiter<'a, T>(&'a Turns<T>, u64);

impl<T> Drop for Waiter<'_, T> {
    fn drop(&mut self) {
        self.0.line().waiting.retain(|(_, number)| *number != self.1);
        self.0.changed.notify_waiters();
    }
}

impl<T: Default> Default for Turns<T> {
    fn default() -> Self {
        Turns { line: Mutex::new(Line { held: Some(T::default()), waiting: vec![], count: 0 }), changed: Notify::new() }
    }
}

impl<T> Turns<T> {
    fn line(&self) -> std::sync::MutexGuard<'_, Line<T>> {
        self.line.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn enter(&self, due: Instant) -> Waiter<'_, T> {
        let mut line = self.line();
        line.count += 1;
        let number = line.count;
        line.waiting.push((due, number));
        Waiter(self, number)
    }

    /// Takes it if it is free and `waiter` comes first.
    fn take(self: &Arc<Self>, waiter: &Waiter<T>) -> Option<Turn<T>> {
        let mut line = self.line();
        let first = line.waiting.iter().min().is_some_and(|(_, number)| *number == waiter.1);
        let held = line.held.take_if(|_| first)?;
        drop(line);
        Some(Turn { turns: self.clone(), held: Some(held) })
    }

    /// The turn, needed at `due`.
    pub async fn turn(self: &Arc<Self>, due: Instant) -> Turn<T> {
        let waiter = self.enter(due);
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            // From here on no change is missed.
            changed.as_mut().enable();
            if let Some(turn) = self.take(&waiter) {
                return turn;
            }
            changed.await;
        }
    }

    /// The turn, if nobody has it or waits for it.
    pub fn idle(self: &Arc<Self>) -> Option<Turn<T>> {
        let mut line = self.line();
        let held = if line.waiting.is_empty() { line.held.take()? } else { return None };
        drop(line);
        Some(Turn { turns: self.clone(), held: Some(held) })
    }

    /// `turn` on a thread that may block.
    pub fn blocking(self: &Arc<Self>, due: Instant) -> Turn<T> {
        let waiter = self.enter(due);
        loop {
            if let Some(turn) = self.take(&waiter) {
                return turn;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }
}

impl<T> Deref for Turn<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.held.as_ref().expect("held until it is dropped")
    }
}

impl<T> DerefMut for Turn<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.held.as_mut().expect("held until it is dropped")
    }
}

impl<T> Drop for Turn<T> {
    fn drop(&mut self) {
        self.turns.line().held = self.held.take();
        self.turns.changed.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn the_one_who_runs_out_first_comes_next() {
        let turns: Arc<Turns<Vec<&'static str>>> = Arc::default();
        let mut now = turns.turn(Instant::now()).await;
        now.push("first");
        let ask = |name: &'static str, seconds: u64| {
            let turns = turns.clone();
            let due = Instant::now() + Duration::from_secs(seconds);
            tokio::spawn(async move { turns.turn(due).await.push(name) })
        };
        let late = ask("has nine seconds", 9);
        let gone = ask("gives up", 0);
        tokio::task::yield_now().await;
        let soon = ask("hears nothing yet", 0);
        tokio::task::yield_now().await;
        gone.abort();
        let _ = gone.await;
        assert!(turns.idle().is_none());
        drop(now);
        assert!(turns.idle().is_none(), "others wait");
        late.await.unwrap();
        soon.await.unwrap();
        assert_eq!(*turns.turn(Instant::now()).await, ["first", "hears nothing yet", "has nine seconds"]);
    }
}
