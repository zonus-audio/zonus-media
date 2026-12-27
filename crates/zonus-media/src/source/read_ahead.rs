//! The thread that fills streamed sources' windows.

use super::StreamAudioSource;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The longest the thread sleeps between looks. A source asks for a window by setting a position
/// the thread picks up on its next look, so this bounds how stale a request can get.
const MAX_WAIT: Duration = Duration::from_millis(20);

struct Entry {
    source: Weak<StreamAudioSource>,
    due: Instant,
}

struct Shared {
    entries: Mutex<Vec<Entry>>,
    wake: Condvar,
    stop: AtomicBool,
}

/// One background thread serving any number of streamed sources, as C++'s `TimeSliceThread` did:
/// each source says, every time it is served, how long until it is worth asking again.
///
/// Sources are held weakly, so a source that is dropped is simply forgotten. Owned by whoever owns
/// the engine; a source does not go looking for a thread.
pub struct ReadAhead {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl ReadAhead {
    pub fn start() -> Self {
        let shared = Arc::new(Shared {
            entries: Mutex::new(Vec::new()),
            wake: Condvar::new(),
            stop: AtomicBool::new(false),
        });
        let worker = shared.clone();
        let thread = std::thread::Builder::new()
            .name("zonus streaming".into())
            .spawn(move || run(&worker))
            .expect("spawning the read-ahead thread");
        ReadAhead {
            shared,
            thread: Some(thread),
        }
    }

    /// Serve `source` from now on.
    pub fn attach(&self, source: &Arc<StreamAudioSource>) {
        let mut entries = self.shared.entries.lock().expect("entries");
        entries.push(Entry {
            source: Arc::downgrade(source),
            due: Instant::now(),
        });
        self.shared.wake.notify_one();
    }
}

fn run(shared: &Shared) {
    let mut entries = shared.entries.lock().expect("entries");
    while !shared.stop.load(Ordering::Relaxed) {
        entries.retain(|e| e.source.strong_count() > 0);
        let now = Instant::now();
        let due: Vec<Arc<StreamAudioSource>> = entries
            .iter()
            .filter(|e| e.due <= now)
            .filter_map(|e| e.source.upgrade())
            .collect();
        if !due.is_empty() {
            drop(entries);
            let waits: Vec<(*const StreamAudioSource, u64)> =
                due.iter().map(|s| (Arc::as_ptr(s), s.service())).collect();
            drop(due);
            entries = shared.entries.lock().expect("entries");
            let now = Instant::now();
            for e in entries.iter_mut() {
                if let Some((_, ms)) = waits.iter().find(|(p, _)| *p == e.source.as_ptr()) {
                    e.due = now + Duration::from_millis(*ms);
                }
            }
            continue;
        }
        let next = entries
            .iter()
            .map(|e| e.due)
            .min()
            .map_or(MAX_WAIT, |d| d.saturating_duration_since(now));
        entries = shared
            .wake
            .wait_timeout(entries, next.min(MAX_WAIT))
            .expect("entries")
            .0;
    }
}

impl Drop for ReadAhead {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        self.shared.wake.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
