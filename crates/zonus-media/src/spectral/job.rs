//! The background job that gives media its spectral analysis.

use super::{Analysis, store};
use crate::peaks::{BandPeaks, SpectrogramPeaks};
use crate::source::AudioSourcePtr;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Bands = 0,
    Spectrogram = 1,
}

pub struct Request {
    /// The media's fingerprint: names the file, identifies the result.
    pub key: u64,
    /// What to read.
    pub source: AudioSourcePtr,
    /// The rate of a source held in memory (a file states its own).
    pub ram_rate: f64,
    /// Higher is sooner.
    pub priority: i32,
    pub kind: Kind,
}

/// A finished result, loaded or computed.
pub enum Done {
    Bands(u64, Arc<BandPeaks>),
    Spectrogram(u64, Arc<SpectrogramPeaks>),
}

type Id = (u64, Kind);

struct State {
    store_dir: Option<PathBuf>,
    queue: BTreeMap<Id, Request>,
    done: BTreeSet<Id>,
    in_hand: Option<Id>,
    generation: u64,
    thread: Option<JoinHandle<()>>,
}

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
    may_compute: Box<dyn Fn() -> bool + Send + Sync>,
    on_done: Box<dyn Fn(Done) + Send + Sync>,
    stop: AtomicBool,
    pending: AtomicUsize,
    computed: AtomicUsize,
    fraction: AtomicU64, // f64 bits
    paused: AtomicBool,
}

/// One worker thread, a queue ordered by priority, and for each request -- band levels or a
/// spectrogram -- either the file it already has or a computation that is then written for next
/// time.
///
/// - **Load before compute.** A media whose file is in the store is read, not analysed again -- at
///   any time, because reading a small file costs playback nothing.
/// - **Compute only while `may_compute` says so** -- the app answers "the transport is stopped".
///   Asked between chunks, so starting playback pauses the work within one chunk; the half-built
///   analysis is kept and resumes, and nothing is written until it is whole.
/// - **Reads the media FILE at its own rate** when the source streams from one, and the buffer at
///   the rate the caller states when it is held in memory -- never the stream's windows, which
///   hold audio around the playhead only and would draw the read-ahead away from it.
/// - **Thread-agnostic delivery**: `on_done` runs on the worker; getting a result onto the
///   message thread is the caller's business.
///
/// Nothing here deletes a file.
pub struct SpectralAnalysisJob {
    shared: Arc<Shared>,
}

impl SpectralAnalysisJob {
    pub fn new(
        may_compute: impl Fn() -> bool + Send + Sync + 'static,
        on_done: impl Fn(Done) + Send + Sync + 'static,
    ) -> Self {
        SpectralAnalysisJob {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    store_dir: None,
                    queue: BTreeMap::new(),
                    done: BTreeSet::new(),
                    in_hand: None,
                    generation: 0,
                    thread: None,
                }),
                wake: Condvar::new(),
                may_compute: Box::new(may_compute),
                on_done: Box::new(on_done),
                stop: AtomicBool::new(false),
                pending: AtomicUsize::new(0),
                computed: AtomicUsize::new(0),
                fraction: AtomicU64::new(0),
                paused: AtomicBool::new(false),
            }),
        }
    }

    /// Where files are read from and written to; takes effect for the next request.
    pub fn set_store_dir(&self, dir: Option<PathBuf>) {
        self.shared.state.lock().expect("state").store_dir = dir;
    }

    pub fn store_dir(&self) -> Option<PathBuf> {
        self.shared.state.lock().expect("state").store_dir.clone()
    }

    /// Queue one kind of analysis for a media, once: done or in hand is ignored, already queued
    /// only has its priority raised. Starts the worker on first use.
    pub fn request(&self, r: Request) {
        if r.key == 0 {
            return;
        }
        let id = (r.key, r.kind);
        let mut st = self.shared.state.lock().expect("state");
        if st.done.contains(&id) || st.in_hand == Some(id) {
            return;
        }
        if let Some(q) = st.queue.get_mut(&id) {
            q.priority = q.priority.max(r.priority);
            return;
        }
        st.queue.insert(id, r);
        self.shared.pending.store(
            st.queue.len() + st.in_hand.is_some() as usize,
            Ordering::Relaxed,
        );
        if st.thread.is_none() {
            let shared = self.shared.clone();
            st.thread = Some(
                std::thread::Builder::new()
                    .name("zonus spectral analysis".into())
                    .spawn(move || run(&shared))
                    .expect("spawning the analysis thread"),
            );
        }
        self.shared.wake.notify_all();
    }

    /// Forget everything queued and done, and abandon the media in hand -- a project closed or
    /// replaced. Nothing is written for an abandoned computation.
    pub fn reset(&self) {
        let mut st = self.shared.state.lock().expect("state");
        st.queue.clear();
        st.done.clear();
        st.generation += 1;
        self.shared
            .pending
            .store(st.in_hand.is_some() as usize, Ordering::Relaxed);
        self.shared.wake.notify_all();
    }

    /// The one in hand included.
    pub fn pending_count(&self) -> usize {
        self.shared.pending.load(Ordering::Relaxed)
    }

    /// Of the one in hand, 0..1.
    pub fn current_fraction(&self) -> f64 {
        f64::from_bits(self.shared.fraction.load(Ordering::Relaxed))
    }

    /// Waiting for the transport to stop.
    pub fn is_paused(&self) -> bool {
        self.shared.paused.load(Ordering::Relaxed)
    }

    /// COMPUTED, not loaded: for tests.
    pub fn computed_count(&self) -> usize {
        self.shared.computed.load(Ordering::Relaxed)
    }
}

impl Drop for SpectralAnalysisJob {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        let thread = {
            let mut st = self.shared.state.lock().expect("state");
            st.generation += 1;
            st.thread.take()
        };
        self.shared.wake.notify_all();
        if let Some(t) = thread {
            let _ = t.join();
        }
    }
}

fn run(shared: &Shared) {
    while !shared.stop.load(Ordering::Relaxed) {
        let (r, dir, generation) = {
            let mut st = shared.state.lock().expect("state");
            // Checked under the lock the dropping side takes, so a stop cannot slip in between
            // this look and the wait below.
            if shared.stop.load(Ordering::Relaxed) {
                return;
            }
            // The highest priority; among equals, the lowest id, as C++'s ordered map gives it.
            let best = st
                .queue
                .iter()
                .fold(None::<(&Id, i32)>, |best, (id, q)| match best {
                    Some((_, p)) if p >= q.priority => best,
                    _ => Some((id, q.priority)),
                });
            let Some(id) = best.map(|(id, _)| *id) else {
                st.in_hand = None;
                shared.pending.store(0, Ordering::Relaxed);
                drop(shared.wake.wait(st).expect("state"));
                continue;
            };
            let r = st.queue.remove(&id).expect("queued");
            st.in_hand = Some(id);
            shared.pending.store(st.queue.len() + 1, Ordering::Relaxed);
            (r, st.store_dir.clone(), st.generation)
        };
        shared.fraction.store(0f64.to_bits(), Ordering::Relaxed);
        let done = match r.kind {
            Kind::Bands => load_or_compute::<BandPeaks>(shared, &r, dir.as_deref(), generation)
                .map(|a| Done::Bands(r.key, Arc::new(a))),
            Kind::Spectrogram => {
                load_or_compute::<SpectrogramPeaks>(shared, &r, dir.as_deref(), generation)
                    .map(|a| Done::Spectrogram(r.key, Arc::new(a)))
            }
        };
        shared.paused.store(false, Ordering::Relaxed);
        {
            let mut st = shared.state.lock().expect("state");
            st.in_hand = None;
            shared.pending.store(st.queue.len(), Ordering::Relaxed);
            if generation != st.generation {
                continue; // reset while it was in hand: nobody wants it now
            }
            st.done.insert((r.key, r.kind));
        }
        if let Some(d) = done {
            (shared.on_done)(d);
        }
    }
}

fn load_or_compute<A: Analysis + Default>(
    shared: &Shared,
    r: &Request,
    dir: Option<&std::path::Path>,
    generation: u64,
) -> Option<A> {
    if let Some(dir) = dir
        && let Some(loaded) = store::load::<A>(dir, r.key, r.source.channels())
    {
        return Some(loaded);
    }
    let mut made = A::default();
    if !compute_into(shared, &mut made, r, generation) || !made.is_built() {
        return None;
    }
    shared.computed.fetch_add(1, Ordering::Relaxed);
    // The store as it is NOW, for writing: a Save As while a media was analysed moved it.
    let now = {
        let st = shared.state.lock().expect("state");
        if st.generation == generation {
            st.store_dir.clone()
        } else {
            dir.map(|d| d.to_path_buf())
        }
    };
    if let Some(dir) = now {
        store::save(&dir, r.key, &made);
    }
    Some(made)
}

fn abandoned(shared: &Shared, generation: u64) -> bool {
    shared.stop.load(Ordering::Relaxed)
        || shared.state.lock().expect("state").generation != generation
}

/// Wait while computing is not allowed. False when the job should stop or the request was
/// abandoned meanwhile.
fn wait_until_allowed(shared: &Shared, generation: u64) -> bool {
    while !(shared.may_compute)() {
        shared.paused.store(true, Ordering::Relaxed);
        if abandoned(shared, generation) {
            return false;
        }
        let st = shared.state.lock().expect("state");
        drop(
            shared
                .wake
                .wait_timeout(st, Duration::from_millis(100))
                .expect("state"),
        );
    }
    shared.paused.store(false, Ordering::Relaxed);
    !abandoned(shared, generation)
}

/// Feed a whole media to `analysis` -- `begin_build`, `push_block` per chunk, `end_build` -- from
/// the buffer when the source is in memory, from its FILE otherwise. The one reading path for every
/// kind of analysis.
fn compute_into<A: Analysis>(
    shared: &Shared,
    analysis: &mut A,
    r: &Request,
    generation: u64,
) -> bool {
    const CHUNK: usize = 1 << 16; // the readers' chunk: a few hundred kB, never the file
    let progress = |done: usize, of: usize| {
        shared
            .fraction
            .store((done as f64 / of as f64).to_bits(), Ordering::Relaxed)
    };
    if let Some(ram) = r.source.ram() {
        let len = ram.iter().map(Vec::len).max().unwrap_or(0);
        analysis.begin_build(
            ram.len(),
            len as u64,
            if r.ram_rate > 0.0 {
                r.ram_rate
            } else {
                48_000.0
            },
        );
        let mut pos = 0;
        while pos < len {
            if !wait_until_allowed(shared, generation) {
                return false;
            }
            let n = CHUNK.min(len - pos);
            analysis.push_block(&ram.iter().map(|c| &c[pos..pos + n]).collect::<Vec<_>>());
            pos += n;
            progress(pos, len);
        }
    } else {
        let Some(file) = r.source.file() else {
            return false;
        };
        let Ok(mut reader) = zonus_wav::WavReader::open(file) else {
            return false;
        };
        let info = reader.info().clone();
        let (channels, len) = (info.spec.channels as usize, info.frames as usize);
        if channels == 0 || len == 0 {
            return false;
        }
        analysis.begin_build(channels, len as u64, info.spec.sample_rate as f64);
        let mut block = vec![vec![0.0f32; CHUNK]; channels];
        let mut pos = 0;
        while pos < len {
            if !wait_until_allowed(shared, generation) {
                return false;
            }
            let n = CHUNK.min(len - pos);
            let mut dest: Vec<&mut [f32]> = block.iter_mut().map(|c| &mut c[..n]).collect();
            if reader.read_planar(pos as u64, &mut dest).is_err() {
                return false;
            }
            analysis.push_block(&block.iter().map(|c| &c[..n]).collect::<Vec<_>>());
            pos += n;
            progress(pos, len);
        }
    }
    analysis.end_build();
    true
}
