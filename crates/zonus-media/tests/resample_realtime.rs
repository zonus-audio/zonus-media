//! What runs on the audio thread must not allocate: the bridge converter's `process`, and a
//! streamed source's `sample` and `read`, hits and misses alike. Counted with an allocator of this
//! test binary's own, armed only around the calls under test.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use zonus_media::resample::Resampler;
use zonus_media::source::{AudioSource, StreamAudioSource};

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ARMED.with(Cell::get) {
            COUNT.with(|c| c.set(c.get() + 1));
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn process_does_not_allocate() {
    let mut r = Resampler::new(2, 1_024, 48_000.0 / 44_100.0);
    let a = vec![0.25f32; 1_024];
    let mut l = vec![0.0f32; 2_048];
    let mut rr = vec![0.0f32; 2_048];
    ARMED.with(|x| x.set(true));
    for i in 0..500 {
        let ratio = 48_000.0 / 44_100.0 * (1.0 + 1e-4 * (i as f64 * 0.01).sin());
        let n = 1 + (i * 37) % 1_024;
        let room = 1 + (i * 53) % 2_048;
        r.process(
            ratio,
            &[&a[..n], &a[..n]],
            &mut [&mut l[..room], &mut rr[..room]],
        );
    }
    r.reset();
    ARMED.with(|x| x.set(false));
    let count = COUNT.with(Cell::get);
    println!("allocations in 500 process calls and a reset: {count}");
    assert_eq!(count, 0);
}

#[test]
fn a_streamed_source_reads_without_allocating() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("realtime_stream");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("x.wav");
    let x: Vec<f32> = (0..100_000).map(|i| (i % 100) as f32 / 100.0).collect();
    let spec = zonus_wav::WavSpec {
        channels: 2,
        sample_rate: 48_000,
        format: zonus_wav::SampleFormat::Int24,
    };
    zonus_wav::write_file(&path, spec, None, &[&x, &x]).unwrap();
    let src = StreamAudioSource::open(&path, 4_096, 0.0).unwrap();
    let mut l = vec![0.0f32; 512];
    let mut r = vec![0.0f32; 512];
    ARMED.with(|x| x.set(true));
    let mut sum = 0.0f32;
    for i in 0..20_000i64 {
        sum += src.sample((i % 2) as usize, i * 5); // hits at first, then misses
    }
    for start in [0i64, 3_000, 50_000, -100, 99_900] {
        src.read(start, &mut [&mut l, &mut r]);
    }
    ARMED.with(|x| x.set(false));
    let count = COUNT.with(Cell::get);
    println!("allocations in 20 000 sample reads and 5 block reads: {count} (sum {sum})");
    assert_eq!(count, 0);
}
