//! WAV, BWF (`bext`) and RF64 reading and writing, with memory-mapped streaming reads.
//!
//! No dependencies, and MIT/Apache, because the devices link it too (impulse responses).
//!
//! Every file starts with a header of one size (104 bytes, plus the `bext` chunk), in which a `JUNK`
//! chunk keeps the place of an RF64 `ds64`: a recording that outgrows RIFF is finished in place. Three
//! to six channels get the extensible format chunk with their channel mask.
//!
//! An integer sample is read as its value over 2^(bits-1). Writing rounds to the nearest value and
//! clips, so audio that is read and written again in its own format does not change.
//!
//! Entry points:
//!
//! - [`read_info`]: the header only, for media identity and probing;
//! - [`read_file`]: the whole file, planar;
//! - [`WavReader`]: block reads from any `Read + Seek`;
//! - [`MappedWav`]: block reads from a memory-mapped file, lock-free and allocation-free, for
//!   streamed clips;
//! - [`WavWriter`] and [`write_file`]: streaming or one-shot writes.

mod bext;
mod encode;
mod error;
mod format;
mod header;
mod mapped;
mod mask;
mod platform;
mod reader;
mod sample;
mod writer;

pub use bext::Bext;
pub use error::WavError;
pub use format::{SampleFormat, WavSpec};
pub use header::WavInfo;
pub use mapped::MappedWav;
pub use reader::{WavFile, WavReader, read_file, read_info};
pub use writer::{WavWriter, write_file};
