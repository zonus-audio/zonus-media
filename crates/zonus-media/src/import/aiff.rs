//! AIFF as Logic Pro writes it: sound data of an odd length without the padding byte the format
//! asks for, the next chunk right behind it. Symphonia looks for that chunk one byte late, finds
//! none and refuses the file, though its sound is whole. Such a file is shown to it ending where the
//! sound ends, padded; the chunks behind it (markers, loops) are not read by an import.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use symphonia::core::io::MediaSource;

/// Where the form's length is written.
const FORM_LENGTH: std::ops::Range<u64> = 4..8;

/// A file cut after `end` bytes with one zero after them, and the length its header then has.
struct Padded {
    file: File,
    end: u64,
    length: [u8; 4],
    at: u64,
}

impl Read for Padded {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.at > self.end || out.is_empty() {
            return Ok(0);
        }
        if self.at == self.end {
            out[0] = 0;
            self.at += 1;
            return Ok(1);
        }
        let most = usize::try_from(self.end - self.at).unwrap_or(usize::MAX);
        let most = most.min(out.len());
        let n = self.file.read(&mut out[..most])?;
        for (at, b) in (self.at..).zip(&mut out[..n]) {
            if FORM_LENGTH.contains(&at) {
                *b = self.length[(at - FORM_LENGTH.start) as usize];
            }
        }
        self.at += n as u64;
        Ok(n)
    }
}

impl Seek for Padded {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let at = match to {
            SeekFrom::Start(at) => Some(at),
            SeekFrom::Current(by) => self.at.checked_add_signed(by),
            SeekFrom::End(by) => (self.end + 1).checked_add_signed(by),
        };
        let at = at.ok_or(io::ErrorKind::InvalidInput)?;
        self.file.seek(SeekFrom::Start(at.min(self.end)))?;
        self.at = at;
        Ok(at)
    }
}

impl MediaSource for Padded {
    fn is_seekable(&self) -> bool {
        true
    }
    fn byte_len(&self) -> Option<u64> {
        Some(self.end + 1)
    }
}

/// Where the sound data of an AIFF ends when it is of an odd length, the file goes on behind it (or
/// stops) without the padding, and what it is was said before it. None for any other file.
fn unpadded_end(file: &mut File) -> io::Result<Option<u64>> {
    let len = file.metadata()?.len();
    let mut form = [0u8; 12];
    file.seek(SeekFrom::Start(0))?;
    if len < 12 || file.read_exact(&mut form).is_err() {
        return Ok(None);
    }
    if &form[..4] != b"FORM" || !matches!(&form[8..], b"AIFF" | b"AIFC") {
        return Ok(None);
    }
    let (mut at, mut described) = (12u64, false);
    while at + 8 <= len {
        let mut head = [0u8; 8];
        file.seek(SeekFrom::Start(at))?;
        file.read_exact(&mut head)?;
        let size = u64::from(u32::from_be_bytes([head[4], head[5], head[6], head[7]]));
        let end = at + 8 + size;
        if &head[..4] == b"SSND" {
            if size % 2 == 0 || !described || end > len {
                return Ok(None);
            }
            // The padding is a zero, which begins no chunk's name; a name is printable.
            let mut next = [0u8; 1];
            let padded = end < len && {
                file.seek(SeekFrom::Start(end))?;
                file.read_exact(&mut next)?;
                next[0] == 0
            };
            return Ok((!padded).then_some(end));
        }
        described |= &head[..4] == b"COMM";
        at = end + size % 2;
    }
    Ok(None)
}

/// `file` for symphonia to read from its start, an AIFF without its padding byte mended.
pub(super) fn source(mut file: File) -> io::Result<Box<dyn MediaSource>> {
    let end = unpadded_end(&mut file)?;
    file.seek(SeekFrom::Start(0))?;
    let length = end.and_then(|end| u32::try_from(end + 1 - 8).ok());
    Ok(match (end, length) {
        (Some(end), Some(length)) => Box::new(Padded {
            file,
            end,
            length: length.to_be_bytes(),
            at: 0,
        }),
        _ => Box::new(file),
    })
}
