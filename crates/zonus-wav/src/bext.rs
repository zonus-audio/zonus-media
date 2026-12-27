//! The Broadcast Wave `bext` chunk (EBU Tech 3285).

/// The fixed part of the chunk, before the coding history.
const FIXED: usize = 602;
const DESCRIPTION: (usize, usize) = (0, 256);
const ORIGINATOR: (usize, usize) = (256, 32);
const ORIGINATOR_REFERENCE: (usize, usize) = (288, 32);
const ORIGINATION_DATE: (usize, usize) = (320, 10);
const ORIGINATION_TIME: (usize, usize) = (330, 8);
const TIME_REFERENCE: usize = 338;
const VERSION: usize = 346;
const UMID: usize = 348;
const RESERVED: usize = 412;

/// A `bext` chunk. The app uses the time reference: a freeze records where on the timeline its
/// capture starts. The other fields are kept so a file passed through keeps what it had.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bext {
    pub description: String,
    pub originator: String,
    pub originator_reference: String,
    /// `yyyy-mm-dd`.
    pub origination_date: String,
    /// `hh:mm:ss`.
    pub origination_time: String,
    /// The first sample's position, in samples since midnight (or, in Zonus, on the timeline).
    pub time_reference: u64,
    pub version: u16,
    pub umid: [u8; 64],
    /// Version 2 keeps the loudness values here; otherwise zero.
    pub reserved: [u8; 190],
    pub coding_history: String,
}

impl Default for Bext {
    fn default() -> Self {
        Bext {
            description: String::new(),
            originator: String::new(),
            originator_reference: String::new(),
            origination_date: String::new(),
            origination_time: String::new(),
            time_reference: 0,
            version: 0,
            umid: [0; 64],
            reserved: [0; 190],
            coding_history: String::new(),
        }
    }
}

/// A text field: up to its first NUL.
fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// `s` cut to at most `max` bytes, on a character boundary.
fn cut(s: &str, max: usize) -> &[u8] {
    let mut end = s.len().min(max);
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s.as_bytes()[..end]
}

impl Bext {
    /// Everything empty and zero. The writer leaves the chunk out then; a reader takes the absence as
    /// this.
    pub fn is_empty(&self) -> bool {
        *self == Bext::default()
    }

    /// Parse a chunk body. A body shorter than the fixed part reads its missing fields as empty.
    pub(crate) fn parse(body: &[u8]) -> Bext {
        let mut fixed = [0u8; FIXED];
        let n = body.len().min(FIXED);
        fixed[..n].copy_from_slice(&body[..n]);
        let field = |(at, len): (usize, usize)| text(&fixed[at..at + len]);
        let mut umid = [0u8; 64];
        umid.copy_from_slice(&fixed[UMID..UMID + 64]);
        let mut reserved = [0u8; 190];
        reserved.copy_from_slice(&fixed[RESERVED..RESERVED + 190]);
        Bext {
            description: field(DESCRIPTION),
            originator: field(ORIGINATOR),
            originator_reference: field(ORIGINATOR_REFERENCE),
            origination_date: field(ORIGINATION_DATE),
            origination_time: field(ORIGINATION_TIME),
            time_reference: u64::from_le_bytes(
                fixed[TIME_REFERENCE..TIME_REFERENCE + 8]
                    .try_into()
                    .unwrap(),
            ),
            version: u16::from_le_bytes([fixed[VERSION], fixed[VERSION + 1]]),
            umid,
            reserved,
            coding_history: text(body.get(FIXED..).unwrap_or(&[])),
        }
    }

    /// The chunk body: the fixed part, then the history with its NUL, zero-padded to a multiple of
    /// four.
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let history = self.coding_history.as_bytes();
        let mut body = vec![0u8; (FIXED + history.len() + 1 + 3) & !3];
        let mut put = |(at, len): (usize, usize), s: &str| {
            let b = cut(s, len);
            body[at..at + b.len()].copy_from_slice(b);
        };
        put(DESCRIPTION, &self.description);
        put(ORIGINATOR, &self.originator);
        put(ORIGINATOR_REFERENCE, &self.originator_reference);
        put(ORIGINATION_DATE, &self.origination_date);
        put(ORIGINATION_TIME, &self.origination_time);
        body[TIME_REFERENCE..TIME_REFERENCE + 8]
            .copy_from_slice(&self.time_reference.to_le_bytes());
        body[VERSION..VERSION + 2].copy_from_slice(&self.version.to_le_bytes());
        body[UMID..UMID + 64].copy_from_slice(&self.umid);
        body[RESERVED..RESERVED + 190].copy_from_slice(&self.reserved);
        body[FIXED..FIXED + history.len()].copy_from_slice(history);
        body
    }
}
