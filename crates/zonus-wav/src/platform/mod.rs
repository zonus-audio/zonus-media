//! Read-only file mappings, on each platform's own calls (no crate: this one has no dependencies).

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub(crate) use unix::Mapping;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub(crate) use windows::Mapping;
