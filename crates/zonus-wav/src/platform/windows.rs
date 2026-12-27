//! File mapping objects on Windows.

use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::os::windows::io::AsRawHandle;

type Handle = *mut c_void;

const PAGE_READONLY: u32 = 0x02;
const FILE_MAP_READ: u32 = 0x04;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileMappingW(
        file: Handle,
        attributes: *mut c_void,
        protect: u32,
        max_size_high: u32,
        max_size_low: u32,
        name: *const u16,
    ) -> Handle;
    fn MapViewOfFile(
        mapping: Handle,
        access: u32,
        offset_high: u32,
        offset_low: u32,
        bytes: usize,
    ) -> *mut c_void;
    fn UnmapViewOfFile(base: *const c_void) -> i32;
    fn CloseHandle(handle: Handle) -> i32;
}

/// The first `len` bytes of a file, mapped read-only.
pub(crate) struct Mapping {
    ptr: *const u8,
    len: usize,
}

// SAFETY: the view is read-only and owned; sharing reads of it between threads is sound.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    /// `len` must be non-zero (a file of zero length cannot be mapped).
    pub(crate) fn new(file: &File, len: u64) -> io::Result<Mapping> {
        let size = usize::try_from(len).map_err(|_| io::Error::other("file too large to map"))?;
        debug_assert!(size > 0);
        // SAFETY: a read-only mapping object over an open handle, then a view of `len` bytes; each
        // result is checked, and the mapping object is closed once the view holds its own
        // reference.
        unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle() as Handle,
                std::ptr::null_mut(),
                PAGE_READONLY,
                (len >> 32) as u32,
                len as u32,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return Err(io::Error::last_os_error());
            }
            let ptr = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, size);
            let err = io::Error::last_os_error();
            CloseHandle(mapping);
            if ptr.is_null() {
                return Err(err);
            }
            Ok(Mapping {
                ptr: ptr as *const u8,
                len: size,
            })
        }
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        // SAFETY: `ptr` maps `len` readable bytes for as long as `self` lives.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: unmapping exactly the view `new` mapped, once.
        unsafe {
            UnmapViewOfFile(self.ptr as *const c_void);
        }
    }
}
