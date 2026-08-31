//! Thin optional FFI to libxrt_coreutil. Missing XRT is not a compile error.

use libloading::Library;
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum XrtError {
    #[error("libxrt_coreutil not loadable: {0}")]
    Load(String),
    #[error("xrtDeviceOpen(0) returned null")]
    OpenFailed,
    #[error("xrtDeviceLoadXclbinFile failed rc={0}")]
    LoadXclbin(i32),
    #[error("path is not valid UTF-8 / CString: {0}")]
    Path(String),
}

type DeviceHandle = *mut c_void;
type FnOpen = unsafe extern "C" fn(c_uint) -> DeviceHandle;
type FnClose = unsafe extern "C" fn(DeviceHandle);
type FnLoadFile = unsafe extern "C" fn(DeviceHandle, *const c_char) -> c_int;

pub struct XrtDevice {
    // Library must outlive the function pointers / handle.
    _lib: Library,
    handle: DeviceHandle,
    close: FnClose,
}

impl XrtDevice {
    pub fn open_index(index: u32) -> Result<Self, XrtError> {
        let lib = unsafe {
            Library::new("libxrt_coreutil.so.2")
                .or_else(|_| Library::new("libxrt_coreutil.so"))
                .map_err(|e| XrtError::Load(e.to_string()))?
        };
        let open: libloading::Symbol<FnOpen> = unsafe {
            lib.get(b"xrtDeviceOpen\0")
                .map_err(|e| XrtError::Load(e.to_string()))?
        };
        let close: libloading::Symbol<FnClose> = unsafe {
            lib.get(b"xrtDeviceClose\0")
                .map_err(|e| XrtError::Load(e.to_string()))?
        };
        let handle = unsafe { open(index) };
        if handle.is_null() {
            return Err(XrtError::OpenFailed);
        }
        // Copy fn pointer out so we can drop the Symbol.
        let close_fn: FnClose = *close;
        Ok(Self {
            _lib: lib,
            handle,
            close: close_fn,
        })
    }

    pub fn load_xclbin_file(&self, path: &Path) -> Result<(), XrtError> {
        let c = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|e| XrtError::Path(e.to_string()))?;
        let load: libloading::Symbol<FnLoadFile> = unsafe {
            self._lib
                .get(b"xrtDeviceLoadXclbinFile\0")
                .map_err(|e| XrtError::Load(e.to_string()))?
        };
        let rc = unsafe { load(self.handle, c.as_ptr()) };
        if rc != 0 {
            Err(XrtError::LoadXclbin(rc))
        } else {
            Ok(())
        }
    }
}

impl Drop for XrtDevice {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.close)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

// libloading::Symbol is not stored; Library is Send? Library is Send+Sync on unix.
unsafe impl Send for XrtDevice {}
