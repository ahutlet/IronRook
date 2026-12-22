//! Large zero-initialised buffers on 2 MB pages where the OS allows it, as
//! Stockfish does for its net and hash table. The threat weights alone span
//! 66 MB: 16,000 pages of 4 KB, far more than the TLB holds, so nearly every
//! row fetched would also pay a page walk. Linux backs `madvise(MADV_HUGEPAGE)`
//! regions with 2 MB pages even when transparent huge pages are set to
//! "madvise" (the usual default); elsewhere this is a plain aligned allocation.

use std::ptr::NonNull;

/// Types for which all-zero bytes are a valid value.
///
/// # Safety
/// Only implement for types whose all-zero bit pattern is a valid value.
pub unsafe trait Zeroable {}

// SAFETY: plain integers and floats: zero bytes are 0.
unsafe impl Zeroable for i8 {}
unsafe impl Zeroable for i16 {}
unsafe impl Zeroable for i32 {}
unsafe impl Zeroable for u8 {}
unsafe impl Zeroable for u16 {}
unsafe impl Zeroable for u32 {}
unsafe impl Zeroable for u64 {}
unsafe impl Zeroable for f32 {}

#[cfg(target_os = "linux")]
const HUGE: usize = 2 << 20;

/// A fixed-length, zero-initialised, at least 64-byte-aligned buffer.
pub struct Big<T> {
    ptr: NonNull<T>,
    len: usize,
    /// Bytes mapped (mmap) or the allocation's layout (fallback).
    map: Mapping,
}

enum Mapping {
    #[cfg(target_os = "linux")]
    Mmap { base: *mut u8, bytes: usize },
    Alloc(std::alloc::Layout),
}

// SAFETY: Big owns its buffer like a Vec<T> does.
unsafe impl<T: Send> Send for Big<T> {}
// SAFETY: shared access only hands out &[T].
unsafe impl<T: Sync> Sync for Big<T> {}

#[cfg(target_os = "linux")]
mod sys {
    use std::ffi::{c_int, c_long, c_void};
    unsafe extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: c_long) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
        pub fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
    pub const PROT_READ: c_int = 1;
    pub const PROT_WRITE: c_int = 2;
    pub const MAP_PRIVATE: c_int = 2;
    pub const MAP_ANONYMOUS: c_int = 0x20;
    pub const MADV_HUGEPAGE: c_int = 14;
}

impl<T: Zeroable> Big<T> {
    /// `len` zeroed values.
    pub fn zeroed(len: usize) -> Big<T> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).expect("buffer size overflows");
        assert!(std::mem::align_of::<T>() <= 64);
        #[cfg(target_os = "linux")]
        if bytes >= HUGE {
            // Map 2 MB more than needed and start at a 2 MB boundary; pages are
            // only allocated (zeroed, huge where possible) on first touch.
            let total = bytes.next_multiple_of(HUGE) + HUGE;
            // SAFETY: an anonymous private mapping; checked for failure below.
            let base = unsafe {
                sys::mmap(std::ptr::null_mut(), total, sys::PROT_READ | sys::PROT_WRITE, sys::MAP_PRIVATE | sys::MAP_ANONYMOUS, -1, 0)
            };
            if base as isize != -1 && !base.is_null() {
                let base = base as *mut u8;
                let start = base.wrapping_add(base.align_offset(HUGE));
                // SAFETY: [start, start + bytes rounded up) lies inside the mapping.
                // A refusal (e.g. no THP support) only loses the speed-up.
                unsafe { sys::madvise(start as *mut _, bytes.next_multiple_of(HUGE), sys::MADV_HUGEPAGE) };
                return Big { ptr: NonNull::new(start as *mut T).unwrap(), len, map: Mapping::Mmap { base, bytes: total } };
            }
        }
        let layout = std::alloc::Layout::from_size_align(bytes.max(64), 64).unwrap();
        // SAFETY: the layout has a non-zero size.
        let p = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(p as *mut T).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        Big { ptr, len, map: Mapping::Alloc(layout) }
    }
}

impl<T: Zeroable + Copy> Big<T> {
    pub fn from_slice(v: &[T]) -> Big<T> {
        let mut b = Big::zeroed(v.len());
        b.copy_from_slice(v);
        b
    }
}

impl<T> std::ops::Deref for Big<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: ptr holds len initialised values (zeroed or written since).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> std::ops::DerefMut for Big<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in deref, and &mut self is unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> Drop for Big<T> {
    fn drop(&mut self) {
        // SAFETY: drop the values, then release the memory as it was obtained.
        unsafe {
            std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), self.len));
            match self.map {
                #[cfg(target_os = "linux")]
                Mapping::Mmap { base, bytes } => {
                    sys::munmap(base as *mut _, bytes);
                }
                Mapping::Alloc(layout) => std::alloc::dealloc(self.ptr.as_ptr() as *mut u8, layout),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn big_buffers() {
        for n in [0usize, 1, 1000, 3 << 20, 5 << 20] {
            let mut b: Big<i16> = Big::zeroed(n);
            assert_eq!(b.len(), n);
            assert_eq!(b.as_ptr() as usize % 64, 0);
            assert!(b.iter().all(|&x| x == 0));
            for (i, x) in b.iter_mut().enumerate() {
                *x = i as i16;
            }
            assert!(b.iter().enumerate().all(|(i, &x)| x == i as i16));
        }
        let v: Vec<i8> = (0..100).map(|i| i as i8).collect();
        assert_eq!(&*Big::from_slice(&v), &v[..]);
    }
}
