//! Fixed-capacity bump arena living *inside* wasm linear memory.
//!
//! ## Why an arena instead of returning `Vec`s
//!
//! Every byte that crosses the JS/Rust boundary by value is a copy. A
//! wasm-bindgen-style `fn kernel(input: &[f32]) -> Vec<f32>` does two per
//! dispatch (marshal in, marshal out). The arena instead hands JS a *pointer* into
//! linear memory, so the TS loader builds a `Float32Array` view directly over the
//! heap:
//!
//! ```text
//!   pg_arena_init(totalBytes)   // (re)create the arena, offset = 0
//!   iptr = pg_alloc(inputBytes)
//!   optr = pg_alloc(outputBytes)
//!   <JS writes inputs through a view, calls the kernel, reads outputs>
//! ```
//!
//! ## Pointer stability (this is the important invariant)
//!
//! The arena is **immovable for the lifetime of one dispatch**. `pg_arena_init`
//! is the ONLY operation that can move it, and it resets the bump offset, so it
//! is only legal *before* any `pg_alloc` of that dispatch. `pg_alloc` never
//! grows: it returns 0 once the budget is exhausted, which makes a sizing bug a
//! clean `STATUS_BAD_POINTER` instead of a dangling `Float32Array`.
//!
//! An earlier version grew the arena on demand inside `pg_reserve` and copied the
//! old block across — that silently invalidated every pointer already handed to
//! JS. Making the arena fixed removed the whole class of bug; the cost is that the
//! loader must know the total byte budget up front, which it does (the payload
//! layout is fully determined by the input shapes).
//!
//! ## JS-side view invalidation
//!
//! `memory.buffer` can still be DETACHED by allocations the kernels make
//! internally (the force kernel sizes two `f32` scratch vectors, marching squares
//! none, collision a cell grid). The rule the loader follows, and which this module
//! supports, is: **never hold a view across a call**. Views are created immediately
//! before a write and immediately before a read of the result, always from a freshly
//! read `exports.memory.buffer`.

use std::alloc::{alloc, dealloc, Layout};

const ALIGN: usize = 16;

static mut BASE: *mut u8 = core::ptr::null_mut();
static mut CAPACITY: usize = 0;
static mut OFFSET: usize = 0;

/// (Re)create the arena with exactly `total_bytes` of capacity and reset the bump
/// offset. Returns the capacity actually available (0 on allocation failure).
///
/// Only legal before any `pg_alloc` of the current dispatch: it may move the base.
#[no_mangle]
pub extern "C" fn pg_arena_init(total_bytes: u32) -> u32 {
    unsafe {
        release();
        OFFSET = 0;
        if total_bytes == 0 {
            return 0;
        }
        // Round up so a sequence of similarly sized dispatches reuses one block.
        let want = ((total_bytes as usize) + 0xFFFF) & !0xFFFF;
        let layout = match Layout::from_size_align(want, ALIGN) {
            Ok(l) => l,
            Err(_) => return 0,
        };
        let p = alloc(layout);
        if p.is_null() {
            return 0;
        }
        BASE = p;
        CAPACITY = want;
        CAPACITY as u32
    }
}

fn unsafe_fence() {}

unsafe fn release() {
    if !BASE.is_null() && CAPACITY > 0 {
        if let Ok(layout) = Layout::from_size_align(CAPACITY, ALIGN) {
            dealloc(BASE, layout);
        }
    }
    BASE = core::ptr::null_mut();
    CAPACITY = 0;
}

/// Drop the arena. Idempotent; the next `pg_arena_init` re-creates it.
#[no_mangle]
pub extern "C" fn pg_arena_free() {
    unsafe {
        release();
        OFFSET = 0;
    }
}

/// Reset the bump offset (keeps the allocation).
#[no_mangle]
pub extern "C" fn pg_reset() {
    unsafe {
        OFFSET = 0;
    }
    unsafe_fence();
}

/// Allocate `len` bytes, 16-byte aligned. Returns 0 when `len == 0` or the budget
/// is exhausted (including when no arena exists yet).
#[no_mangle]
pub extern "C" fn pg_alloc(len: u32) -> u32 {
    unsafe {
        if len == 0 || BASE.is_null() {
            return 0;
        }
        let off = (OFFSET + (ALIGN - 1)) & !(ALIGN - 1);
        let end = match off.checked_add(len as usize) {
            Some(e) => e,
            None => return 0,
        };
        if end > CAPACITY {
            return 0;
        }
        OFFSET = end;
        BASE as usize as u32 + off as u32
    }
}

/// Ensure the arena can hold `bytes` and rewind the bump pointer.
///
/// This is the ONLY operation besides `pg_arena_init`/`pg_arena_free` that can
/// move the arena base, and it is safe for exactly one reason: it resets the bump
/// offset, so it must be called BEFORE any `pg_alloc` of the dispatch. Reserving
/// more than the current capacity reallocates; reserving less simply rewinds,
/// which makes a repeated dispatch of the same shape allocation-free.
///
/// Returns the resulting capacity in bytes (0 when the allocation failed).
#[no_mangle]
pub extern "C" fn pg_reserve(bytes: u32) -> u32 {
    unsafe {
        OFFSET = 0;
        if bytes == 0 {
            return CAPACITY as u32;
        }
        let need = bytes as usize;
        if !BASE.is_null() && need <= CAPACITY {
            return CAPACITY as u32;
        }
        // Grow (or create) a block big enough, rounding up so a sequence of
        // similarly sized dispatches stops reallocating after the first.
        let want = (need + 0xFFFF) & !0xFFFF;
        let layout = match Layout::from_size_align(want, ALIGN) {
            Ok(l) => l,
            Err(_) => return 0,
        };
        let fresh = alloc(layout);
        if fresh.is_null() {
            return 0;
        }
        release();
        BASE = fresh;
        CAPACITY = want;
        CAPACITY as u32
    }
}
/// Current arena capacity in bytes (diagnostics only).
#[no_mangle]
pub extern "C" fn pg_capacity() -> u32 {
    unsafe { CAPACITY as u32 }
}

/// Base address of the arena (diagnostics only).
#[no_mangle]
pub extern "C" fn pg_base() -> u32 {
    unsafe { BASE as usize as u32 }
}

/// Bytes still available in the arena (diagnostics only).
#[no_mangle]
pub extern "C" fn pg_available() -> u32 {
    unsafe {
        if BASE.is_null() {
            return 0;
        }
        (CAPACITY - OFFSET) as u32
    }
}

/// Bounds of wasm linear memory in bytes; used to validate caller pointers.
pub(crate) fn memory_bytes() -> usize {
    core::arch::wasm32::memory_size(0) * 65536
}

/// Validate a caller-supplied `(ptr, len, elem_size)` triple against linear memory.
///
/// A zero pointer is accepted only for a zero length. This is what turns a JS-side
/// sizing bug into `STATUS_BAD_POINTER` rather than a wasm trap that would poison
/// the whole instance.
pub(crate) fn in_bounds(ptr: u32, len: usize, elem_size: usize) -> bool {
    if ptr == 0 {
        return len == 0;
    }
    let p = ptr as usize;
    if p < 4 {
        return false;
    }
    let bytes = match len.checked_mul(elem_size) {
        Some(b) => b,
        None => return false,
    };
    match p.checked_add(bytes) {
        Some(end) => end <= memory_bytes(),
        None => false,
    }
}