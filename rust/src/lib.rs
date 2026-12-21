// Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
// Commercial use requires a separate written licence. See LICENSE.md.

// MLCVERS1 stores one signed 32-bit escape offset per 1,024 values.
// Validate directly against packed bytes without expanding an int32 array.
use std::slice;

const BLOCK: usize = 1024;
const INVALID: i64 = -1;
const WRONG_OFFSET: i64 = -2;
const TOO_MANY: i64 = -3;

const fn table(width: usize) -> [u8; 256] {
    let mask = (1usize << width) - 1;
    let escape = if width == 8 { 128 } else { mask };
    let mut result = [0u8; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut shift = 0;
        while shift < 8 {
            if (byte >> shift) & mask == escape {
                result[byte] += 1;
            }
            shift += width;
        }
        byte += 1;
    }
    result
}

fn validate(codes: &[u8], offsets: &[i32], n: usize, width: usize) -> i64 {
    const TABLES: [[u8; 256]; 4] = [table(1), table(2), table(4), table(8)];
    let counts = match width {
        1 => &TABLES[0],
        2 => &TABLES[1],
        4 => &TABLES[2],
        8 => &TABLES[3],
        _ => return INVALID,
    };
    let per = 8 / width;
    if codes.len() != n / per + (n % per != 0) as usize
        || offsets.len() != n / BLOCK + (n % BLOCK != 0) as usize
    {
        return INVALID;
    }

    let mut total = 0i64;
    for (&offset, block) in offsets.iter().zip(codes.chunks(BLOCK / per)) {
        if i64::from(offset) != total {
            return WRONG_OFFSET;
        }
        for &byte in block {
            total += i64::from(counts[byte as usize]);
        }
    }
    // The final byte may contain unused high bits. Ignore them, as the kernel does.
    if n % per != 0 {
        let last = codes[codes.len() - 1] as usize;
        let mask = (1usize << ((n % per) * width)) - 1;
        total -= i64::from(counts[last] - counts[last & mask]);
    }
    if total > i64::from(i32::MAX) { TOO_MANY } else { total }
}

#[no_mangle]
pub extern "C" fn mlcv_loader_abi() -> u32 {
    1
}

/// Return the exact number of escape values, or a negative status.
///
/// # Safety
/// The caller must keep both arrays readable, aligned, contiguous and immutable
/// for this call. Lengths are element counts. Neither pointer is retained.
#[no_mangle]
pub unsafe extern "C" fn mlcv_validate_level(
    codes: *const u8,
    n_codes: usize,
    offsets: *const i32,
    n_offsets: usize,
    n: usize,
    width: usize,
) -> i64 {
    if codes.is_null()
        || offsets.is_null()
        || n_codes > isize::MAX as usize
        || n_offsets > isize::MAX as usize / 4
        || (offsets as usize) % std::mem::align_of::<i32>() != 0
        || n > isize::MAX as usize
    {
        return INVALID;
    }
    // These are the only unsafe operations. NumPy owns and pins the two arrays.
    let codes = unsafe { slice::from_raw_parts(codes, n_codes) };
    let offsets = unsafe { slice::from_raw_parts(offsets, n_offsets) };
    validate(codes, offsets, n, width)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_byte_and_tail_length() {
        for w in [1, 2, 4, 8] {
            let esc = if w == 8 { 128 } else { (1usize << w) - 1 };
            for byte in 0..256usize {
                for n in 1..=(8 / w) {
                    let count = (0..n)
                        .filter(|&i| (byte >> (i * w)) & ((1 << w) - 1) == esc)
                        .count();
                    assert_eq!(validate(&[byte as u8], &[0], n, w), count as i64);
                }
            }
        }
    }

    #[test]
    fn offsets_and_sizes() {
        let codes = [255u8; 129];
        assert_eq!(validate(&codes, &[0, 1024], 1025, 1), 1025);
        assert_eq!(validate(&codes, &[0, 1023], 1025, 1), WRONG_OFFSET);
        assert_eq!(validate(&codes, &[-1, 1024], 1025, 1), WRONG_OFFSET);
        assert_eq!(validate(&codes, &[0], 1025, 1), INVALID);
        assert_eq!(validate(&codes[..128], &[0, 1024], 1025, 1), INVALID);
        assert_eq!(validate(&[], &[], 0, 3), INVALID);
        assert_eq!(validate(&[], &[], 0, 4), 0);
    }
}
