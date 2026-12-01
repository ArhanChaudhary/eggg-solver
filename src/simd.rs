//! 32-byte vectors and the few byte operations the searches need, with AVX2 (x86-64),
//! NEON (aarch64), simd128 (wasm32) and portable scalar implementations. The backend is
//! chosen at compile time by the target features (`-C target-cpu` / `-C target-feature`):
//! AVX2 needs `avx2` (x86-64-v3, this repository's default for x86-64 Linux), NEON is part
//! of every aarch64 target, simd128 needs `-C target-feature=+simd128`; otherwise the scalar
//! one ([`scalar`], also the reference of the tests).

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(C, align(32))]
pub struct V32(pub [u8; 32]);

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod imp {
    use super::V32;
    use std::arch::x86_64::*;

    #[inline(always)]
    fn ld(a: &V32) -> __m256i {
        unsafe { _mm256_load_si256(a.0.as_ptr() as *const __m256i) }
    }

    #[inline(always)]
    fn st(v: __m256i) -> V32 {
        let mut o = V32([0; 32]);
        unsafe { _mm256_store_si256(o.0.as_mut_ptr() as *mut __m256i, v) };
        o
    }

    #[inline(always)]
    pub fn shuf(a: &V32, idx: &V32) -> V32 {
        unsafe { st(_mm256_shuffle_epi8(ld(a), ld(idx))) }
    }

    #[inline(always)]
    pub fn gather(a: &V32, idx: &V32) -> V32 {
        unsafe {
            let v = ld(a);
            let i = ld(idx);
            let lo = _mm256_permute2x128_si256(v, v, 0x00);
            let hi = _mm256_permute2x128_si256(v, v, 0x11);
            let x = _mm256_shuffle_epi8(lo, i);
            let y = _mm256_shuffle_epi8(hi, i);
            st(_mm256_blendv_epi8(x, y, _mm256_slli_epi16(i, 3)))
        }
    }

    #[inline(always)]
    pub fn movemask(a: &V32) -> u32 {
        unsafe { _mm256_movemask_epi8(ld(a)) as u32 }
    }

    #[inline(always)]
    pub fn is_zero(a: &V32) -> bool {
        unsafe {
            let v = ld(a);
            _mm256_testz_si256(v, v) != 0
        }
    }

    #[inline(always)]
    pub fn add(a: &V32, b: &V32) -> V32 {
        unsafe { st(_mm256_add_epi8(ld(a), ld(b))) }
    }

    #[inline(always)]
    pub fn sub(a: &V32, b: &V32) -> V32 {
        unsafe { st(_mm256_sub_epi8(ld(a), ld(b))) }
    }

    #[inline(always)]
    pub fn min(a: &V32, b: &V32) -> V32 {
        unsafe { st(_mm256_min_epu8(ld(a), ld(b))) }
    }

    #[inline(always)]
    pub fn xor(a: &V32, b: &V32) -> V32 {
        unsafe { st(_mm256_xor_si256(ld(a), ld(b))) }
    }

    #[inline(always)]
    pub fn and(a: &V32, b: &V32) -> V32 {
        unsafe { st(_mm256_and_si256(ld(a), ld(b))) }
    }

    /// Shift every byte left by N bits (bits leaving a byte may enter the next one; only bit
    /// 7 of the result is meaningful).
    #[inline(always)]
    pub fn shl<const N: i32>(a: &V32) -> V32 {
        unsafe { st(_mm256_slli_epi16::<N>(ld(a))) }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod imp {
    use super::V32;
    use std::arch::aarch64::*;

    #[inline(always)]
    fn ld(a: &V32) -> (uint8x16_t, uint8x16_t) {
        unsafe { (vld1q_u8(a.0.as_ptr()), vld1q_u8(a.0.as_ptr().add(16))) }
    }

    #[inline(always)]
    fn st(v: (uint8x16_t, uint8x16_t)) -> V32 {
        let mut o = V32([0; 32]);
        unsafe {
            vst1q_u8(o.0.as_mut_ptr(), v.0);
            vst1q_u8(o.0.as_mut_ptr().add(16), v.1);
        }
        o
    }

    #[inline(always)]
    fn map2(a: &V32, b: &V32, f: impl Fn(uint8x16_t, uint8x16_t) -> uint8x16_t) -> V32 {
        let (a0, a1) = ld(a);
        let (b0, b1) = ld(b);
        st((f(a0, b0), f(a1, b1)))
    }

    /// pshufb: per 16-byte lane, index bit 7 gives 0, else the low nibble selects.
    #[inline(always)]
    pub fn shuf(a: &V32, idx: &V32) -> V32 {
        unsafe {
            let m = vdupq_n_u8(0x8f);
            map2(a, idx, |t, i| vqtbl1q_u8(t, vandq_u8(i, m)))
        }
    }

    #[inline(always)]
    pub fn gather(a: &V32, idx: &V32) -> V32 {
        unsafe {
            let (a0, a1) = ld(a);
            let t = uint8x16x2_t(a0, a1);
            let (i0, i1) = ld(idx);
            st((vqtbl2q_u8(t, i0), vqtbl2q_u8(t, i1)))
        }
    }

    #[inline(always)]
    pub fn movemask(a: &V32) -> u32 {
        unsafe {
            const W: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
            let w = vld1q_u8(W.as_ptr());
            let (a0, a1) = ld(a);
            let m0 = vandq_u8(vcltzq_s8(vreinterpretq_s8_u8(a0)), w);
            let m1 = vandq_u8(vcltzq_s8(vreinterpretq_s8_u8(a1)), w);
            // Pairwise sums: bytes, then quads, then the four mask bytes in lane 0.
            let s = vpaddq_u8(m0, m1);
            let s = vpaddq_u8(s, s);
            let s = vpaddq_u8(s, s);
            vgetq_lane_u32::<0>(vreinterpretq_u32_u8(s))
        }
    }

    #[inline(always)]
    pub fn is_zero(a: &V32) -> bool {
        unsafe {
            let (a0, a1) = ld(a);
            vmaxvq_u8(vorrq_u8(a0, a1)) == 0
        }
    }

    #[inline(always)]
    pub fn add(a: &V32, b: &V32) -> V32 {
        unsafe { map2(a, b, |x, y| vaddq_u8(x, y)) }
    }

    #[inline(always)]
    pub fn sub(a: &V32, b: &V32) -> V32 {
        unsafe { map2(a, b, |x, y| vsubq_u8(x, y)) }
    }

    #[inline(always)]
    pub fn min(a: &V32, b: &V32) -> V32 {
        unsafe { map2(a, b, |x, y| vminq_u8(x, y)) }
    }

    #[inline(always)]
    pub fn xor(a: &V32, b: &V32) -> V32 {
        unsafe { map2(a, b, |x, y| veorq_u8(x, y)) }
    }

    #[inline(always)]
    pub fn and(a: &V32, b: &V32) -> V32 {
        unsafe { map2(a, b, |x, y| vandq_u8(x, y)) }
    }

    #[inline(always)]
    pub fn shl<const N: i32>(a: &V32) -> V32 {
        unsafe {
            let (a0, a1) = ld(a);
            st((vshlq_n_u8::<N>(a0), vshlq_n_u8::<N>(a1)))
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use super::V32;
    use std::arch::wasm32::*;

    #[inline(always)]
    fn ld(a: &V32) -> (v128, v128) {
        // SAFETY: V32 holds 32 bytes (wasm loads need no alignment).
        unsafe {
            (
                v128_load(a.0.as_ptr() as *const v128),
                v128_load(a.0.as_ptr().add(16) as *const v128),
            )
        }
    }

    #[inline(always)]
    fn st(v: (v128, v128)) -> V32 {
        let mut o = V32([0; 32]);
        // SAFETY: as in `ld`.
        unsafe {
            v128_store(o.0.as_mut_ptr() as *mut v128, v.0);
            v128_store(o.0.as_mut_ptr().add(16) as *mut v128, v.1);
        }
        o
    }

    #[inline(always)]
    fn map2(a: &V32, b: &V32, f: impl Fn(v128, v128) -> v128) -> V32 {
        let (a0, a1) = ld(a);
        let (b0, b1) = ld(b);
        st((f(a0, b0), f(a1, b1)))
    }

    /// pshufb: per 16-byte lane, index bit 7 gives 0, else the low nibble selects (swizzle
    /// gives 0 for indices of 16 and more, so bits 4..6 are cleared first).
    #[inline(always)]
    pub fn shuf(a: &V32, idx: &V32) -> V32 {
        let m = u8x16_splat(0x8f);
        map2(a, idx, |t, i| i8x16_swizzle(t, v128_and(i, m)))
    }

    #[inline(always)]
    pub fn gather(a: &V32, idx: &V32) -> V32 {
        let (a0, a1) = ld(a);
        let (i0, i1) = ld(idx);
        // Indices 0..16 select from the low half, 16..32 (16 subtracted) from the high one;
        // the other swizzle of each gives 0.
        let k = u8x16_splat(16);
        let g = |i: v128| v128_or(i8x16_swizzle(a0, i), i8x16_swizzle(a1, i8x16_sub(i, k)));
        st((g(i0), g(i1)))
    }

    #[inline(always)]
    pub fn movemask(a: &V32) -> u32 {
        let (a0, a1) = ld(a);
        i8x16_bitmask(a0) as u32 | (i8x16_bitmask(a1) as u32) << 16
    }

    #[inline(always)]
    pub fn is_zero(a: &V32) -> bool {
        let (a0, a1) = ld(a);
        !v128_any_true(v128_or(a0, a1))
    }

    #[inline(always)]
    pub fn add(a: &V32, b: &V32) -> V32 {
        map2(a, b, |x, y| i8x16_add(x, y))
    }

    #[inline(always)]
    pub fn sub(a: &V32, b: &V32) -> V32 {
        map2(a, b, |x, y| i8x16_sub(x, y))
    }

    #[inline(always)]
    pub fn min(a: &V32, b: &V32) -> V32 {
        map2(a, b, |x, y| u8x16_min(x, y))
    }

    #[inline(always)]
    pub fn xor(a: &V32, b: &V32) -> V32 {
        map2(a, b, |x, y| v128_xor(x, y))
    }

    #[inline(always)]
    pub fn and(a: &V32, b: &V32) -> V32 {
        map2(a, b, |x, y| v128_and(x, y))
    }

    #[inline(always)]
    pub fn shl<const N: i32>(a: &V32) -> V32 {
        let (a0, a1) = ld(a);
        st((i8x16_shl(a0, N as u32), i8x16_shl(a1, N as u32)))
    }
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
use scalar as imp;

/// The portable implementation: the backend without vector instructions, and the reference
/// the vector backends are tested against.
#[cfg_attr(
    any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    allow(dead_code)
)]
pub mod scalar {
    use super::V32;

    #[inline(always)]
    fn zip(a: &V32, b: &V32, f: impl Fn(u8, u8) -> u8) -> V32 {
        V32(std::array::from_fn(|i| f(a.0[i], b.0[i])))
    }

    #[inline(always)]
    pub fn shuf(a: &V32, idx: &V32) -> V32 {
        V32(std::array::from_fn(|i| {
            let x = idx.0[i];
            if x & 0x80 != 0 {
                0
            } else {
                a.0[(i & 16) + (x & 15) as usize]
            }
        }))
    }

    #[inline(always)]
    pub fn gather(a: &V32, idx: &V32) -> V32 {
        V32(std::array::from_fn(|i| a.0[(idx.0[i] & 31) as usize]))
    }

    #[inline(always)]
    pub fn movemask(a: &V32) -> u32 {
        (0..32).fold(0, |m, i| m | ((a.0[i] >> 7) as u32) << i)
    }

    #[inline(always)]
    pub fn is_zero(a: &V32) -> bool {
        a.0.iter().all(|&x| x == 0)
    }

    #[inline(always)]
    pub fn add(a: &V32, b: &V32) -> V32 {
        zip(a, b, u8::wrapping_add)
    }

    #[inline(always)]
    pub fn sub(a: &V32, b: &V32) -> V32 {
        zip(a, b, u8::wrapping_sub)
    }

    #[inline(always)]
    pub fn min(a: &V32, b: &V32) -> V32 {
        zip(a, b, u8::min)
    }

    #[inline(always)]
    pub fn xor(a: &V32, b: &V32) -> V32 {
        zip(a, b, |x, y| x ^ y)
    }

    #[inline(always)]
    pub fn and(a: &V32, b: &V32) -> V32 {
        zip(a, b, |x, y| x & y)
    }

    #[inline(always)]
    pub fn shl<const N: i32>(a: &V32) -> V32 {
        V32(a.0.map(|x| x << N))
    }
}

pub use imp::{add, and, gather, is_zero, min, movemask, shl, shuf, sub, xor};

/// The backend in use: "avx2", "neon", "simd128" or "scalar".
pub const BACKEND: &str = if cfg!(all(target_arch = "x86_64", target_feature = "avx2")) {
    "avx2"
} else if cfg!(all(target_arch = "aarch64", target_feature = "neon")) {
    "neon"
} else if cfg!(all(target_arch = "wasm32", target_feature = "simd128")) {
    "simd128"
} else {
    "scalar"
};

/// Compare every operation of the backend in use with [`scalar`] on `n` pseudo-random
/// vectors (with the index forms the searches use: `gather` indices below 32; `shuf`
/// indices with bit 7 set or below 0x80); the first disagreement, if any.
#[doc(hidden)]
pub fn check_backend(n: u32) -> Result<(), String> {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        // xorshift64*
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let mut vec = |f: &dyn Fn(u8) -> u8| {
        let mut v = [0u8; 32];
        for c in v.chunks_mut(8) {
            c.copy_from_slice(&next().to_le_bytes());
        }
        V32(v.map(f))
    };
    for k in 0..n {
        // Special values first: zero, all ones, single bits.
        let a = match k {
            0 => V32::ZERO,
            1 => V32([0xff; 32]),
            2..34 => {
                let mut z = V32::ZERO;
                z.0[(k - 2) as usize] = 1 << (k % 8);
                z
            }
            _ => vec(&|b| b),
        };
        let b = vec(&|b| b);
        let g = vec(&|b| b & 31);
        let s = vec(&|b| if b & 0x80 != 0 { 0x80 | b } else { b & 0x7f });
        let fail = |op: &str, got: &dyn std::fmt::Debug, want: &dyn std::fmt::Debug| {
            Err(format!(
                "{BACKEND} {op} disagrees with scalar on {a:?}, {b:?}: {got:?} vs {want:?}"
            ))
        };
        macro_rules! same {
            ($op:literal, $got:expr, $want:expr) => {
                if $got != $want {
                    return fail($op, &$got, &$want);
                }
            };
        }
        same!("shuf", shuf(&a, &s), scalar::shuf(&a, &s));
        same!("gather", gather(&a, &g), scalar::gather(&a, &g));
        same!("movemask", movemask(&a), scalar::movemask(&a));
        same!("is_zero", is_zero(&a), scalar::is_zero(&a));
        same!("add", add(&a, &b), scalar::add(&a, &b));
        same!("sub", sub(&a, &b), scalar::sub(&a, &b));
        same!("min", min(&a, &b), scalar::min(&a, &b));
        same!("xor", xor(&a, &b), scalar::xor(&a, &b));
        same!("and", and(&a, &b), scalar::and(&a, &b));
        // (Only bit 7 of a shifted byte is meaningful: see `shl`.)
        let top = |v: V32| v.0.map(|x| x & 0x80);
        same!("shl1", top(shl::<1>(&a)), top(scalar::shl::<1>(&a)));
        same!("shl2", top(shl::<2>(&a)), top(scalar::shl::<2>(&a)));
        same!("shl3", top(shl::<3>(&a)), top(scalar::shl::<3>(&a)));
        same!("shl4", top(shl::<4>(&a)), top(scalar::shl::<4>(&a)));
        same!("shl5", top(shl::<5>(&a)), top(scalar::shl::<5>(&a)));
        same!("shl6", top(shl::<6>(&a)), top(scalar::shl::<6>(&a)));
        same!("shl7", top(shl::<7>(&a)), top(scalar::shl::<7>(&a)));
        for bit in 0..8 {
            let want = (0..32).fold(0, |m, i| m | ((a.0[i] >> bit & 1) as u32) << i);
            same!("bit_mask", a.bit_mask(bit), want);
        }
    }
    Ok(())
}

impl V32 {
    pub const ZERO: V32 = V32([0; 32]);

    pub fn from_slice(s: &[u8]) -> V32 {
        let mut v = [0u8; 32];
        v[..s.len()].copy_from_slice(s);
        V32(v)
    }

    /// `out[i] = self[idx[i]]` for every i (indices < 32).
    #[inline(always)]
    pub fn gather(self, idx: &V32) -> V32 {
        gather(&self, idx)
    }

    /// Bitmask of the bytes whose value has bit `b` set.
    #[inline(always)]
    pub fn bit_mask(self, b: u32) -> u32 {
        match b {
            0 => movemask(&shl::<7>(&self)),
            1 => movemask(&shl::<6>(&self)),
            2 => movemask(&shl::<5>(&self)),
            3 => movemask(&shl::<4>(&self)),
            4 => movemask(&shl::<3>(&self)),
            5 => movemask(&shl::<2>(&self)),
            6 => movemask(&shl::<1>(&self)),
            _ => movemask(&self),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The backend in use (AVX2, NEON, simd128 or scalar) agrees with the scalar one.
    #[test]
    fn backend_matches_scalar() {
        check_backend(20_000).unwrap();
    }

    #[test]
    fn primitives_match_scalar() {
        let mut v = [0u8; 32];
        let mut idx = [0u8; 32];
        let mut sh = [0u8; 32];
        for i in 0..32 {
            v[i] = (i * 7 + 3) as u8 ^ ((i as u8) << 4);
            idx[i] = ((i * 13 + 5) % 32) as u8;
            sh[i] = if i % 5 == 0 {
                0x80
            } else {
                ((i * 11) as u8 & 0x3f) | ((i as u8 & 1) << 6)
            };
        }
        let (a, b) = (V32(v), V32(idx));
        let r = a.gather(&b);
        for i in 0..32 {
            assert_eq!(r.0[i], v[idx[i] as usize]);
        }
        let s = shuf(&a, &V32(sh));
        for i in 0..32 {
            let want = if sh[i] & 0x80 != 0 {
                0
            } else {
                v[(i & 16) + (sh[i] & 15) as usize]
            };
            assert_eq!(s.0[i], want, "shuf byte {i}");
        }
        let m = movemask(&a);
        for i in 0..32 {
            assert_eq!(m >> i & 1, (v[i] >> 7) as u32);
        }
        for k in 0..1000u32 {
            let x = V32(std::array::from_fn(|i| {
                (k.wrapping_mul(2654435761) >> (i % 24)) as u8 ^ (i as u8 * 37)
            }));
            let want = (0..32).fold(0, |a, i| a | ((x.0[i] >> 7) as u32) << i);
            assert_eq!(movemask(&x), want);
        }
        for bit in 0..8 {
            let bm = a.bit_mask(bit);
            for i in 0..32 {
                assert_eq!(bm >> i & 1, (v[i] >> bit & 1) as u32);
            }
        }
        assert!(is_zero(&V32::ZERO));
        for i in 0..32 {
            let mut z = V32::ZERO;
            z.0[i] = 1 << (i % 8);
            assert!(!is_zero(&z));
        }
        let mn = min(&a, &b);
        let ad = add(&a, &b);
        let sb = sub(&a, &b);
        for i in 0..32 {
            assert_eq!(mn.0[i], v[i].min(idx[i]));
            assert_eq!(ad.0[i], v[i].wrapping_add(idx[i]));
            assert_eq!(sb.0[i], v[i].wrapping_sub(idx[i]));
        }
    }
}
