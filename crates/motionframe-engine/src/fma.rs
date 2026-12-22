//! `f32` fused multiply-add that stays inline on wasm.
//!
//! wasm has no fma instruction, so `f32::mul_add` there compiles to an
//! out-of-line soft-float `fmaf` call, paid on every tap of a hot loop.
//! [`mul_add`] returns the same bits: the hardware instruction natively, and
//! inline f64 arithmetic on wasm.

/// `x * y + z` rounded once, bit-identical to IEEE 754 `fusedMultiplyAdd`.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub const fn mul_add(x: f32, y: f32, z: f32) -> f32 {
    x.mul_add(y, z)
}

/// `x * y + z` rounded once, bit-identical to IEEE 754 `fusedMultiplyAdd`.
#[cfg(target_arch = "wasm32")]
#[inline]
pub fn mul_add(x: f32, y: f32, z: f32) -> f32 {
    via_f64(x, y, z)
}

/// Correctly rounded `x * y + z` from f64 arithmetic.
///
/// The product is exact in f64 (24 + 24 significand bits fit in 53), so only
/// the f64 sum and the cast to f32 round. Two roundings compose to one unless
/// the sum lands exactly on a midpoint between two f32s. Every f32 rounding
/// position, normal or subnormal, sits at bit 28 of the f64 significand or
/// above, so a set bit below it rules a midpoint out. musl's `fmaf`, which
/// wasm's libm ports, tests only the normal-range midpoint and misrounds some
/// subnormal results.
///
/// The few sums left over are rounded to odd: `TwoSum` recovers the exact error,
/// and an inexact sum steps to its odd neighbour. Rounding a round-to-odd
/// value with two or more spare bits (53 ≥ 24 + 2) is correct in every range
/// (Boldo & Melquiond, "Emulation of FMA and correctly rounded sums", 2008).
#[cfg(any(target_arch = "wasm32", test))]
#[inline]
fn via_f64(x: f32, y: f32, z: f32) -> f32 {
    let xy = f64::from(x) * f64::from(y);
    let zd = f64::from(z);
    let sum = xy + zd;
    let rounded = sum as f32;
    let bits = sum.to_bits();
    // One mask test settles most calls. A sum the cast keeps exactly,
    // such as a zero tap, has nothing to double-round either.
    if bits & 0x0fff_ffff != 0 || f64::from(rounded).to_bits() == bits || sum.is_nan() {
        return rounded;
    }
    let b = sum - xy;
    let err = (xy - (sum - b)) + (zd - b);
    if err == 0.0 {
        return rounded;
    }
    // Bit 0 is clear here, so one step toward the exact sum is its odd neighbour.
    let away_from_zero = (err > 0.0) == (sum > 0.0);
    f64::from_bits(if away_from_zero { bits + 1 } else { bits - 1 }) as f32
}

#[cfg(test)]
mod tests {
    use super::via_f64;

    /// xorshift64*: deterministic, no dependency.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        fn below(&mut self, n: u32) -> u32 {
            (self.next() % u64::from(n)) as u32
        }

        /// Uniform in `lo..=hi`.
        fn int(&mut self, lo: i32, hi: i32) -> i32 {
            lo + self.below(hi.abs_diff(lo) + 1).cast_signed()
        }

        fn sign(&mut self) -> f64 {
            if self.next() & 1 == 0 {
                1.0
            } else {
                -1.0
            }
        }

        /// Random sign and 24-bit significand with magnitude in `[2^e, 2^(e+1))`,
        /// rounded into f32 (subnormal, zero or infinite past its range).
        fn around(&mut self, e: i32) -> f32 {
            let sig = f64::from((1 << 23) + self.below(1 << 23));
            (self.sign() * sig * pow2(e - 23)) as f32
        }
    }

    fn pow2(e: i32) -> f64 {
        2.0f64.powi(e)
    }

    /// Assert `via_f64` matches the hardware `fmadd` behind `f32::mul_add`.
    /// Returns whether plain f64 evaluation, which double-rounds, matched too.
    fn check(x: f32, y: f32, z: f32) -> bool {
        let want = x.mul_add(y, z);
        let got = via_f64(x, y, z);
        let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        assert!(
            same(got, want),
            "fma({x:e}, {y:e}, {z:e}) = {want:e} ({:08x}), got {got:e} ({:08x}); \
             inputs {:08x} {:08x} {:08x}",
            want.to_bits(),
            got.to_bits(),
            x.to_bits(),
            y.to_bits(),
            z.to_bits(),
        );
        let naive = (f64::from(x) * f64::from(y) + f64::from(z)) as f32;
        same(naive, want)
    }

    /// Four random tests at this count: 12M random triples in total.
    const RANDOM_PER_TEST: u32 = 3_000_000;

    #[test]
    fn matches_hardware_on_special_values() {
        let specials = [
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::from_bits(0x007f_ffff),
            -f32::from_bits(0x007f_ffff),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            pow2(-75) as f32,
            pow2(-63) as f32,
            f32::EPSILON,
            0.5,
            1.0,
            -1.0,
            1.0 + f32::EPSILON,
            3.0,
            pow2(64) as f32,
            pow2(127) as f32,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for &x in &specials {
            for &y in &specials {
                for &z in &specials {
                    check(x, y, z);
                }
            }
        }
    }

    #[test]
    fn matches_hardware_on_random_bit_patterns() {
        // Every exponent, subnormals, infinities and NaN payloads.
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..RANDOM_PER_TEST {
            let v = rng.next();
            let z = rng.next();
            check(
                f32::from_bits(v as u32),
                f32::from_bits((v >> 32) as u32),
                f32::from_bits(z as u32),
            );
        }
    }

    #[test]
    fn matches_hardware_when_product_and_addend_overlap() {
        // Random bits rarely line `x * y` up against `z`. Pin z's exponent
        // near the product's so the sum cancels or carries.
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        for _ in 0..RANDOM_PER_TEST {
            let ex = rng.int(-30, 30);
            let ey = rng.int(-30, 30);
            let ez = ex + ey + rng.int(-30, 30);
            check(rng.around(ex), rng.around(ey), rng.around(ez));
        }
    }

    #[test]
    fn matches_hardware_near_underflow_and_overflow() {
        // Product and addend around 2^-127, where results go subnormal, or
        // around 2^127, where they overflow or only just fail to.
        let mut rng = Rng(0xd1b5_4a32_d192_ed03);
        for i in 0..RANDOM_PER_TEST {
            let (target, ex) = if i % 2 == 0 {
                (-127, rng.int(-40, -4))
            } else {
                (127, rng.int(4, 40))
            };
            let ey = target - ex + rng.int(-4, 4);
            let ez = target + rng.int(-25, 4);
            let z = if i % 7 == 0 { 0.0 } else { rng.around(ez) };
            check(rng.around(ex), rng.around(ey), z);
        }
    }

    #[test]
    fn matches_hardware_on_double_rounding_midpoints() {
        // Sums that f64 rounds onto an exact f32 midpoint. Odd 24-bit p and
        // 24-bit q with p·q = 2^47 ± d, 0 < d < 2^18, give a product of half
        // an f32 ulp of z plus a tail too small for f64 to keep. The f64 sum
        // is then exactly z ± ulp/2, and only the dropped tail says which way
        // the correct result rounds. A quarter or an eighth of an ulp instead
        // gives sums with clear low bits that are not midpoints.
        let mut rng = Rng(0x8cb9_2ba7_2f3d_8dd7);
        let mut factors = Vec::new();
        while factors.len() < 4_000 {
            let p = (1u64 << 23) + u64::from(rng.below(1 << 22) << 1) + 1;
            let q = ((1u64 << 47) + p / 2) / p;
            let d = (p * q).abs_diff(1 << 47);
            if q < (1 << 24) && d != 0 && d < (1 << 18) {
                factors.push((p as f64, q as f64));
            }
        }

        for region in ["normal", "subnormal", "overflow"] {
            let mut naive_wrong = 0;
            for &(p, q) in &factors {
                for i in 0..12 {
                    // z = sig·2^e has ulp 2^e.
                    let (sig, e) = match region {
                        "normal" => ((1 << 23) + rng.below(1 << 23), rng.int(-120, 79)),
                        "subnormal" => (64 + rng.below((1 << 23) - 64), -149),
                        _ => ((1 << 24) - 1 - rng.below(4), 104),
                    };
                    // p·q·2^(e-47-k) ≈ 2^(e-k), split so x and y stay normal.
                    let scale = e - 47 - (1 + i % 3);
                    let ex = scale.div_euclid(2);
                    let x = (rng.sign() * p * pow2(ex)) as f32;
                    let y = (rng.sign() * q * pow2(scale - ex)) as f32;
                    let z = (rng.sign() * f64::from(sig) * pow2(e)) as f32;
                    if !check(x, y, z) {
                        naive_wrong += 1;
                    }
                }
            }
            // The construction must reach the double-rounding path, or this
            // test proves nothing about it.
            assert!(
                naive_wrong >= 1_000,
                "{region}: f64 evaluation double-rounded only {naive_wrong} of {} cases",
                factors.len() * 12
            );
        }
    }
}
