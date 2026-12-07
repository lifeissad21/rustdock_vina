//! Minimal two-lane f64 vector used by hot loops.
//!
//! Every operation is lane-wise IEEE-754 arithmetic, so a computation written
//! with `F64x2` produces exactly the same bits as the two scalar computations
//! it replaces, performed in the same order. On AArch64 it maps to NEON; other
//! targets use a portable array implementation.

#[cfg(target_arch = "aarch64")]
mod imp {
    use core::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub struct F64x2(float64x2_t);

    impl F64x2 {
        #[inline(always)]
        pub fn new(a: f64, b: f64) -> Self {
            // SAFETY: NEON is mandatory on AArch64.
            unsafe { Self(vcombine_f64(vdup_n_f64(a), vdup_n_f64(b))) }
        }

        #[inline(always)]
        pub fn splat(a: f64) -> Self {
            unsafe { Self(vdupq_n_f64(a)) }
        }

        #[inline(always)]
        pub fn mul(self, other: Self) -> Self {
            unsafe { Self(vmulq_f64(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn add(self, other: Self) -> Self {
            unsafe { Self(vaddq_f64(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn lo(self) -> f64 {
            unsafe { vgetq_lane_f64::<0>(self.0) }
        }

        #[inline(always)]
        pub fn hi(self) -> f64 {
            unsafe { vgetq_lane_f64::<1>(self.0) }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod imp {
    #[derive(Clone, Copy)]
    pub struct F64x2([f64; 2]);

    impl F64x2 {
        #[inline(always)]
        pub fn new(a: f64, b: f64) -> Self {
            Self([a, b])
        }

        #[inline(always)]
        pub fn splat(a: f64) -> Self {
            Self([a, a])
        }

        #[inline(always)]
        pub fn mul(self, other: Self) -> Self {
            Self([self.0[0] * other.0[0], self.0[1] * other.0[1]])
        }

        #[inline(always)]
        pub fn add(self, other: Self) -> Self {
            Self([self.0[0] + other.0[0], self.0[1] + other.0[1]])
        }

        #[inline(always)]
        pub fn lo(self) -> f64 {
            self.0[0]
        }

        #[inline(always)]
        pub fn hi(self) -> f64 {
            self.0[1]
        }
    }
}

pub use imp::F64x2;

#[cfg(test)]
mod tests {
    use super::F64x2;

    #[test]
    fn lanes_match_scalar_arithmetic() {
        let a = F64x2::new(0.1, -3.7);
        let b = F64x2::new(1.0 / 3.0, 2.5e-300);
        let p = a.mul(b).add(F64x2::splat(0.7));
        assert_eq!(p.lo().to_bits(), (0.1 * (1.0 / 3.0) + 0.7_f64).to_bits());
        assert_eq!(p.hi().to_bits(), (-3.7 * 2.5e-300 + 0.7_f64).to_bits());
    }
}
