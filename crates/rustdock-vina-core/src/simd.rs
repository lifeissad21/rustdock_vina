//! Minimal SIMD vectors (`F64x2` and `F32x4`) used by hot loops.
//!
//! Lane-wise `add`, `sub`, and `mul` perform IEEE-754 arithmetic matching scalar
//! code bit-for-bit. `fma(self, b, c)` computes `self * b + c` using hardware
//! FMA where available (`aarch64` NEON, `x86_64` with `fma`) and `mul + add`
//! otherwise. On `aarch64` this maps to NEON; on `x86_64` it maps to SSE2;
//! other targets use a portable array implementation.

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
        pub fn from_array(arr: [f64; 2]) -> Self {
            unsafe { Self(vld1q_f64(arr.as_ptr())) }
        }

        #[inline(always)]
        pub fn to_array(self) -> [f64; 2] {
            let mut out = [0.0_f64; 2];
            unsafe { vst1q_f64(out.as_mut_ptr(), self.0) };
            out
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
        pub fn sub(self, other: Self) -> Self {
            unsafe { Self(vsubq_f64(self.0, other.0)) }
        }

        /// Computes `self * b + c` using hardware FMA.
        #[inline(always)]
        pub fn fma(self, b: Self, c: Self) -> Self {
            unsafe { Self(vfmaq_f64(c.0, self.0, b.0)) }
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

    #[derive(Clone, Copy)]
    pub struct F32x4(float32x4_t);

    impl F32x4 {
        #[inline(always)]
        pub fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
            Self::from_array([a, b, c, d])
        }

        #[inline(always)]
        pub fn splat(a: f32) -> Self {
            unsafe { Self(vdupq_n_f32(a)) }
        }

        #[inline(always)]
        pub fn from_array(arr: [f32; 4]) -> Self {
            unsafe { Self(vld1q_f32(arr.as_ptr())) }
        }

        #[inline(always)]
        pub fn to_array(self) -> [f32; 4] {
            let mut out = [0.0_f32; 4];
            unsafe { vst1q_f32(out.as_mut_ptr(), self.0) };
            out
        }

        #[inline(always)]
        pub fn add(self, other: Self) -> Self {
            unsafe { Self(vaddq_f32(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn sub(self, other: Self) -> Self {
            unsafe { Self(vsubq_f32(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn mul(self, other: Self) -> Self {
            unsafe { Self(vmulq_f32(self.0, other.0)) }
        }

        /// Computes `self * b + c` using hardware FMA.
        #[inline(always)]
        pub fn fma(self, b: Self, c: Self) -> Self {
            unsafe { Self(vfmaq_f32(c.0, self.0, b.0)) }
        }

        #[inline(always)]
        pub fn lane0(self) -> f32 {
            unsafe { vgetq_lane_f32::<0>(self.0) }
        }

        #[inline(always)]
        pub fn lane1(self) -> f32 {
            unsafe { vgetq_lane_f32::<1>(self.0) }
        }

        #[inline(always)]
        pub fn lane2(self) -> f32 {
            unsafe { vgetq_lane_f32::<2>(self.0) }
        }

        #[inline(always)]
        pub fn lane3(self) -> f32 {
            unsafe { vgetq_lane_f32::<3>(self.0) }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod imp {
    use core::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct F64x2(__m128d);

    impl F64x2 {
        #[inline(always)]
        pub fn new(a: f64, b: f64) -> Self {
            // SAFETY: SSE2 is mandatory on x86_64.
            unsafe { Self(_mm_setr_pd(a, b)) }
        }

        #[inline(always)]
        pub fn splat(a: f64) -> Self {
            unsafe { Self(_mm_set1_pd(a)) }
        }

        #[inline(always)]
        pub fn from_array(arr: [f64; 2]) -> Self {
            unsafe { Self(_mm_loadu_pd(arr.as_ptr())) }
        }

        #[inline(always)]
        pub fn to_array(self) -> [f64; 2] {
            let mut out = [0.0_f64; 2];
            unsafe { _mm_storeu_pd(out.as_mut_ptr(), self.0) };
            out
        }

        #[inline(always)]
        pub fn mul(self, other: Self) -> Self {
            unsafe { Self(_mm_mul_pd(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn add(self, other: Self) -> Self {
            unsafe { Self(_mm_add_pd(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn sub(self, other: Self) -> Self {
            unsafe { Self(_mm_sub_pd(self.0, other.0)) }
        }

        /// Computes `self * b + c` (hardware FMA if enabled, else `mul + add`).
        #[inline(always)]
        pub fn fma(self, b: Self, c: Self) -> Self {
            #[cfg(target_feature = "fma")]
            {
                unsafe { Self(_mm_fmadd_pd(self.0, b.0, c.0)) }
            }
            #[cfg(not(target_feature = "fma"))]
            {
                self.mul(b).add(c)
            }
        }

        #[inline(always)]
        pub fn lo(self) -> f64 {
            unsafe { _mm_cvtsd_f64(self.0) }
        }

        #[inline(always)]
        pub fn hi(self) -> f64 {
            unsafe { _mm_cvtsd_f64(_mm_unpackhi_pd(self.0, self.0)) }
        }
    }

    #[derive(Clone, Copy)]
    pub struct F32x4(__m128);

    impl F32x4 {
        #[inline(always)]
        pub fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
            // SAFETY: SSE2 is mandatory on x86_64.
            unsafe { Self(_mm_setr_ps(a, b, c, d)) }
        }

        #[inline(always)]
        pub fn splat(a: f32) -> Self {
            unsafe { Self(_mm_set1_ps(a)) }
        }

        #[inline(always)]
        pub fn from_array(arr: [f32; 4]) -> Self {
            unsafe { Self(_mm_loadu_ps(arr.as_ptr())) }
        }

        #[inline(always)]
        pub fn to_array(self) -> [f32; 4] {
            let mut out = [0.0_f32; 4];
            unsafe { _mm_storeu_ps(out.as_mut_ptr(), self.0) };
            out
        }

        #[inline(always)]
        pub fn add(self, other: Self) -> Self {
            unsafe { Self(_mm_add_ps(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn sub(self, other: Self) -> Self {
            unsafe { Self(_mm_sub_ps(self.0, other.0)) }
        }

        #[inline(always)]
        pub fn mul(self, other: Self) -> Self {
            unsafe { Self(_mm_mul_ps(self.0, other.0)) }
        }

        /// Computes `self * b + c` (hardware FMA if enabled, else `mul + add`).
        #[inline(always)]
        pub fn fma(self, b: Self, c: Self) -> Self {
            #[cfg(target_feature = "fma")]
            {
                unsafe { Self(_mm_fmadd_ps(self.0, b.0, c.0)) }
            }
            #[cfg(not(target_feature = "fma"))]
            {
                self.mul(b).add(c)
            }
        }

        #[inline(always)]
        pub fn lane0(self) -> f32 {
            self.to_array()[0]
        }

        #[inline(always)]
        pub fn lane1(self) -> f32 {
            self.to_array()[1]
        }

        #[inline(always)]
        pub fn lane2(self) -> f32 {
            self.to_array()[2]
        }

        #[inline(always)]
        pub fn lane3(self) -> f32 {
            self.to_array()[3]
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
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
        pub fn from_array(arr: [f64; 2]) -> Self {
            Self(arr)
        }

        #[inline(always)]
        pub fn to_array(self) -> [f64; 2] {
            self.0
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
        pub fn sub(self, other: Self) -> Self {
            Self([self.0[0] - other.0[0], self.0[1] - other.0[1]])
        }

        #[inline(always)]
        pub fn fma(self, b: Self, c: Self) -> Self {
            self.mul(b).add(c)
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

    #[derive(Clone, Copy)]
    pub struct F32x4([f32; 4]);

    impl F32x4 {
        #[inline(always)]
        pub fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
            Self([a, b, c, d])
        }

        #[inline(always)]
        pub fn splat(a: f32) -> Self {
            Self([a, a, a, a])
        }

        #[inline(always)]
        pub fn from_array(arr: [f32; 4]) -> Self {
            Self(arr)
        }

        #[inline(always)]
        pub fn to_array(self) -> [f32; 4] {
            self.0
        }

        #[inline(always)]
        pub fn add(self, other: Self) -> Self {
            Self([
                self.0[0] + other.0[0],
                self.0[1] + other.0[1],
                self.0[2] + other.0[2],
                self.0[3] + other.0[3],
            ])
        }

        #[inline(always)]
        pub fn sub(self, other: Self) -> Self {
            Self([
                self.0[0] - other.0[0],
                self.0[1] - other.0[1],
                self.0[2] - other.0[2],
                self.0[3] - other.0[3],
            ])
        }

        #[inline(always)]
        pub fn mul(self, other: Self) -> Self {
            Self([
                self.0[0] * other.0[0],
                self.0[1] * other.0[1],
                self.0[2] * other.0[2],
                self.0[3] * other.0[3],
            ])
        }

        #[inline(always)]
        pub fn fma(self, b: Self, c: Self) -> Self {
            self.mul(b).add(c)
        }

        #[inline(always)]
        pub fn lane0(self) -> f32 {
            self.0[0]
        }

        #[inline(always)]
        pub fn lane1(self) -> f32 {
            self.0[1]
        }

        #[inline(always)]
        pub fn lane2(self) -> f32 {
            self.0[2]
        }

        #[inline(always)]
        pub fn lane3(self) -> f32 {
            self.0[3]
        }
    }
}

pub use imp::{F32x4, F64x2};

#[cfg(test)]
mod tests {
    use super::{F32x4, F64x2};

    #[test]
    fn lanes_match_scalar_arithmetic() {
        let a = F64x2::new(0.1, -3.7);
        let b = F64x2::new(1.0 / 3.0, 2.5e-300);
        let p = a.mul(b).add(F64x2::splat(0.7));
        assert_eq!(p.lo().to_bits(), (0.1 * (1.0 / 3.0) + 0.7_f64).to_bits());
        assert_eq!(p.hi().to_bits(), (-3.7 * 2.5e-300 + 0.7_f64).to_bits());

        let d = a.sub(b);
        assert_eq!(d.lo().to_bits(), (0.1_f64 - 1.0 / 3.0).to_bits());
        assert_eq!(d.hi().to_bits(), (-3.7_f64 - 2.5e-300).to_bits());

        let fma = a.fma(b, F64x2::splat(0.7));
        assert!((fma.lo() - (0.1 * (1.0 / 3.0) + 0.7)).abs() < 1e-15);
        assert!((fma.hi() - (-3.7 * 2.5e-300 + 0.7)).abs() < 1e-15);
        assert_eq!(F64x2::from_array([1.5, -2.5]).to_array(), [1.5, -2.5]);
    }

    #[test]
    fn f32x4_lanes_match_scalar_arithmetic() {
        let a = F32x4::new(1.25, -2.5, 0.5, 4.0);
        let b = F32x4::new(-0.5, 3.0, 2.25, -1.5);
        let c = F32x4::splat(0.75);

        let sum = a.add(b).to_array();
        assert_eq!(sum, [0.75, 0.5, 2.75, 2.5]);

        let diff = a.sub(b).to_array();
        assert_eq!(diff, [1.75, -5.5, -1.75, 5.5]);

        let prod = a.mul(b).to_array();
        assert_eq!(prod, [-0.625, -7.5, 1.125, -6.0]);

        let fma = a.fma(b, c);
        assert_eq!(
            [fma.lane0(), fma.lane1(), fma.lane2(), fma.lane3()],
            [0.125, -6.75, 1.875, -5.25]
        );
    }
}
