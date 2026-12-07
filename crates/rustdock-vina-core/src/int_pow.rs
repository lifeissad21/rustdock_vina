use crate::common::Fl;

#[inline(always)]
pub fn int_pow<const N: usize>(x: Fl) -> Fl {
    let mut result = 1.0;
    let mut base = x;
    let mut exp = N;
    while exp > 0 {
        if exp & 1 == 1 {
            result *= base;
        }
        exp >>= 1;
        if exp > 0 {
            base *= base;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_recursive_template_results() {
        assert_eq!(int_pow::<0>(5.0), 1.0);
        assert_eq!(int_pow::<1>(3.5), 3.5);
        assert_eq!(int_pow::<2>(3.0), 9.0);
        assert_eq!(int_pow::<3>(2.0), 8.0);
        assert_eq!(int_pow::<6>(2.0), 64.0);
        assert_eq!(int_pow::<10>(2.0), 1024.0);
        assert_eq!(int_pow::<12>(2.0), 4096.0);
        assert!((int_pow::<6>(1.5) - 1.5_f64.powi(6)).abs() < 1e-12);
        assert!((int_pow::<10>(1.5) - 1.5_f64.powi(10)).abs() < 1e-12);
        assert!((int_pow::<12>(1.5) - 1.5_f64.powi(12)).abs() < 1e-12);
        let r6 = int_pow::<6>(1.73);
        assert!(((r6 * r6) - 1.73_f64.powi(12)).abs() < 1e-10);
    }
}
