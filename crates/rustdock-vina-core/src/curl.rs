use crate::common::{not_max, sqr, Fl, Vec3, EPSILON_FL};

pub trait CurlDerivative {
    fn scale_by(&mut self, value: Fl);
}

impl CurlDerivative for Fl {
    #[inline(always)]
    fn scale_by(&mut self, value: Fl) {
        *self *= value;
    }
}

impl CurlDerivative for Vec3 {
    #[inline(always)]
    fn scale_by(&mut self, value: Fl) {
        *self *= value;
    }
}

#[inline(always)]
pub fn curl_with_derivative<T: CurlDerivative>(energy: &mut Fl, derivative: &mut T, v: Fl) {
    if *energy > 0.0 && not_max(v) {
        let tmp = if v < EPSILON_FL {
            0.0
        } else {
            v / (v + *energy)
        };
        *energy *= tmp;
        derivative.scale_by(sqr(tmp));
    }
}

/// Branch-free (on `energy > 0.0`) specialization of [`curl_with_derivative`]
/// for [`Vec3`] derivatives. Bit-exact with `curl_with_derivative`.
#[inline(always)]
pub fn curl_with_derivative_vec(energy: &mut Fl, derivative: &mut Vec3, v: Fl) {
    let e = *energy;
    if not_max(v) {
        let positive = e > 0.0;
        let denom = if positive { v + e } else { 1.0 };
        let curled_tmp = if v < EPSILON_FL { 0.0 } else { v / denom };
        let tmp = if positive { curled_tmp } else { 1.0 };
        *energy = if positive { e * tmp } else { e };
        let scale = sqr(tmp);
        derivative.data[0] *= scale;
        derivative.data[1] *= scale;
        derivative.data[2] *= scale;
    }
}

#[inline(always)]
pub fn curl(energy: &mut Fl, v: Fl) {
    if *energy > 0.0 && not_max(v) {
        let tmp = if v < EPSILON_FL {
            0.0
        } else {
            v / (v + *energy)
        };
        *energy *= tmp;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{eq_fl, Vec3};

    #[test]
    fn curls_positive_energy_and_derivative() {
        let mut energy = 2.0;
        let mut deriv = Vec3::new(1.0, 2.0, 3.0);
        curl_with_derivative(&mut energy, &mut deriv, 2.0);
        assert!(eq_fl(energy, 1.0));
        assert!(eq_fl(deriv[0], 0.25));
        assert!(eq_fl(deriv[1], 0.5));
        assert!(eq_fl(deriv[2], 0.75));
    }

    #[test]
    fn curl_with_derivative_vec_matches_generic_bitwise() {
        use crate::common::MAX_FL;

        let energies = [-5.0, -0.0, 0.0, 1e-12, 0.5, 2.0, 100.0, 1e6];
        let vs = [
            -1.0,
            0.0,
            EPSILON_FL * 0.5,
            EPSILON_FL,
            1.5,
            10.0,
            1000.0,
            MAX_FL,
        ];
        for &e0 in &energies {
            for &v in &vs {
                let mut e_gen = e0;
                let mut e_vec = e0;
                let mut d_gen = Vec3::new(-1.25, 0.0, 3.75);
                let mut d_vec = d_gen;
                curl_with_derivative(&mut e_gen, &mut d_gen, v);
                curl_with_derivative_vec(&mut e_vec, &mut d_vec, v);
                assert_eq!(e_vec.to_bits(), e_gen.to_bits(), "e0={e0} v={v}");
                for k in 0..3 {
                    assert_eq!(
                        d_vec[k].to_bits(),
                        d_gen[k].to_bits(),
                        "e0={e0} v={v} k={k}"
                    );
                }
            }
        }
    }
}
