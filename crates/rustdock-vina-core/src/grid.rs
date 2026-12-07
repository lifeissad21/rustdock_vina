use crate::array3d::Array3d;
use crate::common::{elementwise_product, fl_to_sz, Fl, Vec3, EPSILON_FL};
use crate::curl::{curl, curl_with_derivative};
use crate::grid_dim::GridDims;
use crate::simd::{F32x4, F64x2};

#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    pub init: Vec3,
    pub range: Vec3,
    pub factor_inv: Vec3,
    pub data: Array3d<Fl>,
    factor: Vec3,
    dim_fl_minus_1: Vec3,
}

impl Default for Grid {
    fn default() -> Self {
        Self {
            init: Vec3::new(0.0, 0.0, 0.0),
            range: Vec3::new(1.0, 1.0, 1.0),
            factor: Vec3::new(1.0, 1.0, 1.0),
            dim_fl_minus_1: Vec3::new(-1.0, -1.0, -1.0),
            factor_inv: Vec3::new(1.0, 1.0, 1.0),
            data: Array3d::default(),
        }
    }
}

impl Grid {
    pub fn new(gd: &GridDims) -> Self {
        let mut grid = Grid::default();
        grid.init(gd);
        grid
    }

    pub fn init(&mut self, gd: &GridDims) {
        assert!(gd[0].n_voxels >= 1 && gd[1].n_voxels >= 1 && gd[2].n_voxels >= 1);
        self.data = Array3d::new(
            gd[0].n_voxels + 1,
            gd[1].n_voxels + 1,
            gd[2].n_voxels + 1,
            0.0,
        )
        .expect("grid dimensions should fit usize");
        assert!(self.data.dim0() >= 2 && self.data.dim1() >= 2 && self.data.dim2() >= 2);
        assert_eq!(
            self.data.as_slice().len(),
            self.data.dim0() * self.data.dim1() * self.data.dim2()
        );
        self.init = Vec3::new(gd[0].begin, gd[1].begin, gd[2].begin);
        self.range = Vec3::new(gd[0].span(), gd[1].span(), gd[2].span());
        assert!(self.range[0] > 0.0);
        assert!(self.range[1] > 0.0);
        assert!(self.range[2] > 0.0);
        self.dim_fl_minus_1 = Vec3::new(
            (self.data.dim0() - 1) as Fl,
            (self.data.dim1() - 1) as Fl,
            (self.data.dim2() - 1) as Fl,
        );
        for i in 0..3 {
            self.factor[i] = self.dim_fl_minus_1[i] / self.range[i];
            self.factor_inv[i] = 1.0 / self.factor[i];
        }
    }

    #[inline(always)]
    pub fn index_to_argument(&self, x: usize, y: usize, z: usize) -> Vec3 {
        Vec3::new(
            self.init[0] + self.factor_inv[0] * x as Fl,
            self.init[1] + self.factor_inv[1] * y as Fl,
            self.init[2] + self.factor_inv[2] * z as Fl,
        )
    }

    #[inline(always)]
    pub fn initialized(&self) -> bool {
        self.data.dim0() > 0 && self.data.dim1() > 0 && self.data.dim2() > 0
    }

    #[inline]
    pub fn evaluate(&self, location: Vec3, slope: Fl, c: Fl) -> Fl {
        self.evaluate_aux(location, slope, c, None)
    }

    #[inline]
    pub fn evaluate_with_deriv(&self, location: Vec3, slope: Fl, c: Fl, deriv: &mut Vec3) -> Fl {
        self.evaluate_aux(location, slope, c, Some(deriv))
    }

    #[inline(always)]
    fn interpolate_corners_exact(
        data: &[Fl],
        base: usize,
        sy: usize,
        sz: usize,
        x: Fl,
        y: Fl,
        z: Fl,
        v: Fl,
        with_deriv: bool,
    ) -> (Fl, Vec3) {
        debug_assert!(base + 1 + sy + sz < data.len());
        // SAFETY: caller guarantees `base + 1 + sy + sz < data.len()`.
        let at = |offset: usize| unsafe { *data.get_unchecked(base + offset) };
        let f000 = at(0);
        let f100 = at(1);
        let f010 = at(sy);
        let f110 = at(sy + 1);
        let f001 = at(sz);
        let f101 = at(sz + 1);
        let f011 = at(sz + sy);
        let f111 = at(sz + sy + 1);

        let (mx, my, mz) = (1.0 - x, 1.0 - y, 1.0 - z);

        if with_deriv {
            // The value and the three gradient components, computed two lanes at
            // a time: [f, z_g] and [x_g, y_g]. Each lane performs exactly the
            // scalar reference expression's operations in order (a missing
            // third factor is a multiplication by 1.0, which is exact).
            let v2 = F64x2::new;
            let corner =
                |value: Fl, a: F64x2, b: F64x2, c: F64x2| F64x2::splat(value).mul(a).mul(b).mul(c);
            let fz = corner(f000, F64x2::splat(mx), F64x2::splat(my), v2(mz, -1.0))
                .add(corner(
                    f100,
                    F64x2::splat(x),
                    F64x2::splat(my),
                    v2(mz, -1.0),
                ))
                .add(corner(
                    f010,
                    F64x2::splat(mx),
                    F64x2::splat(y),
                    v2(mz, -1.0),
                ))
                .add(corner(f110, F64x2::splat(x), F64x2::splat(y), v2(mz, -1.0)))
                .add(corner(f001, F64x2::splat(mx), F64x2::splat(my), v2(z, 1.0)))
                .add(corner(f101, F64x2::splat(x), F64x2::splat(my), v2(z, 1.0)))
                .add(corner(f011, F64x2::splat(mx), F64x2::splat(y), v2(z, 1.0)))
                .add(corner(f111, F64x2::splat(x), F64x2::splat(y), v2(z, 1.0)));
            let edge = |value: Fl, a: F64x2, b: F64x2| F64x2::splat(value).mul(a).mul(b);
            let xy = edge(f000, v2(-my, mx), v2(mz, -mz))
                .add(edge(f100, v2(my, x), v2(mz, -mz)))
                .add(edge(f010, v2(-y, mx), v2(mz, mz)))
                .add(edge(f110, v2(y, x), v2(mz, mz)))
                .add(edge(f001, v2(-my, mx), v2(z, -z)))
                .add(edge(f101, v2(my, x), v2(z, -z)))
                .add(edge(f011, v2(-y, mx), v2(z, z)))
                .add(edge(f111, v2(y, x), v2(z, z)));
            let mut f = fz.lo();
            let mut gradient = Vec3::new(xy.lo(), xy.hi(), fz.hi());
            curl_with_derivative(&mut f, &mut gradient, v);
            (f, gradient)
        } else {
            let mut f = f000 * mx * my * mz
                + f100 * x * my * mz
                + f010 * mx * y * mz
                + f110 * x * y * mz
                + f001 * mx * my * z
                + f101 * x * my * z
                + f011 * mx * y * z
                + f111 * x * y * z;
            curl(&mut f, v);
            (f, Vec3::new(0.0, 0.0, 0.0))
        }
    }

    #[inline]
    fn evaluate_aux(&self, location: Vec3, slope: Fl, v: Fl, deriv: Option<&mut Vec3>) -> Fl {
        let mut s = elementwise_product(location - self.init, self.factor);
        let dims = [self.data.dim0(), self.data.dim1(), self.data.dim2()];
        let (sy, sz) = (dims[0], dims[0] * dims[1]);
        let data = self.data.as_slice();

        // Fast path: strictly inside the grid box (>99% of search evaluations).
        // Skips miss/region/penalty bookkeeping and fl_to_sz clamping.
        if s[0] >= 0.0
            && s[0] < self.dim_fl_minus_1[0]
            && s[1] >= 0.0
            && s[1] < self.dim_fl_minus_1[1]
            && s[2] >= 0.0
            && s[2] < self.dim_fl_minus_1[2]
        {
            let a0 = s[0] as usize;
            let a1 = s[1] as usize;
            let a2 = s[2] as usize;
            debug_assert!(a0 + 1 < dims[0] && a1 + 1 < dims[1] && a2 + 1 < dims[2]);
            let x = s[0] - a0 as Fl;
            let y = s[1] - a1 as Fl;
            let z = s[2] - a2 as Fl;
            let base = a0 + sy * (a1 + dims[1] * a2);
            debug_assert!(base + 1 + sy + sz < data.len());

            if let Some(deriv) = deriv {
                let (f, gradient) =
                    Self::interpolate_corners_exact(data, base, sy, sz, x, y, z, v, true);
                deriv[0] = self.factor[0] * gradient[0] + 0.0;
                deriv[1] = self.factor[1] * gradient[1] + 0.0;
                deriv[2] = self.factor[2] * gradient[2] + 0.0;
                f + 0.0
            } else {
                let (f, _) = Self::interpolate_corners_exact(data, base, sy, sz, x, y, z, v, false);
                f + 0.0
            }
        } else {
            let mut miss = Vec3::new(0.0, 0.0, 0.0);
            let mut region = [0_i32; 3];
            let mut a = [0_usize; 3];

            for i in 0..3 {
                if s[i] < 0.0 {
                    miss[i] = -s[i];
                    region[i] = -1;
                    a[i] = 0;
                    s[i] = 0.0;
                } else if s[i] >= self.dim_fl_minus_1[i] {
                    miss[i] = s[i] - self.dim_fl_minus_1[i];
                    region[i] = 1;
                    debug_assert!(dims[i] >= 2);
                    a[i] = dims[i] - 2;
                    s[i] = 1.0;
                } else {
                    region[i] = 0;
                    a[i] = fl_to_sz(s[i], usize::MAX);
                    s[i] -= a[i] as Fl;
                }
                debug_assert!(s[i] >= 0.0);
                debug_assert!(s[i] <= 1.0);
                debug_assert!(a[i] + 1 < dims[i]);
            }

            let penalty = slope * miss.dot(self.factor_inv);
            debug_assert!(penalty > -EPSILON_FL);

            let base = a[0] + sy * (a[1] + dims[1] * a[2]);
            debug_assert!(base + 1 + sy + sz < data.len());

            if let Some(deriv) = deriv {
                let (f, gradient) =
                    Self::interpolate_corners_exact(data, base, sy, sz, s[0], s[1], s[2], v, true);
                for i in 0..3 {
                    let gradient_everywhere = if region[i] == 0 { gradient[i] } else { 0.0 };
                    deriv[i] = self.factor[i] * gradient_everywhere + slope * region[i] as Fl;
                }
                f + penalty
            } else {
                let (f, _) =
                    Self::interpolate_corners_exact(data, base, sy, sz, s[0], s[1], s[2], v, false);
                f + penalty
            }
        }
    }
}

/// Compact `f32` affinity grid for `--precision fast` search mode.
///
/// Halves voxel storage and memory bandwidth relative to `Grid` (`f64`) while
/// computing trilinear interpolation via factored 1D FMA lerps (~15 FMAs vs
/// ~48 scalar multiplies). Coordinate-to-voxel mapping and boundary penalties
/// stay in `f64` so large `slope` penalties remain accurate outside the box.
#[derive(Debug, Clone, PartialEq)]
pub struct FastGrid {
    pub init: Vec3,
    pub range: Vec3,
    pub factor_inv: Vec3,
    factor: Vec3,
    dim_fl_minus_1: Vec3,
    dims: [usize; 3],
    sy: usize,
    sz: usize,
    data: Vec<f32>,
}

impl Default for FastGrid {
    fn default() -> Self {
        Self {
            init: Vec3::new(0.0, 0.0, 0.0),
            range: Vec3::new(1.0, 1.0, 1.0),
            factor: Vec3::new(1.0, 1.0, 1.0),
            dim_fl_minus_1: Vec3::new(-1.0, -1.0, -1.0),
            factor_inv: Vec3::new(1.0, 1.0, 1.0),
            dims: [0, 0, 0],
            sy: 0,
            sz: 0,
            data: Vec::new(),
        }
    }
}

impl FastGrid {
    pub fn from_grid(grid: &Grid) -> Self {
        let dims = [grid.data.dim0(), grid.data.dim1(), grid.data.dim2()];
        let data = grid.data.as_slice().iter().map(|&v| v as f32).collect();
        Self {
            init: grid.init,
            range: grid.range,
            factor_inv: grid.factor_inv,
            factor: grid.factor,
            dim_fl_minus_1: grid.dim_fl_minus_1,
            dims,
            sy: dims[0],
            sz: dims[0] * dims[1],
            data,
        }
    }

    #[inline(always)]
    pub fn initialized(&self) -> bool {
        self.dims[0] > 0 && self.dims[1] > 0 && self.dims[2] > 0
    }

    #[inline(always)]
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    #[inline]
    pub fn evaluate(&self, location: Vec3, slope: Fl, v: Fl) -> Fl {
        self.evaluate_aux(location, slope, v, None)
    }

    #[inline]
    pub fn evaluate_with_deriv(&self, location: Vec3, slope: Fl, v: Fl, deriv: &mut Vec3) -> Fl {
        self.evaluate_aux(location, slope, v, Some(deriv))
    }

    #[inline(always)]
    fn interpolate_factored_f32(
        data: &[f32],
        base: usize,
        sy: usize,
        sz: usize,
        x: f32,
        y: f32,
        z: f32,
        v: Fl,
        with_deriv: bool,
    ) -> (Fl, Vec3) {
        debug_assert!(base + 1 + sy + sz < data.len());
        // SAFETY: caller guarantees `base + 1 + sy + sz < data.len()`.
        let at = |offset: usize| unsafe { *data.get_unchecked(base + offset) };
        let f0 = F32x4::new(at(0), at(sy), at(sz), at(sz + sy));
        let f1 = F32x4::new(at(1), at(sy + 1), at(sz + 1), at(sz + sy + 1));

        // 4 X-direction differences and lerps in one SIMD step.
        let dx = f1.sub(f0);
        let c = F32x4::splat(x).fma(dx, f0);
        let [c00, c10, c01, c11] = c.to_array();

        let dy0 = c10 - c00;
        let dy1 = c11 - c01;
        let c0 = y.mul_add(dy0, c00);
        let c1 = y.mul_add(dy1, c01);
        let dz = c1 - c0;
        let mut f = z.mul_add(dz, c0) as Fl;

        if with_deriv {
            let [d00, d10, d01, d11] = dx.to_array();
            let dx0 = y.mul_add(d10 - d00, d00);
            let dx1 = y.mul_add(d11 - d01, d01);
            let x_g = z.mul_add(dx1 - dx0, dx0) as Fl;
            let y_g = z.mul_add(dy1 - dy0, dy0) as Fl;
            let z_g = dz as Fl;
            let mut gradient = Vec3::new(x_g, y_g, z_g);
            curl_with_derivative(&mut f, &mut gradient, v);
            (f, gradient)
        } else {
            curl(&mut f, v);
            (f, Vec3::new(0.0, 0.0, 0.0))
        }
    }

    #[inline]
    fn evaluate_aux(&self, location: Vec3, slope: Fl, v: Fl, deriv: Option<&mut Vec3>) -> Fl {
        let mut s = elementwise_product(location - self.init, self.factor);
        let (sy, sz) = (self.sy, self.sz);
        let data = &self.data;

        if s[0] >= 0.0
            && s[0] < self.dim_fl_minus_1[0]
            && s[1] >= 0.0
            && s[1] < self.dim_fl_minus_1[1]
            && s[2] >= 0.0
            && s[2] < self.dim_fl_minus_1[2]
        {
            let a0 = s[0] as usize;
            let a1 = s[1] as usize;
            let a2 = s[2] as usize;
            let x = (s[0] - a0 as Fl) as f32;
            let y = (s[1] - a1 as Fl) as f32;
            let z = (s[2] - a2 as Fl) as f32;
            let base = a0 + sy * (a1 + self.dims[1] * a2);
            debug_assert!(base + 1 + sy + sz < data.len());

            if let Some(deriv) = deriv {
                let (f, gradient) =
                    Self::interpolate_factored_f32(data, base, sy, sz, x, y, z, v, true);
                deriv[0] = self.factor[0] * gradient[0];
                deriv[1] = self.factor[1] * gradient[1];
                deriv[2] = self.factor[2] * gradient[2];
                f
            } else {
                let (f, _) = Self::interpolate_factored_f32(data, base, sy, sz, x, y, z, v, false);
                f
            }
        } else {
            let mut miss = Vec3::new(0.0, 0.0, 0.0);
            let mut region = [0_i32; 3];
            let mut a = [0_usize; 3];

            for i in 0..3 {
                if s[i] < 0.0 {
                    miss[i] = -s[i];
                    region[i] = -1;
                    a[i] = 0;
                    s[i] = 0.0;
                } else if s[i] >= self.dim_fl_minus_1[i] {
                    miss[i] = s[i] - self.dim_fl_minus_1[i];
                    region[i] = 1;
                    debug_assert!(self.dims[i] >= 2);
                    a[i] = self.dims[i] - 2;
                    s[i] = 1.0;
                } else {
                    region[i] = 0;
                    a[i] = fl_to_sz(s[i], usize::MAX);
                    s[i] -= a[i] as Fl;
                }
            }

            let penalty = slope * miss.dot(self.factor_inv);
            let base = a[0] + sy * (a[1] + self.dims[1] * a[2]);
            debug_assert!(base + 1 + sy + sz < data.len());

            if let Some(deriv) = deriv {
                let (f, gradient) = Self::interpolate_factored_f32(
                    data,
                    base,
                    sy,
                    sz,
                    s[0] as f32,
                    s[1] as f32,
                    s[2] as f32,
                    v,
                    true,
                );
                for i in 0..3 {
                    let gradient_everywhere = if region[i] == 0 { gradient[i] } else { 0.0 };
                    deriv[i] = self.factor[i] * gradient_everywhere + slope * region[i] as Fl;
                }
                f + penalty
            } else {
                let (f, _) = Self::interpolate_factored_f32(
                    data,
                    base,
                    sy,
                    sz,
                    s[0] as f32,
                    s[1] as f32,
                    s[2] as f32,
                    v,
                    false,
                );
                f + penalty
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{eq_fl, MAX_FL};
    use crate::grid_dim::GridDim;

    #[test]
    fn trilinear_interpolation_matches_corner_average() {
        let dims = [
            GridDim::new(0.0, 1.0, 1),
            GridDim::new(0.0, 1.0, 1),
            GridDim::new(0.0, 1.0, 1),
        ];
        let mut grid = Grid::new(&dims);
        *grid.data.get_mut(0, 0, 0) = 0.0;
        *grid.data.get_mut(1, 0, 0) = 1.0;
        *grid.data.get_mut(0, 1, 0) = 1.0;
        *grid.data.get_mut(1, 1, 0) = 2.0;
        *grid.data.get_mut(0, 0, 1) = 1.0;
        *grid.data.get_mut(1, 0, 1) = 2.0;
        *grid.data.get_mut(0, 1, 1) = 2.0;
        *grid.data.get_mut(1, 1, 1) = 3.0;
        assert!(eq_fl(
            grid.evaluate(Vec3::new(0.5, 0.5, 0.5), 0.0, MAX_FL),
            1.5
        ));
    }

    /// The original scalar implementation, kept as the bit-exact reference
    /// for the two-lane version in `evaluate_aux`.
    fn reference_eval(grid: &Grid, location: Vec3, slope: Fl, v: Fl, deriv: &mut Vec3) -> Fl {
        let mut s = elementwise_product(location - grid.init, grid.factor);
        let mut miss = Vec3::new(0.0, 0.0, 0.0);
        let mut region = [0_i32; 3];
        let mut a = [0_usize; 3];
        for i in 0..3 {
            if s[i] < 0.0 {
                miss[i] = -s[i];
                region[i] = -1;
                a[i] = 0;
                s[i] = 0.0;
            } else if s[i] >= grid.dim_fl_minus_1[i] {
                miss[i] = s[i] - grid.dim_fl_minus_1[i];
                region[i] = 1;
                a[i] = grid.data.dim(i) - 2;
                s[i] = 1.0;
            } else {
                a[i] = fl_to_sz(s[i], usize::MAX);
                s[i] -= a[i] as Fl;
            }
        }
        let penalty = slope * miss.dot(grid.factor_inv);
        let (x0, y0, z0) = (a[0], a[1], a[2]);
        let (x1, y1, z1) = (x0 + 1, y0 + 1, z0 + 1);
        let g = |x, y, z| *grid.data.get(x, y, z);
        let (f000, f100, f010, f110) = (g(x0, y0, z0), g(x1, y0, z0), g(x0, y1, z0), g(x1, y1, z0));
        let (f001, f101, f011, f111) = (g(x0, y0, z1), g(x1, y0, z1), g(x0, y1, z1), g(x1, y1, z1));
        let (x, y, z) = (s[0], s[1], s[2]);
        let (mx, my, mz) = (1.0 - x, 1.0 - y, 1.0 - z);
        let mut f = f000 * mx * my * mz
            + f100 * x * my * mz
            + f010 * mx * y * mz
            + f110 * x * y * mz
            + f001 * mx * my * z
            + f101 * x * my * z
            + f011 * mx * y * z
            + f111 * x * y * z;
        let x_g = f000 * -my * mz
            + f100 * my * mz
            + f010 * -y * mz
            + f110 * y * mz
            + f001 * -my * z
            + f101 * my * z
            + f011 * -y * z
            + f111 * y * z;
        let y_g = f000 * mx * -mz
            + f100 * x * -mz
            + f010 * mx * mz
            + f110 * x * mz
            + f001 * mx * -z
            + f101 * x * -z
            + f011 * mx * z
            + f111 * x * z;
        let z_g = f000 * mx * my * -1.0
            + f100 * x * my * -1.0
            + f010 * mx * y * -1.0
            + f110 * x * y * -1.0
            + f001 * mx * my
            + f101 * x * my
            + f011 * mx * y
            + f111 * x * y;
        let mut gradient = Vec3::new(x_g, y_g, z_g);
        curl_with_derivative(&mut f, &mut gradient, v);
        for i in 0..3 {
            let gradient_everywhere = if region[i] == 0 { gradient[i] } else { 0.0 };
            deriv[i] = grid.factor[i] * gradient_everywhere + slope * region[i] as Fl;
        }
        f + penalty
    }

    #[test]
    fn vectorized_derivative_matches_scalar_reference_bitwise() {
        let dims = [
            GridDim::new(-3.0, 4.5, 20),
            GridDim::new(1.0, 7.0, 16),
            GridDim::new(-2.0, 2.5, 12),
        ];
        let mut grid = Grid::new(&dims);
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as Fl / (1u64 << 53) as Fl
        };
        for value in grid.data.as_mut_slice() {
            *value = next() * 6.0 - 4.0;
        }
        for _ in 0..20_000 {
            // Includes points outside the box on every side.
            let location = Vec3::new(next() * 10.0 - 4.5, next() * 9.0 - 0.5, next() * 7.0 - 3.25);
            for (slope, v) in [(1e6, 10.0), (100.0, 1000.0), (1e6, MAX_FL)] {
                let mut fast = Vec3::new(0.0, 0.0, 0.0);
                let mut reference = Vec3::new(0.0, 0.0, 0.0);
                let e = grid.evaluate_with_deriv(location, slope, v, &mut fast);
                let re = reference_eval(&grid, location, slope, v, &mut reference);
                assert_eq!(e.to_bits(), re.to_bits());
                for i in 0..3 {
                    assert_eq!(fast[i].to_bits(), reference[i].to_bits());
                }
            }
        }
    }

    #[test]
    fn fast_grid_agrees_closely_with_exact_grid() {
        let dims = [
            GridDim::new(-3.0, 4.5, 20),
            GridDim::new(1.0, 7.0, 16),
            GridDim::new(-2.0, 2.5, 12),
        ];
        let mut grid = Grid::new(&dims);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as Fl / (1u64 << 53) as Fl
        };
        for value in grid.data.as_mut_slice() {
            *value = next() * 6.0 - 4.0;
        }
        let fast_grid = FastGrid::from_grid(&grid);
        assert!(fast_grid.initialized());
        assert_eq!(fast_grid.dims(), [21, 17, 13]);

        for _ in 0..10_000 {
            let location = Vec3::new(next() * 10.0 - 4.5, next() * 9.0 - 0.5, next() * 7.0 - 3.25);
            for (slope, v) in [(1e6, 10.0), (100.0, 1000.0), (1e6, MAX_FL)] {
                let mut d_fast = Vec3::new(0.0, 0.0, 0.0);
                let mut d_exact = Vec3::new(0.0, 0.0, 0.0);
                let e_fast = fast_grid.evaluate_with_deriv(location, slope, v, &mut d_fast);
                let e_exact = grid.evaluate_with_deriv(location, slope, v, &mut d_exact);
                assert!(
                    (e_fast - e_exact).abs() < 1e-4,
                    "value diff too large: {e_fast} vs {e_exact}"
                );
                for i in 0..3 {
                    assert!(
                        (d_fast[i] - d_exact[i]).abs() < 1e-4,
                        "deriv[{i}] diff too large: {} vs {}",
                        d_fast[i],
                        d_exact[i]
                    );
                }

                let ev_fast = fast_grid.evaluate(location, slope, v);
                let ev_exact = grid.evaluate(location, slope, v);
                assert!(
                    (ev_fast - ev_exact).abs() < 1e-4,
                    "eval diff too large: {ev_fast} vs {ev_exact}"
                );
            }
        }
    }
}
