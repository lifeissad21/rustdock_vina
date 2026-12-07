use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::atom::Atom;
use crate::atom_constants::*;
use crate::cache::read_vina_map;
use crate::common::{elementwise_product, fl_to_sz, Fl, Vec3, EPSILON_FL, ZERO_VEC};
use crate::curl::{curl, curl_with_derivative};
use crate::grid::Grid;
use crate::grid_dim::{GridDim, GridDims};
use crate::simd::F64x2;
use crate::szv_grid::SzvGridModel;

pub const AD4_ELECTROSTATIC_MAP: usize = AD_TYPE_SIZE;
pub const AD4_DESOLVATION_MAP: usize = AD_TYPE_SIZE + 1;
pub const AD4_NUM_MAPS: usize = AD_TYPE_SIZE + 2;

pub fn convert_ad_to_string(t: usize) -> &'static str {
    match t {
        AD_TYPE_C => "C",
        AD_TYPE_A => "A",
        AD_TYPE_N => "N",
        AD_TYPE_O => "O",
        AD_TYPE_P => "P",
        AD_TYPE_S => "S",
        AD_TYPE_H => "H",
        AD_TYPE_F => "F",
        AD_TYPE_I => "I",
        AD_TYPE_NA => "NA",
        AD_TYPE_OA => "OA",
        AD_TYPE_SA => "SA",
        AD_TYPE_HD => "HD",
        AD_TYPE_MG => "Mg",
        AD_TYPE_MN => "Mn",
        AD_TYPE_ZN => "Zn",
        AD_TYPE_CA => "Ca",
        AD_TYPE_FE => "Fe",
        AD_TYPE_CL => "Cl",
        AD_TYPE_BR => "Br",
        AD_TYPE_SI => "Si",
        AD_TYPE_AT => "At",
        AD_TYPE_W => "W",
        AD4_ELECTROSTATIC_MAP => "e",
        AD4_DESOLVATION_MAP => "d",
        _ => panic!("unsupported AD4 map type {t}"),
    }
}

pub fn canonical_ad4_map_type(t: usize) -> Option<usize> {
    match t {
        AD_TYPE_G0 | AD_TYPE_G1 | AD_TYPE_G2 | AD_TYPE_G3 => None,
        AD_TYPE_CG0 | AD_TYPE_CG1 | AD_TYPE_CG2 | AD_TYPE_CG3 => Some(AD_TYPE_C),
        t if t < AD_TYPE_SIZE => Some(t),
        _ => None,
    }
}

pub trait Ad4CacheModel: SzvGridModel {
    fn num_movable_atoms(&self) -> usize;
    fn atoms(&self) -> &[Atom];
    fn coords(&self) -> &[Vec3];
    fn minus_forces_mut(&mut self) -> &mut [Vec3];
    fn is_atom_in_ligand(&self, atom_index: usize) -> bool;
}

#[derive(Debug, Clone, PartialEq)]
pub struct Ad4Cache {
    gd: GridDims,
    slope: Fl,
    grids: Vec<Grid>,
}

impl Default for Ad4Cache {
    fn default() -> Self {
        Self::new(1e6)
    }
}

impl Ad4Cache {
    pub fn new(slope: Fl) -> Self {
        Self {
            gd: [
                GridDim::disabled(),
                GridDim::disabled(),
                GridDim::disabled(),
            ],
            slope,
            grids: vec![Grid::default(); AD4_NUM_MAPS],
        }
    }

    pub fn with_dims(gd: GridDims, slope: Fl) -> Self {
        Self {
            gd,
            slope,
            grids: vec![Grid::default(); AD4_NUM_MAPS],
        }
    }

    pub fn gd(&self) -> GridDims {
        self.gd
    }

    pub fn corner1(&self) -> Vec3 {
        Vec3::new(self.gd[0].begin, self.gd[1].begin, self.gd[2].begin)
    }

    pub fn corner2(&self) -> Vec3 {
        Vec3::new(self.gd[0].end, self.gd[1].end, self.gd[2].end)
    }

    pub fn is_atom_type_grid_initialized(&self, t: usize) -> bool {
        self.grids[t].initialized()
    }

    pub fn eval<M: Ad4CacheModel>(&self, model: &M, v: Fl) -> Fl {
        let mut e = 0.0;
        for i in 0..model.num_movable_atoms() {
            if !model.is_atom_in_ligand(i) {
                continue;
            }
            e += self.eval_atom(&model.atoms()[i], model.coords()[i], v);
        }
        e
    }

    pub fn eval_intra<M: Ad4CacheModel>(&self, model: &mut M, v: Fl) -> Fl {
        let mut e = 0.0;
        for i in 0..model.num_movable_atoms() {
            if model.is_atom_in_ligand(i) {
                continue;
            }
            e += self.eval_atom(&model.atoms()[i], model.coords()[i], v);
        }
        e
    }

    pub fn eval_deriv<M: Ad4CacheModel>(&self, model: &mut M, v: Fl) -> Fl {
        let mut e = 0.0;
        let grid_e = &self.grids[AD4_ELECTROSTATIC_MAP];
        let grid_d = &self.grids[AD4_DESOLVATION_MAP];
        let shared_ed =
            grid_e.initialized() && grid_d.initialized() && grid_geometry_matches(grid_e, grid_d);
        let geom = if shared_ed {
            Some(SharedGridGeometry::from_grid(grid_e))
        } else {
            None
        };
        let data_e = grid_e.data.as_slice();
        let data_d = grid_d.data.as_slice();

        for i in 0..model.num_movable_atoms() {
            let (ad_type, charge) = {
                let atom = &model.atoms()[i];
                (atom.base.atom_type.ad, atom.base.charge)
            };
            let coords = model.coords()[i];
            let Some(t) = canonical_ad4_map_type(ad_type) else {
                model.minus_forces_mut()[i] = ZERO_VEC;
                continue;
            };

            let grid_t = &self.grids[t];
            if let Some(ref g) = geom {
                if grid_geometry_matches(grid_t, grid_e) {
                    let voxel = g.voxel(coords, self.slope);
                    let data_t = grid_t.data.as_slice();
                    let last = voxel.base + 1 + voxel.sy + voxel.sz;
                    assert!(last < data_t.len());
                    debug_assert!(last < data_e.len() && last < data_d.len());

                    let (e_t, d_t) = voxel.eval_with_deriv(data_t, self.slope, v);
                    let (e_e, d_e) = voxel.eval_with_deriv(data_e, self.slope, v);
                    let (e_d, d_d) = voxel.eval_with_deriv(data_d, self.slope, v);

                    let mut minus_force = ZERO_VEC;
                    e += e_t;
                    minus_force += d_t;

                    e += e_e * charge;
                    minus_force += charge * d_e;

                    let charge_abs = charge.abs();
                    e += e_d * charge_abs;
                    minus_force += charge_abs * d_d;

                    model.minus_forces_mut()[i] = minus_force;
                    continue;
                }
            }

            let mut minus_force = ZERO_VEC;

            let mut deriv = ZERO_VEC;
            e += grid_t.evaluate_with_deriv(coords, self.slope, v, &mut deriv);
            minus_force += deriv;

            e += grid_e.evaluate_with_deriv(coords, self.slope, v, &mut deriv) * charge;
            minus_force += charge * deriv;

            let charge_abs = charge.abs();
            e += grid_d.evaluate_with_deriv(coords, self.slope, v, &mut deriv) * charge_abs;
            minus_force += charge_abs * deriv;

            model.minus_forces_mut()[i] = minus_force;
        }
        e
    }

    pub fn is_in_grid<M: Ad4CacheModel>(&self, model: &M, margin: Fl) -> bool {
        for i in 0..model.num_movable_atoms() {
            if model.atoms()[i].base.atom_type.is_hydrogen() {
                continue;
            }
            let coords = model.coords()[i];
            for j in 0..3 {
                if self.gd[j].n_voxels > 0
                    && (coords[j] < self.gd[j].begin - margin
                        || coords[j] > self.gd[j].end + margin)
                {
                    return false;
                }
            }
        }
        true
    }

    pub fn are_atom_types_grid_initialized(&self, atom_types: &[usize]) -> bool {
        for t in atom_types {
            let Some(t) = canonical_ad4_map_type(*t) else {
                continue;
            };
            if !self.is_atom_type_grid_initialized(t) {
                return false;
            }
        }
        self.is_atom_type_grid_initialized(AD4_ELECTROSTATIC_MAP)
            && self.is_atom_type_grid_initialized(AD4_DESOLVATION_MAP)
    }

    pub fn read(&mut self, map_prefix: &str) -> Result<(), String> {
        let mut gds = Vec::new();
        let mut got_c = false;

        for atom_type in 0..AD_TYPE_SIZE {
            let Some(t) = canonical_ad4_map_type(atom_type) else {
                continue;
            };
            if t == AD_TYPE_C {
                if got_c {
                    continue;
                }
                got_c = true;
            }
            let filename = format!("{map_prefix}.{}.map", convert_ad_to_string(t));
            if Path::new(&filename).exists() {
                read_vina_map(&filename, &mut gds, &mut self.grids[t])?;
            }
        }

        read_vina_map(
            &format!("{map_prefix}.e.map"),
            &mut gds,
            &mut self.grids[AD4_ELECTROSTATIC_MAP],
        )?;
        read_vina_map(
            &format!("{map_prefix}.d.map"),
            &mut gds,
            &mut self.grids[AD4_DESOLVATION_MAP],
        )?;

        if gds.is_empty() {
            return Err(format!("No AD4 map files with prefix \"{map_prefix}\""));
        }
        self.gd = gds[0];
        Ok(())
    }

    pub fn write(
        &self,
        out_prefix: &str,
        atom_types: &[usize],
        gpf_filename: &str,
        fld_filename: &str,
        receptor_filename: &str,
    ) -> Result<(), String> {
        let mut got_c = false;
        for t in atom_types {
            let Some(t) = canonical_ad4_map_type(*t) else {
                continue;
            };
            if t == AD_TYPE_C {
                if got_c {
                    continue;
                }
                got_c = true;
            }
            self.write_one_map(t, out_prefix, gpf_filename, fld_filename, receptor_filename)?;
        }
        self.write_one_map(
            AD4_ELECTROSTATIC_MAP,
            out_prefix,
            gpf_filename,
            fld_filename,
            receptor_filename,
        )?;
        self.write_one_map(
            AD4_DESOLVATION_MAP,
            out_prefix,
            gpf_filename,
            fld_filename,
            receptor_filename,
        )?;
        Ok(())
    }

    fn eval_atom(&self, atom: &Atom, coords: Vec3, v: Fl) -> Fl {
        let Some(t) = canonical_ad4_map_type(atom.base.atom_type.ad) else {
            return 0.0;
        };
        let grid_t = &self.grids[t];
        let grid_e = &self.grids[AD4_ELECTROSTATIC_MAP];
        let grid_d = &self.grids[AD4_DESOLVATION_MAP];
        if grid_t.initialized()
            && grid_geometry_matches(grid_t, grid_e)
            && grid_geometry_matches(grid_t, grid_d)
        {
            let geom = SharedGridGeometry::from_grid(grid_t);
            let voxel = geom.voxel(coords, self.slope);
            let data_t = grid_t.data.as_slice();
            let data_e = grid_e.data.as_slice();
            let data_d = grid_d.data.as_slice();
            let last = voxel.base + 1 + voxel.sy + voxel.sz;
            assert!(last < data_t.len());
            debug_assert!(last < data_e.len() && last < data_d.len());
            voxel.eval(data_t, v)
                + voxel.eval(data_e, v) * atom.base.charge
                + voxel.eval(data_d, v) * atom.base.charge.abs()
        } else {
            grid_t.evaluate(coords, self.slope, v)
                + grid_e.evaluate(coords, self.slope, v) * atom.base.charge
                + grid_d.evaluate(coords, self.slope, v) * atom.base.charge.abs()
        }
    }

    fn write_one_map(
        &self,
        t: usize,
        out_prefix: &str,
        gpf_filename: &str,
        fld_filename: &str,
        receptor_filename: &str,
    ) -> Result<(), String> {
        if !self.grids[t].initialized() {
            return Ok(());
        }
        let grid = &self.grids[t];
        let size_x = if grid.data.dim0() % 2 == 0 {
            grid.data.dim0()
        } else {
            grid.data.dim0() - 1
        };
        let size_y = if grid.data.dim1() % 2 == 0 {
            grid.data.dim1()
        } else {
            grid.data.dim1() - 1
        };
        let size_z = if grid.data.dim2() % 2 == 0 {
            grid.data.dim2()
        } else {
            grid.data.dim2() - 1
        };
        let filename = format!("{out_prefix}.{}.map", convert_ad_to_string(t));
        let file = fs::File::create(&filename).map_err(|err| err.to_string())?;
        let mut out = BufWriter::new(file);
        writeln!(out, "GRID_PARAMETER_FILE {gpf_filename}").map_err(|err| err.to_string())?;
        writeln!(out, "GRID_DATA_FILE {fld_filename}").map_err(|err| err.to_string())?;
        writeln!(out, "MACROMOLECULE {receptor_filename}").map_err(|err| err.to_string())?;
        writeln!(out, "SPACING {}", grid.factor_inv[0]).map_err(|err| err.to_string())?;
        writeln!(out, "NELEMENTS {size_x} {size_y} {size_z}").map_err(|err| err.to_string())?;
        let cx = grid.init[0] + grid.range[0] * 0.5;
        let cy = grid.init[1] + grid.range[1] * 0.5;
        let cz = grid.init[2] + grid.range[2] * 0.5;
        writeln!(out, "CENTER {cx} {cy} {cz}").map_err(|err| err.to_string())?;
        for z in 0..grid.data.dim2() {
            for y in 0..grid.data.dim1() {
                for x in 0..grid.data.dim0() {
                    writeln!(out, "{:.4}", grid.data.get(x, y, z))
                        .map_err(|err| err.to_string())?;
                }
            }
        }
        out.flush().map_err(|err| err.to_string())?;
        Ok(())
    }
}

#[inline]
fn grid_geometry_matches(a: &Grid, b: &Grid) -> bool {
    a.init == b.init
        && a.range == b.range
        && a.factor_inv == b.factor_inv
        && a.data.dim0() == b.data.dim0()
        && a.data.dim1() == b.data.dim1()
        && a.data.dim2() == b.data.dim2()
}

struct SharedGridGeometry {
    init: Vec3,
    factor: Vec3,
    factor_inv: Vec3,
    dim_fl_minus_1: Vec3,
    dims: [usize; 3],
    sy: usize,
    sz: usize,
}

struct SharedGridVoxel {
    base: usize,
    sy: usize,
    sz: usize,
    x: Fl,
    y: Fl,
    z: Fl,
    mx: Fl,
    my: Fl,
    mz: Fl,
    region: [i32; 3],
    penalty: Fl,
    factor: Vec3,
}

impl SharedGridGeometry {
    #[inline]
    fn from_grid(grid: &Grid) -> Self {
        let dims = [grid.data.dim0(), grid.data.dim1(), grid.data.dim2()];
        let dim_fl_minus_1 = Vec3::new(
            (dims[0] - 1) as Fl,
            (dims[1] - 1) as Fl,
            (dims[2] - 1) as Fl,
        );
        let factor = Vec3::new(
            dim_fl_minus_1[0] / grid.range[0],
            dim_fl_minus_1[1] / grid.range[1],
            dim_fl_minus_1[2] / grid.range[2],
        );
        Self {
            init: grid.init,
            factor,
            factor_inv: grid.factor_inv,
            dim_fl_minus_1,
            dims,
            sy: dims[0],
            sz: dims[0] * dims[1],
        }
    }

    #[inline]
    fn voxel(&self, location: Vec3, slope: Fl) -> SharedGridVoxel {
        let mut s = elementwise_product(location - self.init, self.factor);
        let mut miss = ZERO_VEC;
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
                assert!(self.dims[i] >= 2);
                a[i] = self.dims[i] - 2;
                s[i] = 1.0;
            } else {
                region[i] = 0;
                a[i] = fl_to_sz(s[i], usize::MAX);
                s[i] -= a[i] as Fl;
            }
            debug_assert!(s[i] >= 0.0 && s[i] <= 1.0);
            debug_assert!(a[i] + 1 < self.dims[i]);
        }

        let penalty = slope * miss.dot(self.factor_inv);
        debug_assert!(penalty > -EPSILON_FL);
        let base = a[0] + self.sy * (a[1] + self.dims[1] * a[2]);
        let (x, y, z) = (s[0], s[1], s[2]);
        SharedGridVoxel {
            base,
            sy: self.sy,
            sz: self.sz,
            x,
            y,
            z,
            mx: 1.0 - x,
            my: 1.0 - y,
            mz: 1.0 - z,
            region,
            penalty,
            factor: self.factor,
        }
    }
}

impl SharedGridVoxel {
    /// Bit-exact trilinear evaluation matching `Grid::evaluate`.
    #[inline]
    fn eval(&self, data: &[Fl], v: Fl) -> Fl {
        let (base, sy, sz) = (self.base, self.sy, self.sz);
        debug_assert!(base + 1 + sy + sz < data.len());
        // SAFETY: caller asserted `base + 1 + sy + sz < data.len()`.
        let at = |offset: usize| unsafe { *data.get_unchecked(base + offset) };
        let f000 = at(0);
        let f100 = at(1);
        let f010 = at(sy);
        let f110 = at(sy + 1);
        let f001 = at(sz);
        let f101 = at(sz + 1);
        let f011 = at(sz + sy);
        let f111 = at(sz + sy + 1);

        let (x, y, z) = (self.x, self.y, self.z);
        let (mx, my, mz) = (self.mx, self.my, self.mz);
        let mut f = f000 * mx * my * mz
            + f100 * x * my * mz
            + f010 * mx * y * mz
            + f110 * x * y * mz
            + f001 * mx * my * z
            + f101 * x * my * z
            + f011 * mx * y * z
            + f111 * x * y * z;
        curl(&mut f, v);
        f + self.penalty
    }

    /// Bit-exact trilinear value and derivative matching `Grid::evaluate_with_deriv`.
    #[inline]
    fn eval_with_deriv(&self, data: &[Fl], slope: Fl, v: Fl) -> (Fl, Vec3) {
        let (base, sy, sz) = (self.base, self.sy, self.sz);
        debug_assert!(base + 1 + sy + sz < data.len());
        // SAFETY: caller asserted `base + 1 + sy + sz < data.len()`.
        let at = |offset: usize| unsafe { *data.get_unchecked(base + offset) };
        let f000 = at(0);
        let f100 = at(1);
        let f010 = at(sy);
        let f110 = at(sy + 1);
        let f001 = at(sz);
        let f101 = at(sz + 1);
        let f011 = at(sz + sy);
        let f111 = at(sz + sy + 1);

        let (x, y, z) = (self.x, self.y, self.z);
        let (mx, my, mz) = (self.mx, self.my, self.mz);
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
        let mut deriv = ZERO_VEC;
        for i in 0..3 {
            let gradient_everywhere = if self.region[i] == 0 {
                gradient[i]
            } else {
                0.0
            };
            deriv[i] = self.factor[i] * gradient_everywhere + slope * self.region[i] as Fl;
        }
        (f + self.penalty, deriv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom_type::AtomType;
    use crate::atom_type::AtomTyping;
    use crate::common::{eq_fl, eq_vec, MAX_FL};
    use crate::grid_dim::GridDim;

    struct FakeModel {
        atoms: Vec<Atom>,
        coords: Vec<Vec3>,
        minus_forces: Vec<Vec3>,
        in_ligand: Vec<bool>,
    }

    impl SzvGridModel for FakeModel {
        fn atom_typing_used(&self) -> AtomTyping {
            AtomTyping::Ad
        }

        fn grid_atoms(&self) -> &[Atom] {
            &self.atoms
        }
    }

    impl Ad4CacheModel for FakeModel {
        fn num_movable_atoms(&self) -> usize {
            self.atoms.len()
        }

        fn atoms(&self) -> &[Atom] {
            &self.atoms
        }

        fn coords(&self) -> &[Vec3] {
            &self.coords
        }

        fn minus_forces_mut(&mut self) -> &mut [Vec3] {
            &mut self.minus_forces
        }

        fn is_atom_in_ligand(&self, atom_index: usize) -> bool {
            self.in_ligand[atom_index]
        }
    }

    fn carbon(charge: Fl) -> Atom {
        let mut atom = Atom::default();
        atom.base.atom_type = AtomType {
            el: EL_TYPE_C,
            ad: AD_TYPE_C,
            xs: XS_TYPE_C_H,
            sy: 0,
        };
        atom.base.charge = charge;
        atom
    }

    fn filled_cache() -> Ad4Cache {
        let dims = [
            GridDim::new(0.0, 1.0, 1),
            GridDim::new(0.0, 1.0, 1),
            GridDim::new(0.0, 1.0, 1),
        ];
        let mut cache = Ad4Cache::with_dims(dims, 0.0);
        for (t, value) in [
            (AD_TYPE_C, 1.0),
            (AD4_ELECTROSTATIC_MAP, 2.0),
            (AD4_DESOLVATION_MAP, 3.0),
        ] {
            cache.grids[t].init(&dims);
            for x in 0..cache.grids[t].data.dim0() {
                for y in 0..cache.grids[t].data.dim1() {
                    for z in 0..cache.grids[t].data.dim2() {
                        *cache.grids[t].data.get_mut(x, y, z) = value;
                    }
                }
            }
        }
        cache
    }

    #[test]
    fn canonicalizes_ad4_types() {
        assert_eq!(canonical_ad4_map_type(AD_TYPE_CG0), Some(AD_TYPE_C));
        assert_eq!(canonical_ad4_map_type(AD_TYPE_G0), None);
        assert_eq!(convert_ad_to_string(AD_TYPE_HD), "HD");
        assert_eq!(convert_ad_to_string(AD4_ELECTROSTATIC_MAP), "e");
    }

    #[test]
    fn evaluates_ligand_maps_with_charge_terms() {
        let cache = filled_cache();
        let atom = carbon(-0.5);
        let model = FakeModel {
            atoms: vec![atom],
            coords: vec![Vec3::new(0.5, 0.5, 0.5)],
            minus_forces: vec![ZERO_VEC],
            in_ligand: vec![true],
        };
        assert!(eq_fl(cache.eval(&model, MAX_FL), 1.0 - 1.0 + 1.5));
        assert!(cache.is_in_grid(&model, 0.0001));
    }

    #[test]
    fn eval_intra_skips_ligand_atoms() {
        let cache = filled_cache();
        let atom = carbon(1.0);
        let mut model = FakeModel {
            atoms: vec![atom],
            coords: vec![Vec3::new(0.5, 0.5, 0.5)],
            minus_forces: vec![ZERO_VEC],
            in_ligand: vec![true],
        };
        assert!(eq_fl(cache.eval_intra(&mut model, MAX_FL), 0.0));
    }

    #[test]
    fn eval_deriv_combines_map_derivatives() {
        let dims = [
            GridDim::new(0.0, 1.0, 1),
            GridDim::new(0.0, 1.0, 1),
            GridDim::new(0.0, 1.0, 1),
        ];
        let mut cache = Ad4Cache::with_dims(dims, 0.0);
        for t in [AD_TYPE_C, AD4_ELECTROSTATIC_MAP, AD4_DESOLVATION_MAP] {
            cache.grids[t].init(&dims);
            *cache.grids[t].data.get_mut(0, 0, 0) = 0.0;
            *cache.grids[t].data.get_mut(1, 0, 0) = 1.0;
            *cache.grids[t].data.get_mut(0, 1, 0) = 0.0;
            *cache.grids[t].data.get_mut(1, 1, 0) = 1.0;
            *cache.grids[t].data.get_mut(0, 0, 1) = 0.0;
            *cache.grids[t].data.get_mut(1, 0, 1) = 1.0;
            *cache.grids[t].data.get_mut(0, 1, 1) = 0.0;
            *cache.grids[t].data.get_mut(1, 1, 1) = 1.0;
        }
        let atom = carbon(0.5);
        let mut model = FakeModel {
            atoms: vec![atom],
            coords: vec![Vec3::new(0.5, 0.5, 0.5)],
            minus_forces: vec![ZERO_VEC],
            in_ligand: vec![true],
        };
        let e = cache.eval_deriv(&mut model, MAX_FL);
        assert!(eq_fl(e, 1.0));
        assert!(eq_vec(model.minus_forces[0], Vec3::new(2.0, 0.0, 0.0)));
    }

    #[test]
    fn required_maps_include_electrostatic_and_desolvation() {
        let mut cache = filled_cache();
        assert!(cache.are_atom_types_grid_initialized(&[AD_TYPE_CG0]));
        cache.grids[AD4_DESOLVATION_MAP] = Grid::default();
        assert!(!cache.are_atom_types_grid_initialized(&[AD_TYPE_C]));
    }

    #[test]
    fn fused_eval_and_eval_deriv_match_individual_grids_bitwise() {
        let dims = [
            GridDim::new(-3.0, 4.5, 10),
            GridDim::new(1.0, 7.0, 8),
            GridDim::new(-2.0, 2.5, 6),
        ];
        let mut cache = Ad4Cache::with_dims(dims, 1e6);
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as Fl / (1u64 << 53) as Fl
        };
        for t in [
            AD_TYPE_C,
            AD_TYPE_OA,
            AD4_ELECTROSTATIC_MAP,
            AD4_DESOLVATION_MAP,
        ] {
            cache.grids[t].init(&dims);
            for value in cache.grids[t].data.as_mut_slice() {
                *value = next() * 6.0 - 3.0;
            }
        }

        let mut atoms = Vec::new();
        let mut coords = Vec::new();
        let mut in_ligand = Vec::new();
        let charges = [-0.65, 0.0, 0.35, -0.12, 1.25];
        for i in 0..500 {
            let mut atom = carbon(charges[i % charges.len()]);
            if i % 3 == 0 {
                atom.base.atom_type.ad = AD_TYPE_OA;
            } else if i % 11 == 0 {
                atom.base.atom_type.ad = AD_TYPE_G0;
            }
            atoms.push(atom);
            coords.push(Vec3::new(
                next() * 10.0 - 4.5,
                next() * 9.0 - 0.5,
                next() * 7.0 - 3.25,
            ));
            in_ligand.push(true);
        }

        for v in [10.0, 1000.0, MAX_FL] {
            let mut model = FakeModel {
                atoms: atoms.clone(),
                coords: coords.clone(),
                minus_forces: vec![ZERO_VEC; atoms.len()],
                in_ligand: in_ligand.clone(),
            };
            let fused_e = cache.eval_deriv(&mut model, v);
            let fused_eval = cache.eval(&model, v);

            let mut ref_e = 0.0;
            let mut ref_eval = 0.0;
            for i in 0..atoms.len() {
                let Some(t) = canonical_ad4_map_type(atoms[i].base.atom_type.ad) else {
                    assert_eq!(model.minus_forces[i], ZERO_VEC);
                    continue;
                };
                let c = coords[i];
                let q = atoms[i].base.charge;
                let mut mf = ZERO_VEC;
                let mut d = ZERO_VEC;
                ref_e += cache.grids[t].evaluate_with_deriv(c, cache.slope, v, &mut d);
                mf += d;
                ref_e += cache.grids[AD4_ELECTROSTATIC_MAP].evaluate_with_deriv(
                    c,
                    cache.slope,
                    v,
                    &mut d,
                ) * q;
                mf += q * d;
                ref_e +=
                    cache.grids[AD4_DESOLVATION_MAP].evaluate_with_deriv(c, cache.slope, v, &mut d)
                        * q.abs();
                mf += q.abs() * d;
                for k in 0..3 {
                    assert_eq!(model.minus_forces[i][k].to_bits(), mf[k].to_bits());
                }

                ref_eval += cache.grids[t].evaluate(c, cache.slope, v)
                    + cache.grids[AD4_ELECTROSTATIC_MAP].evaluate(c, cache.slope, v) * q
                    + cache.grids[AD4_DESOLVATION_MAP].evaluate(c, cache.slope, v) * q.abs();
            }
            assert_eq!(fused_e.to_bits(), ref_e.to_bits());
            assert_eq!(fused_eval.to_bits(), ref_eval.to_bits());
        }
    }
}
