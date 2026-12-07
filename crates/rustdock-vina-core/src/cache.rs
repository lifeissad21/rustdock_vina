use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::array3d::Array3d;
use crate::atom::Atom;
use crate::atom_constants::*;
use crate::atom_type::{num_atom_types, AtomTyping};
use crate::common::{vec_distance_sqr, Fl, Vec3};
use crate::grid::Grid;
use crate::grid_dim::{GridDim, GridDims};
use crate::precalculate::Precalculate;
use crate::szv_grid::{szv_grid_dims, SzvAtom, SzvGrid, SzvGridModel};
use crate::triangular_matrix_index::triangular_matrix_index_permissive;

pub fn convert_xs_to_string(t: usize) -> &'static str {
    match t {
        XS_TYPE_C_H => "C_H",
        XS_TYPE_C_P => "C_P",
        XS_TYPE_N_P => "N_P",
        XS_TYPE_N_D => "N_D",
        XS_TYPE_N_A => "N_A",
        XS_TYPE_N_DA => "N_DA",
        XS_TYPE_O_P => "O_P",
        XS_TYPE_O_D => "O_D",
        XS_TYPE_O_A => "O_A",
        XS_TYPE_O_DA => "O_DA",
        XS_TYPE_S_P => "S_P",
        XS_TYPE_P_P => "P_P",
        XS_TYPE_F_H => "F_H",
        XS_TYPE_CL_H => "Cl_H",
        XS_TYPE_BR_H => "Br_H",
        XS_TYPE_I_H => "I_H",
        XS_TYPE_SI => "Si",
        XS_TYPE_AT => "At",
        XS_TYPE_MET_D => "Met_D",
        XS_TYPE_W => "W",
        _ => panic!("unsupported XS map type {t}"),
    }
}

pub fn canonical_xs_map_type(t: usize) -> Option<usize> {
    match t {
        XS_TYPE_G0 | XS_TYPE_G1 | XS_TYPE_G2 | XS_TYPE_G3 => None,
        XS_TYPE_C_H_CG0 | XS_TYPE_C_H_CG1 | XS_TYPE_C_H_CG2 | XS_TYPE_C_H_CG3 => Some(XS_TYPE_C_H),
        XS_TYPE_C_P_CG0 | XS_TYPE_C_P_CG1 | XS_TYPE_C_P_CG2 | XS_TYPE_C_P_CG3 => Some(XS_TYPE_C_P),
        t if t < XS_TYPE_SIZE => Some(t),
        _ => None,
    }
}

pub trait CacheModel: SzvGridModel {
    fn num_movable_atoms(&self) -> usize;
    fn atoms(&self) -> &[Atom];
    fn coords(&self) -> &[Vec3];
    fn minus_forces_mut(&mut self) -> &mut [Vec3];
    fn is_atom_in_ligand(&self, atom_index: usize) -> bool;
}

#[derive(Debug, Clone, PartialEq)]
pub struct Cache {
    gd: GridDims,
    slope: Fl,
    grids: Vec<Grid>,
}

impl Default for Cache {
    fn default() -> Self {
        Self::new(1e6)
    }
}

impl Cache {
    pub fn new(slope: Fl) -> Self {
        Self {
            gd: [
                GridDim::disabled(),
                GridDim::disabled(),
                GridDim::disabled(),
            ],
            slope,
            grids: vec![Grid::default(); XS_TYPE_SIZE],
        }
    }

    pub fn with_dims(gd: GridDims, slope: Fl) -> Self {
        Self {
            gd,
            slope,
            grids: vec![Grid::default(); XS_TYPE_SIZE],
        }
    }

    pub fn grid_for_type(&self, atom_type: usize) -> Option<&Grid> {
        self.grids.get(atom_type).filter(|g| g.initialized())
    }
    pub fn gd(&self) -> GridDims {
        self.gd
    }

    #[inline(always)]
    pub fn slope(&self) -> Fl {
        self.slope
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

    pub fn eval<M: CacheModel>(&self, model: &M, v: Fl) -> Fl {
        let mut e = 0.0;
        let nat = num_atom_types(AtomTyping::Xs);
        for i in 0..model.num_movable_atoms() {
            let atom = &model.atoms()[i];
            let Some(t) = canonical_xs_map_type(atom.base.atom_type.xs) else {
                continue;
            };
            if t >= nat {
                continue;
            }
            e += self.grids[t].evaluate(model.coords()[i], self.slope, v);
        }
        e
    }

    pub fn eval_intra<M: CacheModel>(&self, model: &mut M, v: Fl) -> Fl {
        let mut e = 0.0;
        let nat = num_atom_types(AtomTyping::Xs);
        for i in 0..model.num_movable_atoms() {
            if model.is_atom_in_ligand(i) {
                continue;
            }
            let atom = &model.atoms()[i];
            let Some(t) = canonical_xs_map_type(atom.base.atom_type.xs) else {
                continue;
            };
            if t >= nat {
                continue;
            }
            e += self.grids[t].evaluate(model.coords()[i], self.slope, v);
        }
        e
    }

    pub fn eval_deriv<M: CacheModel>(&self, model: &mut M, v: Fl) -> Fl {
        let mut e = 0.0;
        let nat = num_atom_types(AtomTyping::Xs);
        for i in 0..model.num_movable_atoms() {
            let atom = &model.atoms()[i];
            let Some(t) = canonical_xs_map_type(atom.base.atom_type.xs) else {
                model.minus_forces_mut()[i] = Vec3::new(0.0, 0.0, 0.0);
                continue;
            };
            if t >= nat {
                model.minus_forces_mut()[i] = Vec3::new(0.0, 0.0, 0.0);
                continue;
            }
            let mut deriv = Vec3::new(0.0, 0.0, 0.0);
            e += self.grids[t].evaluate_with_deriv(model.coords()[i], self.slope, v, &mut deriv);
            model.minus_forces_mut()[i] = deriv;
        }
        e
    }

    pub fn is_in_grid<M: CacheModel>(&self, model: &M, margin: Fl) -> bool {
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
        let nat = num_atom_types(AtomTyping::Xs);
        for t in atom_types {
            let Some(t) = canonical_xs_map_type(*t) else {
                continue;
            };
            if t >= nat {
                continue;
            }
            if !self.is_atom_type_grid_initialized(t) {
                return false;
            }
        }
        true
    }

    pub fn read(&mut self, map_prefix: &str) -> Result<(), String> {
        let mut gds = Vec::new();
        let mut found_at_least_one_map = false;
        let mut got_c_h = false;
        let mut got_c_p = false;

        for atom_type in 0..XS_TYPE_SIZE {
            let mut t = atom_type;
            match t {
                XS_TYPE_G0 | XS_TYPE_G1 | XS_TYPE_G2 | XS_TYPE_G3 => continue,
                XS_TYPE_C_H_CG0 | XS_TYPE_C_H_CG1 | XS_TYPE_C_H_CG2 | XS_TYPE_C_H_CG3 => {
                    if got_c_h {
                        continue;
                    }
                    t = XS_TYPE_C_H;
                    got_c_h = true;
                }
                XS_TYPE_C_P_CG0 | XS_TYPE_C_P_CG1 | XS_TYPE_C_P_CG2 | XS_TYPE_C_P_CG3 => {
                    if got_c_p {
                        continue;
                    }
                    t = XS_TYPE_C_P;
                    got_c_p = true;
                }
                _ => {}
            }
            let filename = format!("{map_prefix}.{}.map", convert_xs_to_string(t));
            if Path::new(&filename).exists() {
                read_vina_map(&filename, &mut gds, &mut self.grids[t])?;
                found_at_least_one_map = true;
            }
        }
        if !found_at_least_one_map {
            return Err(format!("No *.map files with prefix \"{map_prefix}\""));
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
        let mut got_c_h = false;
        let mut got_c_p = false;
        for t in atom_types {
            let Some(t) = canonical_xs_map_type(*t) else {
                continue;
            };
            if t == XS_TYPE_C_H {
                if got_c_h {
                    continue;
                }
                got_c_h = true;
            }
            if t == XS_TYPE_C_P {
                if got_c_p {
                    continue;
                }
                got_c_p = true;
            }
            if !self.grids[t].initialized() {
                continue;
            }
            let grid = &self.grids[t];
            let nx = grid.data.dim0() - 1;
            let ny = grid.data.dim1() - 1;
            let nz = grid.data.dim2() - 1;
            if nx % 2 == 1 || ny % 2 == 1 || nz % 2 == 1 {
                return Err("Can't write maps. Number of voxels (NELEMENTS) is odd. Use --force_even_voxels.".to_string());
            }
            let filename = format!("{out_prefix}.{}.map", convert_xs_to_string(t));
            let file = fs::File::create(&filename).map_err(|err| err.to_string())?;
            let mut out = BufWriter::new(file);
            writeln!(out, "GRID_PARAMETER_FILE {gpf_filename}").map_err(|err| err.to_string())?;
            writeln!(out, "GRID_DATA_FILE {fld_filename}").map_err(|err| err.to_string())?;
            writeln!(out, "MACROMOLECULE {receptor_filename}").map_err(|err| err.to_string())?;
            writeln!(out, "SPACING {}", grid.factor_inv[0]).map_err(|err| err.to_string())?;
            writeln!(out, "NELEMENTS {nx} {ny} {nz}").map_err(|err| err.to_string())?;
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
        }
        Ok(())
    }

    pub fn populate<M: CacheModel + Sync>(
        &mut self,
        model: &M,
        precalculate: &Precalculate,
        atom_types_needed: &[usize],
    ) {
        self.populate_with_threads(model, precalculate, atom_types_needed, 1);
    }

    /// `populate` using up to `threads` worker threads; results do not depend on it.
    pub fn populate_with_threads<M: CacheModel + Sync>(
        &mut self,
        model: &M,
        precalculate: &Precalculate,
        atom_types_needed: &[usize],
        threads: usize,
    ) {
        let _ = self.populate_with_threads_returning_szv(
            model,
            precalculate,
            atom_types_needed,
            threads,
        );
    }

    /// Like `populate_with_threads`, returning the constructed `SzvGrid` when any
    /// maps were populated so callers (e.g., `NonCache`) can reuse it without rebuilding.
    pub fn populate_with_threads_returning_szv<M: CacheModel + Sync>(
        &mut self,
        model: &M,
        precalculate: &Precalculate,
        atom_types_needed: &[usize],
        threads: usize,
    ) -> Option<SzvGrid> {
        let mut needed = Vec::new();
        let mut got_c_h = false;
        let mut got_c_p = false;
        for t in atom_types_needed {
            let Some(t) = canonical_xs_map_type(*t) else {
                continue;
            };
            if t == XS_TYPE_C_H {
                if got_c_h {
                    continue;
                }
                got_c_h = true;
            }
            if t == XS_TYPE_C_P {
                if got_c_p {
                    continue;
                }
                got_c_p = true;
            }
            if !self.grids[t].initialized() {
                needed.push(t);
                self.grids[t].init(&self.gd);
            }
        }
        if needed.is_empty() {
            return None;
        }

        let nat = num_atom_types(AtomTyping::Xs);
        let reduced = szv_grid_dims(&self.gd);
        let ig = SzvGrid::new(model, &reduced, precalculate.cutoff_sqr());
        let dimensions = (
            self.grids[needed[0]].data.dim0(),
            self.grids[needed[0]].data.dim1(),
            self.grids[needed[0]].data.dim2(),
        );

        let n_needed = needed.len();
        let smooth = precalculate.smooth_tables();
        let factor = precalculate.factor();
        let cutoff_sqr = precalculate.cutoff_sqr();
        let n_cutoff = precalculate.n_cutoff();

        // Precompute `pair_offsets[t1 * n_needed + j]` once outside the voxel loop.
        let mut pair_offsets = vec![u32::MAX; nat * n_needed];
        for t1 in 0..nat {
            for (j, &t2) in needed.iter().enumerate() {
                let pair_idx = triangular_matrix_index_permissive(nat, t1, t2);
                let off = precalculate.table_offset_raw(pair_idx);
                if off != u32::MAX {
                    assert!(off as usize + n_cutoff <= smooth.len());
                }
                pair_offsets[t1 * n_needed + j] = off;
            }
        }

        // Each grid point is independent, so z-planes are filled in parallel via
        // lock-free atomic work distribution. Every point keeps the exact
        // receptor-atom summation order, so maps are bit-identical for any thread count.
        let plane = dimensions.0 * dimensions.1;
        let mut storage: Vec<Array3d<Fl>> = needed
            .iter()
            .map(|t| std::mem::take(&mut self.grids[*t].data))
            .collect();
        for s in &storage {
            assert_eq!(s.as_slice().len(), dimensions.2 * plane);
        }

        {
            #[derive(Clone, Copy)]
            struct SyncMutPtr(*mut Fl);
            // SAFETY: Each z-plane index `z` in `0..dimensions.2` is claimed by at most one
            // worker via `AtomicUsize::fetch_add`, so threads write to disjoint `[z * plane .. (z + 1) * plane)` regions.
            unsafe impl Sync for SyncMutPtr {}

            let geometry = &self.grids[needed[0]];
            let x_args: Vec<Fl> = (0..dimensions.0)
                .map(|x| geometry.init[0] + geometry.factor_inv[0] * x as Fl)
                .collect();
            let y_args: Vec<Fl> = (0..dimensions.1)
                .map(|y| geometry.init[1] + geometry.factor_inv[1] * y as Fl)
                .collect();
            let z_args: Vec<Fl> = (0..dimensions.2)
                .map(|z| geometry.init[2] + geometry.factor_inv[2] * z as Fl)
                .collect();

            let cx_for_x: Vec<usize> = x_args.iter().map(|&c| ig.axis_cell_index(0, c)).collect();
            let cy_for_y: Vec<usize> = y_args.iter().map(|&c| ig.axis_cell_index(1, c)).collect();
            let cz_for_z: Vec<usize> = z_args.iter().map(|&c| ig.axis_cell_index(2, c)).collect();
            let [ig_dim0, ig_dim1, _] = ig.dims();

            let base_ptrs: Vec<SyncMutPtr> = storage
                .iter_mut()
                .map(|data| SyncMutPtr(data.as_mut_slice().as_mut_ptr()))
                .collect();
            let next_z = AtomicUsize::new(0);

            let fill = || {
                let mut affinities = vec![0.0; n_needed];
                loop {
                    let z = next_z.fetch_add(1, Ordering::Relaxed);
                    if z >= dimensions.2 {
                        break;
                    }
                    let cz = cz_for_z[z];
                    let z_coord = z_args[z];
                    let plane_offset = z * plane;
                    for y in 0..dimensions.1 {
                        let cy = cy_for_y[y];
                        let y_coord = y_args[y];
                        let cell_yz = ig_dim0 * (cy + ig_dim1 * cz);
                        let mut cached_cx = usize::MAX;
                        let mut cell_atoms: &[SzvAtom] = &[];
                        let row_offset = plane_offset + dimensions.0 * y;
                        for x in 0..dimensions.0 {
                            let cx = cx_for_x[x];
                            if cx != cached_cx {
                                cached_cx = cx;
                                cell_atoms = ig.cell_atoms(cx + cell_yz);
                            }
                            affinities.fill(0.0);
                            let probe_coords = Vec3::new(x_args[x], y_coord, z_coord);
                            for atom in cell_atoms {
                                let t1 = atom.xs as usize;
                                if t1 >= nat {
                                    continue;
                                }
                                let r2 = vec_distance_sqr(atom.coords, probe_coords);
                                if r2 <= cutoff_sqr {
                                    let k = (factor * r2) as usize;
                                    let row = &pair_offsets[t1 * n_needed..(t1 + 1) * n_needed];
                                    for j in 0..n_needed {
                                        let idx = row[j] as usize + k;
                                        affinities[j] += (smooth[idx + 1].0 + smooth[idx].0) * 0.5;
                                    }
                                }
                            }
                            let offset = row_offset + x;
                            for (j, ptr) in base_ptrs.iter().enumerate() {
                                // SAFETY: `z` is unique to this worker and `dimensions.0 * y + x < plane`.
                                unsafe { *ptr.0.add(offset) = affinities[j] };
                            }
                        }
                    }
                }
            };
            let threads = threads.clamp(1, dimensions.2.max(1));
            if threads == 1 {
                fill();
            } else {
                std::thread::scope(|scope| {
                    for _ in 0..threads {
                        scope.spawn(&fill);
                    }
                });
            }
        }
        for (t, data) in needed.iter().zip(storage) {
            self.grids[*t].data = data;
        }
        Some(ig)
    }
}

pub fn vina_split_fields(value: &str) -> Vec<&str> {
    value.split(' ').collect()
}

pub fn read_vina_map(
    filename: &str,
    gds: &mut Vec<GridDims>,
    grid: &mut Grid,
) -> Result<(), String> {
    let file = fs::File::open(filename).map_err(|err| format!("{filename}: {err}"))?;
    let mut reader = BufReader::new(file);
    let mut header = [
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
    ];
    for slot in &mut header {
        let n_read = reader
            .read_line(slot)
            .map_err(|err| format!("{filename}: {err}"))?;
        if n_read == 0 {
            return Err(format!("{filename}: incomplete map header"));
        }
    }
    let fields = |index: usize, label: &str, count: usize| -> Result<Vec<&str>, String> {
        let f: Vec<_> = header[index].split_whitespace().collect();
        if f.len() != count || f[0] != label {
            return Err(format!("{filename}: invalid {label} header"));
        }
        Ok(f)
    };
    let spacing = fields(3, "SPACING", 2)?[1]
        .parse::<Fl>()
        .map_err(|e| e.to_string())?;
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err("Map spacing must be finite and positive".into());
    }
    let counts = fields(4, "NELEMENTS", 4)?;
    let centers = fields(5, "CENTER", 4)?;
    let mut gd = [GridDim::disabled(); 3];
    let mut points = 1usize;
    for i in 0..3 {
        let n = counts[i + 1].parse::<usize>().map_err(|e| e.to_string())?;
        if n == 0 || n % 2 != 0 {
            return Err("Map NELEMENTS must be positive and even".into());
        }
        let center = centers[i + 1].parse::<Fl>().map_err(|e| e.to_string())?;
        let halfspan = n as Fl * spacing / 2.0;
        if !center.is_finite() || !halfspan.is_finite() {
            return Err("Nonfinite map dimensions".into());
        }
        gd[i] = GridDim::new(center - halfspan, center + halfspan, n);
        points = points
            .checked_mul(n.checked_add(1).ok_or("Map size overflow")?)
            .ok_or("Map size overflow")?;
    }
    if gds.first().is_some_and(|previous| *previous != gd) {
        return Err(format!("{filename}: inconsistent map dimensions"));
    }
    let mut parsed = Grid::default();
    parsed.init(&gd);
    let data = parsed.data.as_mut_slice();
    assert_eq!(data.len(), points);

    let mut line = String::with_capacity(32);
    let mut count = 0usize;
    loop {
        line.clear();
        let n_read = reader
            .read_line(&mut line)
            .map_err(|err| format!("{filename}: {err}"))?;
        if n_read == 0 {
            break;
        }
        if count < points {
            let value = line
                .trim()
                .parse::<Fl>()
                .map_err(|e| format!("{filename}: {e}"))?;
            if !value.is_finite() {
                return Err(format!("{filename}: nonfinite map value"));
            }
            data[count] = value;
        }
        count += 1;
    }
    if count != points {
        return Err(format!(
            "{filename}: expected {points} grid values, found {count}"
        ));
    }
    gds.push(gd);
    *grid = parsed;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom_constants::{AD_TYPE_C, EL_TYPE_C};
    use crate::atom_type::AtomType;

    struct FakeModel {
        atoms: Vec<Atom>,
        coords: Vec<Vec3>,
        minus_forces: Vec<Vec3>,
    }

    impl SzvGridModel for FakeModel {
        fn atom_typing_used(&self) -> AtomTyping {
            AtomTyping::Xs
        }

        fn grid_atoms(&self) -> &[Atom] {
            &self.atoms
        }
    }

    impl CacheModel for FakeModel {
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

        fn is_atom_in_ligand(&self, _atom_index: usize) -> bool {
            false
        }
    }

    #[test]
    fn canonicalizes_macrocycle_types() {
        assert_eq!(canonical_xs_map_type(XS_TYPE_C_H_CG0), Some(XS_TYPE_C_H));
        assert_eq!(canonical_xs_map_type(XS_TYPE_G0), None);
        assert_eq!(convert_xs_to_string(XS_TYPE_C_H), "C_H");
    }

    #[test]
    fn populated_maps_match_direct_pair_sums_at_every_point() {
        use crate::common::{vec_distance_sqr, MAX_FL};
        use crate::scoring_function::{ScoringFunction, ScoringFunctionChoice};

        let dims = [
            GridDim::new(-2.5, 1.5, 4),
            GridDim::new(1.0, 4.0, 3),
            GridDim::new(-1.0, 1.0, 2),
        ];
        let atoms = [
            (XS_TYPE_C_H, Vec3::new(0.2, 2.2, 0.1)),
            (XS_TYPE_O_A, Vec3::new(-1.1, 1.3, -0.7)),
            (XS_TYPE_C_H, Vec3::new(8.0, 3.0, 0.0)),
        ]
        .into_iter()
        .map(|(xs, coords)| {
            let mut atom = Atom::default();
            atom.base.atom_type.xs = xs;
            atom.coords = coords;
            atom
        })
        .collect();
        let model = FakeModel {
            atoms,
            coords: vec![],
            minus_forces: vec![],
        };
        let scoring = ScoringFunction::new(
            ScoringFunctionChoice::Vina,
            vec![
                -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 50.0, 0.05846,
            ],
        );
        let p = Precalculate::new(&scoring, MAX_FL, 4.0);
        let mut cache = Cache::with_dims(dims, 0.0);
        let types = [XS_TYPE_C_H, XS_TYPE_O_A];
        cache.populate(&model, &p, &types);
        for t in types {
            let grid = cache.grid_for_type(t).unwrap();
            for z in 0..grid.data.dim2() {
                for y in 0..grid.data.dim1() {
                    for x in 0..grid.data.dim0() {
                        let coords = grid.index_to_argument(x, y, z);
                        let mut expected = 0.0;
                        for atom in &model.atoms {
                            let r2 = vec_distance_sqr(atom.coords, coords);
                            if r2 <= p.cutoff_sqr() {
                                expected +=
                                    p.eval_fast(p.index_permissive(atom.base.atom_type.xs, t), r2);
                            }
                        }
                        assert_eq!(
                            *grid.data.get(x, y, z),
                            expected,
                            "type {t}, point ({x}, {y}, {z})"
                        );
                    }
                }
            }
        }
        let populated = cache.clone();
        cache.populate(&model, &p, &types);
        assert_eq!(cache, populated);
    }

    #[test]
    fn evaluates_initialized_grid() {
        let dims = [
            GridDim::new(0.0, 2.0, 2),
            GridDim::new(0.0, 2.0, 2),
            GridDim::new(0.0, 2.0, 2),
        ];
        let mut cache = Cache::with_dims(dims, 0.0);
        cache.grids[XS_TYPE_C_H].init(&dims);
        for x in 0..cache.grids[XS_TYPE_C_H].data.dim0() {
            for y in 0..cache.grids[XS_TYPE_C_H].data.dim1() {
                for z in 0..cache.grids[XS_TYPE_C_H].data.dim2() {
                    *cache.grids[XS_TYPE_C_H].data.get_mut(x, y, z) = 1.0;
                }
            }
        }
        let mut atom = Atom::default();
        atom.base.atom_type = AtomType {
            el: EL_TYPE_C,
            ad: AD_TYPE_C,
            xs: XS_TYPE_C_H,
            sy: 0,
        };
        let model = FakeModel {
            atoms: vec![atom],
            coords: vec![Vec3::new(1.0, 1.0, 1.0)],
            minus_forces: vec![Vec3::new(0.0, 0.0, 0.0)],
        };
        assert_eq!(cache.eval(&model, crate::common::MAX_FL), 1.0);
        assert!(cache.is_in_grid(&model, 0.0001));
    }

    #[test]
    fn populate_returning_szv_works_with_sparse_precalc_and_threads() {
        use crate::common::MAX_FL;
        use crate::scoring_function::{ScoringFunction, ScoringFunctionChoice};

        let dims = [
            GridDim::new(-4.0, 4.0, 16),
            GridDim::new(-3.0, 3.0, 12),
            GridDim::new(-2.0, 4.0, 12),
        ];
        let atoms = [
            (XS_TYPE_C_H, Vec3::new(0.2, 1.1, 0.5)),
            (XS_TYPE_O_A, Vec3::new(-1.5, -0.7, 2.0)),
            (XS_TYPE_N_D, Vec3::new(2.4, 0.3, -1.2)),
        ]
        .into_iter()
        .map(|(xs, coords)| {
            let mut atom = Atom::default();
            atom.base.atom_type.xs = xs;
            atom.coords = coords;
            atom
        })
        .collect();
        let model = FakeModel {
            atoms,
            coords: vec![],
            minus_forces: vec![],
        };
        let sf = ScoringFunction::new(
            ScoringFunctionChoice::Vina,
            vec![
                -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 50.0, 0.05846,
            ],
        );
        let full_p = Precalculate::new(&sf, MAX_FL, 8.0);
        let receptor_types = [XS_TYPE_C_H, XS_TYPE_O_A, XS_TYPE_N_D];
        let ligand_types = [XS_TYPE_C_H, XS_TYPE_O_A];
        let sparse_p =
            Precalculate::new_for_types(&sf, MAX_FL, 8.0, &receptor_types, &ligand_types);

        let mut c1 = Cache::with_dims(dims, 0.0);
        let szv1 = c1.populate_with_threads_returning_szv(&model, &full_p, &ligand_types, 1);
        assert!(szv1.is_some());
        // Already populated -> returns None.
        assert!(c1
            .populate_with_threads_returning_szv(&model, &full_p, &ligand_types, 1)
            .is_none());

        let mut c4 = Cache::with_dims(dims, 0.0);
        let szv4 = c4.populate_with_threads_returning_szv(&model, &sparse_p, &ligand_types, 4);
        assert_eq!(szv1, szv4);
        assert_eq!(c1, c4);
    }

    #[test]
    fn buffered_write_and_streaming_read_roundtrip_and_reject_bad_counts() {
        use crate::common::MAX_FL;
        use crate::scoring_function::{ScoringFunction, ScoringFunctionChoice};

        let dims = [
            GridDim::new(-2.0, 2.0, 4),
            GridDim::new(-1.0, 1.0, 2),
            GridDim::new(0.0, 2.0, 2),
        ];
        let mut atom = Atom::default();
        atom.base.atom_type.xs = XS_TYPE_C_H;
        atom.coords = Vec3::new(0.3, -0.2, 0.7);
        let model = FakeModel {
            atoms: vec![atom],
            coords: vec![],
            minus_forces: vec![],
        };
        let sf = ScoringFunction::new(
            ScoringFunctionChoice::Vina,
            vec![
                -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 50.0, 0.05846,
            ],
        );
        let p = Precalculate::new(&sf, MAX_FL, 8.0);
        let mut cache = Cache::with_dims(dims, 1e6);
        assert_eq!(cache.slope(), 1e6);
        cache.populate(&model, &p, &[XS_TYPE_C_H]);

        let dir = std::env::temp_dir().join(format!(
            "rustdock-cache-io-test-{}",
            crate::random::auto_seed()
        ));
        fs::create_dir(&dir).unwrap();
        let prefix = dir.join("test").to_str().unwrap().to_string();
        cache
            .write(&prefix, &[XS_TYPE_C_H], "gpf", "fld", "rec")
            .unwrap();

        let mut loaded = Cache::new(1e6);
        loaded.read(&prefix).unwrap();
        let orig = cache.grid_for_type(XS_TYPE_C_H).unwrap();
        let read_grid = loaded.grid_for_type(XS_TYPE_C_H).unwrap();
        assert_eq!(orig.data.as_slice().len(), read_grid.data.as_slice().len());
        for (&a, &b) in orig.data.as_slice().iter().zip(read_grid.data.as_slice()) {
            assert!((a - b).abs() <= 0.0001);
        }

        // Appending an extra value must be rejected.
        let map_path = format!("{prefix}.C_H.map");
        let mut content = fs::read_to_string(&map_path).unwrap();
        content.push_str("0.0000\n");
        fs::write(&map_path, &content).unwrap();
        let mut bad = Cache::new(1e6);
        assert!(bad.read(&prefix).is_err());

        fs::remove_dir_all(&dir).unwrap();
    }
}
