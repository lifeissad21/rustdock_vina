use std::fmt::Write as _;
use std::sync::{Arc, OnceLock};

use crate::ad4cache::Ad4Cache;
use crate::ad4cache::Ad4CacheModel;
use crate::atom::{Atom, AtomIndex, Bond};
use crate::atom_constants::*;
use crate::atom_type::{num_atom_types, AtomTyping};
use crate::cache::{canonical_xs_map_type, Cache, CacheModel};
use crate::common::{not_max, sqr, vec_distance_sqr, Fl, Vec3, EPSILON_FL, MAX_FL, ZERO_VEC};
use crate::conf::{Change, Conf, ConfSize};
use crate::coords::rmsd_upper_bound;
use crate::curl::{curl, curl_with_derivative};
use crate::grid::{FastGrid, Grid};
use crate::igrid::IGrid;
use crate::matrix::StrictlyTriangularMatrix;
use crate::monte_carlo::MonteCarloModel;
use crate::mutate::GyrationRadiusModel;
use crate::non_cache::NonCache;
use crate::non_cache::NonCacheModel;
use crate::precalculate::{PrecalculateByAtom, PrecalculateByAtomModel};
use crate::quasi_newton::QuasiNewtonModel;
use crate::simd::{F32x4, F64x2};
use crate::szv_grid::SzvGridModel;
use crate::tree::{
    count_torsions, FlatFrame, FlatKinematics, FlexibleBody, ForceTorque, MainBranch,
};
use crate::triangular_matrix_index::triangular_matrix_index_permissive;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InteractingPair {
    pub type_pair_index: usize,
    pub a: usize,
    pub b: usize,
}

impl InteractingPair {
    pub const fn new(type_pair_index: usize, a: usize, b: usize) -> Self {
        Self {
            type_pair_index,
            a,
            b,
        }
    }
}

pub type InteractingPairs = Vec<InteractingPair>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedLine {
    pub text: String,
    pub atom_index: Option<usize>,
}

impl ParsedLine {
    pub fn new(text: impl Into<String>, atom_index: Option<usize>) -> Self {
        Self {
            text: text.into(),
            atom_index,
        }
    }
}

pub type Context = Vec<ParsedLine>;

#[derive(Debug, Clone, PartialEq)]
pub struct Ligand {
    pub body: FlexibleBody,
    pub range: crate::tree::AtomRange,
    pub degrees_of_freedom: usize,
    pub pairs: InteractingPairs,
    pub context: Context,
}

impl Ligand {
    pub fn new(body: FlexibleBody, degrees_of_freedom: usize) -> Self {
        Self {
            body,
            range: crate::tree::AtomRange::new(0, 0),
            degrees_of_freedom,
            pairs: Vec::new(),
            context: Vec::new(),
        }
    }

    pub fn set_range(&mut self) {
        self.range = flexible_body_atom_range(&self.body);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Residue {
    pub branch: MainBranch,
}

impl Residue {
    pub fn new(branch: MainBranch) -> Self {
        Self { branch }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceType {
    Fixed,
    Rotor,
    Variable,
}

pub type DistanceTypeMatrix = StrictlyTriangularMatrix<DistanceType>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelPairClass {
    LigandInternal,
    Other,
    Inter,
    Glue,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub coords: Vec<Vec3>,
    pub minus_forces: Vec<Vec3>,
    pub grid_atoms: Vec<Atom>,
    pub atoms: Vec<Atom>,
    pub ligands: Vec<Ligand>,
    pub flex: Vec<Residue>,
    pub flex_context: Context,
    pub other_pairs: InteractingPairs,
    pub inter_pairs: InteractingPairs,
    pub glue_pairs: InteractingPairs,
    num_movable_atoms: usize,
    atom_typing_used: AtomTyping,
    shared_atoms: Option<Arc<Vec<Atom>>>,
    shared_grid_atoms: Option<Arc<Vec<Atom>>>,
}

impl Default for Model {
    fn default() -> Self {
        Self::new(AtomTyping::Xs)
    }
}

impl Model {
    pub fn new(atom_typing_used: AtomTyping) -> Self {
        Self {
            coords: Vec::new(),
            minus_forces: Vec::new(),
            grid_atoms: Vec::new(),
            atoms: Vec::new(),
            ligands: Vec::new(),
            flex: Vec::new(),
            flex_context: Vec::new(),
            other_pairs: Vec::new(),
            inter_pairs: Vec::new(),
            glue_pairs: Vec::new(),
            num_movable_atoms: 0,
            atom_typing_used,
            shared_atoms: None,
            shared_grid_atoms: None,
        }
    }

    fn new_search_scratch(
        atom_typing_used: AtomTyping,
        num_movable_atoms: usize,
        coords: Vec<Vec3>,
        minus_forces: Vec<Vec3>,
        shared_atoms: Arc<Vec<Atom>>,
        shared_grid_atoms: Option<Arc<Vec<Atom>>>,
    ) -> Self {
        Self {
            coords,
            minus_forces,
            grid_atoms: Vec::new(),
            atoms: Vec::new(),
            ligands: Vec::new(),
            flex: Vec::new(),
            flex_context: Vec::new(),
            other_pairs: Vec::new(),
            inter_pairs: Vec::new(),
            glue_pairs: Vec::new(),
            num_movable_atoms,
            atom_typing_used,
            shared_atoms: Some(shared_atoms),
            shared_grid_atoms,
        }
    }

    pub fn set_num_movable_atoms(&mut self, value: usize) {
        assert!(value <= self.atoms.len());
        self.num_movable_atoms = value;
    }

    pub fn push_atom(&mut self, atom: Atom, movable: bool) {
        if movable {
            assert_eq!(self.num_movable_atoms, self.atoms.len());
            self.num_movable_atoms += 1;
        }
        self.coords.push(atom.coords);
        self.minus_forces.push(ZERO_VEC);
        self.atoms.push(atom);
    }

    pub fn push_grid_atom(&mut self, atom: Atom) {
        self.grid_atoms.push(atom);
    }

    pub fn atom_typing_used(&self) -> AtomTyping {
        self.atom_typing_used
    }

    pub fn num_atoms(&self) -> usize {
        self.atoms.len()
    }

    pub fn num_movable_atoms(&self) -> usize {
        self.num_movable_atoms
    }

    pub fn num_ligands(&self) -> usize {
        self.ligands.len()
    }

    pub fn num_flex(&self) -> usize {
        self.flex.len()
    }

    pub fn num_internal_pairs(&self) -> usize {
        self.ligands.iter().map(|ligand| ligand.pairs.len()).sum()
    }

    pub fn num_other_pairs(&self) -> usize {
        self.other_pairs.len()
    }

    pub fn ligand_degrees_of_freedom(&self, ligand_number: usize) -> usize {
        self.ligands[ligand_number].degrees_of_freedom
    }

    pub fn find_ligand(&self, atom_index: usize) -> Option<usize> {
        self.ligands
            .iter()
            .position(|ligand| atom_index >= ligand.range.begin && atom_index < ligand.range.end)
    }

    pub fn is_atom_in_ligand(&self, atom_index: usize) -> bool {
        self.find_ligand(atom_index).is_some()
    }

    pub fn is_movable_atom(&self, atom_index: usize) -> bool {
        atom_index < self.num_movable_atoms
    }

    pub fn center(&self) -> Vec3 {
        if self.num_movable_atoms == 0 {
            return ZERO_VEC;
        }
        let mut center = ZERO_VEC;
        for coord in &self.coords[..self.num_movable_atoms] {
            center += *coord;
        }
        (1.0 / self.num_movable_atoms as Fl) * center
    }

    pub fn get_movable_atom_types(&self, atom_typing_used: AtomTyping) -> Vec<usize> {
        let n = num_atom_types(atom_typing_used);
        let mut out = Vec::new();
        for atom in &self.atoms[..self.num_movable_atoms] {
            let t = atom.base.atom_type.get(atom_typing_used);
            if t < n && !out.contains(&t) {
                out.push(t);
            }
        }
        out
    }

    pub fn get_ligand_coords_vec3(&self) -> Vec<Vec3> {
        assert_eq!(self.ligands.len(), 1);
        let ligand = &self.ligands[0];
        self.coords[ligand.range.begin..ligand.range.end].to_vec()
    }

    pub fn get_ligand_coords_flat(&self) -> Vec<Fl> {
        let mut out = Vec::new();
        for coord in self.get_ligand_coords_vec3() {
            out.extend_from_slice(&coord.data);
        }
        out
    }

    pub fn get_heavy_atom_movable_coords(&self) -> Vec<Vec3> {
        self.atoms[..self.num_movable_atoms]
            .iter()
            .zip(&self.coords)
            .filter_map(|(atom, coord)| {
                if atom.base.atom_type.el != EL_TYPE_H {
                    Some(*coord)
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn get_size(&self) -> ConfSize {
        ConfSize {
            ligands: self
                .ligands
                .iter()
                .map(|ligand| count_torsions(&ligand.body))
                .collect(),
            flex: self
                .flex
                .iter()
                .map(|residue| count_torsions(&residue.branch))
                .collect(),
        }
    }

    pub fn get_initial_conf(&self) -> Conf {
        let mut conf = Conf::new(&self.get_size());
        conf.set_to_null();
        for (out, ligand) in conf.ligands.iter_mut().zip(&self.ligands) {
            out.rigid.position = ligand.body.node.atom_frame.frame.origin();
        }
        conf
    }

    pub fn set(&mut self, c: &Conf) {
        assert_eq!(self.ligands.len(), c.ligands.len());
        assert_eq!(self.flex.len(), c.flex.len());
        for (ligand, conf) in self.ligands.iter_mut().zip(&c.ligands) {
            ligand
                .body
                .set_ligand_conf(&self.atoms, &mut self.coords, conf);
        }
        for (residue, conf) in self.flex.iter_mut().zip(&c.flex) {
            residue
                .branch
                .set_residue_conf(&self.atoms, &mut self.coords, conf);
        }
    }

    pub fn gyration_radius(&self, ligand_number: usize) -> Fl {
        let ligand = &self.ligands[ligand_number];
        let origin = ligand.body.node.atom_frame.frame.origin();
        let mut acc = 0.0;
        let mut counter = 0;
        for i in ligand.range.begin..ligand.range.end {
            if self.atoms[i].base.atom_type.el != EL_TYPE_H {
                acc += vec_distance_sqr(self.coords[i], origin);
                counter += 1;
            }
        }
        if counter > 0 {
            (acc / counter as Fl).sqrt()
        } else {
            0.0
        }
    }

    pub fn evalo(&self, p: &PrecalculateByAtom, v: Vec3) -> Fl {
        eval_interacting_pairs(p, v[2], &self.other_pairs, &self.coords, false)
    }

    pub fn eval_inter(&self, p: &PrecalculateByAtom, v: Vec3) -> Fl {
        eval_interacting_pairs(p, v[2], &self.inter_pairs, &self.coords, false)
    }

    pub fn evali(&self, p: &PrecalculateByAtom, v: Vec3) -> Fl {
        self.ligands
            .iter()
            .map(|ligand| eval_interacting_pairs(p, v[0], &ligand.pairs, &self.coords, false))
            .sum()
    }

    pub fn eval_deriv_with_grid<G>(
        &mut self,
        p: &PrecalculateByAtom,
        ig: &G,
        v: Vec3,
        g: &mut Change,
    ) -> Fl
    where
        G: IGrid<Model>,
    {
        let mut e = ig.eval_deriv(self, v[1]);
        for ligand in &self.ligands {
            e += eval_interacting_pairs_deriv(
                p,
                v[0],
                &ligand.pairs,
                &self.coords,
                &mut self.minus_forces,
                false,
            );
        }
        e += eval_interacting_pairs_deriv(
            p,
            v[2],
            &self.inter_pairs,
            &self.coords,
            &mut self.minus_forces,
            false,
        );
        e += eval_interacting_pairs_deriv(
            p,
            v[2],
            &self.other_pairs,
            &self.coords,
            &mut self.minus_forces,
            false,
        );
        e += eval_interacting_pairs_deriv(
            p,
            v[2],
            &self.glue_pairs,
            &self.coords,
            &mut self.minus_forces,
            true,
        );
        self.write_derivatives(g);
        e
    }

    #[doc(hidden)]
    pub fn bench_pair_terms(&mut self, p: &PrecalculateByAtom, v: Vec3) -> Fl {
        let mut e = 0.0;
        for ligand in &self.ligands {
            e += eval_interacting_pairs_deriv(
                p,
                v[0],
                &ligand.pairs,
                &self.coords,
                &mut self.minus_forces,
                false,
            );
        }
        e += eval_interacting_pairs_deriv(
            p,
            v[2],
            &self.inter_pairs,
            &self.coords,
            &mut self.minus_forces,
            false,
        );
        e += eval_interacting_pairs_deriv(
            p,
            v[2],
            &self.other_pairs,
            &self.coords,
            &mut self.minus_forces,
            false,
        );
        e
    }

    #[doc(hidden)]
    pub fn bench_write_derivatives(&self, g: &mut Change) {
        self.write_derivatives(g);
    }

    pub fn eval_intramolecular<G>(&mut self, p: &PrecalculateByAtom, ig: &G, v: Vec3) -> Fl
    where
        G: IGrid<Model>,
    {
        let mut e = self.evali(p, v);
        e += ig.eval_intra(self, v[1]);
        e += eval_interacting_pairs(p, v[2], &self.other_pairs, &self.coords, false);
        e
    }

    pub fn rmsd_lower_bound(&self, other: &Self) -> Fl {
        self.rmsd_lower_bound_asymmetric(other)
            .max(other.rmsd_lower_bound_asymmetric(self))
    }

    pub fn rmsd_upper_bound_model(&self, other: &Self) -> Fl {
        assert_eq!(self.num_movable_atoms, other.num_movable_atoms);
        let a = self.get_heavy_atom_movable_coords();
        let b = other.get_heavy_atom_movable_coords();
        rmsd_upper_bound(&a, &b)
    }

    pub fn rmsd_ligands_upper_bound(&self, other: &Self) -> Fl {
        assert_eq!(self.ligands.len(), other.ligands.len());
        let mut a = Vec::new();
        let mut b = Vec::new();
        for (ligand, other_ligand) in self.ligands.iter().zip(&other.ligands) {
            assert_eq!(ligand.range, other_ligand.range);
            for i in ligand.range.begin..ligand.range.end {
                assert_eq!(
                    self.atoms[i].base.atom_type.ad,
                    other.atoms[i].base.atom_type.ad
                );
                assert_eq!(
                    self.atoms[i].base.atom_type.xs,
                    other.atoms[i].base.atom_type.xs
                );
                if self.atoms[i].base.atom_type.el != EL_TYPE_H {
                    a.push(self.coords[i]);
                    b.push(other.coords[i]);
                }
            }
        }
        rmsd_upper_bound(&a, &b)
    }

    pub fn clash_penalty(&self) -> Fl {
        self.clash_penalty_aux(&self.other_pairs)
            + self.clash_penalty_aux(&self.inter_pairs)
            + self
                .ligands
                .iter()
                .map(|ligand| self.clash_penalty_aux(&ligand.pairs))
                .sum::<Fl>()
    }

    pub fn atom_coords(&self, index: AtomIndex) -> Vec3 {
        if index.in_grid {
            self.grid_atoms[index.i].coords
        } else {
            self.coords[index.i]
        }
    }

    pub fn distance_sqr_between(&self, a: AtomIndex, b: AtomIndex) -> Fl {
        vec_distance_sqr(self.atom_coords(a), self.atom_coords(b))
    }

    pub fn distance_type_between(
        &self,
        mobility: &DistanceTypeMatrix,
        i: AtomIndex,
        j: AtomIndex,
    ) -> DistanceType {
        if i.in_grid && j.in_grid {
            return DistanceType::Fixed;
        }
        if i.in_grid {
            return if j.i < self.num_movable_atoms {
                DistanceType::Variable
            } else {
                DistanceType::Fixed
            };
        }
        if j.in_grid {
            return if i.i < self.num_movable_atoms {
                DistanceType::Variable
            } else {
                DistanceType::Fixed
            };
        }
        if i.i == j.i {
            DistanceType::Fixed
        } else {
            *mobility.get(mobility_i(i.i, j.i).0, mobility_i(i.i, j.i).1)
        }
    }

    pub fn sz_to_atom_index(&self, i: usize) -> AtomIndex {
        if i < self.grid_atoms.len() {
            AtomIndex::new(i, true)
        } else {
            AtomIndex::new(i - self.grid_atoms.len(), false)
        }
    }

    pub fn initialize(&mut self, mobility: &DistanceTypeMatrix) {
        for ligand in &mut self.ligands {
            ligand.set_range();
        }
        self.assign_bonds(mobility);
        self.assign_types();
        self.initialize_pairs(mobility);
    }

    pub fn assign_bonds(&mut self, mobility: &DistanceTypeMatrix) {
        for atom in self.grid_atoms.iter_mut().chain(&mut self.atoms) {
            atom.bonds.clear();
        }
        let grid_len = self.grid_atoms.len();
        let n = grid_len + self.atoms.len();
        if n == 0 {
            return;
        }

        let max_cov = max_covalent_radius();
        let num_movable = self.num_movable_atoms;

        // Pre-extract flat coordinates and cell indices (4.0 Å grid cells).
        let mut all_coords = Vec::with_capacity(n);
        let mut cells = Vec::with_capacity(n);
        let mut min_c = [i32::MAX; 3];
        let mut max_c = [i32::MIN; 3];
        for i in 0..n {
            let v = if i < grid_len {
                self.grid_atoms[i].coords
            } else {
                self.coords[i - grid_len]
            };
            all_coords.push(v);
            let c = [
                (v[0] * 0.25).floor() as i32,
                (v[1] * 0.25).floor() as i32,
                (v[2] * 0.25).floor() as i32,
            ];
            for k in 0..3 {
                if c[k] < min_c[k] {
                    min_c[k] = c[k];
                }
                if c[k] > max_c[k] {
                    max_c[k] = c[k];
                }
            }
            cells.push(c);
        }

        let dims = [
            (max_c[0] as i64 - min_c[0] as i64 + 1) as usize,
            (max_c[1] as i64 - min_c[1] as i64 + 1) as usize,
            (max_c[2] as i64 - min_c[2] as i64 + 1) as usize,
        ];
        let total_cells = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]));

        enum SpatialIndex {
            Dense {
                dims: [usize; 3],
                min_c: [i32; 3],
                offsets: Vec<u32>,
                atoms: Vec<u32>,
            },
            Sparse(std::collections::HashMap<(i32, i32, i32), Vec<usize>>),
        }

        let spatial = if let Some(total) = total_cells.filter(|&t| t <= 4_000_000) {
            let (nx, ny) = (dims[0], dims[1]);
            let mut offsets = vec![0u32; total + 1];
            for c in &cells {
                let cx = (c[0] - min_c[0]) as usize;
                let cy = (c[1] - min_c[1]) as usize;
                let cz = (c[2] - min_c[2]) as usize;
                let idx = cx + nx * (cy + ny * cz);
                offsets[idx + 1] += 1;
            }
            for k in 1..=total {
                offsets[k] += offsets[k - 1];
            }
            let mut cursor = offsets[..total].to_vec();
            let mut cell_atoms = vec![0u32; n];
            for (i, c) in cells.iter().enumerate() {
                let cx = (c[0] - min_c[0]) as usize;
                let cy = (c[1] - min_c[1]) as usize;
                let cz = (c[2] - min_c[2]) as usize;
                let idx = cx + nx * (cy + ny * cz);
                let pos = cursor[idx] as usize;
                cell_atoms[pos] = i as u32;
                cursor[idx] += 1;
            }
            SpatialIndex::Dense {
                dims,
                min_c,
                offsets,
                atoms: cell_atoms,
            }
        } else {
            let mut buckets = std::collections::HashMap::<(i32, i32, i32), Vec<usize>>::new();
            for (i, c) in cells.iter().enumerate() {
                buckets.entry((c[0], c[1], c[2])).or_default().push(i);
            }
            SpatialIndex::Sparse(buckets)
        };

        let is_variable = |i: usize, j: usize| -> bool {
            let i_grid = i < grid_len;
            let j_grid = j < grid_len;
            if i_grid && j_grid {
                return false;
            }
            if i_grid {
                return (j - grid_len) < num_movable;
            }
            if j_grid {
                return (i - grid_len) < num_movable;
            }
            let ai = i - grid_len;
            let aj = j - grid_len;
            if ai == aj {
                false
            } else {
                let (lo, hi) = mobility_i(ai, aj);
                *mobility.get(lo, hi) == DistanceType::Variable
            }
        };

        // Hoist reusable buffer outside the atom loop; cache (j, AtomIndex, coords, r2_ij).
        let mut relevant: Vec<(usize, AtomIndex, Vec3, Fl)> = Vec::with_capacity(64);

        for i in 0..n {
            let a = self.sz_to_atom_index(i);
            let a_type = self.get_atom_ref(a).base.atom_type;
            let radius = if a_type.ad < AD_TYPE_SIZE {
                ad_type_property(a_type.ad).covalent_radius
            } else {
                max_cov
            };
            let cutoff = sqr(1.1 * (radius + max_cov));
            let coord_a = all_coords[i];
            let [cx, cy, cz] = cells[i];

            relevant.clear();
            match &spatial {
                SpatialIndex::Dense {
                    dims,
                    min_c,
                    offsets,
                    atoms,
                } => {
                    let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
                    let rx = cx - min_c[0];
                    let ry = cy - min_c[1];
                    let rz = cz - min_c[2];
                    for dx in -1..=1 {
                        let nx_i = rx + dx;
                        if nx_i < 0 || nx_i as usize >= nx {
                            continue;
                        }
                        for dy in -1..=1 {
                            let ny_i = ry + dy;
                            if ny_i < 0 || ny_i as usize >= ny {
                                continue;
                            }
                            for dz in -1..=1 {
                                let nz_i = rz + dz;
                                if nz_i < 0 || nz_i as usize >= nz {
                                    continue;
                                }
                                let cell_idx =
                                    nx_i as usize + nx * (ny_i as usize + ny * nz_i as usize);
                                let start = offsets[cell_idx] as usize;
                                let end = offsets[cell_idx + 1] as usize;
                                for &j_u32 in &atoms[start..end] {
                                    let j = j_u32 as usize;
                                    if j == i || is_variable(i, j) {
                                        continue;
                                    }
                                    let coord_j = all_coords[j];
                                    let r2 = vec_distance_sqr(coord_a, coord_j);
                                    if r2 < cutoff {
                                        relevant.push((j, self.sz_to_atom_index(j), coord_j, r2));
                                    }
                                }
                            }
                        }
                    }
                }
                SpatialIndex::Sparse(buckets) => {
                    for dx in -1..=1 {
                        for dy in -1..=1 {
                            for dz in -1..=1 {
                                if let Some(indices) = buckets.get(&(cx + dx, cy + dy, cz + dz)) {
                                    for &j in indices {
                                        if j == i || is_variable(i, j) {
                                            continue;
                                        }
                                        let coord_j = all_coords[j];
                                        let r2 = vec_distance_sqr(coord_a, coord_j);
                                        if r2 < cutoff {
                                            relevant.push((
                                                j,
                                                self.sz_to_atom_index(j),
                                                coord_j,
                                                r2,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for &(j, b, coord_b, r2) in &relevant {
                if j <= i {
                    continue;
                }
                let length =
                    a_type.optimal_covalent_bond_length(self.get_atom_ref(b).base.atom_type);
                if r2 >= sqr(1.1 * length) {
                    continue;
                }
                let between = relevant.iter().any(|&(k, _c, coord_c, r2_ac)| {
                    k != j
                        && r2_ac < r2
                        && vec_distance_sqr(coord_b, coord_c) < r2
                        && !is_variable(j, k)
                });
                if !between {
                    let rotor = if a.in_grid || b.in_grid {
                        false
                    } else {
                        let (lo, hi) = mobility_i(a.i, b.i);
                        *mobility.get(lo, hi) == DistanceType::Rotor
                    };
                    let bond_len = r2.sqrt();
                    self.get_atom_mut(a)
                        .bonds
                        .push(Bond::new(b, bond_len, rotor));
                    self.get_atom_mut(b)
                        .bonds
                        .push(Bond::new(a, bond_len, rotor));
                }
            }
        }
    }

    pub fn append(&mut self, other: &Model) {
        assert_eq!(self.atom_typing_used, other.atom_typing_used);
        let a_m = self.num_movable_atoms;
        let b_m = other.num_movable_atoms;
        let a_n = self.atoms.len();
        let a_g = self.grid_atoms.len();
        let map_a = |i: usize| if i < a_m { i } else { i + b_m };
        let map_b = |i: usize| if i < b_m { i + a_m } else { i + a_n };
        fn remap(model: &mut Model, f: impl Fn(usize) -> usize + Copy, grid_offset: usize) {
            for atom in model.atoms.iter_mut().chain(&mut model.grid_atoms) {
                for bond in &mut atom.bonds {
                    bond.connected_atom_index.i = if bond.connected_atom_index.in_grid {
                        bond.connected_atom_index.i + grid_offset
                    } else {
                        f(bond.connected_atom_index.i)
                    };
                }
            }
            let pairs = |pairs: &mut InteractingPairs| {
                for p in pairs {
                    p.a = f(p.a);
                    p.b = f(p.b);
                }
            };
            let context = |context: &mut Context| {
                for line in context {
                    line.atom_index = line.atom_index.map(f);
                }
            };
            for ligand in &mut model.ligands {
                crate::tree::transform_ranges(&mut ligand.body, f);
                ligand.range.transform(f);
                pairs(&mut ligand.pairs);
                context(&mut ligand.context);
            }
            for residue in &mut model.flex {
                crate::tree::transform_ranges(&mut residue.branch, f);
            }
            context(&mut model.flex_context);
            pairs(&mut model.other_pairs);
            pairs(&mut model.inter_pairs);
            pairs(&mut model.glue_pairs);
        }
        remap(self, map_a, 0);
        let mut b = other.clone();
        remap(&mut b, map_b, a_g);
        self.atoms.splice(a_m..a_m, b.atoms.drain(..b_m));
        self.atoms.extend(b.atoms);
        self.coords.splice(a_m..a_m, b.coords.drain(..b_m));
        self.coords.extend(b.coords);
        self.minus_forces
            .splice(a_m..a_m, b.minus_forces.drain(..b_m));
        self.minus_forces.extend(b.minus_forces);
        self.grid_atoms.extend(b.grid_atoms);
        self.ligands.extend(b.ligands);
        self.flex.extend(b.flex);
        self.flex_context.extend(b.flex_context);
        self.other_pairs.extend(b.other_pairs);
        self.inter_pairs.extend(b.inter_pairs);
        self.glue_pairs.extend(b.glue_pairs);
        let cg_mask = self.compute_cg_masks();
        let n_types = num_atom_types(self.atom_typing_used);
        for i in 0..a_m {
            let t1 = self.atoms[i].base.atom_type.get(self.atom_typing_used);
            if t1 >= n_types {
                continue;
            }
            let mask_i = cg_mask[i];
            let ad_i = self.atoms[i].base.atom_type.ad;
            for j in a_m..a_m + b_m {
                let ad_j = self.atoms[j].base.atom_type.ad;
                if ((mask_i & cg_mask[j]) != 0 && !matches_glue_pair(ad_i, ad_j))
                    || unmatched_closure_dummy(ad_i, ad_j)
                {
                    continue;
                }
                let t2 = self.atoms[j].base.atom_type.get(self.atom_typing_used);
                if t2 >= n_types {
                    continue;
                }
                let p =
                    InteractingPair::new(triangular_matrix_index_permissive(n_types, t1, t2), i, j);
                if matches_glue_pair(ad_i, ad_j) {
                    self.glue_pairs.push(p);
                } else if self.is_atom_in_ligand(i) || self.is_atom_in_ligand(j) {
                    self.inter_pairs.push(p);
                } else {
                    self.other_pairs.push(p);
                }
            }
        }
        self.num_movable_atoms += b_m;
    }

    pub fn assign_types(&mut self) {
        for i in 0..(self.grid_atoms.len() + self.atoms.len()) {
            let ai = self.sz_to_atom_index(i);
            let bonded_to_hd = self.bonded_to_hd(ai);
            let bonded_to_heteroatom = self.bonded_to_heteroatom(ai);
            let atom = self.get_atom_mut(ai);
            atom.base.atom_type.assign_el();
            let acceptor =
                atom.base.atom_type.ad == AD_TYPE_OA || atom.base.atom_type.ad == AD_TYPE_NA;
            let donor_n_or_o = atom.base.atom_type.el == EL_TYPE_MET || bonded_to_hd;
            atom.base.atom_type.xs = match atom.base.atom_type.el {
                EL_TYPE_H => atom.base.atom_type.xs,
                EL_TYPE_C => match atom.base.atom_type.ad {
                    AD_TYPE_CG0 => {
                        if bonded_to_heteroatom {
                            XS_TYPE_C_P_CG0
                        } else {
                            XS_TYPE_C_H_CG0
                        }
                    }
                    AD_TYPE_CG1 => {
                        if bonded_to_heteroatom {
                            XS_TYPE_C_P_CG1
                        } else {
                            XS_TYPE_C_H_CG1
                        }
                    }
                    AD_TYPE_CG2 => {
                        if bonded_to_heteroatom {
                            XS_TYPE_C_P_CG2
                        } else {
                            XS_TYPE_C_H_CG2
                        }
                    }
                    AD_TYPE_CG3 => {
                        if bonded_to_heteroatom {
                            XS_TYPE_C_P_CG3
                        } else {
                            XS_TYPE_C_H_CG3
                        }
                    }
                    _ => {
                        if bonded_to_heteroatom {
                            XS_TYPE_C_P
                        } else {
                            XS_TYPE_C_H
                        }
                    }
                },
                EL_TYPE_N => {
                    if acceptor && donor_n_or_o {
                        XS_TYPE_N_DA
                    } else if acceptor {
                        XS_TYPE_N_A
                    } else if donor_n_or_o {
                        XS_TYPE_N_D
                    } else {
                        XS_TYPE_N_P
                    }
                }
                EL_TYPE_O => {
                    if acceptor && donor_n_or_o {
                        XS_TYPE_O_DA
                    } else if acceptor {
                        XS_TYPE_O_A
                    } else if donor_n_or_o {
                        XS_TYPE_O_D
                    } else {
                        XS_TYPE_O_P
                    }
                }
                EL_TYPE_S => XS_TYPE_S_P,
                EL_TYPE_P => XS_TYPE_P_P,
                EL_TYPE_F => XS_TYPE_F_H,
                EL_TYPE_CL => XS_TYPE_CL_H,
                EL_TYPE_BR => XS_TYPE_BR_H,
                EL_TYPE_I => XS_TYPE_I_H,
                EL_TYPE_SI => XS_TYPE_SI,
                EL_TYPE_AT => XS_TYPE_AT,
                EL_TYPE_MET => XS_TYPE_MET_D,
                EL_TYPE_DUMMY => match atom.base.atom_type.ad {
                    AD_TYPE_G0 => XS_TYPE_G0,
                    AD_TYPE_G1 => XS_TYPE_G1,
                    AD_TYPE_G2 => XS_TYPE_G2,
                    AD_TYPE_G3 => XS_TYPE_G3,
                    AD_TYPE_W => XS_TYPE_SIZE,
                    _ => panic!("unexpected dummy atom type"),
                },
                EL_TYPE_SIZE => atom.base.atom_type.xs,
                _ => panic!("unexpected element type"),
            };
        }
    }

    pub fn initialize_pairs(&mut self, mobility: &DistanceTypeMatrix) {
        self.other_pairs.clear();
        self.inter_pairs.clear();
        self.glue_pairs.clear();
        for ligand in &mut self.ligands {
            ligand.pairs.clear();
        }

        let n_atoms = self.atoms.len();
        let n_types = num_atom_types(self.atom_typing_used);
        let cg_mask = self.compute_cg_masks();
        let mut bonded_stamps = vec![0u32; n_atoms];
        let mut stamp = 0u32;

        for i in 0..n_atoms {
            let t1 = self.atoms[i].base.atom_type.get(self.atom_typing_used);
            if t1 >= n_types {
                continue;
            }
            let i_lig = self.find_ligand(i);
            let mask_i = cg_mask[i];
            let ad_i = self.atoms[i].base.atom_type.ad;
            stamp += 1;
            self.mark_bonded_within(i, 3, &mut bonded_stamps, stamp);
            for j in (i + 1)..n_atoms {
                if *mobility.get(i, j) != DistanceType::Variable || bonded_stamps[j] == stamp {
                    continue;
                }
                let ad_j = self.atoms[j].base.atom_type.ad;
                if ((mask_i & cg_mask[j]) != 0 && !matches_glue_pair(ad_i, ad_j))
                    || unmatched_closure_dummy(ad_i, ad_j)
                {
                    continue;
                }
                let t2 = self.atoms[j].base.atom_type.get(self.atom_typing_used);
                if t2 >= n_types {
                    continue;
                }
                let ip =
                    InteractingPair::new(triangular_matrix_index_permissive(n_types, t1, t2), i, j);
                if matches_glue_pair(ad_i, ad_j) {
                    self.glue_pairs.push(ip);
                } else if let Some(ligand_index) = i_lig {
                    if self.find_ligand(j) == Some(ligand_index) {
                        self.ligands[ligand_index].pairs.push(ip);
                    }
                } else if !self.is_atom_in_ligand(j) {
                    self.other_pairs.push(ip);
                }
            }
        }
    }

    pub fn write_model(&self, model_number: usize, remark: &str) -> String {
        let mut estimated = 32 + remark.len();
        for ligand in &self.ligands {
            for line in &ligand.context {
                estimated += line.text.len() + 1;
            }
        }
        if !self.flex.is_empty() {
            for line in &self.flex_context {
                estimated += line.text.len() + 1;
            }
        }
        let mut out = String::with_capacity(estimated);
        let _ = write!(&mut out, "MODEL {model_number}\n{remark}");
        for ligand in &self.ligands {
            self.write_context_into(&ligand.context, &mut out);
        }
        if !self.flex.is_empty() {
            self.write_context_into(&self.flex_context, &mut out);
        }
        out.push_str("ENDMDL\n");
        out
    }

    fn write_context_into(&self, context: &Context, out: &mut String) {
        for line in context {
            if let Some(index) = line.atom_index {
                push_pdbqt_coords_line(out, self.coords[index], &line.text);
            } else {
                out.push_str(&line.text);
            }
            out.push('\n');
        }
    }

    fn write_derivatives(&self, g: &mut Change) {
        for (ligand, change) in self.ligands.iter().zip(&mut g.ligands) {
            ligand
                .body
                .derivative_ligand(&self.coords, &self.minus_forces, change);
        }
        for (residue, change) in self.flex.iter().zip(&mut g.flex) {
            residue
                .branch
                .derivative_residue(&self.coords, &self.minus_forces, change);
        }
    }

    fn get_atom_ref(&self, index: AtomIndex) -> &Atom {
        if index.in_grid {
            &self.grid_atoms[index.i]
        } else {
            &self.atoms[index.i]
        }
    }

    fn get_atom_mut(&mut self, index: AtomIndex) -> &mut Atom {
        if index.in_grid {
            &mut self.grid_atoms[index.i]
        } else {
            &mut self.atoms[index.i]
        }
    }

    fn bonded_to_hd(&self, index: AtomIndex) -> bool {
        self.get_atom_ref(index).bonds.iter().any(|bond| {
            self.get_atom_ref(bond.connected_atom_index)
                .base
                .atom_type
                .ad
                == AD_TYPE_HD
        })
    }

    fn bonded_to_heteroatom(&self, index: AtomIndex) -> bool {
        self.get_atom_ref(index).bonds.iter().any(|bond| {
            self.get_atom_ref(bond.connected_atom_index)
                .base
                .atom_type
                .is_heteroatom()
        })
    }

    fn mark_bonded_within(&self, atom_index: usize, depth: usize, stamps: &mut [u32], stamp: u32) {
        if stamps[atom_index] == stamp {
            return;
        }
        stamps[atom_index] = stamp;
        if depth == 0 {
            return;
        }
        for bond in &self.atoms[atom_index].bonds {
            if !bond.connected_atom_index.in_grid {
                self.mark_bonded_within(bond.connected_atom_index.i, depth - 1, stamps, stamp);
            }
        }
    }

    fn compute_cg_masks(&self) -> Vec<u8> {
        let mut masks = vec![0u8; self.atoms.len()];
        for (i, atom) in self.atoms.iter().enumerate() {
            let mut mask = cg_bit(atom.base.atom_type.ad);
            for bond in &atom.bonds {
                if !bond.connected_atom_index.in_grid {
                    mask |= cg_bit(self.atoms[bond.connected_atom_index.i].base.atom_type.ad);
                }
            }
            masks[i] = mask;
        }
        masks
    }

    #[cfg(test)]
    fn is_closure_clash(&self, i: usize, j: usize) -> bool {
        let t1 = self.atoms[i].base.atom_type.ad;
        let t2 = self.atoms[j].base.atom_type.ad;
        if matches_glue_pair(t1, t2) {
            return false;
        }
        let mut mask_i = cg_bit(t1);
        for bond in &self.atoms[i].bonds {
            if !bond.connected_atom_index.in_grid {
                mask_i |= cg_bit(self.atoms[bond.connected_atom_index.i].base.atom_type.ad);
            }
        }
        if mask_i == 0 {
            return false;
        }
        let mut mask_j = cg_bit(t2);
        for bond in &self.atoms[j].bonds {
            if !bond.connected_atom_index.in_grid {
                mask_j |= cg_bit(self.atoms[bond.connected_atom_index.i].base.atom_type.ad);
            }
        }
        (mask_i & mask_j) != 0
    }

    fn clash_penalty_aux(&self, pairs: &[InteractingPair]) -> Fl {
        let mut e = 0.0;
        for pair in pairs {
            let a = &self.atoms[pair.a];
            let b = &self.atoms[pair.b];
            let covalent_r = a
                .base
                .atom_type
                .optimal_covalent_bond_length(b.base.atom_type);
            e += pairwise_clash_penalty(
                vec_distance_sqr(self.coords[pair.a], self.coords[pair.b]).sqrt(),
                covalent_r,
            );
        }
        e
    }

    fn rmsd_lower_bound_asymmetric(&self, other: &Self) -> Fl {
        assert_eq!(self.num_movable_atoms, other.num_movable_atoms);
        let mut sum = 0.0;
        let mut counter = 0;
        for i in 0..self.num_movable_atoms {
            let a = &self.atoms[i];
            if a.base.atom_type.el == EL_TYPE_H {
                continue;
            }
            let mut best = MAX_FL;
            for j in 0..self.num_movable_atoms {
                let b = &other.atoms[j];
                if a.base.atom_type.same_element(b.base.atom_type)
                    && !b.base.atom_type.is_hydrogen()
                {
                    best = best.min(vec_distance_sqr(self.coords[i], other.coords[j]));
                }
            }
            assert!(best < 0.1 * MAX_FL);
            sum += best;
            counter += 1;
        }
        if counter == 0 {
            0.0
        } else {
            (sum / counter as Fl).sqrt()
        }
    }
}

impl SzvGridModel for Model {
    fn atom_typing_used(&self) -> AtomTyping {
        self.atom_typing_used
    }

    fn grid_atoms(&self) -> &[Atom] {
        self.shared_grid_atoms
            .as_deref()
            .unwrap_or(&self.grid_atoms)
    }
}

impl PrecalculateByAtomModel for Model {
    fn num_atoms(&self) -> usize {
        self.atoms.len()
    }

    fn atoms(&self) -> &[Atom] {
        &self.atoms
    }
}

impl CacheModel for Model {
    fn num_movable_atoms(&self) -> usize {
        self.num_movable_atoms
    }

    fn atoms(&self) -> &[Atom] {
        self.shared_atoms.as_deref().unwrap_or(&self.atoms)
    }

    fn coords(&self) -> &[Vec3] {
        &self.coords
    }

    fn minus_forces_mut(&mut self) -> &mut [Vec3] {
        &mut self.minus_forces
    }

    fn is_atom_in_ligand(&self, atom_index: usize) -> bool {
        Model::is_atom_in_ligand(self, atom_index)
    }
}

impl NonCacheModel for Model {
    fn num_movable_atoms(&self) -> usize {
        self.num_movable_atoms
    }

    fn atoms(&self) -> &[Atom] {
        self.shared_atoms.as_deref().unwrap_or(&self.atoms)
    }

    fn coords(&self) -> &[Vec3] {
        &self.coords
    }

    fn minus_forces_mut(&mut self) -> &mut [Vec3] {
        &mut self.minus_forces
    }

    fn is_atom_in_ligand(&self, atom_index: usize) -> bool {
        Model::is_atom_in_ligand(self, atom_index)
    }
}

impl Ad4CacheModel for Model {
    fn num_movable_atoms(&self) -> usize {
        self.num_movable_atoms
    }

    fn atoms(&self) -> &[Atom] {
        self.shared_atoms.as_deref().unwrap_or(&self.atoms)
    }

    fn coords(&self) -> &[Vec3] {
        &self.coords
    }

    fn minus_forces_mut(&mut self) -> &mut [Vec3] {
        &mut self.minus_forces
    }

    fn is_atom_in_ligand(&self, atom_index: usize) -> bool {
        Model::is_atom_in_ligand(self, atom_index)
    }
}

impl IGrid<Model> for Cache {
    fn eval(&self, model: &Model, v: Fl) -> Fl {
        Cache::eval(self, model, v)
    }

    fn eval_intra(&self, model: &mut Model, v: Fl) -> Fl {
        Cache::eval_intra(self, model, v)
    }

    fn eval_deriv(&self, model: &mut Model, v: Fl) -> Fl {
        Cache::eval_deriv(self, model, v)
    }
}

impl IGrid<Model> for NonCache {
    fn eval(&self, model: &Model, v: Fl) -> Fl {
        NonCache::eval(self, model, v)
    }

    fn eval_intra(&self, model: &mut Model, v: Fl) -> Fl {
        NonCache::eval_intra(self, model, v)
    }

    fn eval_deriv(&self, model: &mut Model, v: Fl) -> Fl {
        NonCache::eval_deriv(self, model, v)
    }
}

impl IGrid<Model> for Ad4Cache {
    fn eval(&self, model: &Model, v: Fl) -> Fl {
        Ad4Cache::eval(self, model, v)
    }

    fn eval_intra(&self, model: &mut Model, v: Fl) -> Fl {
        Ad4Cache::eval_intra(self, model, v)
    }

    fn eval_deriv(&self, model: &mut Model, v: Fl) -> Fl {
        Ad4Cache::eval_deriv(self, model, v)
    }
}

impl GyrationRadiusModel for Model {
    fn gyration_radius(&self, ligand_index: usize) -> Fl {
        Model::gyration_radius(self, ligand_index)
    }
}

impl crate::conf_independent::ConfIndependentModel for Model {
    fn num_ligands(&self) -> usize {
        self.ligands.len()
    }
    fn ligand(&self, index: usize) -> crate::conf_independent::LigandInfo {
        let l = &self.ligands[index];
        crate::conf_independent::LigandInfo {
            begin: l.range.begin,
            end: l.range.end,
            degrees_of_freedom: l.degrees_of_freedom as Fl,
        }
    }
    fn ligand_length(&self, index: usize) -> usize {
        fn depth(branch: &crate::tree::Branch) -> usize {
            1 + branch.children.iter().map(depth).max().unwrap_or(0)
        }
        self.ligands[index]
            .body
            .children
            .iter()
            .map(depth)
            .max()
            .unwrap_or(0)
    }
    fn atom(&self, index: AtomIndex) -> &Atom {
        self.get_atom_ref(index)
    }
}

/// Immutable search-time topology shared across worker threads via `Arc`.
///
/// Holds flattened kinematics (with unscored XS hydrogens excluded), CSR pair
/// plans indexed in active-atom space, pre-resolved grid map types, heavy-atom
/// index lists for RMSD/gyration radius, and lazily shared receptor grid atoms.
#[derive(Debug)]
pub struct SearchTopology {
    pub kinematics: FlatKinematics,
    pair_plan: PairPlan,
    active_atoms: Arc<Vec<Atom>>,
    shared_grid_atoms: OnceLock<Arc<Vec<Atom>>>,
    active_xs_map_types: Vec<Option<u8>>,
    active_to_model: Vec<usize>,
    num_active_movable: usize,
    num_active_total: usize,
    initial_active_coords: Vec<Vec3>,
    heavy_active_indices: Vec<u32>,
    ligand_heavy_ranges: Vec<(u32, u32)>,
    ligand_heavy_indices: Vec<u32>,
    conf_size: ConfSize,
    atom_typing: AtomTyping,
}

impl SearchTopology {
    pub fn new(model: &Model, precalculate: &PrecalculateByAtom) -> Self {
        let num_movable = model.num_movable_atoms;
        let num_atoms = model.atoms.len();
        let nat_xs = num_atom_types(AtomTyping::Xs);

        let mut is_active_movable = vec![false; num_movable];
        if model.atom_typing_used != AtomTyping::Xs {
            is_active_movable.fill(true);
        } else {
            for (i, atom) in model.atoms[..num_movable].iter().enumerate() {
                if canonical_xs_map_type(atom.base.atom_type.xs).is_some_and(|t| t < nat_xs)
                    || atom.base.atom_type.el != EL_TYPE_H
                {
                    is_active_movable[i] = true;
                }
            }
        }

        // Guarantee every atom participating in any interacting pair is active,
        // including immobile atoms referenced by flexible-residue or glue pairs.
        let mut is_active_immobile = vec![false; num_atoms.saturating_sub(num_movable)];
        let mut mark_pair_atom = |idx: usize| {
            if idx < num_movable {
                is_active_movable[idx] = true;
            } else {
                is_active_immobile[idx - num_movable] = true;
            }
        };
        for ligand in &model.ligands {
            for pair in &ligand.pairs {
                mark_pair_atom(pair.a);
                mark_pair_atom(pair.b);
            }
        }
        for pair in model
            .inter_pairs
            .iter()
            .chain(&model.other_pairs)
            .chain(&model.glue_pairs)
        {
            mark_pair_atom(pair.a);
            mark_pair_atom(pair.b);
        }

        // Preserve ascending original index order so grid summation, pair ordering,
        // and per-node AtomRange contiguity remain 100% bit-exact.
        let mut model_to_active = vec![None; num_atoms];
        let mut active_to_model = Vec::new();
        let mut active_atoms_vec = Vec::new();
        let mut active_xs_map_types = Vec::new();
        let mut initial_active_coords = Vec::new();
        let mut heavy_active_indices = Vec::new();

        for i in 0..num_movable {
            if !is_active_movable[i] {
                continue;
            }
            let active_idx = active_to_model.len();
            model_to_active[i] = Some(active_idx);
            active_to_model.push(i);
            let src = &model.atoms[i];
            active_atoms_vec.push(Atom {
                base: src.base,
                coords: src.coords,
                bonds: Vec::new(),
            });
            let map_t = canonical_xs_map_type(src.base.atom_type.xs)
                .filter(|&t| t < nat_xs)
                .map(|t| t as u8);
            active_xs_map_types.push(map_t);
            initial_active_coords.push(model.coords[i]);
            if src.base.atom_type.el != EL_TYPE_H {
                heavy_active_indices
                    .push(u32::try_from(active_idx).expect("active index fits u32"));
            }
        }
        let num_active_movable = active_to_model.len();

        for i in num_movable..num_atoms {
            if !is_active_immobile[i - num_movable] {
                continue;
            }
            let active_idx = active_to_model.len();
            model_to_active[i] = Some(active_idx);
            active_to_model.push(i);
            initial_active_coords.push(model.coords[i]);
        }
        let num_active_total = active_to_model.len();

        let mut ligand_heavy_ranges = Vec::with_capacity(model.ligands.len());
        let mut ligand_heavy_indices = Vec::new();
        for ligand in &model.ligands {
            let start =
                u32::try_from(ligand_heavy_indices.len()).expect("ligand heavy offset fits u32");
            for i in ligand.range.begin..ligand.range.end {
                if model.atoms[i].base.atom_type.el != EL_TYPE_H {
                    let active_idx = model_to_active[i]
                        .expect("heavy ligand atom must be active in SearchTopology");
                    ligand_heavy_indices
                        .push(u32::try_from(active_idx).expect("active index fits u32"));
                }
            }
            let end =
                u32::try_from(ligand_heavy_indices.len()).expect("ligand heavy offset fits u32");
            ligand_heavy_ranges.push((start, end));
        }

        let ligand_bodies: Vec<&FlexibleBody> = model.ligands.iter().map(|l| &l.body).collect();
        let flex_branches: Vec<&MainBranch> = model.flex.iter().map(|r| &r.branch).collect();
        let kinematics = FlatKinematics::compile(
            &ligand_bodies,
            &flex_branches,
            &model.atoms,
            num_movable,
            &is_active_movable,
        );
        let pair_plan =
            PairPlan::new_active(model, precalculate, &model_to_active, num_active_total);
        let conf_size = model.get_size();

        Self {
            kinematics,
            pair_plan,
            active_atoms: Arc::new(active_atoms_vec),
            shared_grid_atoms: OnceLock::new(),
            active_xs_map_types,
            active_to_model,
            num_active_movable,
            num_active_total,
            initial_active_coords,
            heavy_active_indices,
            ligand_heavy_ranges,
            ligand_heavy_indices,
            conf_size,
            atom_typing: model.atom_typing_used,
        }
    }

    pub fn with_shared_grid_atoms(self, grid_atoms: Arc<Vec<Atom>>) -> Self {
        let _ = self.shared_grid_atoms.set(grid_atoms);
        self
    }

    #[inline(always)]
    pub fn num_active_movable(&self) -> usize {
        self.num_active_movable
    }

    #[inline(always)]
    pub fn num_active_total(&self) -> usize {
        self.num_active_total
    }

    #[inline(always)]
    pub fn active_xs_map_types(&self) -> &[Option<u8>] {
        &self.active_xs_map_types
    }

    #[inline(always)]
    pub fn active_to_model(&self) -> &[usize] {
        &self.active_to_model
    }

    #[inline(always)]
    pub fn conf_size(&self) -> &ConfSize {
        &self.conf_size
    }
}

pub struct SearchModel<'a, G> {
    pub model: Model,
    pub precalculate: &'a PrecalculateByAtom,
    pub grid: &'a G,
    topology: Arc<SearchTopology>,
    scratch_model: Model,
    frames: Vec<FlatFrame>,
    node_ft: Vec<ForceTorque>,
    is_cloned: bool,
}

impl<'a, G> SearchModel<'a, G> {
    pub fn new(mut model: Model, precalculate: &'a PrecalculateByAtom, grid: &'a G) -> Self {
        let topology = Arc::new(SearchTopology::new(&model, precalculate));
        // Zero inactive atom forces once so `self.model.minus_forces` matches
        // `Model::eval_deriv_with_grid` bit-for-bit on skipped hydrogens.
        for inactive in &topology.kinematics.inactive_atoms {
            model.minus_forces[inactive.model_atom_idx as usize] = ZERO_VEC;
        }
        let frames = topology.kinematics.initial_frames();
        let node_ft = vec![ForceTorque::default(); topology.kinematics.num_nodes()];
        let scratch_model = Model::new_search_scratch(
            topology.atom_typing,
            topology.num_active_movable,
            topology.initial_active_coords.clone(),
            vec![ZERO_VEC; topology.num_active_total],
            topology.active_atoms.clone(),
            None,
        );
        Self {
            model,
            precalculate,
            grid,
            topology,
            scratch_model,
            frames,
            node_ft,
            is_cloned: false,
        }
    }

    /// Creates a lightweight search worker directly from a shared `SearchTopology`
    /// without cloning a full `Model` (Wave 2 fast path).
    pub fn from_shared(
        topology: Arc<SearchTopology>,
        precalculate: &'a PrecalculateByAtom,
        grid: &'a G,
    ) -> Self {
        let frames = topology.kinematics.initial_frames();
        let node_ft = vec![ForceTorque::default(); topology.kinematics.num_nodes()];
        let shared_grid = topology.shared_grid_atoms.get().cloned();
        let scratch_model = Model::new_search_scratch(
            topology.atom_typing,
            topology.num_active_movable,
            topology.initial_active_coords.clone(),
            vec![ZERO_VEC; topology.num_active_total],
            topology.active_atoms.clone(),
            shared_grid,
        );
        Self {
            model: Model::new(topology.atom_typing),
            precalculate,
            grid,
            topology,
            scratch_model,
            frames,
            node_ft,
            is_cloned: true,
        }
    }

    #[inline(always)]
    pub fn topology(&self) -> &Arc<SearchTopology> {
        &self.topology
    }

    #[inline(always)]
    pub fn active_coords(&self) -> &[Vec3] {
        &self.scratch_model.coords
    }

    #[inline(always)]
    pub fn active_minus_forces(&self) -> &[Vec3] {
        &self.scratch_model.minus_forces
    }

    /// Copies heavy movable atom coordinates into `out`, reusing its capacity.
    #[inline]
    pub fn fill_heavy_atom_movable_coords(&self, out: &mut Vec<Vec3>) {
        out.clear();
        out.reserve(self.topology.heavy_active_indices.len());
        let coords = &self.scratch_model.coords;
        for &idx in &self.topology.heavy_active_indices {
            out.push(coords[idx as usize]);
        }
    }

    /// Reconstructs all movable coordinates (including skipped hydrogens) and
    /// ligand root frames into `target` from this worker's current state.
    pub fn sync_to_model(&self, target: &mut Model) {
        let active_coords = &self.scratch_model.coords;
        for (active_idx, &model_idx) in self.topology.active_to_model
            [..self.topology.num_active_movable]
            .iter()
            .enumerate()
        {
            target.coords[model_idx] = active_coords[active_idx];
        }
        self.topology
            .kinematics
            .sync_inactive_coords(&self.frames, &mut target.coords);
        for (lig_idx, &root_node) in self
            .topology
            .kinematics
            .ligand_root_nodes
            .iter()
            .enumerate()
        {
            target.ligands[lig_idx].body.node.atom_frame.frame =
                self.frames[root_node as usize].frame;
        }
    }

    /// Direct XS grid evaluation fast path using pre-resolved map indices (Wave 2).
    #[inline]
    pub fn eval_deriv_with_grids(
        &mut self,
        grids: &[Option<&Grid>],
        slope: Fl,
        v: Vec3,
        gradient: &mut Change,
    ) -> Fl {
        let mut e = 0.0;
        let coords = &self.scratch_model.coords;
        let forces = &mut self.scratch_model.minus_forces;
        for ((&map_t, &coord), force) in self
            .topology
            .active_xs_map_types
            .iter()
            .zip(coords)
            .zip(forces.iter_mut())
        {
            if let Some(t) = map_t {
                if let Some(grid) = grids[t as usize] {
                    let mut deriv = ZERO_VEC;
                    e += grid.evaluate_with_deriv(coord, slope, v[1], &mut deriv);
                    *force = deriv;
                } else {
                    *force = ZERO_VEC;
                }
            } else {
                *force = ZERO_VEC;
            }
        }
        for set in &self.topology.pair_plan.sets {
            e += set.eval_deriv(self.precalculate, v[set.v_index], coords, forces);
        }
        self.topology.kinematics.write_derivatives(
            &self.frames,
            coords,
            forces,
            &mut self.node_ft,
            gradient,
        );
        e
    }

    /// Approximate `--precision fast` evaluation path using `FastGrid` (`f32` voxels).
    #[inline]
    pub fn eval_deriv_with_fast_grids(
        &mut self,
        grids: &[Option<&FastGrid>],
        slope: Fl,
        v: Vec3,
        gradient: &mut Change,
    ) -> Fl {
        let mut e = 0.0;
        let coords = &self.scratch_model.coords;
        let forces = &mut self.scratch_model.minus_forces;
        for ((&map_t, &coord), force) in self
            .topology
            .active_xs_map_types
            .iter()
            .zip(coords)
            .zip(forces.iter_mut())
        {
            if let Some(t) = map_t {
                if let Some(grid) = grids[t as usize] {
                    let mut deriv = ZERO_VEC;
                    e += grid.evaluate_with_deriv(coord, slope, v[1], &mut deriv);
                    *force = deriv;
                } else {
                    *force = ZERO_VEC;
                }
            } else {
                *force = ZERO_VEC;
            }
        }
        for set in &self.topology.pair_plan.sets {
            e += set.eval_deriv(self.precalculate, v[set.v_index], coords, forces);
        }
        self.topology.kinematics.write_derivatives(
            &self.frames,
            coords,
            forces,
            &mut self.node_ft,
            gradient,
        );
        e
    }

    /// Approximate `--precision fast` evaluation path using `FastGrid` (`f32` voxels)
    /// and `FastPairTables` (`f32` pair-potential tables) with `F32x4` pair scratch buffers.
    #[inline]
    pub fn eval_deriv_with_fast_grids_and_pairs(
        &mut self,
        grids: &[Option<FastGrid>; XS_TYPE_SIZE],
        pair_tables: &FastPairTables,
        slope: Fl,
        v: Vec3,
        gradient: &mut Change,
        coords_f32: &mut [[f32; 4]],
        forces_f32: &mut [[f32; 4]],
    ) -> Fl {
        let mut e = 0.0;
        let coords = &self.scratch_model.coords;
        let forces = &mut self.scratch_model.minus_forces;
        for ((&map_t, &coord), force) in self
            .topology
            .active_xs_map_types
            .iter()
            .zip(coords)
            .zip(forces.iter_mut())
        {
            if let Some(t) = map_t {
                if let Some(grid) = &grids[t as usize] {
                    let mut deriv = ZERO_VEC;
                    e += grid.evaluate_with_deriv(coord, slope, v[1], &mut deriv);
                    *force = deriv;
                } else {
                    *force = ZERO_VEC;
                }
            } else {
                *force = ZERO_VEC;
            }
        }
        if !self.topology.pair_plan.sets.is_empty() && !coords.is_empty() {
            // Shift coordinates by `coords[0]` in f64 before casting to f32 so
            // relative pair vectors keep full 24-bit precision even at large coordinates.
            let origin = coords[0];
            for (dst, src) in coords_f32.iter_mut().zip(coords.iter()) {
                *dst = [
                    (src.data[0] - origin.data[0]) as f32,
                    (src.data[1] - origin.data[1]) as f32,
                    (src.data[2] - origin.data[2]) as f32,
                    0.0,
                ];
            }
            forces_f32.fill([0.0; 4]);
            for set in &self.topology.pair_plan.sets {
                e += set.eval_deriv_fast(pair_tables, v[set.v_index], coords_f32, forces_f32);
            }
            let n_mov = self.topology.num_active_movable;
            for (force, f32_force) in forces[..n_mov].iter_mut().zip(&forces_f32[..n_mov]) {
                force.data[0] += f32_force[0] as Fl;
                force.data[1] += f32_force[1] as Fl;
                force.data[2] += f32_force[2] as Fl;
            }
        }
        self.topology.kinematics.write_derivatives(
            &self.frames,
            coords,
            forces,
            &mut self.node_ft,
            gradient,
        );
        e
    }

    /// Returns heap bytes owned exclusively by this `SearchModel` instance
    /// (excluding shared `Arc<SearchTopology>` data).
    pub fn owned_scratch_heap_bytes(&self) -> usize {
        self.scratch_model.coords.capacity() * std::mem::size_of::<Vec3>()
            + self.scratch_model.minus_forces.capacity() * std::mem::size_of::<Vec3>()
            + self.scratch_model.atoms.capacity() * std::mem::size_of::<Atom>()
            + self.scratch_model.grid_atoms.capacity() * std::mem::size_of::<Atom>()
            + self.frames.capacity() * std::mem::size_of::<FlatFrame>()
            + self.node_ft.capacity() * std::mem::size_of::<ForceTorque>()
            + self.model.coords.capacity() * std::mem::size_of::<Vec3>()
            + self.model.minus_forces.capacity() * std::mem::size_of::<Vec3>()
            + self.model.atoms.capacity() * std::mem::size_of::<Atom>()
            + self.model.grid_atoms.capacity() * std::mem::size_of::<Atom>()
    }
}

impl<G> Clone for SearchModel<'_, G> {
    fn clone(&self) -> Self {
        // Lazily promote receptor `grid_atoms` into `Arc` once so `NonCache`
        // keeps working on clones while every clone allocates only tiny scratch buffers.
        let shared_grid = if let Some(shared) = self.topology.shared_grid_atoms.get() {
            Some(shared.clone())
        } else if !self.model.grid_atoms.is_empty() {
            Some(
                self.topology
                    .shared_grid_atoms
                    .get_or_init(|| Arc::new(self.model.grid_atoms.clone()))
                    .clone(),
            )
        } else {
            None
        };

        let scratch_model = Model::new_search_scratch(
            self.topology.atom_typing,
            self.topology.num_active_movable,
            self.scratch_model.coords.clone(),
            vec![ZERO_VEC; self.topology.num_active_total],
            self.topology.active_atoms.clone(),
            shared_grid,
        );
        Self {
            model: Model::new(self.topology.atom_typing),
            precalculate: self.precalculate,
            grid: self.grid,
            topology: self.topology.clone(),
            scratch_model,
            frames: self.frames.clone(),
            node_ft: vec![ForceTorque::default(); self.topology.kinematics.num_nodes()],
            is_cloned: true,
        }
    }
}

impl<G: IGrid<Model>> QuasiNewtonModel for SearchModel<'_, G> {
    #[inline]
    fn set_conf(&mut self, conf: &Conf) {
        self.topology
            .kinematics
            .set_conf(conf, &mut self.frames, &mut self.scratch_model.coords);
        if !self.is_cloned {
            let active_coords = &self.scratch_model.coords;
            for (active_idx, &model_idx) in self.topology.active_to_model
                [..self.topology.num_active_movable]
                .iter()
                .enumerate()
            {
                self.model.coords[model_idx] = active_coords[active_idx];
            }
            if !self.topology.kinematics.inactive_atoms.is_empty() {
                self.topology
                    .kinematics
                    .sync_inactive_coords(&self.frames, &mut self.model.coords);
            }
            for (lig_idx, &root_node) in self
                .topology
                .kinematics
                .ligand_root_nodes
                .iter()
                .enumerate()
            {
                self.model.ligands[lig_idx].body.node.atom_frame.frame =
                    self.frames[root_node as usize].frame;
            }
        }
    }

    #[inline]
    fn eval_deriv(&mut self, v: Vec3, gradient: &mut Change) -> Fl {
        // Same terms, in the same order, as `Model::eval_deriv_with_grid`.
        let mut e = if !self.is_cloned && self.scratch_model.shared_grid_atoms.is_none() {
            std::mem::swap(
                &mut self.model.grid_atoms,
                &mut self.scratch_model.grid_atoms,
            );
            let grid_e = self.grid.eval_deriv(&mut self.scratch_model, v[1]);
            std::mem::swap(
                &mut self.model.grid_atoms,
                &mut self.scratch_model.grid_atoms,
            );
            grid_e
        } else {
            self.grid.eval_deriv(&mut self.scratch_model, v[1])
        };

        let coords = &self.scratch_model.coords;
        let forces = &mut self.scratch_model.minus_forces;
        for set in &self.topology.pair_plan.sets {
            e += set.eval_deriv(self.precalculate, v[set.v_index], coords, forces);
        }
        self.topology.kinematics.write_derivatives(
            &self.frames,
            coords,
            forces,
            &mut self.node_ft,
            gradient,
        );

        if !self.is_cloned {
            for (active_idx, &model_idx) in self.topology.active_to_model.iter().enumerate() {
                self.model.minus_forces[model_idx] = forces[active_idx];
            }
        }
        e
    }
}

/// Fast-path curl scaling for `(energy, force)` matching `curl_with_derivative` bit-for-bit.
/// Bypasses the floating-point division whenever `energy <= 0.0` (~90% of pairs).
#[inline(always)]
fn curl_with_derivative_vec(energy: &mut Fl, derivative: &mut Vec3, v: Fl) {
    let e = *energy;
    if e > 0.0 && not_max(v) {
        let tmp = if v < EPSILON_FL { 0.0 } else { v / (v + e) };
        *energy = e * tmp;
        let scale = sqr(tmp);
        derivative.data[0] *= scale;
        derivative.data[1] *= scale;
        derivative.data[2] *= scale;
    }
}

#[derive(Debug, Clone, Copy)]
struct CompiledTarget {
    b: u32,
    /// Start of this pair's table in `PrecalculateByAtom`'s flat storage.
    table: u32,
}

/// One interacting-pair list compiled into CSR groups `(a, start, end)` in
/// evaluation order so the inner loop has no `a != current_a` branch and caches
/// both `coord_a` and `force_a` in registers.
#[derive(Debug)]
struct CompiledPairSet {
    groups: Vec<(u32, u32, u32)>,
    targets: Vec<CompiledTarget>,
    /// Which component of the curl vector `v` applies (0 = intra-ligand, 2 = others).
    v_index: usize,
    with_max_cutoff: bool,
    /// Every atom index in `groups`/`targets` is below this bound.
    atom_bound: usize,
}

/// The model's interacting pairs, in evaluation order, with table offsets
/// resolved once instead of on every energy evaluation.
#[derive(Debug)]
struct PairPlan {
    sets: Vec<CompiledPairSet>,
}

impl PairPlan {
    fn new_active(
        model: &Model,
        p: &PrecalculateByAtom,
        model_to_active: &[Option<usize>],
        num_active_total: usize,
    ) -> Self {
        let compile = |pairs: &[InteractingPair], v_index: usize, with_max_cutoff: bool| {
            let mut groups: Vec<(u32, u32, u32)> = Vec::new();
            let mut targets: Vec<CompiledTarget> = Vec::with_capacity(pairs.len());
            let mut atom_bound = 0usize;

            for pair in pairs {
                assert!(pair.a < pair.b && pair.b < model.coords.len());
                let active_a = model_to_active[pair.a].expect("pair.a must be active");
                let active_b = model_to_active[pair.b].expect("pair.b must be active");
                assert!(active_a < active_b && active_b < num_active_total);
                atom_bound = atom_bound.max(active_b + 1);
                let a_u32 = u32::try_from(active_a).expect("atom index fits u32");
                let b_u32 = u32::try_from(active_b).expect("atom index fits u32");
                let target_idx = u32::try_from(targets.len()).expect("target count fits u32");
                targets.push(CompiledTarget {
                    b: b_u32,
                    table: p.table_offset(pair.a, pair.b),
                });
                match groups.last_mut() {
                    Some(last) if last.0 == a_u32 => {
                        last.2 = target_idx + 1;
                    }
                    _ => {
                        groups.push((a_u32, target_idx, target_idx + 1));
                    }
                }
            }

            CompiledPairSet {
                groups,
                targets,
                v_index,
                with_max_cutoff,
                atom_bound,
            }
        };
        let mut sets = Vec::new();
        for ligand in &model.ligands {
            sets.push(compile(&ligand.pairs, 0, false));
        }
        sets.push(compile(&model.inter_pairs, 2, false));
        sets.push(compile(&model.other_pairs, 2, false));
        sets.push(compile(&model.glue_pairs, 2, true));
        sets.retain(|set| !set.targets.is_empty());
        Self { sets }
    }
}

/// Compact `f32` pair-potential lookup tables for `--precision fast` search mode.
///
/// Stores `(energy, dor)` in 8 bytes/entry (half the `f64` table size) to reduce
/// L1/L2 cache footprint during inner-loop pair evaluations.
#[derive(Debug, Clone)]
pub struct FastPairTables {
    smooth_f32: Vec<(f32, f32)>,
    factor: f32,
    cutoff_sqr: f32,
    max_cutoff_sqr: f32,
}

impl FastPairTables {
    pub fn from_precalculate(p: &PrecalculateByAtom) -> Self {
        let to_f32 = |x: Fl| x.clamp(-(f32::MAX as Fl), f32::MAX as Fl) as f32;
        let smooth_f32 = p
            .smooth_tables()
            .iter()
            .map(|&(e, dor)| (to_f32(e), to_f32(dor)))
            .collect();
        Self {
            smooth_f32,
            factor: p.factor() as f32,
            cutoff_sqr: p.cutoff_sqr() as f32,
            max_cutoff_sqr: p.max_cutoff_sqr() as f32,
        }
    }

    #[inline(always)]
    pub fn smooth_tables(&self) -> &[(f32, f32)] {
        &self.smooth_f32
    }

    #[inline(always)]
    pub fn factor(&self) -> f32 {
        self.factor
    }

    #[inline(always)]
    pub fn cutoff_sqr(&self) -> f32 {
        self.cutoff_sqr
    }

    #[inline(always)]
    pub fn max_cutoff_sqr(&self) -> f32 {
        self.max_cutoff_sqr
    }
}

/// Pre-resolved bit-exact Vina/Vinardo (`Cache`) search model.
///
/// Wraps a lightweight `SearchModel<'a, Cache>` created via `SearchModel::from_shared`
/// together with pre-resolved `[Option<&'a Grid>; XS_TYPE_SIZE]` references and `slope`,
/// bypassing `DockingGrid` enum dispatch, `Cache::eval_deriv`'s per-atom `Atom` scan,
/// `canonical_xs_map_type`, and single-thread `!is_cloned` model sync overhead.
#[derive(Clone)]
pub struct ExactCacheSearchModel<'a> {
    inner: SearchModel<'a, Cache>,
    grids: [Option<&'a Grid>; XS_TYPE_SIZE],
    slope: Fl,
}

impl<'a> ExactCacheSearchModel<'a> {
    pub fn new(model: &Model, precalculate: &'a PrecalculateByAtom, cache: &'a Cache) -> Self {
        let topology = Arc::new(SearchTopology::new(model, precalculate));
        Self::from_shared(topology, precalculate, cache)
    }

    pub fn from_shared(
        topology: Arc<SearchTopology>,
        precalculate: &'a PrecalculateByAtom,
        cache: &'a Cache,
    ) -> Self {
        let inner = SearchModel::from_shared(topology, precalculate, cache);
        let grids = std::array::from_fn(|t| cache.grid_for_type(t));
        Self {
            inner,
            grids,
            slope: cache.slope(),
        }
    }

    #[inline(always)]
    pub fn topology(&self) -> &Arc<SearchTopology> {
        self.inner.topology()
    }

    #[inline(always)]
    pub fn active_coords(&self) -> &[Vec3] {
        self.inner.active_coords()
    }

    #[inline(always)]
    pub fn active_minus_forces(&self) -> &[Vec3] {
        self.inner.active_minus_forces()
    }

    pub fn owned_scratch_heap_bytes(&self) -> usize {
        self.inner.owned_scratch_heap_bytes()
    }
}

impl GyrationRadiusModel for ExactCacheSearchModel<'_> {
    #[inline]
    fn gyration_radius(&self, index: usize) -> Fl {
        self.inner.gyration_radius(index)
    }
}

impl QuasiNewtonModel for ExactCacheSearchModel<'_> {
    #[inline]
    fn set_conf(&mut self, conf: &Conf) {
        self.inner.set_conf(conf);
    }

    #[inline]
    fn eval_deriv(&mut self, v: Vec3, gradient: &mut Change) -> Fl {
        self.inner
            .eval_deriv_with_grids(&self.grids, self.slope, v, gradient)
    }
}

impl MonteCarloModel for ExactCacheSearchModel<'_> {
    #[inline]
    fn size(&self) -> ConfSize {
        self.inner.size()
    }

    #[inline]
    fn heavy_atom_movable_coords(&self) -> Vec<Vec3> {
        self.inner.heavy_atom_movable_coords()
    }

    #[inline]
    fn fill_heavy_atom_movable_coords(&self, out: &mut Vec<Vec3>) {
        self.inner.fill_heavy_atom_movable_coords(out);
    }
}

/// High-throughput `--precision fast` Vina/Vinardo search model.
///
/// Shares `f32` affinity grids (`Arc<[Option<FastGrid>; XS_TYPE_SIZE]>`) and
/// `f32` pair-potential tables (`Arc<FastPairTables>`) across worker threads,
/// while each worker clones only lightweight `SearchModel` scratch buffers.
#[derive(Clone)]
pub struct FastCacheSearchModel<'a> {
    inner: SearchModel<'a, Cache>,
    grids: Arc<[Option<FastGrid>; XS_TYPE_SIZE]>,
    pair_tables: Arc<FastPairTables>,
    slope: Fl,
    coords_f32: Vec<[f32; 4]>,
    forces_f32: Vec<[f32; 4]>,
}

impl<'a> FastCacheSearchModel<'a> {
    pub fn new(model: &Model, precalculate: &'a PrecalculateByAtom, cache: &'a Cache) -> Self {
        let topology = Arc::new(SearchTopology::new(model, precalculate));
        let mut active_types = [false; XS_TYPE_SIZE];
        for &map_t in topology.active_xs_map_types() {
            if let Some(t) = map_t {
                active_types[t as usize] = true;
            }
        }
        let grids = Arc::new(std::array::from_fn(|t| {
            if active_types[t] {
                cache.grid_for_type(t).map(FastGrid::from_grid)
            } else {
                None
            }
        }));
        let pair_tables = Arc::new(FastPairTables::from_precalculate(precalculate));
        Self::from_shared(topology, precalculate, cache, grids, pair_tables)
    }

    pub fn from_shared(
        topology: Arc<SearchTopology>,
        precalculate: &'a PrecalculateByAtom,
        cache: &'a Cache,
        grids: Arc<[Option<FastGrid>; XS_TYPE_SIZE]>,
        pair_tables: Arc<FastPairTables>,
    ) -> Self {
        let n_active = topology.num_active_total();
        let inner = SearchModel::from_shared(topology, precalculate, cache);
        Self {
            inner,
            grids,
            pair_tables,
            slope: cache.slope(),
            coords_f32: vec![[0.0; 4]; n_active],
            forces_f32: vec![[0.0; 4]; n_active],
        }
    }

    #[inline(always)]
    pub fn topology(&self) -> &Arc<SearchTopology> {
        self.inner.topology()
    }

    #[inline(always)]
    pub fn pair_tables(&self) -> &Arc<FastPairTables> {
        &self.pair_tables
    }

    #[inline(always)]
    pub fn grids(&self) -> &Arc<[Option<FastGrid>; XS_TYPE_SIZE]> {
        &self.grids
    }

    pub fn owned_scratch_heap_bytes(&self) -> usize {
        self.inner.owned_scratch_heap_bytes()
            + self.coords_f32.capacity() * std::mem::size_of::<[f32; 4]>()
            + self.forces_f32.capacity() * std::mem::size_of::<[f32; 4]>()
    }
}

impl GyrationRadiusModel for FastCacheSearchModel<'_> {
    #[inline]
    fn gyration_radius(&self, index: usize) -> Fl {
        self.inner.gyration_radius(index)
    }
}

impl QuasiNewtonModel for FastCacheSearchModel<'_> {
    #[inline]
    fn set_conf(&mut self, conf: &Conf) {
        self.inner.set_conf(conf);
    }

    #[inline]
    fn eval_deriv(&mut self, v: Vec3, gradient: &mut Change) -> Fl {
        self.inner.eval_deriv_with_fast_grids_and_pairs(
            &self.grids,
            &self.pair_tables,
            self.slope,
            v,
            gradient,
            &mut self.coords_f32,
            &mut self.forces_f32,
        )
    }
}

impl MonteCarloModel for FastCacheSearchModel<'_> {
    #[inline]
    fn size(&self) -> ConfSize {
        self.inner.size()
    }

    #[inline]
    fn heavy_atom_movable_coords(&self) -> Vec<Vec3> {
        self.inner.heavy_atom_movable_coords()
    }

    #[inline]
    fn fill_heavy_atom_movable_coords(&self, out: &mut Vec<Vec3>) {
        self.inner.fill_heavy_atom_movable_coords(out);
    }
}

impl CompiledPairSet {
    /// Bit-identical to `eval_interacting_pairs_deriv` over the same pairs.
    #[inline]
    fn eval_deriv(
        &self,
        p: &PrecalculateByAtom,
        v: Fl,
        coords: &[Vec3],
        forces: &mut [Vec3],
    ) -> Fl {
        let cutoff_sqr = if self.with_max_cutoff {
            p.max_cutoff_sqr()
        } else {
            p.cutoff_sqr()
        };
        debug_assert!(cutoff_sqr <= p.max_cutoff_sqr());
        assert!(self.atom_bound <= coords.len() && self.atom_bound <= forces.len());
        let (smooth, factor) = (p.smooth_tables(), p.factor());
        let mut e = 0.0;
        for &(a_u32, start, end) in &self.groups {
            let a = a_u32 as usize;
            // SAFETY: every `a` in `groups` is < atom_bound <= coords.len(), forces.len().
            let coord_a = unsafe { *coords.get_unchecked(a) };
            let mut force_a = unsafe { *forces.get_unchecked(a) };
            // SAFETY: `start..end` was built from `self.targets.len()`.
            let group_targets = unsafe { self.targets.get_unchecked(start as usize..end as usize) };
            for target in group_targets {
                let b = target.b as usize;
                // SAFETY: b < atom_bound <= coords.len().
                let r = unsafe { *coords.get_unchecked(b) } - coord_a;
                let r2 = r.norm_sqr();
                if r2 < cutoff_sqr {
                    let r2_factored = factor * r2;
                    let i1 = r2_factored as usize;
                    let rem = r2_factored - r2_factored.floor();
                    let base = target.table as usize + i1;
                    // SAFETY: r2 < cutoff_sqr <= max_cutoff_sqr, so i1 + 1 < n, the
                    // per-table length, and `table` addresses a whole table.
                    let (p1, p2) =
                        unsafe { (*smooth.get_unchecked(base), *smooth.get_unchecked(base + 1)) };
                    let v1 = F64x2::from_array([p1.0, p1.1]);
                    let v2 = F64x2::from_array([p2.0, p2.1]);
                    let interp = v1.add(F64x2::splat(rem).mul(v2.sub(v1)));
                    let mut pair_e = interp.lo();
                    let dor = interp.hi();
                    let mut force = dor * r;
                    curl_with_derivative_vec(&mut pair_e, &mut force, v);
                    e += pair_e;
                    force_a -= force;
                    // SAFETY: b < atom_bound <= forces.len(); b != a since a < b.
                    unsafe { *forces.get_unchecked_mut(b) += force };
                }
            }
            // SAFETY: a < atom_bound <= forces.len().
            unsafe { *forces.get_unchecked_mut(a) = force_a };
        }
        e
    }

    /// Approximate `--precision fast` pair evaluation using `f32` lookup tables
    /// (`FastPairTables`) and `F32x4` SIMD vector force updates.
    #[inline]
    fn eval_deriv_fast(
        &self,
        tables: &FastPairTables,
        v: Fl,
        coords_f32: &[[f32; 4]],
        forces_f32: &mut [[f32; 4]],
    ) -> Fl {
        let cutoff_sqr = if self.with_max_cutoff {
            tables.max_cutoff_sqr
        } else {
            tables.cutoff_sqr
        };
        assert!(self.atom_bound <= coords_f32.len() && self.atom_bound <= forces_f32.len());
        let smooth = &tables.smooth_f32;
        let factor = tables.factor;
        let curl_enabled = not_max(v);
        let v_f32 = v as f32;
        let v_tiny = v < EPSILON_FL;
        let mut e = 0.0_f32;
        for &(a_u32, start, end) in &self.groups {
            let a = a_u32 as usize;
            // SAFETY: every `a` in `groups` is < atom_bound <= coords_f32.len(), forces_f32.len().
            let coord_a = F32x4::from_array(unsafe { *coords_f32.get_unchecked(a) });
            let mut force_a = F32x4::from_array(unsafe { *forces_f32.get_unchecked(a) });
            // SAFETY: `start..end` was built from `self.targets.len()`.
            let group_targets = unsafe { self.targets.get_unchecked(start as usize..end as usize) };
            for target in group_targets {
                let b = target.b as usize;
                // SAFETY: b < atom_bound <= coords_f32.len().
                let r = F32x4::from_array(unsafe { *coords_f32.get_unchecked(b) }).sub(coord_a);
                let r_sq = r.mul(r).to_array();
                let r2 = r_sq[0] + r_sq[1] + r_sq[2];
                if r2 < cutoff_sqr {
                    let r2_factored = factor * r2;
                    let i1 = r2_factored as usize;
                    let rem = r2_factored - r2_factored.floor();
                    let base = target.table as usize + i1;
                    debug_assert!(base + 1 < smooth.len());
                    // SAFETY: `r2 < cutoff_sqr` guarantees `i1 + 1 < table_len`
                    // (`PrecalculateByAtom` pads tables by `+ 3`) and `table` addresses a valid table.
                    let (p1, p2) =
                        unsafe { (*smooth.get_unchecked(base), *smooth.get_unchecked(base + 1)) };
                    let mut pair_e = rem.mul_add(p2.0 - p1.0, p1.0);
                    let mut dor = rem.mul_add(p2.1 - p1.1, p1.1);
                    if pair_e > 0.0 && curl_enabled {
                        let tmp = if v_tiny {
                            0.0_f32
                        } else {
                            v_f32 / (v_f32 + pair_e)
                        };
                        pair_e *= tmp;
                        dor *= tmp * tmp;
                    }
                    let f = r.mul(F32x4::splat(dor));
                    e += pair_e;
                    force_a = force_a.sub(f);
                    // SAFETY: b < atom_bound <= forces_f32.len(); b != a since a < b.
                    let fb = unsafe { forces_f32.get_unchecked_mut(b) };
                    *fb = F32x4::from_array(*fb).add(f).to_array();
                }
            }
            // SAFETY: a < atom_bound <= forces_f32.len().
            unsafe { *forces_f32.get_unchecked_mut(a) = force_a.to_array() };
        }
        e as Fl
    }
}

impl<G> GyrationRadiusModel for SearchModel<'_, G> {
    #[inline]
    fn gyration_radius(&self, index: usize) -> Fl {
        let root_node = self.topology.kinematics.ligand_root_nodes[index] as usize;
        let origin = self.frames[root_node].frame.origin();
        let (start, end) = self.topology.ligand_heavy_ranges[index];
        let indices = &self.topology.ligand_heavy_indices[start as usize..end as usize];
        if indices.is_empty() {
            return 0.0;
        }
        let coords = &self.scratch_model.coords;
        let mut acc = 0.0;
        for &active_idx in indices {
            acc += vec_distance_sqr(coords[active_idx as usize], origin);
        }
        (acc / indices.len() as Fl).sqrt()
    }
}
impl<G: IGrid<Model>> MonteCarloModel for SearchModel<'_, G> {
    #[inline]
    fn size(&self) -> ConfSize {
        self.topology.conf_size.clone()
    }
    #[inline]
    fn heavy_atom_movable_coords(&self) -> Vec<Vec3> {
        let mut out = Vec::with_capacity(self.topology.heavy_active_indices.len());
        self.fill_heavy_atom_movable_coords(&mut out);
        out
    }
    #[inline]
    fn fill_heavy_atom_movable_coords(&self, out: &mut Vec<Vec3>) {
        SearchModel::fill_heavy_atom_movable_coords(self, out);
    }
}

pub fn eval_interacting_pairs(
    p: &PrecalculateByAtom,
    v: Fl,
    pairs: &[InteractingPair],
    coords: &[Vec3],
    with_max_cutoff: bool,
) -> Fl {
    let cutoff_sqr = if with_max_cutoff {
        p.max_cutoff_sqr()
    } else {
        p.cutoff_sqr()
    };
    let mut e = 0.0;
    for pair in pairs {
        let r2 = vec_distance_sqr(coords[pair.a], coords[pair.b]);
        if r2 < cutoff_sqr {
            let mut tmp = p.eval_fast(pair.a, pair.b, r2);
            curl(&mut tmp, v);
            e += tmp;
        }
    }
    e
}

pub fn eval_interacting_pairs_deriv(
    p: &PrecalculateByAtom,
    v: Fl,
    pairs: &[InteractingPair],
    coords: &[Vec3],
    forces: &mut [Vec3],
    with_max_cutoff: bool,
) -> Fl {
    let cutoff_sqr = if with_max_cutoff {
        p.max_cutoff_sqr()
    } else {
        p.cutoff_sqr()
    };
    let mut e = 0.0;
    for pair in pairs {
        let r = coords[pair.b] - coords[pair.a];
        let r2 = r.norm_sqr();
        if r2 < cutoff_sqr {
            let (mut pair_e, dor) = p.eval_deriv(pair.a, pair.b, r2);
            let mut force = dor * r;
            curl_with_derivative(&mut pair_e, &mut force, v);
            e += pair_e;
            forces[pair.a] -= force;
            forces[pair.b] += force;
        }
    }
    e
}

pub fn pairwise_clash_penalty(r: Fl, covalent_r: Fl) -> Fl {
    assert!(r >= 0.0);
    assert!(covalent_r > crate::common::EPSILON_FL);
    let x = r / covalent_r;
    if x > 2.0 {
        0.0
    } else {
        1.0 - sqr(x) / 4.0
    }
}

pub fn coords_to_pdbqt_string(coords: Vec3, line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    push_pdbqt_coords_line(&mut out, coords, line);
    out
}

#[inline]
fn push_pdbqt_coords_line(out: &mut String, coords: Vec3, line: &str) {
    assert!(line.len() >= 54);
    out.push_str(&line[..30]);
    let _ = write!(out, "{:8.3}{:8.3}{:8.3}", coords[0], coords[1], coords[2]);
    out.push_str(&line[54..]);
}

#[inline(always)]
fn cg_bit(ad: usize) -> u8 {
    match ad {
        AD_TYPE_CG0 => 1 << 0,
        AD_TYPE_CG1 => 1 << 1,
        AD_TYPE_CG2 => 1 << 2,
        AD_TYPE_CG3 => 1 << 3,
        _ => 0,
    }
}

fn flexible_body_atom_range(body: &FlexibleBody) -> crate::tree::AtomRange {
    let mut range = body.node.atom_frame.range;
    for child in &body.children {
        let child_range = branch_atom_range(child);
        range.begin = range.begin.min(child_range.begin);
        range.end = range.end.max(child_range.end);
    }
    range
}

fn branch_atom_range(branch: &crate::tree::Branch) -> crate::tree::AtomRange {
    let mut range = branch.node.axis_frame.atom_frame.range;
    for child in &branch.children {
        let child_range = branch_atom_range(child);
        range.begin = range.begin.min(child_range.begin);
        range.end = range.end.max(child_range.end);
    }
    range
}

fn matches_glue_pair(t1: usize, t2: usize) -> bool {
    matches!(
        (t1, t2),
        (AD_TYPE_CG0, AD_TYPE_G0)
            | (AD_TYPE_G0, AD_TYPE_CG0)
            | (AD_TYPE_CG1, AD_TYPE_G1)
            | (AD_TYPE_G1, AD_TYPE_CG1)
            | (AD_TYPE_CG2, AD_TYPE_G2)
            | (AD_TYPE_G2, AD_TYPE_CG2)
            | (AD_TYPE_CG3, AD_TYPE_G3)
            | (AD_TYPE_G3, AD_TYPE_CG3)
    )
}

fn unmatched_closure_dummy(t1: usize, t2: usize) -> bool {
    matches!(
        (t1, t2),
        (AD_TYPE_G0, t) if t != AD_TYPE_CG0
    ) || matches!((t1, t2), (t, AD_TYPE_G0) if t != AD_TYPE_CG0)
        || matches!((t1, t2), (AD_TYPE_G1, t) if t != AD_TYPE_CG1)
        || matches!((t1, t2), (t, AD_TYPE_G1) if t != AD_TYPE_CG1)
        || matches!((t1, t2), (AD_TYPE_G2, t) if t != AD_TYPE_CG2)
        || matches!((t1, t2), (t, AD_TYPE_G2) if t != AD_TYPE_CG2)
        || matches!((t1, t2), (AD_TYPE_G3, t) if t != AD_TYPE_CG3)
        || matches!((t1, t2), (t, AD_TYPE_G3) if t != AD_TYPE_CG3)
}

fn mobility_i(i: usize, j: usize) -> (usize, usize) {
    if i < j {
        (i, j)
    } else {
        (j, i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom_type::AtomType;
    use crate::common::{eq_fl, eq_vec};
    use crate::conf::RigidConf;
    use crate::quaternion::QT_IDENTITY;
    use crate::tree::{Heterotree, RigidBody};

    fn typed_atom(el: usize, ad: usize, xs: usize, coords: Vec3) -> Atom {
        let mut atom = Atom {
            coords,
            ..Atom::default()
        };
        atom.base.atom_type = AtomType { el, ad, xs, sy: 0 };
        atom
    }

    #[test]
    fn model_basic_queries_match_reference_shape() {
        let mut model = Model::default();
        model.push_atom(
            typed_atom(EL_TYPE_C, AD_TYPE_C, XS_TYPE_C_H, Vec3::new(0.0, 0.0, 0.0)),
            true,
        );
        model.push_atom(
            typed_atom(EL_TYPE_O, AD_TYPE_OA, XS_TYPE_O_A, Vec3::new(2.0, 0.0, 0.0)),
            true,
        );
        model.ligands.push(Ligand {
            body: Heterotree::new(RigidBody::new(ZERO_VEC, 0, 2)),
            range: crate::tree::AtomRange::new(0, 2),
            degrees_of_freedom: 6,
            pairs: Vec::new(),
            context: Vec::new(),
        });
        assert_eq!(model.num_movable_atoms(), 2);
        assert!(model.is_atom_in_ligand(1));
        assert_eq!(model.find_ligand(1), Some(0));
        assert!(eq_vec(model.center(), Vec3::new(1.0, 0.0, 0.0)));
        assert_eq!(
            model.get_movable_atom_types(AtomTyping::Xs),
            vec![XS_TYPE_C_H, XS_TYPE_O_A]
        );
    }

    #[test]
    fn set_updates_ligand_coordinates_from_conf() {
        let mut model = Model::default();
        model.push_atom(
            typed_atom(EL_TYPE_C, AD_TYPE_C, XS_TYPE_C_H, Vec3::new(1.0, 0.0, 0.0)),
            true,
        );
        model.ligands.push(Ligand {
            body: Heterotree::new(RigidBody::new(ZERO_VEC, 0, 1)),
            range: crate::tree::AtomRange::new(0, 1),
            degrees_of_freedom: 6,
            pairs: Vec::new(),
            context: Vec::new(),
        });
        let mut conf = model.get_initial_conf();
        conf.ligands[0].rigid = RigidConf {
            position: Vec3::new(5.0, 0.0, 0.0),
            orientation: QT_IDENTITY,
        };
        model.set(&conf);
        assert!(eq_vec(model.coords[0], Vec3::new(6.0, 0.0, 0.0)));
    }

    #[test]
    fn interaction_pair_evaluation_uses_atom_precalculate_indices() {
        let pair = InteractingPair::new(0, 0, 1);
        let coords = [ZERO_VEC, Vec3::new(2.0, 0.0, 0.0)];
        let mut forces = vec![ZERO_VEC; 2];
        let mut fake = Model::default();
        fake.push_atom(
            typed_atom(EL_TYPE_C, AD_TYPE_C, XS_TYPE_C_H, coords[0]),
            true,
        );
        fake.push_atom(
            typed_atom(EL_TYPE_C, AD_TYPE_C, XS_TYPE_C_H, coords[1]),
            true,
        );
        let sf = crate::scoring_function::ScoringFunction::new(
            crate::scoring_function::ScoringFunctionChoice::Vina,
            vec![0.0; 6],
        );
        let p = PrecalculateByAtom::new(&sf, &fake, 1000.0, 16.0);
        assert!(eq_fl(
            eval_interacting_pairs(&p, 1000.0, &[pair], &coords, false),
            0.0
        ));
        assert!(eq_fl(
            eval_interacting_pairs_deriv(&p, 1000.0, &[pair], &coords, &mut forces, false),
            0.0
        ));
    }

    #[test]
    fn pdbqt_coord_rewrite_matches_fixed_columns() {
        let line = "ATOM      1  C   LIG A   1       0.000   0.000   0.000  0.00  0.00    +0.000 C";
        let out = coords_to_pdbqt_string(Vec3::new(1.25, -2.5, 3.75), line);
        assert_eq!(&out[30..54], "   1.250  -2.500   3.750");
    }

    fn example_fixture(path: &str) -> String {
        format!(
            "{}/../../reference/example/{path}",
            env!("CARGO_MANIFEST_DIR")
        )
    }

    fn vina_scoring() -> crate::scoring_function::ScoringFunction {
        crate::scoring_function::ScoringFunction::new(
            crate::scoring_function::ScoringFunctionChoice::Vina,
            vec![
                -0.035579,
                -0.005156,
                0.840245,
                -0.035069,
                -0.587439,
                50.0,
                5.0 * 0.05846 / 0.1 - 1.0,
            ],
        )
    }

    fn grid_dims_from_center_size(
        center: Vec3,
        size: Vec3,
        spacing: Fl,
    ) -> crate::grid_dim::GridDims {
        let mut gd = [crate::grid_dim::GridDim::disabled(); 3];
        for i in 0..3 {
            let n = (size[i] / spacing).ceil() as usize;
            let span = n as Fl * spacing;
            gd[i] =
                crate::grid_dim::GridDim::new(center[i] - 0.5 * span, center[i] + 0.5 * span, n);
        }
        gd
    }

    #[test]
    fn curl_with_derivative_vec_matches_reference_bitwise() {
        let energies = [-100.0, -1.5, -0.0, 0.0, 1e-12, 0.5, 10.0, 1e6, 1e15];
        let vs = [0.0, 1e-18, 1e-10, 1.5, 10.0, 1000.0, MAX_FL];
        let base_deriv = Vec3::new(-3.25, 0.0, 7.125);
        for &e0 in &energies {
            for &v in &vs {
                let mut e_ref = e0;
                let mut d_ref = base_deriv;
                curl_with_derivative(&mut e_ref, &mut d_ref, v);

                let mut e_fast = e0;
                let mut d_fast = base_deriv;
                curl_with_derivative_vec(&mut e_fast, &mut d_fast, v);

                assert_eq!(e_fast.to_bits(), e_ref.to_bits(), "e={e0}, v={v}");
                assert_eq!(
                    d_fast.data.map(Fl::to_bits),
                    d_ref.data.map(Fl::to_bits),
                    "e={e0}, v={v}"
                );
            }
        }
    }

    #[test]
    fn search_model_and_clone_match_model_bitwise_on_1iep_cache_and_non_cache() {
        use crate::parse_pdbqt::{parse_ligand_pdbqt_from_file, parse_receptor_pdbqt};
        use crate::precalculate::Precalculate;
        use crate::random::Rng64;

        let mut model = parse_receptor_pdbqt(
            &example_fixture("basic_docking/solution/1iep_receptor.pdbqt"),
            "",
            AtomTyping::Xs,
        )
        .unwrap();
        let ligand = parse_ligand_pdbqt_from_file(
            &example_fixture("basic_docking/solution/1iep_ligand.pdbqt"),
            AtomTyping::Xs,
        )
        .unwrap();
        model.append(&ligand);

        let sf = vina_scoring();
        let p_atom = PrecalculateByAtom::new(&sf, &model, MAX_FL, 32.0);
        let p_type = Precalculate::new(&sf, MAX_FL, 32.0);
        let gd = grid_dims_from_center_size(
            Vec3::new(15.19, 53.903, 16.917),
            Vec3::new(20.0, 20.0, 20.0),
            0.375,
        );
        let mut cache = Cache::with_dims(gd, 1e6);
        let types = model.get_movable_atom_types(AtomTyping::Xs);
        cache.populate_with_threads(&model, &p_type, &types, 2);
        let non_cache = NonCache::new(&model, gd, p_type, 1e6);

        let mut search = SearchModel::new(model.clone(), &p_atom, &cache);
        // 1iep ligand has polar hydrogens; active search atoms must skip them.
        assert!(
            search.topology().num_active_movable() < model.num_movable_atoms(),
            "expected unscored hydrogens to be skipped: active={} vs total={}",
            search.topology().num_active_movable(),
            model.num_movable_atoms()
        );

        let mut cloned = search.clone();
        assert!(
            cloned.owned_scratch_heap_bytes() < 5120,
            "cloned SearchModel scratch too large: {} bytes",
            cloned.owned_scratch_heap_bytes()
        );

        let mut from_shared = SearchModel::from_shared(search.topology().clone(), &p_atom, &cache);

        let mut nc_search = SearchModel::new(model.clone(), &p_atom, &non_cache);
        let mut nc_cloned = nc_search.clone();
        assert!(nc_cloned.owned_scratch_heap_bytes() < 5120);

        // Prepare FastGrid array for --precision fast parity check.
        let exact_grids: Vec<Option<&Grid>> =
            (0..XS_TYPE_SIZE).map(|t| cache.grid_for_type(t)).collect();
        let owned_fast_grids: Vec<Option<FastGrid>> = exact_grids
            .iter()
            .map(|g| g.map(FastGrid::from_grid))
            .collect();
        let fast_grids: Vec<Option<&FastGrid>> =
            owned_fast_grids.iter().map(|g| g.as_ref()).collect();

        let size = model.get_size();
        let (c1, c2) = (cache.corner1(), cache.corner2());
        let mut rng = Rng64::new(17);
        let mut reference = model.clone();

        for k in 0..50 {
            let mut conf = Conf::new(&size);
            conf.randomize(c1, c2, &mut rng);
            let hunt = if k % 2 == 0 {
                Vec3::new(1000.0, 1000.0, 1000.0)
            } else {
                Vec3::new(10.0, 10.0, 10.0)
            };

            let mut g_ref = Change::new(&size);
            let mut g_s = Change::new(&size);
            let mut g_c = Change::new(&size);
            let mut g_sh = Change::new(&size);
            let mut g_direct = Change::new(&size);
            let mut g_f32 = Change::new(&size);

            reference.set(&conf);
            let e_ref = reference.eval_deriv_with_grid(&p_atom, &cache, hunt, &mut g_ref);

            search.set_conf(&conf);
            let e_s = search.eval_deriv(hunt, &mut g_s);

            cloned.set_conf(&conf);
            let e_c = cloned.eval_deriv(hunt, &mut g_c);

            from_shared.set_conf(&conf);
            let e_sh = from_shared.eval_deriv(hunt, &mut g_sh);
            let e_direct =
                from_shared.eval_deriv_with_grids(&exact_grids, 1e6, hunt, &mut g_direct);
            let e_f32 = from_shared.eval_deriv_with_fast_grids(&fast_grids, 1e6, hunt, &mut g_f32);

            assert_eq!(e_s.to_bits(), e_ref.to_bits(), "search cache e at {k}");
            assert_eq!(g_s, g_ref, "search cache g at {k}");
            assert_eq!(e_c.to_bits(), e_ref.to_bits(), "cloned cache e at {k}");
            assert_eq!(g_c, g_ref, "cloned cache g at {k}");
            assert_eq!(
                e_sh.to_bits(),
                e_ref.to_bits(),
                "from_shared cache e at {k}"
            );
            assert_eq!(g_sh, g_ref, "from_shared cache g at {k}");
            assert_eq!(e_direct.to_bits(), e_ref.to_bits(), "direct grids e at {k}");
            assert_eq!(g_direct, g_ref, "direct grids g at {k}");
            assert!(
                (e_f32 - e_ref).abs() < 1e-3,
                "fast_grids e diff too large at {k}: {e_f32} vs {e_ref}"
            );

            // Gyration radius and heavy atom coordinates match bit-for-bit.
            assert_eq!(
                cloned.gyration_radius(0).to_bits(),
                reference.gyration_radius(0).to_bits()
            );
            assert_eq!(
                cloned.heavy_atom_movable_coords(),
                reference.get_heavy_atom_movable_coords()
            );

            // Synced model coordinates (including skipped hydrogens) match bit-for-bit.
            assert!(search
                .model
                .coords
                .iter()
                .zip(&reference.coords)
                .all(|(a, b)| a.data.map(Fl::to_bits) == b.data.map(Fl::to_bits)));

            // NonCache parity on both uncloned and cloned SearchModel!
            let mut g_nc_ref = Change::new(&size);
            let mut g_nc_s = Change::new(&size);
            let mut g_nc_c = Change::new(&size);
            let e_nc_ref = reference.eval_deriv_with_grid(&p_atom, &non_cache, hunt, &mut g_nc_ref);
            nc_search.set_conf(&conf);
            let e_nc_s = nc_search.eval_deriv(hunt, &mut g_nc_s);
            nc_cloned.set_conf(&conf);
            let e_nc_c = nc_cloned.eval_deriv(hunt, &mut g_nc_c);

            assert_eq!(e_nc_s.to_bits(), e_nc_ref.to_bits(), "non_cache e at {k}");
            assert_eq!(g_nc_s, g_nc_ref, "non_cache g at {k}");
            assert_eq!(
                e_nc_c.to_bits(),
                e_nc_ref.to_bits(),
                "cloned non_cache e at {k}"
            );
            assert_eq!(g_nc_c, g_nc_ref, "cloned non_cache g at {k}");
        }
    }

    #[test]
    fn search_model_matches_model_bitwise_on_flexible_and_macrocycle() {
        use crate::parse_pdbqt::{parse_ligand_pdbqt_from_file, parse_receptor_pdbqt};
        use crate::precalculate::Precalculate;
        use crate::random::Rng64;

        let sf = vina_scoring();
        let p_type = Precalculate::new(&sf, MAX_FL, 32.0);

        // 1) Flexible receptor + ligand (includes flex trees and immobile atoms in other_pairs).
        let mut flex_model = parse_receptor_pdbqt(
            &example_fixture("flexible_docking/solution/1fpu_receptor_rigid.pdbqt"),
            &example_fixture("flexible_docking/solution/1fpu_receptor_flex.pdbqt"),
            AtomTyping::Xs,
        )
        .unwrap();
        let flex_lig = parse_ligand_pdbqt_from_file(
            &example_fixture("flexible_docking/solution/1iep_ligand.pdbqt"),
            AtomTyping::Xs,
        )
        .unwrap();
        flex_model.append(&flex_lig);
        assert!(flex_model.num_atoms() > flex_model.num_movable_atoms());
        assert!(!flex_model.flex.is_empty());

        let flex_gd = grid_dims_from_center_size(
            Vec3::new(15.19, 53.903, 16.917),
            Vec3::new(20.0, 20.0, 20.0),
            0.375,
        );
        let mut flex_cache = Cache::with_dims(flex_gd, 1e6);
        let flex_types = flex_model.get_movable_atom_types(AtomTyping::Xs);
        flex_cache.populate_with_threads(&flex_model, &p_type, &flex_types, 2);
        let flex_p = PrecalculateByAtom::new(&sf, &flex_model, MAX_FL, 32.0);

        let mut flex_search = SearchModel::new(flex_model.clone(), &flex_p, &flex_cache);
        let mut flex_cloned = flex_search.clone();
        let mut flex_ref = flex_model.clone();
        let flex_size = flex_model.get_size();
        let mut rng = Rng64::new(31);
        for k in 0..40 {
            let mut conf = Conf::new(&flex_size);
            conf.randomize(flex_cache.corner1(), flex_cache.corner2(), &mut rng);
            let hunt = Vec3::new(10.0, 10.0, 10.0);
            let (mut g_ref, mut g_s, mut g_c) = (
                Change::new(&flex_size),
                Change::new(&flex_size),
                Change::new(&flex_size),
            );
            flex_ref.set(&conf);
            let e_ref = flex_ref.eval_deriv_with_grid(&flex_p, &flex_cache, hunt, &mut g_ref);
            flex_search.set_conf(&conf);
            let e_s = flex_search.eval_deriv(hunt, &mut g_s);
            flex_cloned.set_conf(&conf);
            let e_c = flex_cloned.eval_deriv(hunt, &mut g_c);
            assert_eq!(e_s.to_bits(), e_ref.to_bits(), "flex e at {k}");
            assert_eq!(g_s, g_ref, "flex g at {k}");
            assert_eq!(e_c.to_bits(), e_ref.to_bits(), "flex cloned e at {k}");
            assert_eq!(g_c, g_ref, "flex cloned g at {k}");
        }

        // 2) Macrocycle ligand (includes glue_pairs, CG0..CG3, G0..G3).
        let mut macro_model = parse_receptor_pdbqt(
            &example_fixture("docking_with_macrocycles/solution/BACE_1_receptor.pdbqt"),
            "",
            AtomTyping::Xs,
        )
        .unwrap();
        let macro_lig = parse_ligand_pdbqt_from_file(
            &example_fixture("docking_with_macrocycles/solution/BACE_1_ligand.pdbqt"),
            AtomTyping::Xs,
        )
        .unwrap();
        macro_model.append(&macro_lig);
        assert!(!macro_model.glue_pairs.is_empty());

        let macro_gd = grid_dims_from_center_size(
            Vec3::new(30.402, 4.948, 16.017),
            Vec3::new(20.0, 20.0, 20.0),
            0.375,
        );
        let mut macro_cache = Cache::with_dims(macro_gd, 1e6);
        let macro_types = macro_model.get_movable_atom_types(AtomTyping::Xs);
        macro_cache.populate_with_threads(&macro_model, &p_type, &macro_types, 2);
        let macro_p = PrecalculateByAtom::new(&sf, &macro_model, MAX_FL, 32.0);

        let mut macro_search = SearchModel::new(macro_model.clone(), &macro_p, &macro_cache);
        let mut macro_cloned = macro_search.clone();
        let mut macro_ref = macro_model.clone();
        let macro_size = macro_model.get_size();
        for k in 0..40 {
            let mut conf = Conf::new(&macro_size);
            conf.randomize(macro_cache.corner1(), macro_cache.corner2(), &mut rng);
            let hunt = Vec3::new(1000.0, 1000.0, 1000.0);
            let (mut g_ref, mut g_s, mut g_c) = (
                Change::new(&macro_size),
                Change::new(&macro_size),
                Change::new(&macro_size),
            );
            macro_ref.set(&conf);
            let e_ref = macro_ref.eval_deriv_with_grid(&macro_p, &macro_cache, hunt, &mut g_ref);
            macro_search.set_conf(&conf);
            let e_s = macro_search.eval_deriv(hunt, &mut g_s);
            macro_cloned.set_conf(&conf);
            let e_c = macro_cloned.eval_deriv(hunt, &mut g_c);
            assert_eq!(e_s.to_bits(), e_ref.to_bits(), "macro e at {k}");
            assert_eq!(g_s, g_ref, "macro g at {k}");
            assert_eq!(e_c.to_bits(), e_ref.to_bits(), "macro cloned e at {k}");
            assert_eq!(g_c, g_ref, "macro cloned g at {k}");
        }
    }

    #[test]
    fn assign_bonds_dense_grid_matches_reference_implementation() {
        // Build a model with rigid grid atoms, movable ligand atoms, and immobile atoms.
        let mut model = Model::new(AtomTyping::Xs);
        model.push_grid_atom(typed_atom(
            EL_TYPE_C,
            AD_TYPE_C,
            XS_TYPE_C_H,
            Vec3::new(0.0, 0.0, 0.0),
        ));
        model.push_grid_atom(typed_atom(
            EL_TYPE_C,
            AD_TYPE_C,
            XS_TYPE_C_H,
            Vec3::new(1.5, 0.0, 0.0),
        ));
        model.push_grid_atom(typed_atom(
            EL_TYPE_O,
            AD_TYPE_OA,
            XS_TYPE_O_A,
            Vec3::new(2.9, 0.0, 0.0),
        ));
        // Collinear closer atom that must block a bond between grid 0 and grid 2.
        model.push_grid_atom(typed_atom(
            EL_TYPE_H,
            AD_TYPE_HD,
            XS_TYPE_SIZE,
            Vec3::new(2.9, 1.0, 0.0),
        ));
        // Distant atom > 4 Å away.
        model.push_grid_atom(typed_atom(
            EL_TYPE_N,
            AD_TYPE_N,
            XS_TYPE_N_P,
            Vec3::new(10.0, -5.0, 8.0),
        ));
        model.push_grid_atom(typed_atom(
            EL_TYPE_C,
            AD_TYPE_C,
            XS_TYPE_C_H,
            Vec3::new(11.4, -5.0, 8.0),
        ));

        // Movable atoms (0..3) and an immobile atom (3) bonded to grid & movable atoms.
        model.push_atom(
            typed_atom(EL_TYPE_C, AD_TYPE_C, XS_TYPE_C_H, Vec3::new(0.0, 5.0, 0.0)),
            true,
        );
        model.push_atom(
            typed_atom(EL_TYPE_C, AD_TYPE_C, XS_TYPE_C_H, Vec3::new(1.5, 5.0, 0.0)),
            true,
        );
        model.push_atom(
            typed_atom(EL_TYPE_O, AD_TYPE_OA, XS_TYPE_O_A, Vec3::new(2.8, 5.0, 0.0)),
            true,
        );
        model.push_atom(
            typed_atom(EL_TYPE_C, AD_TYPE_C, XS_TYPE_C_H, Vec3::new(0.0, 1.5, 0.0)),
            false,
        );

        let mut mobility = DistanceTypeMatrix::new(model.atoms.len(), DistanceType::Variable);
        *mobility.get_mut(0, 1) = DistanceType::Rotor;
        *mobility.get_mut(1, 2) = DistanceType::Fixed;
        *mobility.get_mut(0, 3) = DistanceType::Fixed;

        let mut reference = model.clone();
        model.assign_bonds(&mobility);

        // Naive O(N^2) reference assign_bonds.
        for atom in reference.grid_atoms.iter_mut().chain(&mut reference.atoms) {
            atom.bonds.clear();
        }
        let n = reference.grid_atoms.len() + reference.atoms.len();
        for i in 0..n {
            let a = reference.sz_to_atom_index(i);
            let radius = if reference.get_atom_ref(a).base.atom_type.ad < AD_TYPE_SIZE {
                ad_type_property(reference.get_atom_ref(a).base.atom_type.ad).covalent_radius
            } else {
                max_covalent_radius()
            };
            let cutoff = sqr(1.1 * (radius + max_covalent_radius()));
            let relevant: Vec<usize> = (0..n)
                .filter(|&j| {
                    j != i
                        && reference.distance_type_between(
                            &mobility,
                            a,
                            reference.sz_to_atom_index(j),
                        ) != DistanceType::Variable
                        && reference.distance_sqr_between(a, reference.sz_to_atom_index(j)) < cutoff
                })
                .collect();
            for &j in &relevant {
                if j <= i {
                    continue;
                }
                let b = reference.sz_to_atom_index(j);
                let length = reference
                    .get_atom_ref(a)
                    .base
                    .atom_type
                    .optimal_covalent_bond_length(reference.get_atom_ref(b).base.atom_type);
                let r2 = reference.distance_sqr_between(a, b);
                let between = relevant.iter().any(|&k| {
                    let c = reference.sz_to_atom_index(k);
                    c != a
                        && c != b
                        && reference.distance_type_between(&mobility, a, c)
                            != DistanceType::Variable
                        && reference.distance_type_between(&mobility, b, c)
                            != DistanceType::Variable
                        && reference.distance_sqr_between(a, c) < r2
                        && reference.distance_sqr_between(b, c) < r2
                });
                if r2 < sqr(1.1 * length) && !between {
                    let rotor =
                        reference.distance_type_between(&mobility, a, b) == DistanceType::Rotor;
                    reference
                        .get_atom_mut(a)
                        .bonds
                        .push(Bond::new(b, r2.sqrt(), rotor));
                    reference
                        .get_atom_mut(b)
                        .bonds
                        .push(Bond::new(a, r2.sqrt(), rotor));
                }
            }
        }

        assert_eq!(model.grid_atoms.len(), reference.grid_atoms.len());
        for (idx, (a, b)) in model
            .grid_atoms
            .iter()
            .zip(&reference.grid_atoms)
            .enumerate()
        {
            assert_eq!(a.bonds, b.bonds, "grid_atom {idx} bonds mismatch");
        }
        for (idx, (a, b)) in model.atoms.iter().zip(&reference.atoms).enumerate() {
            assert_eq!(a.bonds, b.bonds, "atom {idx} bonds mismatch");
        }
    }

    #[test]
    fn closure_clash_cg_mask_matches_reference_on_macrocycle_and_synthetic() {
        use crate::parse_pdbqt::parse_ligand_pdbqt_from_file;

        fn ref_bonded_1(model: &Model, i: usize) -> Vec<usize> {
            let mut out = vec![i];
            for b in &model.atoms[i].bonds {
                if !b.connected_atom_index.in_grid && !out.contains(&b.connected_atom_index.i) {
                    out.push(b.connected_atom_index.i);
                }
            }
            out
        }

        fn ref_is_closure_clash(model: &Model, i: usize, j: usize) -> bool {
            let t1 = model.atoms[i].base.atom_type.ad;
            let t2 = model.atoms[j].base.atom_type.ad;
            if matches_glue_pair(t1, t2) {
                return false;
            }
            let ni = ref_bonded_1(model, i);
            let nj = ref_bonded_1(model, j);
            let mut i_has = [false; 4];
            for idx in ni {
                match model.atoms[idx].base.atom_type.ad {
                    AD_TYPE_CG0 => i_has[0] = true,
                    AD_TYPE_CG1 => i_has[1] = true,
                    AD_TYPE_CG2 => i_has[2] = true,
                    AD_TYPE_CG3 => i_has[3] = true,
                    _ => {}
                }
            }
            nj.into_iter().any(|idx| {
                matches!(
                    (model.atoms[idx].base.atom_type.ad, i_has),
                    (AD_TYPE_CG0, [true, _, _, _])
                        | (AD_TYPE_CG1, [_, true, _, _])
                        | (AD_TYPE_CG2, [_, _, true, _])
                        | (AD_TYPE_CG3, [_, _, _, true])
                )
            })
        }

        let macro_lig = parse_ligand_pdbqt_from_file(
            &example_fixture("docking_with_macrocycles/solution/BACE_1_ligand.pdbqt"),
            AtomTyping::Xs,
        )
        .unwrap();
        let masks = macro_lig.compute_cg_masks();
        let mut saw_clash = false;
        let mut saw_glue = false;
        for i in 0..macro_lig.atoms.len() {
            for j in (i + 1)..macro_lig.atoms.len() {
                let ad_i = macro_lig.atoms[i].base.atom_type.ad;
                let ad_j = macro_lig.atoms[j].base.atom_type.ad;
                let fast_mask = (masks[i] & masks[j]) != 0 && !matches_glue_pair(ad_i, ad_j);
                let fast_fn = macro_lig.is_closure_clash(i, j);
                let expected = ref_is_closure_clash(&macro_lig, i, j);
                assert_eq!(fast_mask, expected, "mask mismatch for ({i}, {j})");
                assert_eq!(fast_fn, expected, "fn mismatch for ({i}, {j})");
                if expected {
                    saw_clash = true;
                }
                if matches_glue_pair(ad_i, ad_j) {
                    saw_glue = true;
                }
            }
        }
        assert!(saw_clash);
        assert!(saw_glue);
    }

    #[test]
    fn write_model_matches_per_line_reference_output() {
        use crate::parse_pdbqt::parse_ligand_pdbqt_from_file;

        let mut lig = parse_ligand_pdbqt_from_file(
            &example_fixture("basic_docking/solution/1iep_ligand.pdbqt"),
            AtomTyping::Xs,
        )
        .unwrap();
        for (i, c) in lig.coords.iter_mut().enumerate() {
            *c = Vec3::new(1.25 * i as Fl - 10.0, 2.5 - 0.1 * i as Fl, 0.375 * i as Fl);
        }
        let remark = "REMARK VINA RESULT:   -12.345      0.000      0.000\n";
        let fast = lig.write_model(1, remark);

        let mut reference = format!("MODEL 1\n{remark}");
        for line in &lig.ligands[0].context {
            if let Some(index) = line.atom_index {
                let mut s = line.text.clone();
                s.replace_range(30..38, &format!("{:8.3}", lig.coords[index][0]));
                s.replace_range(38..46, &format!("{:8.3}", lig.coords[index][1]));
                s.replace_range(46..54, &format!("{:8.3}", lig.coords[index][2]));
                reference.push_str(&s);
            } else {
                reference.push_str(&line.text);
            }
            reference.push('\n');
        }
        reference.push_str("ENDMDL\n");
        assert_eq!(fast, reference);
    }

    #[test]
    fn exact_and_fast_cache_search_models_verify_parity_and_buffer_reuse() {
        use crate::parse_pdbqt::{parse_ligand_pdbqt_from_file, parse_receptor_pdbqt};
        use crate::precalculate::Precalculate;
        use crate::random::Rng64;

        let mut model = parse_receptor_pdbqt(
            &example_fixture("basic_docking/solution/1iep_receptor.pdbqt"),
            "",
            AtomTyping::Xs,
        )
        .unwrap();
        let ligand = parse_ligand_pdbqt_from_file(
            &example_fixture("basic_docking/solution/1iep_ligand.pdbqt"),
            AtomTyping::Xs,
        )
        .unwrap();
        model.append(&ligand);

        let sf = vina_scoring();
        let p_atom = PrecalculateByAtom::new(&sf, &model, MAX_FL, 32.0);
        let p_type = Precalculate::new(&sf, MAX_FL, 32.0);
        let gd = grid_dims_from_center_size(
            Vec3::new(15.19, 53.903, 16.917),
            Vec3::new(20.0, 20.0, 20.0),
            0.375,
        );
        let mut cache = Cache::with_dims(gd, 1e6);
        let types = model.get_movable_atom_types(AtomTyping::Xs);
        cache.populate_with_threads(&model, &p_type, &types, 2);

        let mut exact = ExactCacheSearchModel::new(&model, &p_atom, &cache);
        let mut exact_clone = exact.clone();
        assert!(exact.owned_scratch_heap_bytes() < 5120);
        assert!(exact_clone.owned_scratch_heap_bytes() < 5120);

        let mut fast = FastCacheSearchModel::new(&model, &p_atom, &cache);
        let mut fast_clone = fast.clone();
        assert!(fast.owned_scratch_heap_bytes() < 5120);
        assert!(fast_clone.owned_scratch_heap_bytes() < 5120);
        assert_eq!(std::mem::size_of::<(f32, f32)>(), 8);
        assert_eq!(
            fast.pair_tables().smooth_tables().len(),
            p_atom.smooth_tables().len()
        );

        let size = model.get_size();
        let (c1, c2) = (cache.corner1(), cache.corner2());
        let mut rng = Rng64::new(31);
        let mut reference = model.clone();
        let mut coords_buf = Vec::with_capacity(64);
        let coords_ptr = coords_buf.as_ptr();

        for k in 0..50 {
            let mut conf = Conf::new(&size);
            conf.randomize(c1, c2, &mut rng);
            let hunt = if k % 2 == 0 {
                Vec3::new(1000.0, 1000.0, 1000.0)
            } else {
                Vec3::new(10.0, 10.0, 10.0)
            };

            let mut g_ref = Change::new(&size);
            let mut g_exact = Change::new(&size);
            let mut g_exact_clone = Change::new(&size);
            let mut g_fast = Change::new(&size);
            let mut g_fast_clone = Change::new(&size);

            reference.set(&conf);
            let e_ref = reference.eval_deriv_with_grid(&p_atom, &cache, hunt, &mut g_ref);

            exact.set_conf(&conf);
            let e_exact = exact.eval_deriv(hunt, &mut g_exact);
            exact_clone.set_conf(&conf);
            let e_exact_clone = exact_clone.eval_deriv(hunt, &mut g_exact_clone);

            fast.set_conf(&conf);
            let e_fast = fast.eval_deriv(hunt, &mut g_fast);
            fast_clone.set_conf(&conf);
            let e_fast_clone = fast_clone.eval_deriv(hunt, &mut g_fast_clone);

            assert_eq!(e_exact.to_bits(), e_ref.to_bits(), "exact e at {k}");
            assert_eq!(g_exact, g_ref, "exact g at {k}");
            assert_eq!(
                e_exact_clone.to_bits(),
                e_ref.to_bits(),
                "exact clone e at {k}"
            );
            assert_eq!(g_exact_clone, g_ref, "exact clone g at {k}");
            assert_eq!(
                exact.gyration_radius(0).to_bits(),
                reference.gyration_radius(0).to_bits()
            );

            // Verify MonteCarloModel::fill_heavy_atom_movable_coords reuses buffer without reallocating.
            MonteCarloModel::fill_heavy_atom_movable_coords(&exact, &mut coords_buf);
            assert_eq!(coords_buf.as_ptr(), coords_ptr);
            assert_eq!(coords_buf, reference.get_heavy_atom_movable_coords());

            assert_eq!(e_fast.to_bits(), e_fast_clone.to_bits());
            assert_eq!(g_fast, g_fast_clone);
            assert!(
                (e_fast - e_ref).abs() < 1e-2,
                "fast e diff too large at {k}: {e_fast} vs {e_ref}"
            );
            for i in 0..g_ref.num_floats() {
                assert!(
                    (g_fast.get(i) - g_ref.get(i)).abs() < 5e-2,
                    "fast grad[{i}] diff too large at {k}: {} vs {}",
                    g_fast.get(i),
                    g_ref.get(i)
                );
            }
        }
    }
}
