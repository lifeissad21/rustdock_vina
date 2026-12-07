use crate::atom::Atom;
use crate::atom_type::{num_atom_types, AtomTyping};
use crate::cache::canonical_xs_map_type;
use crate::common::{Fl, Vec3, ZERO_VEC};
use crate::curl::{curl, curl_with_derivative};
use crate::grid_dim::GridDims;
use crate::precalculate::Precalculate;
use crate::szv_grid::{szv_grid_dims, SzvGrid, SzvGridModel};
use crate::triangular_matrix_index::triangular_matrix_index_permissive;

pub trait NonCacheModel: SzvGridModel {
    fn num_movable_atoms(&self) -> usize;
    fn atoms(&self) -> &[Atom];
    fn coords(&self) -> &[Vec3];
    fn minus_forces_mut(&mut self) -> &mut [Vec3];
    fn is_atom_in_ligand(&self, atom_index: usize) -> bool;
}

#[derive(Debug, Clone, PartialEq)]
pub struct NonCache {
    sgrid: SzvGrid,
    gd: GridDims,
    p: Precalculate,
    pub slope: Fl,
}

impl NonCache {
    pub fn new<M: NonCacheModel>(model: &M, gd: GridDims, p: Precalculate, slope: Fl) -> Self {
        let sgrid = SzvGrid::new(model, &szv_grid_dims(&gd), p.cutoff_sqr());
        Self::with_szv_grid(sgrid, gd, p, slope)
    }

    /// Constructs a `NonCache` reusing an already-built `SzvGrid` (e.g. returned from
    /// `Cache::populate_with_threads_returning_szv`).
    pub fn with_szv_grid(sgrid: SzvGrid, gd: GridDims, p: Precalculate, slope: Fl) -> Self {
        Self {
            sgrid,
            gd,
            p,
            slope,
        }
    }

    pub fn eval<M: NonCacheModel>(&self, model: &M, v: Fl) -> Fl {
        let mut e = 0.0;
        let nat = num_atom_types(AtomTyping::Xs);
        for i in 0..model.num_movable_atoms() {
            let mut this_e = 0.0;
            let mut out_of_bounds_penalty = 0.0;
            let a_xs = model.atoms()[i].base.atom_type.xs;
            let Some(t1) = canonical_xs_map_type(a_xs) else {
                continue;
            };
            if t1 >= nat {
                continue;
            }
            let a_coords = model.coords()[i];
            let adjusted = self.adjusted_coords(a_coords, &mut out_of_bounds_penalty, None);
            out_of_bounds_penalty *= self.slope;
            this_e += self.eval_adjusted_atom(a_xs, adjusted);
            curl(&mut this_e, v);
            e += this_e + out_of_bounds_penalty;
        }
        e
    }

    pub fn eval_intra<M: NonCacheModel>(&self, model: &mut M, v: Fl) -> Fl {
        let mut e = 0.0;
        let nat = num_atom_types(AtomTyping::Xs);
        for i in 0..model.num_movable_atoms() {
            if model.is_atom_in_ligand(i) {
                continue;
            }
            let mut this_e = 0.0;
            let mut out_of_bounds_penalty = 0.0;
            let a_xs = model.atoms()[i].base.atom_type.xs;
            let Some(t1) = canonical_xs_map_type(a_xs) else {
                continue;
            };
            if t1 >= nat {
                continue;
            }
            let adjusted =
                self.adjusted_coords(model.coords()[i], &mut out_of_bounds_penalty, None);
            out_of_bounds_penalty *= self.slope;
            this_e += self.eval_adjusted_atom(a_xs, adjusted);
            curl(&mut this_e, v);
            e += this_e + out_of_bounds_penalty;
        }
        e
    }

    pub fn eval_deriv<M: NonCacheModel>(&self, model: &mut M, v: Fl) -> Fl {
        self.eval_deriv_with_slope(model, v, self.slope)
    }

    /// Evaluates explicit energy and derivatives using an explicit `slope` parameter
    /// without mutating `self.slope`, enabling shared `&NonCache` parallel refinement.
    pub fn eval_deriv_with_slope<M: NonCacheModel>(&self, model: &mut M, v: Fl, slope: Fl) -> Fl {
        let mut e = 0.0;
        let nat = num_atom_types(AtomTyping::Xs);
        let cutoff_sqr = self.p.cutoff_sqr();
        for i in 0..model.num_movable_atoms() {
            let a_xs = model.atoms()[i].base.atom_type.xs;
            let Some(t1) = canonical_xs_map_type(a_xs) else {
                model.minus_forces_mut()[i] = ZERO_VEC;
                continue;
            };
            if t1 >= nat {
                model.minus_forces_mut()[i] = ZERO_VEC;
                continue;
            }

            let mut this_e = 0.0;
            let mut deriv = ZERO_VEC;
            let mut out_of_bounds_deriv = ZERO_VEC;
            let mut out_of_bounds_penalty = 0.0;
            let adjusted = self.adjusted_coords(
                model.coords()[i],
                &mut out_of_bounds_penalty,
                Some(&mut out_of_bounds_deriv),
            );
            out_of_bounds_penalty *= slope;
            out_of_bounds_deriv *= slope;

            for b in self.sgrid.possibilities_atoms(adjusted) {
                let b_xs = b.xs as usize;
                debug_assert!(b_xs < nat);
                let r_ba = adjusted - b.coords;
                let r2 = r_ba.norm_sqr();
                if r2 < cutoff_sqr {
                    let type_pair_index = triangular_matrix_index_permissive(nat, a_xs, b_xs);
                    let (pair_e, dor) = self.p.eval_deriv_within_cutoff(type_pair_index, r2);
                    this_e += pair_e;
                    deriv += dor * r_ba;
                }
            }
            curl_with_derivative(&mut this_e, &mut deriv, v);
            model.minus_forces_mut()[i] = deriv + out_of_bounds_deriv;
            e += this_e + out_of_bounds_penalty;
        }
        e
    }

    pub fn within<M: NonCacheModel>(&self, model: &M, margin: Fl) -> bool {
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

    fn adjusted_coords(
        &self,
        coords: Vec3,
        out_of_bounds_penalty: &mut Fl,
        mut out_of_bounds_deriv: Option<&mut Vec3>,
    ) -> Vec3 {
        let mut adjusted = coords;
        for j in 0..3 {
            if self.gd[j].n_voxels == 0 {
                continue;
            }
            if coords[j] < self.gd[j].begin {
                adjusted[j] = self.gd[j].begin;
                if let Some(deriv) = out_of_bounds_deriv.as_deref_mut() {
                    deriv[j] = -1.0;
                }
                *out_of_bounds_penalty += (coords[j] - self.gd[j].begin).abs();
            } else if coords[j] > self.gd[j].end {
                adjusted[j] = self.gd[j].end;
                if let Some(deriv) = out_of_bounds_deriv.as_deref_mut() {
                    deriv[j] = 1.0;
                }
                *out_of_bounds_penalty += (coords[j] - self.gd[j].end).abs();
            }
        }
        adjusted
    }

    fn eval_adjusted_atom(&self, a_xs: usize, adjusted: Vec3) -> Fl {
        let mut e = 0.0;
        let nat = num_atom_types(AtomTyping::Xs);
        let cutoff_sqr = self.p.cutoff_sqr();
        for b in self.sgrid.possibilities_atoms(adjusted) {
            let b_xs = b.xs as usize;
            debug_assert!(b_xs < nat);
            let r_ba = adjusted - b.coords;
            let r2 = r_ba.norm_sqr();
            if r2 < cutoff_sqr {
                let type_pair_index = triangular_matrix_index_permissive(nat, a_xs, b_xs);
                e += self.p.eval_fast_within_cutoff(type_pair_index, r2);
            }
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom_constants::{AD_TYPE_C, EL_TYPE_C, XS_TYPE_C_H};
    use crate::atom_type::AtomType;
    use crate::common::{eq_fl, eq_vec};
    use crate::grid_dim::GridDim;
    use crate::precalculate::Precalculate;
    use crate::scoring_function::{ScoringFunction, ScoringFunctionChoice};

    #[derive(Clone)]
    struct FakeModel {
        atoms: Vec<Atom>,
        coords: Vec<Vec3>,
        grid_atoms: Vec<Atom>,
        minus_forces: Vec<Vec3>,
        atom_in_ligand: Vec<bool>,
    }

    impl SzvGridModel for FakeModel {
        fn atom_typing_used(&self) -> AtomTyping {
            AtomTyping::Xs
        }

        fn grid_atoms(&self) -> &[Atom] {
            &self.grid_atoms
        }
    }

    impl NonCacheModel for FakeModel {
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
            self.atom_in_ligand[atom_index]
        }
    }

    fn carbon_atom(coords: Vec3) -> Atom {
        let mut atom = Atom {
            coords,
            ..Atom::default()
        };
        atom.base.atom_type = AtomType {
            el: EL_TYPE_C,
            ad: AD_TYPE_C,
            xs: XS_TYPE_C_H,
            sy: 0,
        };
        atom
    }

    fn precalculate() -> Precalculate {
        let sf = ScoringFunction::new(ScoringFunctionChoice::Vina, vec![0.0; 6]);
        Precalculate::new(&sf, 1000.0, 16.0)
    }

    #[test]
    fn within_rejects_heavy_atom_outside_grid() {
        let atom = carbon_atom(Vec3::new(2.0, 0.5, 0.5));
        let model = FakeModel {
            atoms: vec![atom.clone()],
            coords: vec![atom.coords],
            grid_atoms: vec![carbon_atom(Vec3::new(0.5, 0.5, 0.5))],
            minus_forces: vec![ZERO_VEC],
            atom_in_ligand: vec![false],
        };
        let dims = [
            GridDim::new(0.0, 1.0, 1),
            GridDim::new(0.0, 1.0, 1),
            GridDim::new(0.0, 1.0, 1),
        ];
        let non_cache = NonCache::new(&model, dims, precalculate(), 10.0);
        assert!(!non_cache.within(&model, 0.0001));
    }

    #[test]
    fn eval_deriv_adds_out_of_bounds_force() {
        let atom = carbon_atom(Vec3::new(-1.0, 0.5, 0.5));
        let mut model = FakeModel {
            atoms: vec![atom.clone()],
            coords: vec![atom.coords],
            grid_atoms: vec![carbon_atom(Vec3::new(0.5, 0.5, 0.5))],
            minus_forces: vec![ZERO_VEC],
            atom_in_ligand: vec![false],
        };
        let dims = [
            GridDim::new(0.0, 1.0, 1),
            GridDim::new(0.0, 1.0, 1),
            GridDim::new(0.0, 1.0, 1),
        ];
        let non_cache = NonCache::new(&model, dims, precalculate(), 10.0);
        let e = non_cache.eval_deriv(&mut model, 1000.0);
        assert!(eq_fl(e, 10.0));
        assert!(eq_vec(model.minus_forces[0], Vec3::new(-10.0, 0.0, 0.0)));
    }

    #[test]
    fn eval_intra_skips_ligand_atoms() {
        let atom = carbon_atom(Vec3::new(-1.0, 0.5, 0.5));
        let mut model = FakeModel {
            atoms: vec![atom.clone()],
            coords: vec![atom.coords],
            grid_atoms: vec![carbon_atom(Vec3::new(0.5, 0.5, 0.5))],
            minus_forces: vec![ZERO_VEC],
            atom_in_ligand: vec![true],
        };
        let dims = [
            GridDim::new(0.0, 1.0, 1),
            GridDim::new(0.0, 1.0, 1),
            GridDim::new(0.0, 1.0, 1),
        ];
        let non_cache = NonCache::new(&model, dims, precalculate(), 10.0);
        assert!(eq_fl(non_cache.eval_intra(&mut model, 1000.0), 0.0));
    }

    #[test]
    fn with_szv_grid_and_eval_deriv_with_slope_match_new_and_support_parallel_reads() {
        use crate::atom_constants::{XS_TYPE_N_D, XS_TYPE_O_A};
        use crate::common::MAX_FL;

        let sf = ScoringFunction::new(
            ScoringFunctionChoice::Vina,
            vec![
                -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 50.0, 0.05846,
            ],
        );
        let p = Precalculate::new(&sf, MAX_FL, 16.0);
        let dims = [
            GridDim::new(-3.0, 3.0, 6),
            GridDim::new(-3.0, 3.0, 6),
            GridDim::new(-3.0, 3.0, 6),
        ];

        let make_atom = |xs, coords| {
            let mut a = carbon_atom(coords);
            a.base.atom_type.xs = xs;
            a
        };
        let movable = vec![
            make_atom(XS_TYPE_C_H, Vec3::new(0.2, 0.4, -0.3)),
            make_atom(XS_TYPE_O_A, Vec3::new(-3.4, 1.2, 0.5)),
            make_atom(XS_TYPE_N_D, Vec3::new(1.5, -1.1, 2.8)),
        ];
        let receptor = vec![
            make_atom(XS_TYPE_C_H, Vec3::new(1.0, 0.5, 0.0)),
            make_atom(XS_TYPE_O_A, Vec3::new(-2.5, 1.0, 0.2)),
            make_atom(XS_TYPE_N_D, Vec3::new(2.0, -0.5, 2.0)),
        ];
        let base_model = FakeModel {
            coords: movable.iter().map(|a| a.coords).collect(),
            minus_forces: vec![ZERO_VEC; movable.len()],
            atom_in_ligand: vec![true, false, true],
            atoms: movable,
            grid_atoms: receptor,
        };

        let sgrid = SzvGrid::new(&base_model, &szv_grid_dims(&dims), p.cutoff_sqr());
        let nc_new = NonCache::new(&base_model, dims, p.clone(), 100.0);
        let nc_shared = NonCache::with_szv_grid(sgrid, dims, p, 100.0);
        assert_eq!(nc_new, nc_shared);

        assert_eq!(
            nc_new.eval(&base_model, 100.0).to_bits(),
            nc_shared.eval(&base_model, 100.0).to_bits()
        );

        let mut m1 = base_model.clone();
        let mut m2 = base_model.clone();
        let mut nc_mut = nc_new.clone();
        nc_mut.slope = 500.0;
        let e1 = nc_mut.eval_deriv(&mut m1, 100.0);
        let e2 = nc_shared.eval_deriv_with_slope(&mut m2, 100.0, 500.0);
        assert_eq!(nc_shared.slope, 100.0);
        assert_eq!(e1.to_bits(), e2.to_bits());
        assert_eq!(m1.minus_forces, m2.minus_forces);

        // Concurrent shared `&NonCache` evaluation with different slopes.
        let results: Vec<(Fl, Vec<Vec3>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = [100.0, 500.0, 1000.0]
                .into_iter()
                .map(|slope| {
                    let mut m = base_model.clone();
                    let nc = &nc_shared;
                    scope.spawn(move || {
                        let e = nc.eval_deriv_with_slope(&mut m, 100.0, slope);
                        (e, m.minus_forces)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(results[1].0.to_bits(), e1.to_bits());
        assert_eq!(results[1].1, m1.minus_forces);
    }
}
