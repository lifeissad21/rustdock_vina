use crate::atom::Atom;
use crate::atom_type::{num_atom_types, AtomTyping};
use crate::common::{Fl, Pair};
use crate::conf_independent::{ad4_tors_add, num_tors_div, ConfIndependentInputs};
use crate::potentials::{
    Ad4Electrostatic, Ad4Hb, Ad4Solvation, Ad4Vdw, Gaussian, Hydrophobic, LinearAttraction,
    NonDirHBond, PotentialKind, Repulsion,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoringFunctionChoice {
    Vina,
    Ad42,
    Vinardo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfIndependentTerm {
    NumTorsDiv,
    Ad4TorsAdd,
}

pub struct ScoringFunction {
    potentials: Vec<PotentialKind>,
    conf_independents: Vec<ConfIndependentTerm>,
    weights: Vec<Fl>,
    cutoff: Fl,
    max_cutoff: Fl,
    atom_typing: AtomTyping,
}

impl ScoringFunction {
    pub fn new(choice: ScoringFunctionChoice, weights: Vec<Fl>) -> Self {
        let mut potentials: Vec<PotentialKind> = Vec::new();
        let mut conf_independents = Vec::new();
        let cutoff;
        let max_cutoff;
        let atom_typing;

        match choice {
            ScoringFunctionChoice::Vina => {
                potentials.push(PotentialKind::Gaussian(Gaussian {
                    offset: 0.0,
                    width: 0.5,
                    cutoff: 8.0,
                    vinardo: false,
                }));
                potentials.push(PotentialKind::Gaussian(Gaussian {
                    offset: 3.0,
                    width: 2.0,
                    cutoff: 8.0,
                    vinardo: false,
                }));
                potentials.push(PotentialKind::Repulsion(Repulsion {
                    offset: 0.0,
                    cutoff: 8.0,
                    vinardo: false,
                }));
                potentials.push(PotentialKind::Hydrophobic(Hydrophobic {
                    good: 0.5,
                    bad: 1.5,
                    cutoff: 8.0,
                    vinardo: false,
                }));
                potentials.push(PotentialKind::NonDirHBond(NonDirHBond {
                    good: -0.7,
                    bad: 0.0,
                    cutoff: 8.0,
                    vinardo: false,
                }));
                potentials.push(PotentialKind::LinearAttraction(LinearAttraction {
                    cutoff: 20.0,
                }));
                conf_independents.push(ConfIndependentTerm::NumTorsDiv);
                atom_typing = AtomTyping::Xs;
                cutoff = 8.0;
                max_cutoff = 20.0;
            }
            ScoringFunctionChoice::Vinardo => {
                potentials.push(PotentialKind::Gaussian(Gaussian {
                    offset: 0.0,
                    width: 0.8,
                    cutoff: 8.0,
                    vinardo: true,
                }));
                potentials.push(PotentialKind::Repulsion(Repulsion {
                    offset: 0.0,
                    cutoff: 8.0,
                    vinardo: true,
                }));
                potentials.push(PotentialKind::Hydrophobic(Hydrophobic {
                    good: 0.0,
                    bad: 2.5,
                    cutoff: 8.0,
                    vinardo: true,
                }));
                potentials.push(PotentialKind::NonDirHBond(NonDirHBond {
                    good: -0.6,
                    bad: 0.0,
                    cutoff: 8.0,
                    vinardo: true,
                }));
                potentials.push(PotentialKind::LinearAttraction(LinearAttraction {
                    cutoff: 20.0,
                }));
                conf_independents.push(ConfIndependentTerm::NumTorsDiv);
                atom_typing = AtomTyping::Xs;
                cutoff = 8.0;
                max_cutoff = 20.0;
            }
            ScoringFunctionChoice::Ad42 => {
                potentials.push(PotentialKind::Ad4Vdw(Ad4Vdw {
                    smoothing: 0.5,
                    cap: 100000.0,
                    cutoff: 8.0,
                }));
                potentials.push(PotentialKind::Ad4Hb(Ad4Hb {
                    smoothing: 0.5,
                    cap: 100000.0,
                    cutoff: 8.0,
                }));
                potentials.push(PotentialKind::Ad4Electrostatic(Ad4Electrostatic {
                    cap: 100.0,
                    cutoff: 20.48,
                }));
                potentials.push(PotentialKind::Ad4Solvation(Ad4Solvation {
                    desolvation_sigma: 3.6,
                    solvation_q: 0.01097,
                    charge_dependent: true,
                    cutoff: 20.48,
                }));
                potentials.push(PotentialKind::LinearAttraction(LinearAttraction {
                    cutoff: 20.0,
                }));
                conf_independents.push(ConfIndependentTerm::Ad4TorsAdd);
                atom_typing = AtomTyping::Ad;
                cutoff = 20.48;
                max_cutoff = 20.48;
            }
        }

        Self {
            potentials,
            conf_independents,
            weights,
            cutoff,
            max_cutoff,
            atom_typing,
        }
    }

    pub fn eval_atoms(&self, a: &Atom, b: &Atom, r: Fl) -> Fl {
        self.potentials
            .iter()
            .enumerate()
            .map(|(i, potential)| {
                self.weights.get(i).copied().unwrap_or(0.0) * potential.eval_atoms(a, b, r)
            })
            .sum()
    }

    pub fn eval_atom_refs(&self, a: &Atom, b: &Atom, r: Fl) -> Fl {
        self.eval_atoms(a, b, r)
    }

    pub fn eval_types(&self, t1: usize, t2: usize, r: Fl) -> Fl {
        self.potentials
            .iter()
            .enumerate()
            .map(|(i, potential)| {
                self.weights.get(i).copied().unwrap_or(0.0) * potential.eval_types(t1, t2, r)
            })
            .sum()
    }

    /// Batch-fills `out[k].0 = v.min(self.eval_types(t1, t2, rs[k]))` for sorted ascending `rs`,
    /// hoisting pair-invariant constants outside the `0..rs.len()` loop.
    pub fn fill_type_table(&self, t1: usize, t2: usize, rs: &[Fl], v: Fl, out: &mut [Pair]) {
        assert_eq!(rs.len(), out.len());
        debug_assert!(rs.windows(2).all(|w| w[0] <= w[1]));
        for pair in out.iter_mut() {
            pair.0 = 0.0;
        }
        for (i, potential) in self.potentials.iter().enumerate() {
            let w = self.weights.get(i).copied().unwrap_or(0.0);
            potential.accumulate_type_table(t1, t2, rs, w, out);
        }
        for pair in out.iter_mut() {
            pair.0 = v.min(pair.0);
        }
    }

    /// Batch-fills `out[k].0 = v.min(self.eval_atoms(a, b, rs[k]))` for sorted ascending `rs`,
    /// hoisting pair-invariant constants outside the `0..rs.len()` loop.
    pub fn fill_atom_table(&self, a: &Atom, b: &Atom, rs: &[Fl], v: Fl, out: &mut [Pair]) {
        assert_eq!(rs.len(), out.len());
        debug_assert!(rs.windows(2).all(|w| w[0] <= w[1]));
        for pair in out.iter_mut() {
            pair.0 = 0.0;
        }
        for (i, potential) in self.potentials.iter().enumerate() {
            let w = self.weights.get(i).copied().unwrap_or(0.0);
            potential.accumulate_atom_table(a, b, rs, w, out);
        }
        for pair in out.iter_mut() {
            pair.0 = v.min(pair.0);
        }
    }

    pub fn conf_independent_from_inputs(&self, input: &ConfIndependentInputs, mut e: Fl) -> Fl {
        let mut index = self.potentials.len();
        for term in &self.conf_independents {
            e = match term {
                ConfIndependentTerm::NumTorsDiv => {
                    num_tors_div(input, e, &self.weights, &mut index)
                }
                ConfIndependentTerm::Ad4TorsAdd => {
                    ad4_tors_add(input, e, &self.weights, &mut index)
                }
            };
        }
        assert_eq!(index, self.weights.len());
        e
    }

    pub fn cutoff(&self) -> Fl {
        self.cutoff
    }

    /// Whether any pair potential depends on atom partial charges.
    pub fn uses_charge(&self) -> bool {
        self.potentials
            .iter()
            .any(|potential| potential.uses_charge())
    }

    pub fn max_cutoff(&self) -> Fl {
        self.max_cutoff
    }

    pub fn atom_typing(&self) -> AtomTyping {
        self.atom_typing
    }

    pub fn get_atom_typing(&self) -> AtomTyping {
        self.atom_typing()
    }

    pub fn atom_types(&self) -> Vec<usize> {
        (0..num_atom_types(self.atom_typing)).collect()
    }

    pub fn num_atom_types(&self) -> usize {
        num_atom_types(self.atom_typing)
    }

    pub fn weights(&self) -> &[Fl] {
        &self.weights
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom::Atom;
    use crate::atom_constants::{
        AD_TYPE_C, AD_TYPE_CG0, AD_TYPE_G0, AD_TYPE_HD, AD_TYPE_N, AD_TYPE_OA, EL_TYPE_C,
        EL_TYPE_H, EL_TYPE_N, EL_TYPE_O, XS_TYPE_C_H, XS_TYPE_C_H_CG0, XS_TYPE_C_P, XS_TYPE_G0,
        XS_TYPE_N_D, XS_TYPE_O_A, XS_TYPE_SIZE,
    };
    use crate::atom_type::AtomType;
    use crate::common::MAX_FL;

    fn vina_sf() -> ScoringFunction {
        ScoringFunction::new(
            ScoringFunctionChoice::Vina,
            vec![
                -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 50.0, 0.05846,
            ],
        )
    }

    fn vinardo_sf() -> ScoringFunction {
        ScoringFunction::new(
            ScoringFunctionChoice::Vinardo,
            vec![-0.045, 0.8, -0.035, -0.6, 50.0, 0.05846],
        )
    }

    fn ad4_sf() -> ScoringFunction {
        ScoringFunction::new(
            ScoringFunctionChoice::Ad42,
            vec![0.1662, 0.1209, 0.1406, 0.1322, 50.0, 0.2983],
        )
    }

    #[test]
    fn vina_scoring_function_has_reference_shape() {
        let sf = vina_sf();
        assert_eq!(sf.atom_typing(), AtomTyping::Xs);
        assert_eq!(sf.cutoff(), 8.0);
        assert_eq!(sf.max_cutoff(), 20.0);
        assert_eq!(sf.atom_types().len(), sf.num_atom_types());
        let _ = sf.eval_types(XS_TYPE_C_H, XS_TYPE_C_H, 4.0);
    }

    #[test]
    fn fill_type_table_matches_eval_types_bitwise() {
        let rs: Vec<Fl> = (0..500).map(|i| (i as Fl / 2.0).sqrt()).collect();
        let mut buf = vec![(0.0, 0.0); rs.len()];
        for sf in [vina_sf(), vinardo_sf()] {
            for t2 in 0..XS_TYPE_SIZE {
                for t1 in 0..=t2 {
                    sf.fill_type_table(t1, t2, &rs, 100.0, &mut buf);
                    for (k, &r) in rs.iter().enumerate() {
                        let expected = (100.0 as Fl).min(sf.eval_types(t1, t2, r));
                        assert_eq!(
                            buf[k].0.to_bits(),
                            expected.to_bits(),
                            "mismatch for ({t1}, {t2}) at k={k}, r={r}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fill_atom_table_matches_eval_atoms_bitwise() {
        let make = |el, ad, xs, charge| {
            let mut a = Atom::default();
            a.base.atom_type = AtomType { el, ad, xs, sy: 0 };
            a.base.charge = charge;
            a
        };
        let atoms = [
            make(EL_TYPE_C, AD_TYPE_C, XS_TYPE_C_H, 0.0),
            make(EL_TYPE_O, AD_TYPE_OA, XS_TYPE_O_A, -0.42),
            make(EL_TYPE_N, AD_TYPE_N, XS_TYPE_N_D, 0.27),
            make(EL_TYPE_H, AD_TYPE_HD, XS_TYPE_SIZE, 0.31),
            make(EL_TYPE_C, AD_TYPE_CG0, XS_TYPE_C_H_CG0, 0.05),
            make(EL_TYPE_C, AD_TYPE_G0, XS_TYPE_G0, 0.0),
            make(EL_TYPE_C, AD_TYPE_C, XS_TYPE_C_P, -0.15),
        ];
        let rs: Vec<Fl> = (0..600).map(|i| (i as Fl / 1.3).sqrt()).collect();
        let mut buf = vec![(0.0, 0.0); rs.len()];
        for sf in [vina_sf(), vinardo_sf(), ad4_sf()] {
            for i in 0..atoms.len() {
                for j in i..atoms.len() {
                    sf.fill_atom_table(&atoms[i], &atoms[j], &rs, MAX_FL, &mut buf);
                    for (k, &r) in rs.iter().enumerate() {
                        let expected = MAX_FL.min(sf.eval_atoms(&atoms[i], &atoms[j], r));
                        assert_eq!(
                            buf[k].0.to_bits(),
                            expected.to_bits(),
                            "mismatch for atoms ({i}, {j}) at k={k}, r={r}"
                        );
                    }
                }
            }
        }
    }
}
