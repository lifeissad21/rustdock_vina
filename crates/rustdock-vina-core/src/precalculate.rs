use crate::atom::Atom;
use crate::common::{sqr, Fl, Pair, EPSILON_FL};
use crate::matrix::TriangularMatrix;
use crate::scoring_function::ScoringFunction;

#[derive(Debug, Clone, PartialEq)]
pub struct PrecalculateElement {
    pub smooth: Vec<Pair>,
    fast: Vec<Fl>,
    factor: Fl,
}

impl PrecalculateElement {
    pub fn new(n: usize, factor: Fl) -> Self {
        Self {
            smooth: vec![(0.0, 0.0); n],
            fast: vec![0.0; n],
            factor,
        }
    }

    #[inline]
    pub fn eval_fast(&self, r2: Fl) -> Fl {
        debug_assert!(r2 * self.factor < self.fast.len() as Fl);
        let i = (self.factor * r2) as usize;
        self.fast[i]
    }

    #[inline]
    pub fn eval_deriv(&self, r2: Fl) -> Pair {
        let r2_factored = self.factor * r2;
        debug_assert!(r2_factored + 1.0 < self.smooth.len() as Fl);
        let i1 = r2_factored as usize;
        let i2 = i1 + 1;
        let rem = r2_factored - i1 as Fl;
        debug_assert!(rem >= -EPSILON_FL);
        debug_assert!(rem < 1.0 + EPSILON_FL);
        let p1 = self.smooth[i1];
        let p2 = self.smooth[i2];
        let e = p1.0 + rem * (p2.0 - p1.0);
        let dor = p1.1 + rem * (p2.1 - p1.1);
        (e, dor)
    }

    pub fn init_from_smooth_fst(&mut self, rs: &[Fl]) {
        let n = self.smooth.len();
        assert_eq!(rs.len(), n);
        assert_eq!(self.fast.len(), n);
        for i in 0..n {
            if i == 0 || i == n - 1 {
                self.smooth[i].1 = 0.0;
            } else {
                let delta = rs[i + 1] - rs[i - 1];
                let r = rs[i];
                self.smooth[i].1 = (self.smooth[i + 1].0 - self.smooth[i - 1].0) / (delta * r);
            }
            let f1 = self.smooth[i].0;
            let f2 = if i + 1 >= n {
                0.0
            } else {
                self.smooth[i + 1].0
            };
            self.fast[i] = (f2 + f1) / 2.0;
        }
    }

    pub fn min_smooth_fst(&self) -> usize {
        let mut tmp = 0;
        for i_inv in 0..self.smooth.len() {
            let i = self.smooth.len() - i_inv - 1;
            if i_inv == 0 || self.smooth[i].0 < self.smooth[tmp].0 {
                tmp = i;
            }
        }
        tmp
    }

    pub fn widen_smooth_fst(&mut self, rs: &[Fl], left: Fl, right: Fl) {
        let mut tmp = vec![0.0; self.smooth.len()];
        let min_index = self.min_smooth_fst();
        assert!(min_index < rs.len());
        assert_eq!(rs.len(), self.smooth.len());
        let optimal_r = rs[min_index];
        for i in 0..self.smooth.len() {
            let mut r = rs[i];
            if r < optimal_r - left {
                r += left;
            } else if r > optimal_r + right {
                r -= right;
            } else {
                r = optimal_r;
            }
            if r < 0.0 {
                r = 0.0;
            }
            if r > *rs.last().expect("rs non-empty") {
                r = *rs.last().expect("rs non-empty");
            }
            tmp[i] = self.eval_deriv(sqr(r)).0;
        }
        for (pair, value) in self.smooth.iter_mut().zip(tmp) {
            pair.0 = value;
        }
    }

    pub fn widen(&mut self, rs: &[Fl], left: Fl, right: Fl) {
        self.widen_smooth_fst(rs, left, right);
        self.init_from_smooth_fst(rs);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Precalculate {
    cutoff_sqr: Fl,
    max_cutoff_sqr: Fl,
    n: usize,
    factor: Fl,
    data: TriangularMatrix<PrecalculateElement>,
}

impl Precalculate {
    pub fn new(sf: &ScoringFunction, v: Fl, factor: Fl) -> Self {
        Self::new_with_threads(sf, v, factor, 1)
    }

    /// `new` with tables built on up to `threads` threads. Each table is
    /// computed exactly as in the serial version, so results are identical.
    pub fn new_with_threads(sf: &ScoringFunction, v: Fl, factor: Fl, threads: usize) -> Self {
        let cutoff_sqr = sqr(sf.cutoff());
        let max_cutoff_sqr = sqr(sf.max_cutoff());
        let n = (factor * max_cutoff_sqr) as usize + 3;
        assert!(factor > EPSILON_FL);
        assert!((max_cutoff_sqr * factor) as usize + 1 < n);
        assert!(max_cutoff_sqr * factor + 1.0 < n as Fl);
        let mut data =
            TriangularMatrix::new(sf.num_atom_types(), PrecalculateElement::new(n, factor));
        let rs = calculate_rs(n, factor);

        // Packed index k = t1 + t2 * (t2 + 1) / 2 for t1 <= t2.
        let dim = data.dim();
        let types: Vec<(usize, usize)> = (0..dim)
            .flat_map(|t2| (0..=t2).map(move |t1| (t1, t2)))
            .collect();
        let fill = |k: usize, p: &mut PrecalculateElement| {
            let (t1, t2) = types[k];
            for (i, smooth) in p.smooth.iter_mut().enumerate() {
                smooth.0 = v.min(sf.eval_types(t1, t2, rs[i]));
            }
            p.init_from_smooth_fst(&rs);
        };
        const CHUNK: usize = 8;
        let jobs = std::sync::Mutex::new(data.as_mut_slice().chunks_mut(CHUNK).enumerate());
        let work = || loop {
            let job = jobs.lock().expect("table job queue").next();
            let Some((chunk, elements)) = job else {
                break;
            };
            for (offset, p) in elements.iter_mut().enumerate() {
                fill(chunk * CHUNK + offset, p);
            }
        };
        let threads = threads.clamp(1, types.len().div_ceil(CHUNK).max(1));
        if threads == 1 {
            work();
        } else {
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(&work);
                }
            });
        }

        Self {
            cutoff_sqr,
            max_cutoff_sqr,
            n,
            factor,
            data,
        }
    }

    pub fn eval_fast(&self, type_pair_index: usize, r2: Fl) -> Fl {
        assert!(r2 <= self.max_cutoff_sqr);
        self.data.get_flat(type_pair_index).eval_fast(r2)
    }

    pub fn eval_deriv(&self, type_pair_index: usize, r2: Fl) -> Pair {
        assert!(r2 <= self.max_cutoff_sqr);
        self.data.get_flat(type_pair_index).eval_deriv(r2)
    }

    pub fn index_permissive(&self, t1: usize, t2: usize) -> usize {
        self.data.index_permissive(t1, t2)
    }

    pub fn cutoff_sqr(&self) -> Fl {
        self.cutoff_sqr
    }

    pub fn max_cutoff_sqr(&self) -> Fl {
        self.max_cutoff_sqr
    }

    pub fn widen(&mut self, left: Fl, right: Fl) {
        let rs = calculate_rs(self.n, self.factor);
        for t1 in 0..self.data.dim() {
            for t2 in t1..self.data.dim() {
                self.data.get_mut(t1, t2).widen(&rs, left, right);
            }
        }
    }
}

pub trait PrecalculateByAtomModel {
    fn num_atoms(&self) -> usize;
    fn atoms(&self) -> &[Atom];
}

/// Pair-potential lookup tables for the atoms of a model.
///
/// Official Vina stores one table per *atom pair*. The potentials only read
/// each atom's type (and its charge, for AD4 terms), so atoms with identical
/// inputs produce bit-identical tables. Atoms are grouped into such
/// equivalence classes and one table is kept per *ordered class pair* that
/// occurs, evaluated with the same argument order as the per-atom table it
/// replaces. Results are therefore identical, while Vina/Vinardo memory drops
/// from O(atoms^2) tables to O(types^2) and AD4 never stores more than before.
#[derive(Debug, Clone, PartialEq)]
pub struct PrecalculateByAtom {
    cutoff_sqr: Fl,
    max_cutoff_sqr: Fl,
    n: usize,
    factor: Fl,
    num_atoms: usize,
    num_classes: usize,
    atom_class: Vec<u32>,
    /// Start of each ordered class pair's table in `smooth`/`fast`, or `NO_TABLE`.
    table_offset: Vec<u32>,
    /// All tables back to back, `n` entries each: (energy, d energy / r / dr).
    smooth: Vec<Pair>,
    fast: Vec<Fl>,
}

fn atom_class_key(atom: &Atom, with_charge: bool) -> (usize, usize, usize, usize, u64) {
    let t = &atom.base.atom_type;
    let charge = if with_charge {
        atom.base.charge.to_bits()
    } else {
        0
    };
    (t.el, t.ad, t.xs, t.sy, charge)
}

const NO_TABLE: u32 = u32::MAX;

impl PrecalculateByAtom {
    pub fn new<M: PrecalculateByAtomModel>(
        sf: &ScoringFunction,
        model: &M,
        v: Fl,
        factor: Fl,
    ) -> Self {
        let cutoff_sqr = sqr(sf.cutoff());
        let max_cutoff_sqr = sqr(sf.max_cutoff());
        let n = (factor * max_cutoff_sqr) as usize + 3;
        let atoms = model.atoms();
        assert_eq!(atoms.len(), model.num_atoms());
        assert!(factor > EPSILON_FL);
        assert!((max_cutoff_sqr * factor) as usize + 1 < n);
        assert!(max_cutoff_sqr * factor + 1.0 < n as Fl);

        let with_charge = sf.uses_charge();
        let mut representatives: Vec<usize> = Vec::new();
        let mut keys = Vec::new();
        let mut atom_class = Vec::with_capacity(atoms.len());
        for (index, atom) in atoms.iter().enumerate() {
            let key = atom_class_key(atom, with_charge);
            let class = match keys.iter().position(|k| *k == key) {
                Some(class) => class,
                None => {
                    keys.push(key);
                    representatives.push(index);
                    keys.len() - 1
                }
            };
            atom_class.push(class as u32);
        }
        let num_classes = representatives.len();

        // Only ordered class pairs (class(i), class(j)) with i <= j are ever looked up.
        let mut table_offset = vec![NO_TABLE; num_classes * num_classes];
        let mut needed = Vec::new();
        for j in 0..atoms.len() {
            for i in 0..=j {
                let slot = atom_class[i] as usize * num_classes + atom_class[j] as usize;
                if table_offset[slot] == NO_TABLE {
                    let offset = needed.len() * n;
                    assert!(
                        offset + n <= u32::MAX as usize,
                        "pair tables exceed u32 offsets"
                    );
                    table_offset[slot] = offset as u32;
                    needed.push((atom_class[i] as usize, atom_class[j] as usize));
                }
            }
        }

        let rs = calculate_rs(n, factor);
        let mut smooth = Vec::with_capacity(needed.len() * n);
        let mut fast = Vec::with_capacity(needed.len() * n);
        for &(ci, cj) in &needed {
            let (a, b) = (&atoms[representatives[ci]], &atoms[representatives[cj]]);
            let mut p = PrecalculateElement::new(n, factor);
            for (k, value) in p.smooth.iter_mut().enumerate() {
                value.0 = v.min(sf.eval_atom_refs(a, b, rs[k]));
            }
            p.init_from_smooth_fst(&rs);
            smooth.extend_from_slice(&p.smooth);
            fast.extend_from_slice(&p.fast);
        }

        Self {
            cutoff_sqr,
            max_cutoff_sqr,
            n,
            factor,
            num_atoms: atoms.len(),
            num_classes,
            atom_class,
            table_offset,
            smooth,
            fast,
        }
    }

    #[inline(always)]
    fn offset(&self, i: usize, j: usize) -> usize {
        debug_assert!(i <= j && j < self.num_atoms);
        let ci = self.atom_class[i] as usize;
        let cj = self.atom_class[j] as usize;
        let offset = self.table_offset[ci * self.num_classes + cj];
        debug_assert!(offset != NO_TABLE);
        offset as usize
    }

    /// Number of distinct atom classes (by type, and by charge when it is scored).
    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// Offset of the (i, j) table within `smooth_tables()`; requires i <= j.
    pub fn table_offset(&self, i: usize, j: usize) -> u32 {
        assert!(i <= j && j < self.num_atoms);
        let offset = self.table_offset
            [self.atom_class[i] as usize * self.num_classes + self.atom_class[j] as usize];
        assert!(offset != NO_TABLE);
        assert!(offset as usize + self.n <= self.smooth.len());
        offset
    }

    /// All (energy, derivative / r) tables back to back; see `table_offset`.
    pub fn smooth_tables(&self) -> &[Pair] {
        &self.smooth
    }

    /// Number of distinct lookup tables actually stored.
    pub fn num_tables(&self) -> usize {
        self.fast.len() / self.n
    }

    #[inline]
    pub fn eval_fast(&self, i: usize, j: usize, r2: Fl) -> Fl {
        debug_assert!(r2 <= self.max_cutoff_sqr);
        let k = (self.factor * r2) as usize;
        assert!(k < self.n);
        self.fast[self.offset(i, j) + k]
    }

    /// Interpolated (energy, derivative / r), identical to `PrecalculateElement::eval_deriv`.
    #[inline]
    pub fn eval_deriv(&self, i: usize, j: usize, r2: Fl) -> Pair {
        debug_assert!(r2 <= self.max_cutoff_sqr);
        let r2_factored = self.factor * r2;
        let i1 = r2_factored as usize;
        // i1 + 1 < n holds for every r2 <= max_cutoff_sqr (asserted in `new`).
        assert!(i1 + 1 < self.n);
        let rem = r2_factored - i1 as Fl;
        let base = self.offset(i, j) + i1;
        let [p1, p2]: &[Pair; 2] = self.smooth[base..base + 2].try_into().unwrap();
        let e = p1.0 + rem * (p2.0 - p1.0);
        let dor = p1.1 + rem * (p2.1 - p1.1);
        (e, dor)
    }

    pub fn index_permissive(&self, t1: usize, t2: usize) -> usize {
        crate::triangular_matrix_index::triangular_matrix_index_permissive(self.num_atoms, t1, t2)
    }

    pub fn cutoff_sqr(&self) -> Fl {
        self.cutoff_sqr
    }

    pub fn max_cutoff_sqr(&self) -> Fl {
        self.max_cutoff_sqr
    }

    pub fn factor(&self) -> Fl {
        self.factor
    }

    pub fn widen(&mut self, left: Fl, right: Fl) {
        let n = self.n;
        let rs = calculate_rs(n, self.factor);
        for (smooth, fast) in self.smooth.chunks_mut(n).zip(self.fast.chunks_mut(n)) {
            let mut element = PrecalculateElement {
                smooth: smooth.to_vec(),
                fast: fast.to_vec(),
                factor: self.factor,
            };
            element.widen(&rs, left, right);
            smooth.copy_from_slice(&element.smooth);
            fast.copy_from_slice(&element.fast);
        }
    }
}

fn calculate_rs(n: usize, factor: Fl) -> Vec<Fl> {
    (0..n).map(|i| (i as Fl / factor).sqrt()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom::Atom;
    use crate::atom_constants::{AD_TYPE_C, EL_TYPE_C, XS_TYPE_C_H};
    use crate::atom_type::AtomType;
    use crate::common::MAX_FL;
    use crate::scoring_function::ScoringFunctionChoice;

    #[test]
    fn element_interpolates_derivative_table() {
        let mut element = PrecalculateElement::new(4, 1.0);
        element.smooth[0].0 = 0.0;
        element.smooth[1].0 = 1.0;
        element.smooth[2].0 = 4.0;
        element.smooth[3].0 = 9.0;
        element.init_from_smooth_fst(&[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(element.eval_fast(1.0), 2.5);
        assert_eq!(element.eval_deriv(1.5).0, 2.5);
    }

    #[test]
    fn builds_type_precalculate_table() {
        let sf = ScoringFunction::new(
            ScoringFunctionChoice::Vina,
            vec![
                -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 50.0, 0.05846,
            ],
        );
        let p = Precalculate::new(&sf, MAX_FL, 4.0);
        let index = p.index_permissive(XS_TYPE_C_H, XS_TYPE_C_H);
        let _ = p.eval_fast(index, 1.0);
    }

    struct FakeModel {
        atoms: Vec<Atom>,
    }

    impl PrecalculateByAtomModel for FakeModel {
        fn num_atoms(&self) -> usize {
            self.atoms.len()
        }

        fn atoms(&self) -> &[Atom] {
            &self.atoms
        }
    }

    #[test]
    fn builds_atom_precalculate_table() {
        let sf = ScoringFunction::new(
            ScoringFunctionChoice::Vina,
            vec![
                -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 50.0, 0.05846,
            ],
        );
        let mut atom = Atom::default();
        atom.base.atom_type = AtomType {
            el: EL_TYPE_C,
            ad: AD_TYPE_C,
            xs: XS_TYPE_C_H,
            sy: 0,
        };
        let p = PrecalculateByAtom::new(&sf, &FakeModel { atoms: vec![atom] }, MAX_FL, 4.0);
        let _ = p.eval_fast(0, 0, 1.0);
    }

    fn typed_atom(el: usize, ad: usize, xs: usize, charge: Fl) -> Atom {
        let mut atom = Atom::default();
        atom.base.atom_type = AtomType { el, ad, xs, sy: 0 };
        atom.base.charge = charge;
        atom
    }

    fn mixed_atoms() -> Vec<Atom> {
        use crate::atom_constants::{
            AD_TYPE_N, AD_TYPE_OA, EL_TYPE_N, EL_TYPE_O, XS_TYPE_C_P, XS_TYPE_N_D, XS_TYPE_O_A,
        };
        vec![
            typed_atom(EL_TYPE_C, AD_TYPE_C, XS_TYPE_C_H, 0.012),
            typed_atom(EL_TYPE_O, AD_TYPE_OA, XS_TYPE_O_A, -0.39),
            typed_atom(EL_TYPE_C, AD_TYPE_C, XS_TYPE_C_H, 0.035),
            typed_atom(EL_TYPE_N, AD_TYPE_N, XS_TYPE_N_D, -0.2),
            typed_atom(EL_TYPE_C, AD_TYPE_C, XS_TYPE_C_P, 0.21),
            typed_atom(EL_TYPE_O, AD_TYPE_OA, XS_TYPE_O_A, -0.39),
            typed_atom(EL_TYPE_C, AD_TYPE_C, XS_TYPE_C_H, 0.012),
        ]
    }

    /// Shared class tables must reproduce official Vina's one-table-per-atom-pair
    /// values bit for bit, for charge-independent and charge-dependent scoring.
    #[test]
    fn shared_atom_tables_match_per_pair_reference_bitwise() {
        let scoring = [
            ScoringFunction::new(
                ScoringFunctionChoice::Vina,
                vec![
                    -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 50.0, 0.05846,
                ],
            ),
            ScoringFunction::new(
                ScoringFunctionChoice::Ad42,
                vec![0.1662, 0.1209, 0.1406, 0.1322, 50.0, 0.2983],
            ),
        ];
        let model = FakeModel {
            atoms: mixed_atoms(),
        };
        let factor = 32.0;
        for sf in &scoring {
            let p = PrecalculateByAtom::new(sf, &model, MAX_FL, factor);
            let n = (factor * sqr(sf.max_cutoff())) as usize + 3;
            let rs = calculate_rs(n, factor);
            if sf.uses_charge() {
                assert!(p.num_classes() >= 5);
            } else {
                // Atoms 0/2/6 and 1/5 share types; charges are ignored.
                assert_eq!(p.num_classes(), 4);
            }
            for j in 0..model.atoms.len() {
                for i in 0..=j {
                    let mut reference = PrecalculateElement::new(n, factor);
                    for (k, value) in reference.smooth.iter_mut().enumerate() {
                        value.0 =
                            MAX_FL.min(sf.eval_atom_refs(&model.atoms[i], &model.atoms[j], rs[k]));
                    }
                    reference.init_from_smooth_fst(&rs);
                    for step in 0..400 {
                        let r2 = step as Fl * 0.16 + 0.0123;
                        if r2 > sqr(sf.max_cutoff()) {
                            break;
                        }
                        let (e, d) = p.eval_deriv(i, j, r2);
                        let (re, rd) = reference.eval_deriv(r2);
                        assert_eq!(e.to_bits(), re.to_bits(), "energy {i} {j} {r2}");
                        assert_eq!(d.to_bits(), rd.to_bits(), "derivative {i} {j} {r2}");
                        assert_eq!(
                            p.eval_fast(i, j, r2).to_bits(),
                            reference.eval_fast(r2).to_bits()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn threaded_type_tables_equal_serial() {
        let sf = ScoringFunction::new(
            ScoringFunctionChoice::Vina,
            vec![
                -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 50.0, 0.05846,
            ],
        );
        let serial = Precalculate::new(&sf, MAX_FL, 32.0);
        for threads in [2, 5] {
            assert!(serial == Precalculate::new_with_threads(&sf, MAX_FL, 32.0, threads));
        }
    }
}
