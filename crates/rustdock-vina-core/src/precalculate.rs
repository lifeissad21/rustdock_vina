use crate::atom::Atom;
use crate::atom_type::AtomTyping;
use crate::common::{sqr, Fl, Pair, EPSILON_FL};
use crate::potentials::{is_ad_glued, is_glued};
use crate::scoring_function::ScoringFunction;
use crate::triangular_matrix_index::{triangular_matrix_index, triangular_matrix_index_permissive};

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

#[inline]
fn init_derivatives_from_smooth_fst(smooth: &mut [Pair], rs: &[Fl]) {
    let n = smooth.len();
    debug_assert_eq!(rs.len(), n);
    if n == 0 {
        return;
    }
    smooth[0].1 = 0.0;
    for i in 1..n.saturating_sub(1) {
        let delta = rs[i + 1] - rs[i - 1];
        let r = rs[i];
        smooth[i].1 = (smooth[i + 1].0 - smooth[i - 1].0) / (delta * r);
    }
    smooth[n - 1].1 = 0.0;
}

fn min_smooth_fst_slice(smooth: &[Pair]) -> usize {
    let mut tmp = 0;
    for i_inv in 0..smooth.len() {
        let i = smooth.len() - i_inv - 1;
        if i_inv == 0 || smooth[i].0 < smooth[tmp].0 {
            tmp = i;
        }
    }
    tmp
}

#[inline]
fn eval_deriv_slice(smooth: &[Pair], factor: Fl, r2: Fl) -> Pair {
    let r2_factored = factor * r2;
    let i1 = r2_factored as usize;
    if i1 + 1 >= smooth.len() {
        return (smooth.last().map_or(0.0, |p| p.0), 0.0);
    }
    let rem = r2_factored - i1 as Fl;
    let p1 = smooth[i1];
    let p2 = smooth[i1 + 1];
    let e = p1.0 + rem * (p2.0 - p1.0);
    let dor = p1.1 + rem * (p2.1 - p1.1);
    (e, dor)
}

fn widen_slice(smooth: &mut [Pair], rs: &[Fl], factor: Fl, left: Fl, right: Fl) {
    let n = smooth.len();
    assert_eq!(rs.len(), n);
    if n == 0 {
        return;
    }
    let mut tmp = vec![0.0; n];
    let min_index = min_smooth_fst_slice(smooth);
    let optimal_r = rs[min_index];
    let last_r = *rs.last().expect("rs non-empty");
    for i in 0..n {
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
        if r > last_r {
            r = last_r;
        }
        tmp[i] = eval_deriv_slice(smooth, factor, sqr(r)).0;
    }
    for (pair, value) in smooth.iter_mut().zip(tmp) {
        pair.0 = value;
    }
    init_derivatives_from_smooth_fst(smooth, rs);
}

#[derive(Debug, Clone, PartialEq)]
pub struct Precalculate {
    cutoff_sqr: Fl,
    max_cutoff_sqr: Fl,
    n_cutoff: usize,
    n_max_cutoff: usize,
    factor: Fl,
    dim: usize,
    /// Offset into `smooth` for each symmetric triangular pair index, or `NO_TABLE`.
    table_offset: Vec<u32>,
    /// Length of each pair's table in `smooth` (0 when not built).
    table_len: Vec<u32>,
    /// Contiguous storage for all built tables: `(energy, d energy / r / dr)`.
    smooth: Vec<Pair>,
    num_tables: usize,
}

impl Precalculate {
    pub fn new(sf: &ScoringFunction, v: Fl, factor: Fl) -> Self {
        Self::new_with_threads(sf, v, factor, 1)
    }

    /// `new` with tables built on up to `threads` threads. Each table is
    /// computed exactly as in the serial version, so results are identical.
    pub fn new_with_threads(sf: &ScoringFunction, v: Fl, factor: Fl, threads: usize) -> Self {
        let dim = sf.num_atom_types();
        let num_slots = dim * (dim + 1) / 2;
        let needed_slots = vec![true; num_slots];
        Self::build_from_slots(sf, v, factor, &needed_slots, threads)
    }

    /// Builds pair tables only for symmetric `(t1, t2)` pairs with `t1 in active_types_a`
    /// and `t2 in active_types_b` (order-independent).
    pub fn new_for_types(
        sf: &ScoringFunction,
        v: Fl,
        factor: Fl,
        active_types_a: &[usize],
        active_types_b: &[usize],
    ) -> Self {
        Self::new_for_types_with_threads(sf, v, factor, active_types_a, active_types_b, 1)
    }

    /// Multi-threaded variant of `new_for_types`.
    pub fn new_for_types_with_threads(
        sf: &ScoringFunction,
        v: Fl,
        factor: Fl,
        active_types_a: &[usize],
        active_types_b: &[usize],
        threads: usize,
    ) -> Self {
        let dim = sf.num_atom_types();
        let num_slots = dim * (dim + 1) / 2;
        let mut needed_slots = vec![false; num_slots];
        for &a in active_types_a {
            if a >= dim {
                continue;
            }
            for &b in active_types_b {
                if b >= dim {
                    continue;
                }
                let slot = triangular_matrix_index_permissive(dim, a, b);
                needed_slots[slot] = true;
            }
        }
        Self::build_from_slots(sf, v, factor, &needed_slots, threads)
    }

    fn build_from_slots(
        sf: &ScoringFunction,
        v: Fl,
        factor: Fl,
        needed_slots: &[bool],
        threads: usize,
    ) -> Self {
        let cutoff_sqr = sqr(sf.cutoff());
        let max_cutoff_sqr = sqr(sf.max_cutoff());
        let n_cutoff = (factor * cutoff_sqr) as usize + 3;
        let n_max_cutoff = (factor * max_cutoff_sqr) as usize + 3;
        assert!(factor > EPSILON_FL);
        assert!((cutoff_sqr * factor) as usize + 1 < n_cutoff);
        assert!(cutoff_sqr * factor + 1.0 < n_cutoff as Fl);
        assert!((max_cutoff_sqr * factor) as usize + 1 < n_max_cutoff);
        assert!(max_cutoff_sqr * factor + 1.0 < n_max_cutoff as Fl);

        let dim = sf.num_atom_types();
        let num_slots = dim * (dim + 1) / 2;
        debug_assert_eq!(needed_slots.len(), num_slots);
        let is_xs = sf.atom_typing() == AtomTyping::Xs;

        let mut table_offset = vec![NO_TABLE; num_slots];
        let mut table_len = vec![0u32; num_slots];
        let mut built_pairs: Vec<(usize, usize, usize)> = Vec::new();
        let mut total_len = 0usize;
        let mut max_len = 0usize;

        for t2 in 0..dim {
            for t1 in 0..=t2 {
                let slot = triangular_matrix_index(dim, t1, t2);
                if !needed_slots[slot] {
                    continue;
                }
                let len = if is_xs && is_glued(t1, t2) {
                    n_max_cutoff
                } else {
                    n_cutoff
                };
                assert!(
                    total_len + len <= u32::MAX as usize,
                    "pair tables exceed u32 offsets"
                );
                table_offset[slot] = total_len as u32;
                table_len[slot] = len as u32;
                built_pairs.push((t1, t2, len));
                total_len += len;
                if len > max_len {
                    max_len = len;
                }
            }
        }

        let mut smooth = vec![(0.0, 0.0); total_len];
        if !built_pairs.is_empty() {
            let rs = calculate_rs(max_len, factor);
            let mut slices: Vec<(usize, usize, &mut [Pair])> =
                Vec::with_capacity(built_pairs.len());
            let mut rest = smooth.as_mut_slice();
            for &(t1, t2, len) in &built_pairs {
                let (head, tail) = rest.split_at_mut(len);
                slices.push((t1, t2, head));
                rest = tail;
            }

            const CHUNK: usize = 8;
            let threads = threads.clamp(1, slices.len().div_ceil(CHUNK).max(1));
            if threads == 1 {
                for (t1, t2, slice) in &mut slices {
                    let rs_slice = &rs[..slice.len()];
                    sf.fill_type_table(*t1, *t2, rs_slice, v, slice);
                    init_derivatives_from_smooth_fst(slice, rs_slice);
                }
            } else {
                let jobs = std::sync::Mutex::new(slices.chunks_mut(CHUNK));
                let work = || loop {
                    let job = jobs.lock().expect("table job queue").next();
                    let Some(chunk) = job else {
                        break;
                    };
                    for (t1, t2, slice) in chunk.iter_mut() {
                        let rs_slice = &rs[..slice.len()];
                        sf.fill_type_table(*t1, *t2, rs_slice, v, slice);
                        init_derivatives_from_smooth_fst(slice, rs_slice);
                    }
                };
                std::thread::scope(|scope| {
                    for _ in 0..threads {
                        scope.spawn(&work);
                    }
                });
            }
        }

        Self {
            cutoff_sqr,
            max_cutoff_sqr,
            n_cutoff,
            n_max_cutoff,
            factor,
            dim,
            table_offset,
            table_len,
            smooth,
            num_tables: built_pairs.len(),
        }
    }

    #[inline]
    pub fn eval_fast(&self, type_pair_index: usize, r2: Fl) -> Fl {
        debug_assert!(r2 <= self.max_cutoff_sqr);
        let base = self.table_offset[type_pair_index];
        debug_assert!(base != NO_TABLE, "pair table {type_pair_index} not built");
        let len = self.table_len[type_pair_index] as usize;
        let k = (self.factor * r2) as usize;
        if k + 1 < len {
            let idx = base as usize + k;
            (self.smooth[idx + 1].0 + self.smooth[idx].0) * 0.5
        } else if k < len {
            (0.0 + self.smooth[base as usize + k].0) * 0.5
        } else {
            0.0
        }
    }

    #[inline]
    pub fn eval_deriv(&self, type_pair_index: usize, r2: Fl) -> Pair {
        debug_assert!(r2 <= self.max_cutoff_sqr);
        let base = self.table_offset[type_pair_index];
        debug_assert!(base != NO_TABLE, "pair table {type_pair_index} not built");
        let len = self.table_len[type_pair_index] as usize;
        let r2_factored = self.factor * r2;
        let i1 = r2_factored as usize;
        if i1 + 1 >= len {
            return (0.0, 0.0);
        }
        let rem = r2_factored - i1 as Fl;
        let idx = base as usize + i1;
        let [p1, p2]: &[Pair; 2] = self.smooth[idx..idx + 2].try_into().unwrap();
        let e = p1.0 + rem * (p2.0 - p1.0);
        let dor = p1.1 + rem * (p2.1 - p1.1);
        (e, dor)
    }

    /// Fast-path `eval_fast` when the caller has already verified `r2 <= cutoff_sqr`.
    #[inline]
    pub(crate) fn eval_fast_within_cutoff(&self, type_pair_index: usize, r2: Fl) -> Fl {
        debug_assert!(r2 <= self.cutoff_sqr);
        let base = self.table_offset[type_pair_index];
        debug_assert!(base != NO_TABLE, "pair table {type_pair_index} not built");
        let k = (self.factor * r2) as usize;
        debug_assert!(k + 1 < self.table_len[type_pair_index] as usize);
        let idx = base as usize + k;
        (self.smooth[idx + 1].0 + self.smooth[idx].0) * 0.5
    }

    /// Fast-path `eval_deriv` when the caller has already verified `r2 <= cutoff_sqr`.
    #[inline]
    pub(crate) fn eval_deriv_within_cutoff(&self, type_pair_index: usize, r2: Fl) -> Pair {
        debug_assert!(r2 <= self.cutoff_sqr);
        let base = self.table_offset[type_pair_index];
        debug_assert!(base != NO_TABLE, "pair table {type_pair_index} not built");
        let r2_factored = self.factor * r2;
        let i1 = r2_factored as usize;
        debug_assert!(i1 + 1 < self.table_len[type_pair_index] as usize);
        let rem = r2_factored - i1 as Fl;
        let idx = base as usize + i1;
        let [p1, p2]: &[Pair; 2] = self.smooth[idx..idx + 2].try_into().unwrap();
        let e = p1.0 + rem * (p2.0 - p1.0);
        let dor = p1.1 + rem * (p2.1 - p1.1);
        (e, dor)
    }

    #[inline]
    pub fn index_permissive(&self, t1: usize, t2: usize) -> usize {
        triangular_matrix_index_permissive(self.dim, t1, t2)
    }

    #[inline]
    pub fn cutoff_sqr(&self) -> Fl {
        self.cutoff_sqr
    }

    #[inline]
    pub fn max_cutoff_sqr(&self) -> Fl {
        self.max_cutoff_sqr
    }

    #[inline]
    pub fn factor(&self) -> Fl {
        self.factor
    }

    #[inline]
    pub fn smooth_tables(&self) -> &[Pair] {
        &self.smooth
    }

    #[inline]
    pub fn table_offset(&self, type_pair_index: usize) -> Option<u32> {
        let off = self.table_offset[type_pair_index];
        (off != NO_TABLE).then_some(off)
    }

    #[inline]
    pub(crate) fn table_offset_raw(&self, type_pair_index: usize) -> u32 {
        self.table_offset[type_pair_index]
    }

    #[inline]
    pub fn table_len(&self, type_pair_index: usize) -> usize {
        self.table_len[type_pair_index] as usize
    }

    #[inline]
    pub fn num_tables(&self) -> usize {
        self.num_tables
    }

    #[inline]
    pub(crate) fn n_cutoff(&self) -> usize {
        self.n_cutoff
    }

    pub fn widen(&mut self, left: Fl, right: Fl) {
        let max_len = self.table_len.iter().copied().max().unwrap_or(0) as usize;
        if max_len == 0 {
            return;
        }
        let rs = calculate_rs(max_len, self.factor);
        for (&offset, &len) in self.table_offset.iter().zip(&self.table_len) {
            if offset == NO_TABLE {
                continue;
            }
            let start = offset as usize;
            let len = len as usize;
            widen_slice(
                &mut self.smooth[start..start + len],
                &rs[..len],
                self.factor,
                left,
                right,
            );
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
/// each atom's type (and its charge, for AD4 terms) and are symmetric in `(a, b)`,
/// so atoms with identical inputs produce bit-identical tables. Atoms are grouped
/// into equivalence classes and one table is kept per symmetric class pair
/// `(ci.min(cj), ci.max(cj))` that occurs. Non-glue tables are sized to `cutoff`
/// while glue pairs are sized to `max_cutoff`, and `eval_fast` is computed
/// directly from `smooth` without storing a redundant `fast` array.
#[derive(Debug, Clone, PartialEq)]
pub struct PrecalculateByAtom {
    cutoff_sqr: Fl,
    max_cutoff_sqr: Fl,
    n_cutoff: usize,
    n_max_cutoff: usize,
    factor: Fl,
    num_atoms: usize,
    num_classes: usize,
    atom_class: Vec<u32>,
    /// Start of each symmetric class pair's table in `smooth`, or `NO_TABLE`.
    table_offset: Vec<u32>,
    /// Length of each symmetric class pair's table in `smooth` (0 if `NO_TABLE`).
    table_len: Vec<u32>,
    /// All tables back to back: `(energy, d energy / r / dr)`.
    smooth: Vec<Pair>,
    num_tables: usize,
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
        let (atoms, atom_class, representatives) = Self::classify_atoms(sf, model);
        let num_classes = representatives.len();
        let num_slots = num_classes * (num_classes + 1) / 2;
        let mut needed_slots = vec![false; num_slots];
        for j in 0..atoms.len() {
            let cj = atom_class[j] as usize;
            for i in 0..=j {
                let ci = atom_class[i] as usize;
                let slot = triangular_matrix_index_permissive(num_classes, ci, cj);
                needed_slots[slot] = true;
            }
        }
        Self::build_from_slots(
            sf,
            atoms,
            atom_class,
            &representatives,
            &needed_slots,
            v,
            factor,
        )
    }

    /// Builds lookup tables only for the symmetric equivalence-class pairs present in `needed_pairs`.
    pub fn new_for_pairs<M: PrecalculateByAtomModel>(
        sf: &ScoringFunction,
        model: &M,
        v: Fl,
        factor: Fl,
        needed_pairs: &[(usize, usize)],
    ) -> Self {
        let (atoms, atom_class, representatives) = Self::classify_atoms(sf, model);
        let num_classes = representatives.len();
        let num_slots = num_classes * (num_classes + 1) / 2;
        let mut needed_slots = vec![false; num_slots];
        for &(i, j) in needed_pairs {
            assert!(i < atoms.len() && j < atoms.len());
            let ci = atom_class[i] as usize;
            let cj = atom_class[j] as usize;
            let slot = triangular_matrix_index_permissive(num_classes, ci, cj);
            needed_slots[slot] = true;
        }
        Self::build_from_slots(
            sf,
            atoms,
            atom_class,
            &representatives,
            &needed_slots,
            v,
            factor,
        )
    }

    fn classify_atoms<'a, M: PrecalculateByAtomModel>(
        sf: &ScoringFunction,
        model: &'a M,
    ) -> (&'a [Atom], Vec<u32>, Vec<usize>) {
        let atoms = model.atoms();
        assert_eq!(atoms.len(), model.num_atoms());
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
        (atoms, atom_class, representatives)
    }

    fn build_from_slots(
        sf: &ScoringFunction,
        atoms: &[Atom],
        atom_class: Vec<u32>,
        representatives: &[usize],
        needed_slots: &[bool],
        v: Fl,
        factor: Fl,
    ) -> Self {
        let cutoff_sqr = sqr(sf.cutoff());
        let max_cutoff_sqr = sqr(sf.max_cutoff());
        let n_cutoff = (factor * cutoff_sqr) as usize + 3;
        let n_max_cutoff = (factor * max_cutoff_sqr) as usize + 3;
        assert!(factor > EPSILON_FL);
        assert!((cutoff_sqr * factor) as usize + 1 < n_cutoff);
        assert!(cutoff_sqr * factor + 1.0 < n_cutoff as Fl);
        assert!((max_cutoff_sqr * factor) as usize + 1 < n_max_cutoff);
        assert!(max_cutoff_sqr * factor + 1.0 < n_max_cutoff as Fl);

        let num_classes = representatives.len();
        let num_slots = num_classes * (num_classes + 1) / 2;
        debug_assert_eq!(needed_slots.len(), num_slots);

        let mut table_offset = vec![NO_TABLE; num_slots];
        let mut table_len = vec![0u32; num_slots];
        let mut needed: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut total_len = 0usize;
        let mut max_len = 0usize;

        for cj in 0..num_classes {
            for ci in 0..=cj {
                let slot = triangular_matrix_index(num_classes, ci, cj);
                if !needed_slots[slot] {
                    continue;
                }
                let a = &atoms[representatives[ci]];
                let b = &atoms[representatives[cj]];
                let glued = is_glued(a.base.atom_type.xs, b.base.atom_type.xs)
                    || is_ad_glued(a.base.atom_type.ad, b.base.atom_type.ad);
                let len = if glued { n_max_cutoff } else { n_cutoff };
                assert!(
                    total_len + len <= u32::MAX as usize,
                    "pair tables exceed u32 offsets"
                );
                table_offset[slot] = total_len as u32;
                table_len[slot] = len as u32;
                needed.push((ci, cj, total_len, len));
                total_len += len;
                if len > max_len {
                    max_len = len;
                }
            }
        }

        let mut smooth = vec![(0.0, 0.0); total_len];
        if !needed.is_empty() {
            let rs = calculate_rs(max_len, factor);
            for &(ci, cj, offset, len) in &needed {
                let (a, b) = (&atoms[representatives[ci]], &atoms[representatives[cj]]);
                let slice = &mut smooth[offset..offset + len];
                let rs_slice = &rs[..len];
                sf.fill_atom_table(a, b, rs_slice, v, slice);
                init_derivatives_from_smooth_fst(slice, rs_slice);
            }
        }

        Self {
            cutoff_sqr,
            max_cutoff_sqr,
            n_cutoff,
            n_max_cutoff,
            factor,
            num_atoms: atoms.len(),
            num_classes,
            atom_class,
            table_offset,
            table_len,
            smooth,
            num_tables: needed.len(),
        }
    }

    #[inline(always)]
    fn offset_and_len(&self, i: usize, j: usize) -> (usize, usize) {
        debug_assert!(i <= j && j < self.num_atoms);
        let ci = self.atom_class[i] as usize;
        let cj = self.atom_class[j] as usize;
        let slot = triangular_matrix_index_permissive(self.num_classes, ci, cj);
        let offset = self.table_offset[slot];
        debug_assert!(offset != NO_TABLE);
        (offset as usize, self.table_len[slot] as usize)
    }

    /// Number of distinct atom classes (by type, and by charge when it is scored).
    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// Offset of the (i, j) table within `smooth_tables()`; requires i <= j.
    pub fn table_offset(&self, i: usize, j: usize) -> u32 {
        assert!(i <= j && j < self.num_atoms);
        let slot = triangular_matrix_index_permissive(
            self.num_classes,
            self.atom_class[i] as usize,
            self.atom_class[j] as usize,
        );
        let offset = self.table_offset[slot];
        let len = self.table_len[slot] as usize;
        assert!(offset != NO_TABLE);
        assert!(offset as usize + len <= self.smooth.len());
        offset
    }

    /// All (energy, derivative / r) tables back to back; see `table_offset`.
    pub fn smooth_tables(&self) -> &[Pair] {
        &self.smooth
    }

    /// Number of distinct lookup tables actually stored.
    pub fn num_tables(&self) -> usize {
        self.num_tables
    }

    #[inline]
    pub fn eval_fast(&self, i: usize, j: usize, r2: Fl) -> Fl {
        debug_assert!(r2 <= self.max_cutoff_sqr);
        let (base, len) = self.offset_and_len(i, j);
        let k = (self.factor * r2) as usize;
        if k + 1 < len {
            let idx = base + k;
            (self.smooth[idx + 1].0 + self.smooth[idx].0) * 0.5
        } else if k < len {
            (0.0 + self.smooth[base + k].0) * 0.5
        } else {
            0.0
        }
    }

    /// Interpolated (energy, derivative / r), identical to `PrecalculateElement::eval_deriv`.
    #[inline]
    pub fn eval_deriv(&self, i: usize, j: usize, r2: Fl) -> Pair {
        debug_assert!(r2 <= self.max_cutoff_sqr);
        let (base, len) = self.offset_and_len(i, j);
        let r2_factored = self.factor * r2;
        let i1 = r2_factored as usize;
        if i1 + 1 >= len {
            return (0.0, 0.0);
        }
        let rem = r2_factored - i1 as Fl;
        let idx = base + i1;
        let [p1, p2]: &[Pair; 2] = self.smooth[idx..idx + 2].try_into().unwrap();
        let e = p1.0 + rem * (p2.0 - p1.0);
        let dor = p1.1 + rem * (p2.1 - p1.1);
        (e, dor)
    }

    pub fn index_permissive(&self, t1: usize, t2: usize) -> usize {
        triangular_matrix_index_permissive(self.num_atoms, t1, t2)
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
        let max_len = self.table_len.iter().copied().max().unwrap_or(0) as usize;
        if max_len == 0 {
            return;
        }
        let rs = calculate_rs(max_len, self.factor);
        for (&offset, &len) in self.table_offset.iter().zip(&self.table_len) {
            if offset == NO_TABLE {
                continue;
            }
            let start = offset as usize;
            let len = len as usize;
            widen_slice(
                &mut self.smooth[start..start + len],
                &rs[..len],
                self.factor,
                left,
                right,
            );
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

    #[test]
    fn flat_type_tables_match_element_reference_and_shrink_memory() {
        use crate::atom_constants::{XS_TYPE_C_H_CG0, XS_TYPE_G0, XS_TYPE_O_A};

        let sf = ScoringFunction::new(
            ScoringFunctionChoice::Vina,
            vec![
                -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 50.0, 0.05846,
            ],
        );
        let factor = 32.0;
        let p = Precalculate::new(&sf, MAX_FL, factor);
        let n_cutoff = (factor * sqr(sf.cutoff())) as usize + 3;
        let n_max = (factor * sqr(sf.max_cutoff())) as usize + 3;

        // Non-glue pairs use n_cutoff; glue pairs use n_max_cutoff.
        let ch_oa = p.index_permissive(XS_TYPE_C_H, XS_TYPE_O_A);
        let glue = p.index_permissive(XS_TYPE_G0, XS_TYPE_C_H_CG0);
        assert_eq!(p.table_len(ch_oa), n_cutoff);
        assert_eq!(p.table_len(glue), n_max);
        assert!(p.smooth_tables().len() < 528 * n_max / 5);

        let rs = calculate_rs(n_max, factor);
        for &(t1, t2) in &[(XS_TYPE_C_H, XS_TYPE_O_A), (XS_TYPE_G0, XS_TYPE_C_H_CG0)] {
            let mut reference = PrecalculateElement::new(n_max, factor);
            for (k, value) in reference.smooth.iter_mut().enumerate() {
                value.0 = MAX_FL.min(sf.eval_types(t1, t2, rs[k]));
            }
            reference.init_from_smooth_fst(&rs);
            let idx = p.index_permissive(t1, t2);
            for step in 0..500 {
                let r2 = step as Fl * 0.8 + 0.017;
                if r2 > sqr(sf.max_cutoff()) {
                    break;
                }
                assert_eq!(
                    p.eval_fast(idx, r2).to_bits(),
                    reference.eval_fast(r2).to_bits(),
                    "eval_fast mismatch ({t1}, {t2}) at r2={r2}"
                );
                let (e, d) = p.eval_deriv(idx, r2);
                let (re, rd) = reference.eval_deriv(r2);
                assert_eq!(
                    e.to_bits(),
                    re.to_bits(),
                    "eval_deriv e ({t1}, {t2}) r2={r2}"
                );
                assert_eq!(
                    d.to_bits(),
                    rd.to_bits(),
                    "eval_deriv d ({t1}, {t2}) r2={r2}"
                );
            }
        }
    }

    #[test]
    fn sparse_type_tables_match_full_bitwise() {
        use crate::atom_constants::{XS_TYPE_N_D, XS_TYPE_O_A};

        let sf = ScoringFunction::new(
            ScoringFunctionChoice::Vina,
            vec![
                -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 50.0, 0.05846,
            ],
        );
        let full = Precalculate::new(&sf, MAX_FL, 32.0);
        let types_a = [XS_TYPE_C_H, XS_TYPE_O_A];
        let types_b = [XS_TYPE_C_H, XS_TYPE_N_D];
        let sparse = Precalculate::new_for_types(&sf, MAX_FL, 32.0, &types_a, &types_b);
        let sparse_mt =
            Precalculate::new_for_types_with_threads(&sf, MAX_FL, 32.0, &types_a, &types_b, 2);
        assert_eq!(sparse, sparse_mt);
        assert_eq!(sparse.num_tables(), 4);
        assert!(sparse.smooth_tables().len() < full.smooth_tables().len() / 50);

        for &a in &types_a {
            for &b in &types_b {
                let idx = sparse.index_permissive(a, b);
                assert!(sparse.table_offset(idx).is_some());
                for step in 0..200 {
                    let r2 = step as Fl * 0.31 + 0.01;
                    if r2 > sqr(sf.cutoff()) {
                        break;
                    }
                    assert_eq!(
                        sparse.eval_fast(idx, r2).to_bits(),
                        full.eval_fast(idx, r2).to_bits()
                    );
                    let (e, d) = sparse.eval_deriv(idx, r2);
                    let (fe, fd) = full.eval_deriv(idx, r2);
                    assert_eq!(e.to_bits(), fe.to_bits());
                    assert_eq!(d.to_bits(), fd.to_bits());
                }
            }
        }
    }

    #[test]
    fn atom_precalculate_symmetric_sparse_and_glue_sizing() {
        use crate::atom_constants::{AD_TYPE_CG0, AD_TYPE_G0, XS_TYPE_C_H_CG0, XS_TYPE_G0};

        let sf = ScoringFunction::new(
            ScoringFunctionChoice::Vina,
            vec![
                -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 50.0, 0.05846,
            ],
        );
        let mut atoms = mixed_atoms();
        atoms.push(typed_atom(EL_TYPE_C, AD_TYPE_G0, XS_TYPE_G0, 0.0));
        atoms.push(typed_atom(EL_TYPE_C, AD_TYPE_CG0, XS_TYPE_C_H_CG0, 0.0));
        let model = FakeModel { atoms };

        let factor = 32.0;
        let full = PrecalculateByAtom::new(&sf, &model, MAX_FL, factor);
        // Symmetric triangular class pairs: at most C*(C+1)/2 tables.
        let c = full.num_classes();
        assert!(full.num_tables() <= c * (c + 1) / 2);

        // Sparse pair subset including the glue pair (7, 8).
        let pairs = [(0, 1), (1, 3), (7, 8)];
        let sparse = PrecalculateByAtom::new_for_pairs(&sf, &model, MAX_FL, factor, &pairs);
        assert_eq!(sparse.num_tables(), 3);
        assert!(sparse.smooth_tables().len() < full.smooth_tables().len());

        for &(i, j) in &pairs {
            let max_r2 = if i == 7 && j == 8 {
                sqr(sf.max_cutoff())
            } else {
                sqr(sf.cutoff())
            };
            for step in 0..400 {
                let r2 = step as Fl * 0.9 + 0.013;
                if r2 > max_r2 {
                    break;
                }
                assert_eq!(
                    sparse.eval_fast(i, j, r2).to_bits(),
                    full.eval_fast(i, j, r2).to_bits()
                );
                let (e, d) = sparse.eval_deriv(i, j, r2);
                let (fe, fd) = full.eval_deriv(i, j, r2);
                assert_eq!(e.to_bits(), fe.to_bits());
                assert_eq!(d.to_bits(), fd.to_bits());
            }
        }
    }

    #[test]
    fn widen_matches_element_reference_bitwise() {
        let sf = ScoringFunction::new(
            ScoringFunctionChoice::Vina,
            vec![
                -0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 50.0, 0.05846,
            ],
        );
        let factor = 8.0;
        let mut p =
            Precalculate::new_for_types(&sf, MAX_FL, factor, &[XS_TYPE_C_H], &[XS_TYPE_C_H]);
        p.widen(0.25, 0.5);

        let n_cutoff = (factor * sqr(sf.cutoff())) as usize + 3;
        let rs = calculate_rs(n_cutoff, factor);
        let mut reference = PrecalculateElement::new(n_cutoff, factor);
        for (k, value) in reference.smooth.iter_mut().enumerate() {
            value.0 = MAX_FL.min(sf.eval_types(XS_TYPE_C_H, XS_TYPE_C_H, rs[k]));
        }
        reference.init_from_smooth_fst(&rs);
        reference.widen(&rs, 0.25, 0.5);

        let idx = p.index_permissive(XS_TYPE_C_H, XS_TYPE_C_H);
        for step in 0..200 {
            let r2 = step as Fl * 0.3 + 0.01;
            if r2 > sqr(sf.cutoff()) {
                break;
            }
            assert_eq!(
                p.eval_fast(idx, r2).to_bits(),
                reference.eval_fast(r2).to_bits()
            );
            let (e, d) = p.eval_deriv(idx, r2);
            let (re, rd) = reference.eval_deriv(r2);
            assert_eq!(e.to_bits(), re.to_bits());
            assert_eq!(d.to_bits(), rd.to_bits());
        }
    }
}
