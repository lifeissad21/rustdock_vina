use crate::common::{Fl, EPSILON_FL};
use crate::matrix::TriangularMatrix;

pub trait ChangeVector: Clone {
    fn num_floats(&self) -> usize;
    fn get(&self, index: usize) -> Fl;
    fn set(&mut self, index: usize, value: Fl);

    /// Copies all values, in `get` order, into `out` (length `num_floats`).
    fn write_flat(&self, out: &mut [Fl]) {
        for (i, value) in out.iter_mut().enumerate() {
            *value = self.get(i);
        }
    }

    /// Sets all values, in `get` order, from `src` (length `num_floats`).
    fn read_flat(&mut self, src: &[Fl]) {
        for (i, value) in src.iter().enumerate() {
            self.set(i, *value);
        }
    }
}

pub trait IncrementBy<P> {
    fn increment(&mut self, change: &P, factor: Fl);
}

impl ChangeVector for crate::conf::Change {
    fn num_floats(&self) -> usize {
        self.num_floats()
    }

    fn get(&self, index: usize) -> Fl {
        self.get(index)
    }

    fn set(&mut self, index: usize, value: Fl) {
        *self.get_mut(index) = value;
    }

    fn write_flat(&self, out: &mut [Fl]) {
        crate::conf::Change::write_flat(self, out);
    }

    fn read_flat(&mut self, src: &[Fl]) {
        crate::conf::Change::read_flat(self, src);
    }
}

impl IncrementBy<crate::conf::Change> for crate::conf::Conf {
    fn increment(&mut self, change: &crate::conf::Change, factor: Fl) {
        self.increment(change, factor);
    }
}

pub type FlMat = TriangularMatrix<Fl>;

pub fn minus_mat_vec_product<C: ChangeVector>(m: &FlMat, input: &C, output: &mut C) {
    let n = m.dim();
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..n {
            sum += *m.get_permissive(i, j) * input.get(j);
        }
        output.set(i, -sum);
    }
}

pub fn scalar_product<C: ChangeVector>(a: &C, b: &C, n: usize) -> Fl {
    let mut tmp = 0.0;
    for i in 0..n {
        tmp += a.get(i) * b.get(i);
    }
    tmp
}

pub fn bfgs_update<C: ChangeVector>(h: &mut FlMat, p: &C, y: &C, alpha: Fl) -> bool {
    let yp = scalar_product(y, p, h.dim());
    if alpha * yp < EPSILON_FL {
        return false;
    }
    let mut minus_hy = y.clone();
    minus_mat_vec_product(h, y, &mut minus_hy);
    let yhy = -scalar_product(y, &minus_hy, h.dim());
    let r = 1.0 / (alpha * yp);
    let n = p.num_floats();
    for i in 0..n {
        for j in i..n {
            let value = *h.get(i, j)
                + alpha * r * (minus_hy.get(i) * p.get(j) + minus_hy.get(j) * p.get(i))
                + alpha * alpha * (r * r * yhy + r) * p.get(i) * p.get(j);
            *h.get_mut(i, j) = value;
        }
    }
    true
}

pub fn line_search<F, X, C>(
    f: &mut F,
    n: usize,
    x: &X,
    g: &C,
    f0: Fl,
    p: &C,
    x_new: &mut X,
    g_new: &mut C,
    f1: &mut Fl,
    evalcount: &mut i32,
) -> Fl
where
    F: FnMut(&X, &mut C) -> Fl,
    X: Clone + IncrementBy<C>,
    C: ChangeVector,
{
    let c0 = 0.0001;
    let max_trials = 10;
    let multiplier = 0.5;
    let mut alpha = 1.0;
    let pg = scalar_product(p, g, n);

    for _ in 0..max_trials {
        *x_new = x.clone();
        x_new.increment(p, alpha);
        *f1 = f(x_new, g_new);
        *evalcount += 1;
        if *f1 - f0 < c0 * alpha * pg {
            break;
        }
        alpha *= multiplier;
    }
    alpha
}

pub fn set_diagonal(m: &mut FlMat, x: Fl) {
    for i in 0..m.dim() {
        *m.get_mut(i, i) = x;
    }
}

pub fn subtract_change<C: ChangeVector>(b: &mut C, a: &C, n: usize) {
    for i in 0..n {
        b.set(i, b.get(i) - a.get(i));
    }
}

/// Dense lower-level helpers on flat vectors and an `n × n` row-major inverse
/// Hessian used by [`bfgs_with_workspace`]. They perform the same
/// floating-point operations, in the same order, as the generic
/// `ChangeVector` functions above, so results are bit-identical.
mod flat {
    use super::{Fl, EPSILON_FL};

    #[inline]
    pub fn dot(a: &[Fl], b: &[Fl]) -> Fl {
        let mut tmp = 0.0;
        for (x, y) in a.iter().zip(b) {
            tmp += x * y;
        }
        tmp
    }

    #[inline]
    pub fn set_diagonal_dense(h: &mut [Fl], n: usize, value: Fl) {
        for i in 0..n {
            h[i * n + i] = value;
        }
    }

    #[inline]
    pub fn minus_mat_vec_product_dense(m: &[Fl], n: usize, input: &[Fl], output: &mut [Fl]) {
        for i in 0..n {
            let row = &m[i * n..i * n + n];
            let mut sum = 0.0;
            for (&mij, &xj) in row.iter().zip(input.iter()) {
                sum += mij * xj;
            }
            output[i] = -sum;
        }
    }

    #[inline]
    pub fn bfgs_update_dense(
        h: &mut [Fl],
        n: usize,
        p: &[Fl],
        y: &[Fl],
        minus_hy: &mut [Fl],
        alpha: Fl,
    ) -> bool {
        let yp = dot(y, p);
        if alpha * yp < EPSILON_FL {
            return false;
        }
        minus_mat_vec_product_dense(h, n, y, minus_hy);
        let yhy = -dot(y, minus_hy);
        let r = 1.0 / (alpha * yp);
        let c1 = alpha * r;
        let c2 = alpha * alpha * (r * r * yhy + r);
        for i in 0..n {
            let pi = p[i];
            let mhy_i = minus_hy[i];
            let c2_pi = c2 * pi;
            let row_i = i * n;
            for j in i..n {
                let value = h[row_i + j] + c1 * (mhy_i * p[j] + minus_hy[j] * pi) + c2_pi * p[j];
                h[row_i + j] = value;
                h[j * n + i] = value;
            }
        }
        true
    }
}

/// Reusable zero-allocation workspace for repeated BFGS local optimizations.
#[derive(Debug, Clone)]
pub struct BfgsWorkspace<X, C> {
    h_dense: Vec<Fl>,
    x_new: X,
    g_new: C,
    x_orig: X,
    p: C,
    scratch: Vec<Fl>,
}

impl<X: Clone, C: ChangeVector> BfgsWorkspace<X, C> {
    pub fn new(x_template: &X, g_template: &C) -> Self {
        let n = g_template.num_floats();
        Self {
            h_dense: vec![0.0; n * n],
            x_new: x_template.clone(),
            g_new: g_template.clone(),
            x_orig: x_template.clone(),
            p: g_template.clone(),
            scratch: vec![0.0; 5 * n],
        }
    }
}

impl BfgsWorkspace<crate::conf::Conf, crate::conf::Change> {
    pub fn for_size(size: &crate::conf::ConfSize) -> Self {
        let x = crate::conf::Conf::new(size);
        let g = crate::conf::Change::new(size);
        Self::new(&x, &g)
    }
}

/// Result of [`bfgs_with_workspace`], reporting the final energy and whether
/// `x` was rolled back to its initial state (so callers like `QuasiNewton`
/// know whether `model` already has `x` applied).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BfgsOutcome {
    pub energy: Fl,
    pub rolled_back: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn bfgs_with_workspace<F, X, C>(
    f: &mut F,
    x: &mut X,
    g: &mut C,
    max_steps: u32,
    _average_required_improvement: Fl,
    _over: usize,
    evalcount: &mut i32,
    ws: &mut BfgsWorkspace<X, C>,
    restore_grad_on_rollback: bool,
) -> BfgsOutcome
where
    F: FnMut(&X, &mut C) -> Fl,
    X: Clone + IncrementBy<C>,
    C: ChangeVector,
{
    let n = g.num_floats();
    let h_len = n * n;
    if ws.h_dense.len() != h_len {
        ws.h_dense.resize(h_len, 0.0);
    }
    ws.h_dense.fill(0.0);
    flat::set_diagonal_dense(&mut ws.h_dense, n, 1.0);

    let scratch_len = 5 * n;
    if ws.scratch.len() != scratch_len {
        ws.scratch.resize(scratch_len, 0.0);
    }
    if ws.g_new.num_floats() != n {
        ws.g_new.clone_from(g);
        ws.p.clone_from(g);
    }

    let mut f0 = f(x, g);
    *evalcount += 1;

    let f_orig = f0;
    ws.x_orig.clone_from(x);

    let (gf, rest) = ws.scratch.split_at_mut(n);
    let (pf, rest) = rest.split_at_mut(n);
    let (yf, rest) = rest.split_at_mut(n);
    let (minus_hy, g_new_flat) = rest.split_at_mut(n);
    g.write_flat(gf);

    let mut grad_dirty = false;

    for step in 0..max_steps {
        flat::minus_mat_vec_product_dense(&ws.h_dense, n, gf, pf);
        ws.p.read_flat(pf);

        // line_search
        let c0 = 0.0001;
        let max_trials = 10;
        let multiplier = 0.5;
        let mut alpha = 1.0;
        let pg = flat::dot(pf, gf);
        let mut f1 = 0.0;
        for _ in 0..max_trials {
            ws.x_new.clone_from(x);
            ws.x_new.increment(&ws.p, alpha);
            f1 = f(&ws.x_new, &mut ws.g_new);
            *evalcount += 1;
            if f1 - f0 < c0 * alpha * pg {
                break;
            }
            alpha *= multiplier;
        }

        // y = g_new - g
        ws.g_new.write_flat(g_new_flat);
        for ((y, &gn), &go) in yf.iter_mut().zip(g_new_flat.iter()).zip(gf.iter()) {
            *y = gn - go;
        }

        f0 = f1;
        x.clone_from(&ws.x_new);
        if flat::dot(gf, gf) < 1e-10 {
            break;
        }
        gf.copy_from_slice(g_new_flat);
        grad_dirty = true;

        if step == 0 {
            let yy = flat::dot(yf, yf);
            if yy.abs() > EPSILON_FL {
                flat::set_diagonal_dense(&mut ws.h_dense, n, alpha * flat::dot(yf, pf) / yy);
            }
        }
        flat::bfgs_update_dense(&mut ws.h_dense, n, pf, yf, minus_hy, alpha);
    }

    let rolled_back = if f0 > f_orig {
        f0 = f_orig;
        x.clone_from(&ws.x_orig);
        // `g` is never modified inside the loop, so it already holds `g_orig`
        // without needing a separate `g_orig` clone.
        let _ = restore_grad_on_rollback;
        true
    } else {
        if grad_dirty {
            g.read_flat(gf);
        }
        false
    };

    BfgsOutcome {
        energy: f0,
        rolled_back,
    }
}

pub fn bfgs<F, X, C>(
    f: &mut F,
    x: &mut X,
    g: &mut C,
    max_steps: u32,
    average_required_improvement: Fl,
    over: usize,
    evalcount: &mut i32,
) -> Fl
where
    F: FnMut(&X, &mut C) -> Fl,
    X: Clone + IncrementBy<C>,
    C: ChangeVector,
{
    let mut ws = BfgsWorkspace::new(x, g);
    bfgs_with_workspace(
        f,
        x,
        g,
        max_steps,
        average_required_improvement,
        over,
        evalcount,
        &mut ws,
        true,
    )
    .energy
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conf::{Change, Conf, ConfSize};

    #[test]
    fn scalar_product_reads_change_flattening() {
        let size = ConfSize {
            ligands: vec![1],
            flex: vec![],
        };
        let mut a = Change::new(&size);
        let mut b = Change::new(&size);
        a.set(0, 2.0);
        b.set(0, 3.0);
        assert_eq!(scalar_product(&a, &b, a.num_floats()), 6.0);
    }

    #[test]
    fn bfgs_runs_on_quadratic_smoke_case() {
        let size = ConfSize {
            ligands: vec![],
            flex: vec![1],
        };
        let mut x = Conf::new(&size);
        x.flex[0].torsions[0] = 2.0;
        let mut g = Change::new(&size);
        let mut evals = 0;
        let mut f = |conf: &Conf, grad: &mut Change| {
            let value = conf.flex[0].torsions[0];
            grad.set(0, 2.0 * value);
            value * value
        };
        let result = bfgs(&mut f, &mut x, &mut g, 10, 0.0, 10, &mut evals);
        assert!(result <= 4.0);
        assert!(evals > 0);
    }

    /// The original generic implementation, kept as the bit-exact reference.
    fn reference_bfgs<F, X, C>(
        f: &mut F,
        x: &mut X,
        g: &mut C,
        max_steps: u32,
        evalcount: &mut i32,
    ) -> Fl
    where
        F: FnMut(&X, &mut C) -> Fl,
        X: Clone + IncrementBy<C>,
        C: ChangeVector,
    {
        let n = g.num_floats();
        let mut h = TriangularMatrix::new(n, 0.0);
        set_diagonal(&mut h, 1.0);
        let mut g_new = g.clone();
        let mut x_new = x.clone();
        let mut f0 = f(x, g);
        *evalcount += 1;
        let (f_orig, g_orig, x_orig) = (f0, g.clone(), x.clone());
        let mut p = g.clone();
        for step in 0..max_steps {
            minus_mat_vec_product(&h, g, &mut p);
            let mut f1 = 0.0;
            let alpha = line_search(
                f, n, x, g, f0, &p, &mut x_new, &mut g_new, &mut f1, evalcount,
            );
            let mut y = g_new.clone();
            subtract_change(&mut y, g, n);
            f0 = f1;
            *x = x_new.clone();
            if scalar_product(g, g, n).sqrt() < 1e-5 {
                break;
            }
            *g = g_new.clone();
            if step == 0 {
                let yy = scalar_product(&y, &y, n);
                if yy.abs() > EPSILON_FL {
                    set_diagonal(&mut h, alpha * scalar_product(&y, &p, n) / yy);
                }
            }
            bfgs_update(&mut h, &p, &y, alpha);
        }
        if f0 > f_orig {
            f0 = f_orig;
            *x = x_orig;
            *g = g_orig;
        }
        f0
    }

    #[test]
    fn flat_bfgs_matches_reference_bitwise() {
        use crate::common::Vec3;
        use crate::quaternion::Quaternion;
        // A coupled, non-quadratic objective over a ligand (position, orientation,
        // torsions) and a flexible residue, with an analytic gradient.
        let size = ConfSize {
            ligands: vec![3],
            flex: vec![2],
        };
        let objective = |c: &Conf, g: &mut Change| {
            let l = &c.ligands[0];
            let target = Vec3::new(1.5, -0.7, 2.25);
            let d = l.rigid.position - target;
            let q = l.rigid.orientation;
            let mut e = d.norm_sqr() + 0.3 * (d[0] * d[1]).sin() + 0.5 * (1.0 - q.r * q.r);
            for k in 0..3 {
                g.ligands[0].rigid.position[k] = 2.0 * d[k];
                g.ligands[0].rigid.orientation[k] = q.r * [q.i, q.j, q.k][k];
            }
            g.ligands[0].rigid.position[0] += 0.3 * d[1] * (d[0] * d[1]).cos();
            g.ligands[0].rigid.position[1] += 0.3 * d[0] * (d[0] * d[1]).cos();
            for (k, t) in l.torsions.iter().enumerate() {
                e += (1.0 - (t - 0.4 * k as Fl).cos()) * (1.0 + k as Fl);
                g.ligands[0].torsions[k] = (t - 0.4 * k as Fl).sin() * (1.0 + k as Fl);
            }
            for (k, t) in c.flex[0].torsions.iter().enumerate() {
                e += 0.7 * (1.0 - (2.0 * t + k as Fl).cos());
                g.flex[0].torsions[k] = 1.4 * (2.0 * t + k as Fl).sin();
            }
            e
        };
        for (trial, steps) in [(0u32, 30u32), (1, 3), (2, 0), (3, 50)] {
            let mut x = Conf::new(&size);
            x.ligands[0].rigid.position = Vec3::new(-1.0 + trial as Fl, 0.5, 3.0);
            x.ligands[0].rigid.orientation =
                Quaternion::new(0.9, 0.1 * trial as Fl, -0.3, 0.2).normalized();
            x.ligands[0].torsions = vec![2.5, -1.0 + 0.3 * trial as Fl, 0.1];
            x.flex[0].torsions = vec![-2.0, 1.2];
            let mut x_ref = x.clone();
            let (mut g, mut g_ref) = (Change::new(&size), Change::new(&size));
            let (mut evals, mut evals_ref) = (0, 0);
            let mut f = objective;
            let mut f_ref = objective;
            let e = bfgs(&mut f, &mut x, &mut g, steps, 0.0, 10, &mut evals);
            let e_ref = reference_bfgs(&mut f_ref, &mut x_ref, &mut g_ref, steps, &mut evals_ref);
            assert_eq!(e.to_bits(), e_ref.to_bits(), "trial {trial}");
            assert_eq!(evals, evals_ref);
            assert!(
                steps == 0 || evals > 3,
                "objective should take several steps"
            );
            assert_eq!(x, x_ref);
            assert_eq!(g, g_ref);
        }
    }

    #[test]
    fn workspace_reuse_matches_reference_bitwise_including_rollback() {
        use crate::common::Vec3;
        use crate::quaternion::Quaternion;

        let size = ConfSize {
            ligands: vec![2],
            flex: vec![1],
        };
        let mut ws = BfgsWorkspace::for_size(&size);
        let h_cap = ws.h_dense.capacity();
        let scratch_cap = ws.scratch.capacity();

        // Coupled smooth objective for normal descent + early convergence.
        let smooth = |c: &Conf, g: &mut Change| {
            let l = &c.ligands[0];
            let d = l.rigid.position - Vec3::new(0.5, -1.0, 0.25);
            let mut e = d.norm_sqr();
            for k in 0..3 {
                g.ligands[0].rigid.position[k] = 2.0 * d[k];
                g.ligands[0].rigid.orientation[k] = 0.0;
            }
            for (k, t) in l.torsions.iter().enumerate() {
                e += (1.0 - t.cos()) * (k as Fl + 1.0);
                g.ligands[0].torsions[k] = t.sin() * (k as Fl + 1.0);
            }
            let ft = c.flex[0].torsions[0];
            e += 0.5 * ft * ft;
            g.flex[0].torsions[0] = ft;
            e
        };

        for (trial, steps, start_pos) in [
            (0u32, 30u32, Vec3::new(3.0, -2.0, 1.0)),
            (1, 50, Vec3::new(0.5 + 1e-7, -1.0, 0.25)), // hits dot < 1e-10 early exit
            (2, 0, Vec3::new(-1.0, 2.0, 0.5)),          // zero steps
        ] {
            let mut x = Conf::new(&size);
            x.ligands[0].rigid.position = start_pos;
            x.ligands[0].rigid.orientation = Quaternion::new(1.0, 0.0, 0.0, 0.0);
            x.ligands[0].torsions = if trial == 1 {
                vec![0.0, 0.0]
            } else {
                vec![1.2, -0.8]
            };
            x.flex[0].torsions = if trial == 1 { vec![0.0] } else { vec![0.9] };
            let mut x_ref = x.clone();
            let (mut g, mut g_ref) = (Change::new(&size), Change::new(&size));
            let (mut evals, mut evals_ref) = (0, 0);
            let mut f = smooth;
            let mut f_ref = smooth;
            let outcome = bfgs_with_workspace(
                &mut f, &mut x, &mut g, steps, 0.0, 10, &mut evals, &mut ws, true,
            );
            let e_ref = reference_bfgs(&mut f_ref, &mut x_ref, &mut g_ref, steps, &mut evals_ref);
            assert!(!outcome.rolled_back, "trial {trial} should not roll back");
            assert_eq!(outcome.energy.to_bits(), e_ref.to_bits());
            assert_eq!(evals, evals_ref);
            assert_eq!(x, x_ref);
            assert_eq!(g, g_ref);
        }

        // Non-monotone objective whose gradient points uphill so BFGS rolls back.
        let uphill = |c: &Conf, g: &mut Change| {
            let p = c.ligands[0].rigid.position[0];
            g.ligands[0].rigid.position = Vec3::new(-1.0, 0.0, 0.0);
            g.ligands[0].rigid.orientation = Vec3::new(0.0, 0.0, 0.0);
            for t in &mut g.ligands[0].torsions {
                *t = 0.0;
            }
            g.flex[0].torsions[0] = 0.0;
            // Energy increases as p increases (opposite to negative gradient).
            p * p + 10.0 * p.max(0.0)
        };
        let mut x = Conf::new(&size);
        let mut x_ref = x.clone();
        let (mut g, mut g_ref) = (Change::new(&size), Change::new(&size));
        let (mut evals, mut evals_ref) = (0, 0);
        let mut f = uphill;
        let mut f_ref = uphill;
        let outcome = bfgs_with_workspace(
            &mut f, &mut x, &mut g, 5, 0.0, 10, &mut evals, &mut ws, true,
        );
        let e_ref = reference_bfgs(&mut f_ref, &mut x_ref, &mut g_ref, 5, &mut evals_ref);
        assert!(outcome.rolled_back);
        assert_eq!(outcome.energy.to_bits(), e_ref.to_bits());
        assert_eq!(evals, evals_ref);
        assert_eq!(x, x_ref);
        assert_eq!(g, g_ref);

        // Workspace buffers must not have reallocated across calls.
        assert_eq!(ws.h_dense.capacity(), h_cap);
        assert_eq!(ws.scratch.capacity(), scratch_cap);
    }
}
