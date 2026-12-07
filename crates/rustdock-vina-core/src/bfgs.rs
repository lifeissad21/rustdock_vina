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

/// Dense lower-level helpers on flat vectors used by `bfgs`. They perform the
/// same floating-point operations, in the same order, as the generic
/// `ChangeVector` functions above, so results are bit-identical.
mod flat {
    use super::{Fl, FlMat, EPSILON_FL};

    #[inline]
    pub fn dot(a: &[Fl], b: &[Fl]) -> Fl {
        let mut tmp = 0.0;
        for (x, y) in a.iter().zip(b) {
            tmp += x * y;
        }
        tmp
    }

    /// Packed upper-triangular storage of `FlMat`: (i, j), i <= j at i + j(j+1)/2.
    #[inline]
    fn index(i: usize, j: usize) -> usize {
        if i <= j {
            i + j * (j + 1) / 2
        } else {
            j + i * (i + 1) / 2
        }
    }

    pub fn minus_mat_vec_product(m: &[Fl], n: usize, input: &[Fl], output: &mut [Fl]) {
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                sum += m[index(i, j)] * input[j];
            }
            output[i] = -sum;
        }
    }

    pub fn bfgs_update(h: &mut FlMat, p: &[Fl], y: &[Fl], minus_hy: &mut [Fl], alpha: Fl) -> bool {
        let n = h.dim();
        let yp = dot(y, p);
        if alpha * yp < EPSILON_FL {
            return false;
        }
        minus_mat_vec_product(h.as_slice(), n, y, minus_hy);
        let yhy = -dot(y, minus_hy);
        let r = 1.0 / (alpha * yp);
        let m = h.as_mut_slice();
        for i in 0..n {
            for j in i..n {
                let k = i + j * (j + 1) / 2;
                m[k] = m[k]
                    + alpha * r * (minus_hy[i] * p[j] + minus_hy[j] * p[i])
                    + alpha * alpha * (r * r * yhy + r) * p[i] * p[j];
            }
        }
        true
    }
}

pub fn bfgs<F, X, C>(
    f: &mut F,
    x: &mut X,
    g: &mut C,
    max_steps: u32,
    _average_required_improvement: Fl,
    _over: usize,
    evalcount: &mut i32,
) -> Fl
where
    F: FnMut(&X, &mut C) -> Fl,
    X: Clone + IncrementBy<C>,
    C: ChangeVector,
{
    // Same algorithm and arithmetic as the reference implementation; vectors
    // live in flat scratch arrays and conformations are copied with
    // `clone_from` so the loop does not allocate.
    let n = g.num_floats();
    let mut h = TriangularMatrix::new(n, 0.0);
    set_diagonal(&mut h, 1.0);

    let mut g_new = g.clone();
    let mut x_new = x.clone();
    let mut f0 = f(x, g);
    *evalcount += 1;

    let f_orig = f0;
    let g_orig = g.clone();
    let x_orig = x.clone();
    let mut p = g.clone();

    let mut scratch = vec![0.0; 4 * n];
    let (gf, rest) = scratch.split_at_mut(n);
    let (pf, rest) = rest.split_at_mut(n);
    let (yf, minus_hy) = rest.split_at_mut(n);
    g.write_flat(gf);

    for step in 0..max_steps {
        flat::minus_mat_vec_product(h.as_slice(), n, gf, pf);
        p.read_flat(pf);

        // line_search
        let c0 = 0.0001;
        let max_trials = 10;
        let multiplier = 0.5;
        let mut alpha = 1.0;
        let pg = flat::dot(pf, gf);
        let mut f1 = 0.0;
        for _ in 0..max_trials {
            x_new.clone_from(x);
            x_new.increment(&p, alpha);
            f1 = f(&x_new, &mut g_new);
            *evalcount += 1;
            if f1 - f0 < c0 * alpha * pg {
                break;
            }
            alpha *= multiplier;
        }

        // y = g_new - g
        g_new.write_flat(yf);
        for (y, g) in yf.iter_mut().zip(gf.iter()) {
            *y -= *g;
        }

        f0 = f1;
        x.clone_from(&x_new);
        if flat::dot(gf, gf).sqrt() < 1e-5 {
            break;
        }
        g.clone_from(&g_new);
        g.write_flat(gf);

        if step == 0 {
            let yy = flat::dot(yf, yf);
            if yy.abs() > EPSILON_FL {
                set_diagonal(&mut h, alpha * flat::dot(yf, pf) / yy);
            }
        }
        flat::bfgs_update(&mut h, pf, yf, minus_hy, alpha);
    }

    if f0 > f_orig {
        f0 = f_orig;
        *x = x_orig;
        *g = g_orig;
    }
    f0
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
}
