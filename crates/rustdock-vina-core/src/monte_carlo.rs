use crate::bfgs::BfgsWorkspace;
use crate::common::{Fl, Vec3, MAX_FL};
use crate::conf::{Change, Conf, ConfSize, OutputContainer, OutputType};
use crate::coords::add_to_output_container;
use crate::incrementable::Incrementable;
use crate::mutate::{mutate_conf_cached, mutate_conf_fast, GyrationRadiusModel, MutateCache};
use crate::quasi_newton::{QuasiNewton, QuasiNewtonModel};
use crate::random::{random_fl, FastRng, Rng64};

pub trait MonteCarloModel: QuasiNewtonModel + GyrationRadiusModel {
    fn size(&self) -> ConfSize;
    fn heavy_atom_movable_coords(&self) -> Vec<Vec3>;

    /// Fills `out` with the current heavy-atom movable coordinates, allowing
    /// implementations to reuse `out`'s existing allocation across MC steps.
    #[inline]
    fn fill_heavy_atom_movable_coords(&self, out: &mut Vec<Vec3>) {
        *out = self.heavy_atom_movable_coords();
    }
}

#[inline]
pub fn metropolis_accept(old_f: Fl, new_f: Fl, temperature: Fl, generator: &mut Rng64) -> bool {
    if new_f < old_f {
        return true;
    }
    let acceptance_probability = ((old_f - new_f) / temperature).exp();
    random_fl(0.0, 1.0, generator) < acceptance_probability
}

/// Fast-RNG Metropolis acceptance check for `--precision fast` search mode.
#[inline]
pub fn metropolis_accept_fast(
    old_f: Fl,
    new_f: Fl,
    temperature: Fl,
    generator: &mut FastRng,
) -> bool {
    if new_f < old_f {
        return true;
    }
    let acceptance_probability = ((old_f - new_f) / temperature).exp();
    generator.uniform01() < acceptance_probability
}

#[derive(Debug, Clone, PartialEq)]
pub struct MonteCarlo {
    pub max_evals: u32,
    pub global_steps: u32,
    pub temperature: Fl,
    pub hunt_cap: Vec3,
    pub min_rmsd: Fl,
    pub num_saved_mins: usize,
    pub mutation_amplitude: Fl,
    pub local_steps: u32,
}

impl Default for MonteCarlo {
    fn default() -> Self {
        Self {
            max_evals: 0,
            global_steps: 2500,
            temperature: 1.2,
            hunt_cap: Vec3::new(10.0, 1.5, 10.0),
            min_rmsd: 0.5,
            num_saved_mins: 50,
            mutation_amplitude: 2.0,
            local_steps: 0,
        }
    }
}

impl MonteCarlo {
    pub fn run_best<M: MonteCarloModel>(
        &self,
        model: &mut M,
        corner1: Vec3,
        corner2: Vec3,
        increment_me: Option<&mut dyn Incrementable>,
        generator: &mut Rng64,
    ) -> OutputType {
        let mut out = OutputContainer::new();
        self.run(model, &mut out, corner1, corner2, increment_me, generator);
        assert!(!out.is_empty());
        out.remove(0)
    }

    pub fn run<M: MonteCarloModel>(
        &self,
        model: &mut M,
        out: &mut OutputContainer,
        corner1: Vec3,
        corner2: Vec3,
        increment_me: Option<&mut dyn Incrementable>,
        generator: &mut Rng64,
    ) {
        let size = model.size();
        let mut workspace = BfgsWorkspace::for_size(&size);
        self.run_inner(
            model,
            None,
            out,
            corner1,
            corner2,
            increment_me,
            generator,
            &mut workspace,
        );
    }

    /// Runs a Monte Carlo chain reusing a caller-owned [`BfgsWorkspace`] and
    /// optionally reading step-0 gyration radii from an immutable `initial_model`
    /// so worker threads can reuse a single mutable `model` across tasks while
    /// staying 100% bit-exact with cloning `model` per task.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_workspace<M: MonteCarloModel>(
        &self,
        model: &mut M,
        initial_model: Option<&M>,
        out: &mut OutputContainer,
        corner1: Vec3,
        corner2: Vec3,
        increment_me: Option<&mut dyn Incrementable>,
        generator: &mut Rng64,
        workspace: &mut BfgsWorkspace<Conf, Change>,
    ) {
        self.run_inner(
            model,
            initial_model,
            out,
            corner1,
            corner2,
            increment_me,
            generator,
            workspace,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_inner<M: MonteCarloModel>(
        &self,
        model: &mut M,
        initial_model: Option<&M>,
        out: &mut OutputContainer,
        corner1: Vec3,
        corner2: Vec3,
        mut increment_me: Option<&mut dyn Incrementable>,
        generator: &mut Rng64,
        workspace: &mut BfgsWorkspace<Conf, Change>,
    ) {
        let mut evalcount = 0;
        let authentic_v = Vec3::new(1000.0, 1000.0, 1000.0);
        let size = model.size();
        let mut gradient = Change::new(&size);
        let mut tmp = OutputType::new(Conf::new(&size), 0.0);
        tmp.c.randomize(corner1, corner2, generator);
        let mut candidate = OutputType::new(Conf::new(&size), 0.0);
        let mutate_cache = MutateCache::new(&tmp.c);
        let mut best_e = MAX_FL;
        let quasi_newton = QuasiNewton {
            max_steps: self.local_steps,
            average_required_improvement: 0.0,
        };

        for step in 0..self.global_steps {
            if let Some(increment_me) = increment_me.as_deref_mut() {
                increment_me.increment();
            }
            if self.max_evals > 0 && evalcount > self.max_evals as i32 {
                break;
            }
            candidate.c.clone_from(&tmp.c);
            let gr_model = if step == 0 {
                initial_model.unwrap_or(&*model)
            } else {
                &*model
            };
            mutate_conf_cached(
                &mut candidate.c,
                gr_model,
                self.mutation_amplitude,
                &mutate_cache,
                generator,
            );
            quasi_newton.optimize_with_workspace(
                model,
                &mut candidate,
                &mut gradient,
                self.hunt_cap,
                &mut evalcount,
                workspace,
            );
            if step == 0 || metropolis_accept(tmp.e, candidate.e, self.temperature, generator) {
                std::mem::swap(&mut tmp.c, &mut candidate.c);
                tmp.e = candidate.e;
                if tmp.e < best_e || out.len() < self.num_saved_mins {
                    quasi_newton.optimize_with_workspace(
                        model,
                        &mut tmp,
                        &mut gradient,
                        authentic_v,
                        &mut evalcount,
                        workspace,
                    );
                    model.fill_heavy_atom_movable_coords(&mut tmp.coords);
                    add_to_output_container(out, tmp.clone(), self.min_rmsd, self.num_saved_mins);
                    if tmp.e < best_e {
                        best_e = tmp.e;
                    }
                }
            }
        }
        assert!(!out.is_empty());
        assert!(out.first().unwrap().e <= out.last().unwrap().e);
    }

    pub fn run_best_fast<M: MonteCarloModel>(
        &self,
        model: &mut M,
        corner1: Vec3,
        corner2: Vec3,
        increment_me: Option<&mut dyn Incrementable>,
        generator: &mut FastRng,
    ) -> OutputType {
        let mut out = OutputContainer::new();
        self.run_fast(model, &mut out, corner1, corner2, increment_me, generator);
        assert!(!out.is_empty());
        out.remove(0)
    }

    /// Runs a Monte Carlo chain using `FastRng` (`Xoshiro256++`) and `mutate_conf_fast`
    /// for `--precision fast` search mode.
    pub fn run_fast<M: MonteCarloModel>(
        &self,
        model: &mut M,
        out: &mut OutputContainer,
        corner1: Vec3,
        corner2: Vec3,
        increment_me: Option<&mut dyn Incrementable>,
        generator: &mut FastRng,
    ) {
        let size = model.size();
        let mut workspace = BfgsWorkspace::for_size(&size);
        self.run_inner_fast(
            model,
            None,
            out,
            corner1,
            corner2,
            increment_me,
            generator,
            &mut workspace,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_with_workspace_fast<M: MonteCarloModel>(
        &self,
        model: &mut M,
        initial_model: Option<&M>,
        out: &mut OutputContainer,
        corner1: Vec3,
        corner2: Vec3,
        increment_me: Option<&mut dyn Incrementable>,
        generator: &mut FastRng,
        workspace: &mut BfgsWorkspace<Conf, Change>,
    ) {
        self.run_inner_fast(
            model,
            initial_model,
            out,
            corner1,
            corner2,
            increment_me,
            generator,
            workspace,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_inner_fast<M: MonteCarloModel>(
        &self,
        model: &mut M,
        initial_model: Option<&M>,
        out: &mut OutputContainer,
        corner1: Vec3,
        corner2: Vec3,
        mut increment_me: Option<&mut dyn Incrementable>,
        generator: &mut FastRng,
        workspace: &mut BfgsWorkspace<Conf, Change>,
    ) {
        let mut evalcount = 0;
        let authentic_v = Vec3::new(1000.0, 1000.0, 1000.0);
        let size = model.size();
        let mut gradient = Change::new(&size);
        let mut tmp = OutputType::new(Conf::new(&size), 0.0);
        tmp.c.randomize_fast(corner1, corner2, generator);
        let mut candidate = OutputType::new(Conf::new(&size), 0.0);
        let mutate_cache = MutateCache::new(&tmp.c);
        let mut best_e = MAX_FL;
        let quasi_newton = QuasiNewton {
            max_steps: self.local_steps,
            average_required_improvement: 0.0,
        };

        for step in 0..self.global_steps {
            if let Some(increment_me) = increment_me.as_deref_mut() {
                increment_me.increment();
            }
            if self.max_evals > 0 && evalcount > self.max_evals as i32 {
                break;
            }
            candidate.c.clone_from(&tmp.c);
            let gr_model = if step == 0 {
                initial_model.unwrap_or(&*model)
            } else {
                &*model
            };
            mutate_conf_fast(
                &mut candidate.c,
                gr_model,
                self.mutation_amplitude,
                &mutate_cache,
                generator,
            );
            quasi_newton.optimize_with_workspace(
                model,
                &mut candidate,
                &mut gradient,
                self.hunt_cap,
                &mut evalcount,
                workspace,
            );
            if step == 0 || metropolis_accept_fast(tmp.e, candidate.e, self.temperature, generator)
            {
                std::mem::swap(&mut tmp.c, &mut candidate.c);
                tmp.e = candidate.e;
                if tmp.e < best_e || out.len() < self.num_saved_mins {
                    quasi_newton.optimize_with_workspace(
                        model,
                        &mut tmp,
                        &mut gradient,
                        authentic_v,
                        &mut evalcount,
                        workspace,
                    );
                    model.fill_heavy_atom_movable_coords(&mut tmp.coords);
                    add_to_output_container(out, tmp.clone(), self.min_rmsd, self.num_saved_mins);
                    if tmp.e < best_e {
                        best_e = tmp.e;
                    }
                }
            }
        }
        assert!(!out.is_empty());
        assert!(out.first().unwrap().e <= out.last().unwrap().e);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bfgs::ChangeVector;

    #[derive(Clone)]
    struct FakeModel {
        size: ConfSize,
    }

    impl GyrationRadiusModel for FakeModel {
        fn gyration_radius(&self, _ligand_index: usize) -> Fl {
            1.0
        }
    }

    impl QuasiNewtonModel for FakeModel {
        fn set_conf(&mut self, _conf: &Conf) {}

        fn eval_deriv(&mut self, _v: Vec3, gradient: &mut Change) -> Fl {
            for i in 0..gradient.num_floats() {
                gradient.set(i, 0.0);
            }
            0.0
        }
    }

    impl MonteCarloModel for FakeModel {
        fn size(&self) -> ConfSize {
            self.size.clone()
        }

        fn heavy_atom_movable_coords(&self) -> Vec<Vec3> {
            vec![Vec3::new(0.0, 0.0, 0.0)]
        }
    }

    #[test]
    fn accepts_lower_energy_and_runs_smoke() {
        let mut rng = Rng64::new(5);
        assert!(metropolis_accept(2.0, 1.0, 1.2, &mut rng));

        let mc = MonteCarlo {
            global_steps: 2,
            num_saved_mins: 2,
            ..Default::default()
        };
        let mut model = FakeModel {
            size: ConfSize {
                ligands: vec![1],
                flex: vec![],
            },
        };
        let mut out = Vec::new();
        mc.run(
            &mut model,
            &mut out,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
            None,
            &mut rng,
        );
        assert!(!out.is_empty());
    }

    #[test]
    fn fill_heavy_atom_movable_coords_reuses_buffer_capacity() {
        use std::cell::Cell;

        struct ReuseModel {
            size: ConfSize,
            pos: Vec3,
            reuse_hits: Cell<usize>,
        }

        impl GyrationRadiusModel for ReuseModel {
            fn gyration_radius(&self, _ligand_index: usize) -> Fl {
                1.0
            }
        }

        impl QuasiNewtonModel for ReuseModel {
            fn set_conf(&mut self, conf: &Conf) {
                self.pos = conf.ligands[0].rigid.position;
            }

            fn eval_deriv(&mut self, _v: Vec3, gradient: &mut Change) -> Fl {
                for i in 0..gradient.num_floats() {
                    gradient.set(i, 0.0);
                }
                self.pos.norm_sqr()
            }
        }

        impl MonteCarloModel for ReuseModel {
            fn size(&self) -> ConfSize {
                self.size.clone()
            }

            fn heavy_atom_movable_coords(&self) -> Vec<Vec3> {
                vec![self.pos, self.pos + Vec3::new(1.0, 0.0, 0.0)]
            }

            fn fill_heavy_atom_movable_coords(&self, out: &mut Vec<Vec3>) {
                if out.capacity() >= 2 {
                    self.reuse_hits.set(self.reuse_hits.get() + 1);
                }
                out.clear();
                out.push(self.pos);
                out.push(self.pos + Vec3::new(1.0, 0.0, 0.0));
            }
        }

        let size = ConfSize {
            ligands: vec![1],
            flex: vec![],
        };
        let mc = MonteCarlo {
            global_steps: 10,
            num_saved_mins: 5,
            ..Default::default()
        };
        let mut m1 = ReuseModel {
            size: size.clone(),
            pos: Vec3::new(0.0, 0.0, 0.0),
            reuse_hits: Cell::new(0),
        };
        let mut m2 = ReuseModel {
            size: size.clone(),
            pos: Vec3::new(0.0, 0.0, 0.0),
            reuse_hits: Cell::new(0),
        };
        let mut out1 = Vec::new();
        let mut out2 = Vec::new();
        let mut ws = BfgsWorkspace::for_size(&size);
        mc.run(
            &mut m1,
            &mut out1,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 2.0, 2.0),
            None,
            &mut Rng64::new(19),
        );
        mc.run_with_workspace(
            &mut m2,
            None,
            &mut out2,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 2.0, 2.0),
            None,
            &mut Rng64::new(19),
            &mut ws,
        );
        assert_eq!(out1, out2);
        assert!(!out1.is_empty());
        assert!(m1.reuse_hits.get() > 0, "expected coords buffer reuse");
        assert!(m2.reuse_hits.get() > 0, "expected coords buffer reuse");
    }

    #[test]
    fn fast_monte_carlo_accepts_lower_energy_and_is_deterministic() {
        let mut rng = FastRng::new(5);
        assert!(metropolis_accept_fast(2.0, 1.0, 1.2, &mut rng));

        let size = ConfSize {
            ligands: vec![2],
            flex: vec![1],
        };
        let mc = MonteCarlo {
            global_steps: 12,
            local_steps: 4,
            num_saved_mins: 4,
            ..Default::default()
        };
        let mut m1 = FakeModel { size: size.clone() };
        let mut m2 = FakeModel { size: size.clone() };
        let mut out1 = Vec::new();
        let mut out2 = Vec::new();
        let mut ws = BfgsWorkspace::for_size(&size);
        mc.run_fast(
            &mut m1,
            &mut out1,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 2.0, 2.0),
            None,
            &mut FastRng::new(23),
        );
        mc.run_with_workspace_fast(
            &mut m2,
            None,
            &mut out2,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 2.0, 2.0),
            None,
            &mut FastRng::new(23),
            &mut ws,
        );
        assert!(!out1.is_empty());
        assert_eq!(out1, out2);
        let best = mc.run_best_fast(
            &mut m1,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 2.0, 2.0),
            None,
            &mut FastRng::new(23),
        );
        assert_eq!(best, out1[0]);
    }
}
