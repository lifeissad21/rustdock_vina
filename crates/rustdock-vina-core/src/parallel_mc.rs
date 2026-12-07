use crate::bfgs::BfgsWorkspace;
use crate::common::{Fl, Vec3};
use crate::conf::{OutputContainer, OutputType};
use crate::coords::add_to_output_container;
use crate::monte_carlo::{MonteCarlo, MonteCarloModel};
use crate::parallel_progress::ParallelProgress;
use crate::random::{random_int, FastRng, Rng64};

#[derive(Debug, Clone, PartialEq)]
pub struct ParallelMc {
    pub mc: MonteCarlo,
    pub num_tasks: usize,
    pub num_threads: usize,
    pub display_progress: bool,
}

impl Default for ParallelMc {
    fn default() -> Self {
        Self {
            mc: MonteCarlo::default(),
            num_tasks: 8,
            num_threads: 1,
            display_progress: true,
        }
    }
}

pub fn merge_output_containers(
    incoming: &[OutputType],
    out: &mut OutputContainer,
    min_rmsd: Fl,
    max_size: usize,
) {
    for output in incoming {
        add_to_output_container(out, output.clone(), min_rmsd, max_size);
    }
}

pub fn merge_many_output_containers(
    many: &[OutputContainer],
    out: &mut OutputContainer,
    _min_rmsd: Fl,
    max_size: usize,
) {
    let min_rmsd = 2.0;
    for incoming in many {
        merge_output_containers(incoming, out, min_rmsd, max_size);
    }
    out.sort_by(crate::conf::output_compare);
}

impl ParallelMc {
    pub fn run<M, F>(
        &self,
        model: &M,
        out: &mut OutputContainer,
        corner1: Vec3,
        corner2: Vec3,
        generator: &mut Rng64,
        progress_callback: Option<F>,
    ) where
        M: MonteCarloModel + Clone + Send + Sync,
        F: FnMut(f64),
    {
        assert!(self.num_tasks > 0 && self.num_threads > 0);
        let seeds: Vec<_> = (0..self.num_tasks)
            .map(|_| random_int(0, 1_000_000, generator) as u64)
            .collect();
        // Tasks are handed out dynamically (work sharing) so faster cores take
        // more of them; each task's seed and output slot are fixed by its
        // index, so results do not depend on scheduling.
        let task_outputs: Vec<std::sync::Mutex<OutputContainer>> = (0..self.num_tasks)
            .map(|_| std::sync::Mutex::new(Vec::new()))
            .collect();
        let next_task = std::sync::atomic::AtomicUsize::new(0);
        let workers = self.num_threads.min(self.num_tasks);
        let size = model.size();

        if !self.display_progress {
            // Skip creating an mpsc channel and run worker 0 directly on the
            // calling thread (spawning `workers - 1` helper threads).
            let run_worker = || {
                let mut task_model = model.clone();
                let mut workspace = BfgsWorkspace::for_size(&size);
                loop {
                    let task = next_task.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if task >= seeds.len() {
                        break;
                    }
                    let mut task_out = Vec::new();
                    let mut rng = Rng64::new(seeds[task]);
                    self.mc.run_with_workspace(
                        &mut task_model,
                        Some(model),
                        &mut task_out,
                        corner1,
                        corner2,
                        None,
                        &mut rng,
                        &mut workspace,
                    );
                    *task_outputs[task].lock().expect("task output") = task_out;
                }
            };
            std::thread::scope(|scope| {
                for _ in 1..workers {
                    scope.spawn(run_worker);
                }
                run_worker();
            });
        } else {
            let mut progress = ParallelProgress::new(
                progress_callback.map(|callback| Box::new(callback) as Box<dyn FnMut(f64)>),
            );
            progress.init((self.num_tasks as u32 * self.mc.global_steps) as u64);
            let (sender, receiver) = std::sync::mpsc::channel();
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let sender = sender.clone();
                    let (seeds, task_outputs, next_task, size) =
                        (&seeds, &task_outputs, &next_task, &size);
                    scope.spawn(move || {
                        let mut task_model = model.clone();
                        let mut workspace = BfgsWorkspace::for_size(size);
                        loop {
                            let task = next_task.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if task >= seeds.len() {
                                break;
                            }
                            let mut task_out = Vec::new();
                            let mut rng = Rng64::new(seeds[task]);
                            let mut steps = 0u64;
                            let mut tick = || {
                                steps += 1;
                                if steps % 100 == 0 {
                                    let _ = sender.send(100);
                                }
                            };
                            self.mc.run_with_workspace(
                                &mut task_model,
                                Some(model),
                                &mut task_out,
                                corner1,
                                corner2,
                                Some(&mut tick),
                                &mut rng,
                                &mut workspace,
                            );
                            if steps % 100 != 0 {
                                let _ = sender.send(steps % 100);
                            }
                            *task_outputs[task].lock().expect("task output") = task_out;
                        }
                    });
                }
                drop(sender);
                for steps in receiver {
                    progress.advance(steps);
                }
            });
        }
        let task_outputs: Vec<OutputContainer> = task_outputs
            .into_iter()
            .map(|out| out.into_inner().expect("task output"))
            .collect();

        merge_many_output_containers(&task_outputs, out, self.mc.min_rmsd, self.mc.num_saved_mins);
    }

    /// Parallel Monte Carlo search using `FastRng` (`Xoshiro256++`) for `--precision fast`.
    /// Deterministic and thread-count-invariant for any given seed.
    pub fn run_fast<M, F>(
        &self,
        model: &M,
        out: &mut OutputContainer,
        corner1: Vec3,
        corner2: Vec3,
        generator: &mut FastRng,
        progress_callback: Option<F>,
    ) where
        M: MonteCarloModel + Clone + Send + Sync,
        F: FnMut(f64),
    {
        assert!(self.num_tasks > 0 && self.num_threads > 0);
        let seeds: Vec<_> = (0..self.num_tasks)
            .map(|_| generator.random_int(0, 1_000_000) as u64)
            .collect();
        let task_outputs: Vec<std::sync::Mutex<OutputContainer>> = (0..self.num_tasks)
            .map(|_| std::sync::Mutex::new(Vec::new()))
            .collect();
        let next_task = std::sync::atomic::AtomicUsize::new(0);
        let workers = self.num_threads.min(self.num_tasks);
        let size = model.size();

        if !self.display_progress {
            let run_worker = || {
                let mut task_model = model.clone();
                let mut workspace = BfgsWorkspace::for_size(&size);
                loop {
                    let task = next_task.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if task >= seeds.len() {
                        break;
                    }
                    let mut task_out = Vec::new();
                    let mut rng = FastRng::new(seeds[task]);
                    self.mc.run_with_workspace_fast(
                        &mut task_model,
                        Some(model),
                        &mut task_out,
                        corner1,
                        corner2,
                        None,
                        &mut rng,
                        &mut workspace,
                    );
                    *task_outputs[task].lock().expect("task output") = task_out;
                }
            };
            std::thread::scope(|scope| {
                for _ in 1..workers {
                    scope.spawn(run_worker);
                }
                run_worker();
            });
        } else {
            let mut progress = ParallelProgress::new(
                progress_callback.map(|callback| Box::new(callback) as Box<dyn FnMut(f64)>),
            );
            progress.init((self.num_tasks as u32 * self.mc.global_steps) as u64);
            let (sender, receiver) = std::sync::mpsc::channel();
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let sender = sender.clone();
                    let (seeds, task_outputs, next_task, size) =
                        (&seeds, &task_outputs, &next_task, &size);
                    scope.spawn(move || {
                        let mut task_model = model.clone();
                        let mut workspace = BfgsWorkspace::for_size(size);
                        loop {
                            let task = next_task.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if task >= seeds.len() {
                                break;
                            }
                            let mut task_out = Vec::new();
                            let mut rng = FastRng::new(seeds[task]);
                            let mut steps = 0u64;
                            let mut tick = || {
                                steps += 1;
                                if steps % 100 == 0 {
                                    let _ = sender.send(100);
                                }
                            };
                            self.mc.run_with_workspace_fast(
                                &mut task_model,
                                Some(model),
                                &mut task_out,
                                corner1,
                                corner2,
                                Some(&mut tick),
                                &mut rng,
                                &mut workspace,
                            );
                            if steps % 100 != 0 {
                                let _ = sender.send(steps % 100);
                            }
                            *task_outputs[task].lock().expect("task output") = task_out;
                        }
                    });
                }
                drop(sender);
                for steps in receiver {
                    progress.advance(steps);
                }
            });
        }
        let task_outputs: Vec<OutputContainer> = task_outputs
            .into_iter()
            .map(|out| out.into_inner().expect("task output"))
            .collect();

        merge_many_output_containers(&task_outputs, out, self.mc.min_rmsd, self.mc.num_saved_mins);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bfgs::ChangeVector;
    use crate::conf::{Change, Conf, ConfSize};
    use crate::mutate::GyrationRadiusModel;
    use crate::quasi_newton::QuasiNewtonModel;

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
    fn parallel_mc_runs_tasks_with_stable_merge_order() {
        let pmc = ParallelMc {
            mc: MonteCarlo {
                global_steps: 1,
                num_saved_mins: 2,
                ..Default::default()
            },
            num_tasks: 2,
            num_threads: 1,
            display_progress: false,
        };
        let model = FakeModel {
            size: ConfSize {
                ligands: vec![1],
                flex: vec![],
            },
        };
        let mut out = Vec::new();
        pmc.run(
            &model,
            &mut out,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
            &mut Rng64::new(3),
            Option::<fn(f64)>::None,
        );
        assert!(!out.is_empty());
    }

    #[test]
    fn parallel_mc_clones_once_per_worker_and_is_thread_count_invariant() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct StatefulModel {
            size: ConfSize,
            clones: Arc<AtomicUsize>,
            current_torsion: Fl,
            current_pos: Vec3,
        }

        impl Clone for StatefulModel {
            fn clone(&self) -> Self {
                self.clones.fetch_add(1, Ordering::Relaxed);
                Self {
                    size: self.size.clone(),
                    clones: Arc::clone(&self.clones),
                    current_torsion: self.current_torsion,
                    current_pos: self.current_pos,
                }
            }
        }

        impl GyrationRadiusModel for StatefulModel {
            fn gyration_radius(&self, _ligand_index: usize) -> Fl {
                // Intentionally depends on current conformation to verify step-0
                // reads the immutable initial model rather than stale worker state.
                1.5 + 0.5 * self.current_torsion.cos()
            }
        }

        impl QuasiNewtonModel for StatefulModel {
            fn set_conf(&mut self, conf: &Conf) {
                self.current_pos = conf.ligands[0].rigid.position;
                self.current_torsion = conf.ligands[0].torsions[0];
            }

            fn eval_deriv(&mut self, _v: Vec3, gradient: &mut Change) -> Fl {
                for k in 0..3 {
                    gradient.ligands[0].rigid.position[k] = 2.0 * self.current_pos[k];
                    gradient.ligands[0].rigid.orientation[k] = 0.0;
                }
                gradient.ligands[0].torsions[0] = self.current_torsion.sin();
                self.current_pos.norm_sqr() + (1.0 - self.current_torsion.cos())
            }
        }

        impl MonteCarloModel for StatefulModel {
            fn size(&self) -> ConfSize {
                self.size.clone()
            }

            fn heavy_atom_movable_coords(&self) -> Vec<Vec3> {
                vec![self.current_pos]
            }
        }

        let clones_1 = Arc::new(AtomicUsize::new(0));
        let clones_2 = Arc::new(AtomicUsize::new(0));
        let clones_prog = Arc::new(AtomicUsize::new(0));
        let make_model = |clones: Arc<AtomicUsize>| StatefulModel {
            size: ConfSize {
                ligands: vec![1],
                flex: vec![],
            },
            clones,
            current_torsion: 0.7,
            current_pos: Vec3::new(0.0, 0.0, 0.0),
        };

        let base_mc = MonteCarlo {
            global_steps: 25,
            local_steps: 5,
            num_saved_mins: 5,
            ..Default::default()
        };

        let mut out_1 = Vec::new();
        ParallelMc {
            mc: base_mc.clone(),
            num_tasks: 6,
            num_threads: 1,
            display_progress: false,
        }
        .run(
            &make_model(Arc::clone(&clones_1)),
            &mut out_1,
            Vec3::new(-2.0, -2.0, -2.0),
            Vec3::new(2.0, 2.0, 2.0),
            &mut Rng64::new(42),
            Option::<fn(f64)>::None,
        );
        assert_eq!(clones_1.load(Ordering::Relaxed), 1);

        let mut out_2 = Vec::new();
        ParallelMc {
            mc: base_mc.clone(),
            num_tasks: 6,
            num_threads: 2,
            display_progress: false,
        }
        .run(
            &make_model(Arc::clone(&clones_2)),
            &mut out_2,
            Vec3::new(-2.0, -2.0, -2.0),
            Vec3::new(2.0, 2.0, 2.0),
            &mut Rng64::new(42),
            Option::<fn(f64)>::None,
        );
        assert_eq!(clones_2.load(Ordering::Relaxed), 2);
        assert_eq!(out_1, out_2);

        let mut out_prog = Vec::new();
        let mut progress_updates = Vec::new();
        ParallelMc {
            mc: base_mc,
            num_tasks: 6,
            num_threads: 2,
            display_progress: true,
        }
        .run(
            &make_model(Arc::clone(&clones_prog)),
            &mut out_prog,
            Vec3::new(-2.0, -2.0, -2.0),
            Vec3::new(2.0, 2.0, 2.0),
            &mut Rng64::new(42),
            Some(|pct: f64| progress_updates.push(pct)),
        );
        assert_eq!(clones_prog.load(Ordering::Relaxed), 2);
        assert_eq!(out_1, out_prog);
        assert!(!progress_updates.is_empty());
    }

    #[test]
    fn parallel_mc_fast_is_thread_count_invariant_and_reports_progress() {
        let base_mc = MonteCarlo {
            global_steps: 20,
            local_steps: 4,
            num_saved_mins: 4,
            ..Default::default()
        };
        let model = FakeModel {
            size: ConfSize {
                ligands: vec![2],
                flex: vec![],
            },
        };
        let mut out_1 = Vec::new();
        ParallelMc {
            mc: base_mc.clone(),
            num_tasks: 6,
            num_threads: 1,
            display_progress: false,
        }
        .run_fast(
            &model,
            &mut out_1,
            Vec3::new(-2.0, -2.0, -2.0),
            Vec3::new(2.0, 2.0, 2.0),
            &mut FastRng::new(42),
            Option::<fn(f64)>::None,
        );
        let mut out_2 = Vec::new();
        ParallelMc {
            mc: base_mc.clone(),
            num_tasks: 6,
            num_threads: 3,
            display_progress: false,
        }
        .run_fast(
            &model,
            &mut out_2,
            Vec3::new(-2.0, -2.0, -2.0),
            Vec3::new(2.0, 2.0, 2.0),
            &mut FastRng::new(42),
            Option::<fn(f64)>::None,
        );
        let mut out_prog = Vec::new();
        let mut progress_updates = Vec::new();
        ParallelMc {
            mc: base_mc,
            num_tasks: 6,
            num_threads: 2,
            display_progress: true,
        }
        .run_fast(
            &model,
            &mut out_prog,
            Vec3::new(-2.0, -2.0, -2.0),
            Vec3::new(2.0, 2.0, 2.0),
            &mut FastRng::new(42),
            Some(|pct: f64| progress_updates.push(pct)),
        );
        assert!(!out_1.is_empty());
        assert_eq!(out_1, out_2);
        assert_eq!(out_1, out_prog);
        assert!(!progress_updates.is_empty());
    }
}
