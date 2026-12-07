use crate::bfgs::{bfgs_with_workspace, BfgsWorkspace};
use crate::common::{Fl, Vec3};
use crate::conf::{Change, Conf, OutputType};

pub trait QuasiNewtonModel {
    fn set_conf(&mut self, conf: &Conf);
    fn eval_deriv(&mut self, v: Vec3, gradient: &mut Change) -> Fl;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuasiNewton {
    pub max_steps: u32,
    pub average_required_improvement: Fl,
}

impl Default for QuasiNewton {
    fn default() -> Self {
        Self {
            max_steps: 1000,
            average_required_improvement: 0.0,
        }
    }
}

impl QuasiNewton {
    pub fn optimize<M: QuasiNewtonModel>(
        &self,
        model: &mut M,
        out: &mut OutputType,
        gradient: &mut Change,
        v: Vec3,
        evalcount: &mut i32,
    ) {
        let mut workspace = BfgsWorkspace::new(&out.c, gradient);
        self.optimize_with_workspace(model, out, gradient, v, evalcount, &mut workspace);
    }

    #[inline]
    pub fn optimize_with_workspace<M: QuasiNewtonModel>(
        &self,
        model: &mut M,
        out: &mut OutputType,
        gradient: &mut Change,
        v: Vec3,
        evalcount: &mut i32,
        workspace: &mut BfgsWorkspace<Conf, Change>,
    ) {
        let mut aux = |conf: &Conf, gradient: &mut Change| {
            model.set_conf(conf);
            model.eval_deriv(v, gradient)
        };
        let outcome = bfgs_with_workspace(
            &mut aux,
            &mut out.c,
            gradient,
            self.max_steps,
            self.average_required_improvement,
            10,
            evalcount,
            workspace,
            false,
        );
        if outcome.rolled_back {
            model.set_conf(&out.c);
        }
        out.e = outcome.energy;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bfgs::ChangeVector;
    use crate::conf::{ConfSize, OutputType};

    struct FakeModel;

    impl QuasiNewtonModel for FakeModel {
        fn set_conf(&mut self, _conf: &Conf) {}

        fn eval_deriv(&mut self, _v: Vec3, gradient: &mut Change) -> Fl {
            gradient.set(0, 0.0);
            1.5
        }
    }

    #[test]
    fn updates_output_energy() {
        let size = ConfSize {
            ligands: vec![],
            flex: vec![1],
        };
        let mut out = OutputType::new(Conf::new(&size), 0.0);
        let mut gradient = Change::new(&size);
        let mut evalcount = 0;
        QuasiNewton {
            max_steps: 0,
            average_required_improvement: 0.0,
        }
        .optimize(
            &mut FakeModel,
            &mut out,
            &mut gradient,
            Vec3::new(1.0, 1.0, 1.0),
            &mut evalcount,
        );
        assert_eq!(out.e, 1.5);
        assert_eq!(evalcount, 1);
    }

    struct TrackingModel {
        set_conf_calls: i32,
        last_conf: Option<Conf>,
        uphill: bool,
    }

    impl QuasiNewtonModel for TrackingModel {
        fn set_conf(&mut self, conf: &Conf) {
            self.set_conf_calls += 1;
            self.last_conf = Some(conf.clone());
        }

        fn eval_deriv(&mut self, _v: Vec3, gradient: &mut Change) -> Fl {
            let x = self.last_conf.as_ref().unwrap().flex[0].torsions[0];
            if self.uphill {
                gradient.set(0, -1.0);
                x * x + 10.0 * x.max(0.0)
            } else {
                gradient.set(0, 2.0 * x);
                x * x
            }
        }
    }

    #[test]
    fn optimize_with_workspace_skips_trailing_set_conf_unless_rolled_back() {
        let size = ConfSize {
            ligands: vec![],
            flex: vec![1],
        };
        let mut ws = BfgsWorkspace::for_size(&size);
        let qn = QuasiNewton {
            max_steps: 10,
            average_required_improvement: 0.0,
        };

        // Normal descent: no rollback -> skips redundant trailing `set_conf`.
        let mut start = Conf::new(&size);
        start.flex[0].torsions[0] = 1.5;
        let mut out = OutputType::new(start, 0.0);
        let mut gradient = Change::new(&size);
        let mut evalcount = 0;
        let mut model = TrackingModel {
            set_conf_calls: 0,
            last_conf: None,
            uphill: false,
        };
        qn.optimize_with_workspace(
            &mut model,
            &mut out,
            &mut gradient,
            Vec3::new(1.0, 1.0, 1.0),
            &mut evalcount,
            &mut ws,
        );
        assert_eq!(model.set_conf_calls, evalcount);
        assert_eq!(model.last_conf.as_ref(), Some(&out.c));

        // Rollback case: must call trailing `set_conf` to restore original conf.
        let mut out_rb = OutputType::new(Conf::new(&size), 0.0);
        let mut evalcount_rb = 0;
        let mut model_rb = TrackingModel {
            set_conf_calls: 0,
            last_conf: None,
            uphill: true,
        };
        qn.optimize_with_workspace(
            &mut model_rb,
            &mut out_rb,
            &mut gradient,
            Vec3::new(1.0, 1.0, 1.0),
            &mut evalcount_rb,
            &mut ws,
        );
        assert_eq!(model_rb.set_conf_calls, evalcount_rb + 1);
        assert_eq!(model_rb.last_conf.as_ref(), Some(&out_rb.c));
    }
}
