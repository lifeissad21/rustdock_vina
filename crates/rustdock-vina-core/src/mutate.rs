use crate::common::{Fl, EPSILON_FL, PI};
use crate::conf::Conf;
use crate::quaternion::quaternion_increment;
use crate::random::{random_fl, random_inside_sphere, random_int, FastRng, Rng64};

pub trait GyrationRadiusModel {
    fn gyration_radius(&self, ligand_index: usize) -> Fl;
}

#[inline]
pub fn count_mutable_entities(conf: &Conf) -> usize {
    conf.ligands
        .iter()
        .map(|ligand| 2 + ligand.torsions.len())
        .sum::<usize>()
        + conf
            .flex
            .iter()
            .map(|residue| residue.torsions.len())
            .sum::<usize>()
}

/// Precomputed mutation entity count and Boost-compatible integer bucket width
/// (`2^32 / mutable_entities_num`) so [`mutate_conf_cached`] avoids recounting
/// entities and dividing on every Monte Carlo step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MutateCache {
    pub mutable_entities_num: usize,
    pub bucket: u64,
}

impl MutateCache {
    #[inline]
    pub fn new(conf: &Conf) -> Self {
        Self::from_count(count_mutable_entities(conf))
    }

    #[inline]
    pub fn from_count(mutable_entities_num: usize) -> Self {
        let bucket = if mutable_entities_num > 1 {
            4294967296u64 / (mutable_entities_num as u64)
        } else {
            0
        };
        Self {
            mutable_entities_num,
            bucket,
        }
    }
}

#[inline]
fn apply_mutation<M: GyrationRadiusModel>(
    conf: &mut Conf,
    model: &M,
    amplitude: Fl,
    mut which: usize,
    generator: &mut Rng64,
) {
    for (i, ligand) in conf.ligands.iter_mut().enumerate() {
        if which == 0 {
            ligand.rigid.position += amplitude * random_inside_sphere(generator);
            return;
        }
        which -= 1;
        if which == 0 {
            let gr = model.gyration_radius(i);
            if gr > EPSILON_FL {
                let rotation = (amplitude / gr) * random_inside_sphere(generator);
                quaternion_increment(&mut ligand.rigid.orientation, rotation);
            }
            return;
        }
        which -= 1;
        if which < ligand.torsions.len() {
            ligand.torsions[which] = random_fl(-PI, PI, generator);
            return;
        }
        which -= ligand.torsions.len();
    }

    for residue in &mut conf.flex {
        if which < residue.torsions.len() {
            residue.torsions[which] = random_fl(-PI, PI, generator);
            return;
        }
        which -= residue.torsions.len();
    }
}

pub fn mutate_conf<M: GyrationRadiusModel>(
    conf: &mut Conf,
    model: &M,
    amplitude: Fl,
    generator: &mut Rng64,
) {
    let mutable_entities_num = count_mutable_entities(conf);
    if mutable_entities_num == 0 {
        return;
    }
    let which = random_int(0, mutable_entities_num as i32 - 1, generator) as usize;
    apply_mutation(conf, model, amplitude, which, generator);
}

/// Bit-exact equivalent of [`mutate_conf`] using precomputed [`MutateCache`].
#[inline]
pub fn mutate_conf_cached<M: GyrationRadiusModel>(
    conf: &mut Conf,
    model: &M,
    amplitude: Fl,
    cache: &MutateCache,
    generator: &mut Rng64,
) {
    debug_assert_eq!(cache.mutable_entities_num, count_mutable_entities(conf));
    if cache.mutable_entities_num == 0 {
        return;
    }
    let which = if cache.mutable_entities_num == 1 {
        0
    } else {
        let width = cache.mutable_entities_num as u64;
        let bucket = cache.bucket;
        loop {
            let value = u64::from(generator.next_u32()) / bucket;
            if value < width {
                break value as usize;
            }
        }
    };
    apply_mutation(conf, model, amplitude, which, generator);
}

/// Fast-RNG mutation variant for `--precision fast` search mode.
#[inline]
pub fn mutate_conf_fast<M: GyrationRadiusModel>(
    conf: &mut Conf,
    model: &M,
    amplitude: Fl,
    cache: &MutateCache,
    generator: &mut FastRng,
) {
    debug_assert_eq!(cache.mutable_entities_num, count_mutable_entities(conf));
    if cache.mutable_entities_num == 0 {
        return;
    }
    let mut which = if cache.mutable_entities_num == 1 {
        0
    } else {
        generator.random_u64_below(cache.mutable_entities_num as u64) as usize
    };

    for (i, ligand) in conf.ligands.iter_mut().enumerate() {
        if which == 0 {
            ligand.rigid.position += amplitude * generator.random_inside_sphere();
            return;
        }
        which -= 1;
        if which == 0 {
            let gr = model.gyration_radius(i);
            if gr > EPSILON_FL {
                let rotation = (amplitude / gr) * generator.random_inside_sphere();
                quaternion_increment(&mut ligand.rigid.orientation, rotation);
            }
            return;
        }
        which -= 1;
        if which < ligand.torsions.len() {
            ligand.torsions[which] = generator.random_fl(-PI, PI);
            return;
        }
        which -= ligand.torsions.len();
    }

    for residue in &mut conf.flex {
        if which < residue.torsions.len() {
            residue.torsions[which] = generator.random_fl(-PI, PI);
            return;
        }
        which -= residue.torsions.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conf::{Conf, ConfSize};

    struct FakeModel;

    impl GyrationRadiusModel for FakeModel {
        fn gyration_radius(&self, _ligand_index: usize) -> Fl {
            1.0
        }
    }

    #[test]
    fn counts_mutable_entities_like_reference() {
        let conf = Conf::new(&ConfSize {
            ligands: vec![2],
            flex: vec![3],
        });
        assert_eq!(count_mutable_entities(&conf), 7);
    }

    #[test]
    fn mutation_handles_empty_conf() {
        let mut conf = Conf::default();
        mutate_conf(&mut conf, &FakeModel, 2.0, &mut Rng64::new(1));
        assert!(conf.ligands.is_empty());
    }

    #[test]
    fn mutate_conf_cached_matches_mutate_conf_bitwise() {
        let sizes = [
            ConfSize {
                ligands: vec![],
                flex: vec![],
            },
            ConfSize {
                ligands: vec![],
                flex: vec![1], // width == 1 fast path
            },
            ConfSize {
                ligands: vec![0, 3],
                flex: vec![2, 1],
            },
        ];
        for (case_idx, size) in sizes.iter().enumerate() {
            let mut conf_ref = Conf::new(size);
            let mut conf_cached = conf_ref.clone();
            let cache = MutateCache::new(&conf_cached);
            let mut rng_ref = Rng64::new(100 + case_idx as u64);
            let mut rng_cached = Rng64::new(100 + case_idx as u64);
            for step in 0..300 {
                mutate_conf(&mut conf_ref, &FakeModel, 2.0, &mut rng_ref);
                mutate_conf_cached(&mut conf_cached, &FakeModel, 2.0, &cache, &mut rng_cached);
                assert_eq!(conf_cached, conf_ref, "case={case_idx} step={step}");
            }
            assert_eq!(rng_cached.next_u32(), rng_ref.next_u32());
        }
    }

    #[test]
    fn mutate_conf_fast_mutates_within_bounds() {
        let size = ConfSize {
            ligands: vec![3],
            flex: vec![2],
        };
        let mut conf = Conf::new(&size);
        let cache = MutateCache::new(&conf);
        let mut rng = FastRng::new(99);
        for _ in 0..200 {
            mutate_conf_fast(&mut conf, &FakeModel, 2.0, &cache, &mut rng);
            for &t in &conf.ligands[0].torsions {
                assert!((-PI..=PI).contains(&t));
            }
            for &t in &conf.flex[0].torsions {
                assert!((-PI..=PI).contains(&t));
            }
            assert!(conf.ligands[0].rigid.orientation.norm_sqr().is_finite());
        }
    }
}
