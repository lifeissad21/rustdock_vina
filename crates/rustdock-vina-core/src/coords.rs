use crate::common::{vec_distance_sqr, Fl, Vec3, MAX_FL};
use crate::conf::{output_compare, OutputContainer, OutputType};

/// Squared upper-bound RMSD between two coordinate lists (avoids `sqrt`).
#[inline]
pub fn rmsd_sqr_upper_bound(a: &[Vec3], b: &[Vec3]) -> Fl {
    assert_eq!(a.len(), b.len());
    let acc: Fl = a.iter().zip(b).map(|(x, y)| vec_distance_sqr(*x, *y)).sum();
    if a.is_empty() {
        0.0
    } else {
        acc / a.len() as Fl
    }
}

#[inline]
pub fn rmsd_upper_bound(a: &[Vec3], b: &[Vec3]) -> Fl {
    rmsd_sqr_upper_bound(a, b).sqrt()
}

/// Finds the closest pose in `b` using squared RMSD (avoids `sqrt` per pose).
#[inline]
pub fn find_closest_sqr(a: &[Vec3], b: &[OutputType]) -> (usize, Fl) {
    let mut tmp = (b.len(), MAX_FL);
    for (i, output) in b.iter().enumerate() {
        let res = rmsd_sqr_upper_bound(a, &output.coords);
        if i == 0 || res < tmp.1 {
            tmp = (i, res);
        }
    }
    tmp
}

#[inline]
pub fn find_closest(a: &[Vec3], b: &[OutputType]) -> (usize, Fl) {
    let (idx, sqr_val) = find_closest_sqr(a, b);
    if idx < b.len() {
        (idx, sqr_val.sqrt())
    } else {
        (idx, MAX_FL)
    }
}

/// Restores sorted order in O(K) after inserting or lowering the energy of
/// `out[idx]` in an already-sorted container. Preserves `slice::sort_by`'s
/// exact tie-breaking stability (equal-energy elements stay to the left).
#[inline]
fn sift_left_sorted(out: &mut [OutputType], idx: usize) {
    let mut target = idx;
    while target > 0 && output_compare(&out[target - 1], &out[idx]) == std::cmp::Ordering::Greater {
        target -= 1;
    }
    if target < idx {
        out[target..=idx].rotate_right(1);
    }
}

pub fn add_to_output_container(
    out: &mut OutputContainer,
    t: OutputType,
    min_rmsd: Fl,
    max_size: usize,
) {
    let closest_sqr = find_closest_sqr(&t.coords, out);
    let min_rmsd_sqr = if min_rmsd > 0.0 {
        min_rmsd * min_rmsd
    } else {
        -1.0
    };
    if closest_sqr.0 < out.len() && closest_sqr.1 < min_rmsd_sqr {
        if t.e < out[closest_sqr.0].e {
            out[closest_sqr.0] = t;
            sift_left_sorted(out, closest_sqr.0);
        }
    } else if out.len() < max_size {
        out.push(t);
        let last = out.len() - 1;
        sift_left_sorted(out, last);
    } else if !out.is_empty() && t.e < out.last().expect("non-empty checked").e {
        let last = out.len() - 1;
        out[last] = t;
        sift_left_sorted(out, last);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::eq_fl;
    use crate::conf::{Conf, OutputType};

    #[test]
    fn computes_rmsd_upper_bound() {
        let a = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)];
        let b = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(3.0, 0.0, 0.0)];
        assert!(eq_fl(rmsd_upper_bound(&a, &b), 2.0_f64.sqrt()));
    }

    #[test]
    fn replaces_similar_higher_energy_pose() {
        let mut out = vec![OutputType {
            coords: vec![Vec3::new(0.0, 0.0, 0.0)],
            ..OutputType::new(Conf::default(), 2.0)
        }];
        let better = OutputType {
            coords: vec![Vec3::new(0.1, 0.0, 0.0)],
            ..OutputType::new(Conf::default(), 1.0)
        };
        add_to_output_container(&mut out, better, 0.5, 10);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].e, 1.0);
    }

    fn reference_add_to_output_container(
        out: &mut OutputContainer,
        t: OutputType,
        min_rmsd: Fl,
        max_size: usize,
    ) {
        let closest_rmsd = find_closest(&t.coords, out);
        if closest_rmsd.0 < out.len() && closest_rmsd.1 < min_rmsd {
            if t.e < out[closest_rmsd.0].e {
                out[closest_rmsd.0] = t;
            }
        } else if out.len() < max_size {
            out.push(t);
        } else if !out.is_empty() && t.e < out.last().expect("non-empty checked").e {
            let last = out.len() - 1;
            out[last] = t;
        }
        out.sort_by(output_compare);
    }

    #[test]
    fn squared_rmsd_clustering_and_sift_match_reference_bitwise() {
        use crate::random::{random_fl, random_int, Rng64};

        let mut rng = Rng64::new(77);
        for (min_rmsd, max_size) in [(0.5, 8usize), (2.0, 5), (0.0, 6), (-1.0, 4)] {
            let mut opt = OutputContainer::new();
            let mut reference = OutputContainer::new();

            for step in 0..200 {
                // Quantize energies periodically to exercise tie-breaking stability.
                let e = if step % 3 == 0 {
                    random_int(-10, 5, &mut rng) as Fl * 0.5
                } else {
                    random_fl(-8.0, 2.0, &mut rng)
                };
                // Cluster positions around a handful of centers to trigger all branches.
                let base = random_int(0, 5, &mut rng) as Fl;
                let coords = vec![
                    Vec3::new(
                        base + random_fl(-0.6, 0.6, &mut rng),
                        random_fl(-0.6, 0.6, &mut rng),
                        0.0,
                    ),
                    Vec3::new(
                        base + random_fl(-0.6, 0.6, &mut rng),
                        1.0 + random_fl(-0.6, 0.6, &mut rng),
                        0.0,
                    ),
                ];
                let pose = OutputType {
                    coords,
                    lb: step as Fl, // unique tag to verify exact tie-break stability
                    ..OutputType::new(Conf::default(), e)
                };
                add_to_output_container(&mut opt, pose.clone(), min_rmsd, max_size);
                reference_add_to_output_container(&mut reference, pose, min_rmsd, max_size);
                assert_eq!(opt, reference, "min_rmsd={min_rmsd} step={step}");
            }
        }
    }
}
