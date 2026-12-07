use crate::array3d::checked_multiply3;
use crate::atom::Atom;
use crate::atom_type::{num_atom_types, AtomTyping};
use crate::brick::brick_distance_sqr;
use crate::common::{fl_to_sz, Fl, Vec3, EPSILON_FL};
use crate::grid_dim::{GridDim, GridDims};

pub trait SzvGridModel {
    fn atom_typing_used(&self) -> AtomTyping;
    fn grid_atoms(&self) -> &[Atom];
}

/// Compact receptor atom payload stored contiguously per `SzvGrid` cell
/// for zero-indirection scanning in map population and `NonCache`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SzvAtom {
    pub coords: Vec3,
    pub xs: u8,
}

impl Default for SzvAtom {
    fn default() -> Self {
        Self {
            coords: Vec3::new(0.0, 0.0, 0.0),
            xs: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SzvGrid {
    dims: [usize; 3],
    offsets: Vec<u32>,
    indices: Vec<usize>,
    cell_atoms: Vec<SzvAtom>,
    init: Vec3,
    range: Vec3,
    inv_cell_size: [Fl; 3],
    tolerance: [Fl; 3],
}

impl Default for SzvGrid {
    fn default() -> Self {
        Self {
            dims: [0, 0, 0],
            offsets: Vec::new(),
            indices: Vec::new(),
            cell_atoms: Vec::new(),
            init: Vec3::new(0.0, 0.0, 0.0),
            range: Vec3::new(0.0, 0.0, 0.0),
            inv_cell_size: [0.0; 3],
            tolerance: [0.0; 3],
        }
    }
}

#[inline]
fn axis_aabb_range(
    coord: Fl,
    cutoff: Fl,
    init: Fl,
    inv_cell_size: Fl,
    dim: usize,
) -> (usize, usize) {
    if dim == 0 {
        return (1, 0);
    }
    if inv_cell_size == 0.0 {
        return (0, dim - 1);
    }
    let lo_f = ((coord - cutoff - init) * inv_cell_size).floor() - 1.0;
    let hi_f = ((coord + cutoff - init) * inv_cell_size).ceil() + 1.0;
    let lo = if lo_f <= 0.0 {
        0
    } else if lo_f >= dim as Fl {
        return (1, 0);
    } else {
        lo_f as usize
    };
    let hi = if hi_f < 0.0 {
        return (1, 0);
    } else if hi_f >= (dim - 1) as Fl {
        dim - 1
    } else {
        hi_f as usize
    };
    (lo, hi)
}

impl SzvGrid {
    pub fn new<M: SzvGridModel>(model: &M, gd: &GridDims, cutoff_sqr: Fl) -> Self {
        let dims = [gd[0].n_voxels, gd[1].n_voxels, gd[2].n_voxels];
        let num_cells = checked_multiply3(dims[0], dims[1], dims[2])
            .expect("szv grid dimensions should fit usize");
        let init = Vec3::new(gd[0].begin, gd[1].begin, gd[2].begin);
        let end = Vec3::new(gd[0].end, gd[1].end, gd[2].end);
        let range = end - init;
        let inv_cell_size = [
            if range[0] > 0.0 {
                dims[0] as Fl / range[0]
            } else {
                0.0
            },
            if range[1] > 0.0 {
                dims[1] as Fl / range[1]
            } else {
                0.0
            },
            if range[2] > 0.0 {
                dims[2] as Fl / range[2]
            } else {
                0.0
            },
        ];
        // Reconstructing the upper bound can lose an ulp at translated boxes.
        let tolerance = [
            4.0 * EPSILON_FL * init[0].abs().max((init[0] + range[0]).abs()).max(1.0),
            4.0 * EPSILON_FL * init[1].abs().max((init[1] + range[1]).abs()).max(1.0),
            4.0 * EPSILON_FL * init[2].abs().max((init[2] + range[2]).abs()).max(1.0),
        ];

        let atom_typing = model.atom_typing_used();
        let nat = num_atom_types(atom_typing);
        let grid_atoms = model.grid_atoms();

        let relevant_indexes = grid_atoms
            .iter()
            .enumerate()
            .filter_map(|(i, atom)| {
                let atom_type = atom.base.atom_type.get(atom_typing);
                if atom_type < nat && brick_distance_sqr(init, end, atom.coords) < cutoff_sqr {
                    Some(i)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();

        let x_coords: Vec<Fl> = (0..=dims[0])
            .map(|x| init[0] + range[0] * x as Fl / dims[0] as Fl)
            .collect();
        let y_coords: Vec<Fl> = (0..=dims[1])
            .map(|y| init[1] + range[1] * y as Fl / dims[1] as Fl)
            .collect();
        let z_coords: Vec<Fl> = (0..=dims[2])
            .map(|z| init[2] + range[2] * z as Fl / dims[2] as Fl)
            .collect();

        let cutoff = if cutoff_sqr > 0.0 {
            cutoff_sqr.sqrt()
        } else {
            0.0
        };
        let mut counts = vec![0u32; num_cells];
        let mut entries: Vec<(u32, usize)> = Vec::new();

        // Inverted O(N) loop over relevant atoms in ascending index order preserves
        // exact per-cell atom ordering while only visiting voxels inside each atom's AABB.
        for &atom_idx in &relevant_indexes {
            let coords = grid_atoms[atom_idx].coords;
            let (x0, x1) = axis_aabb_range(coords[0], cutoff, init[0], inv_cell_size[0], dims[0]);
            if x0 > x1 {
                continue;
            }
            let (y0, y1) = axis_aabb_range(coords[1], cutoff, init[1], inv_cell_size[1], dims[1]);
            if y0 > y1 {
                continue;
            }
            let (z0, z1) = axis_aabb_range(coords[2], cutoff, init[2], inv_cell_size[2], dims[2]);
            if z0 > z1 {
                continue;
            }
            for z in z0..=z1 {
                let bz = z_coords[z];
                let ez = z_coords[z + 1];
                for y in y0..=y1 {
                    let by = y_coords[y];
                    let ey = y_coords[y + 1];
                    let row_base = dims[0] * (y + dims[1] * z);
                    for x in x0..=x1 {
                        let begin = Vec3::new(x_coords[x], by, bz);
                        let end = Vec3::new(x_coords[x + 1], ey, ez);
                        if brick_distance_sqr(begin, end, coords) < cutoff_sqr {
                            let cell = x + row_base;
                            counts[cell] += 1;
                            entries.push((cell as u32, atom_idx));
                        }
                    }
                }
            }
        }

        let mut offsets = Vec::with_capacity(num_cells + 1);
        let mut running = 0usize;
        for &c in &counts {
            offsets.push(u32::try_from(running).expect("szv grid CSR exceeds u32"));
            running += c as usize;
        }
        offsets.push(u32::try_from(running).expect("szv grid CSR exceeds u32"));

        let mut cursor = offsets[..num_cells].to_vec();
        let mut indices = vec![0usize; running];
        let mut cell_atoms = vec![SzvAtom::default(); running];
        for &(cell, atom_idx) in &entries {
            let pos = cursor[cell as usize] as usize;
            cursor[cell as usize] += 1;
            indices[pos] = atom_idx;
            let atom = &grid_atoms[atom_idx];
            cell_atoms[pos] = SzvAtom {
                coords: atom.coords,
                xs: atom.base.atom_type.xs.min(u8::MAX as usize) as u8,
            };
        }

        Self {
            dims,
            offsets,
            indices,
            cell_atoms,
            init,
            range,
            inv_cell_size,
            tolerance,
        }
    }

    pub fn average_num_possibilities(&self) -> Fl {
        let num_cells = self.dims[0] * self.dims[1] * self.dims[2];
        self.indices.len() as Fl / num_cells as Fl
    }

    #[inline]
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    #[inline]
    pub fn axis_cell_index(&self, axis: usize, coord: Fl) -> usize {
        let tolerance = self.tolerance[axis];
        assert!(coord + tolerance >= self.init[axis]);
        assert!(coord <= self.init[axis] + self.range[axis] + tolerance);
        let tmp = (coord - self.init[axis]) * self.inv_cell_size[axis];
        fl_to_sz(tmp, self.dims[axis] - 1)
    }

    #[inline]
    pub fn cell_index(&self, coords: Vec3) -> usize {
        let ix = self.axis_cell_index(0, coords[0]);
        let iy = self.axis_cell_index(1, coords[1]);
        let iz = self.axis_cell_index(2, coords[2]);
        ix + self.dims[0] * (iy + self.dims[1] * iz)
    }

    #[inline]
    pub fn cell_atoms(&self, cell: usize) -> &[SzvAtom] {
        let start = self.offsets[cell] as usize;
        let end = self.offsets[cell + 1] as usize;
        &self.cell_atoms[start..end]
    }

    #[inline]
    pub fn possibilities(&self, coords: Vec3) -> &[usize] {
        let cell = self.cell_index(coords);
        let start = self.offsets[cell] as usize;
        let end = self.offsets[cell + 1] as usize;
        &self.indices[start..end]
    }

    #[inline]
    pub fn possibilities_atoms(&self, coords: Vec3) -> &[SzvAtom] {
        self.cell_atoms(self.cell_index(coords))
    }

    pub fn index_to_coord(&self, i: usize, j: usize, k: usize) -> Vec3 {
        let index = Vec3::new(i as Fl, j as Fl, k as Fl);
        Vec3::new(
            self.init[0] + self.range[0] * index[0] / self.dims[0] as Fl,
            self.init[1] + self.range[1] * index[1] / self.dims[1] as Fl,
            self.init[2] + self.range[2] * index[2] / self.dims[2] as Fl,
        )
    }
}

pub fn szv_grid_dims(gd: &GridDims) -> GridDims {
    [single_dim(gd[0]), single_dim(gd[1]), single_dim(gd[2])]
}

fn single_dim(dim: GridDim) -> GridDim {
    let n_fl = (dim.end - dim.begin) / 3.0;
    let n_int = n_fl as i32;
    GridDim::new(
        dim.begin,
        dim.end,
        if n_int < 1 { 1 } else { n_int as usize },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom::Atom;
    use crate::atom_constants::{AD_TYPE_C, EL_TYPE_C, XS_TYPE_C_H};
    use crate::atom_type::AtomType;

    struct FakeModel {
        atoms: Vec<Atom>,
    }

    impl SzvGridModel for FakeModel {
        fn atom_typing_used(&self) -> AtomTyping {
            AtomTyping::Xs
        }

        fn grid_atoms(&self) -> &[Atom] {
            &self.atoms
        }
    }

    #[test]
    fn translated_upper_boundary_survives_rounding() {
        let begin = -10.759111;
        let end = 7.240889;
        assert!(begin + (end - begin) < end);
        let dims = [GridDim::new(begin, end, 6); 3];
        let grid = SzvGrid::new(&FakeModel { atoms: vec![] }, &dims, 4.0);
        assert!(grid.possibilities(Vec3::new(end, end, end)).is_empty());
        assert!(grid
            .possibilities(Vec3::new(begin, begin, begin))
            .is_empty());
    }

    #[test]
    #[should_panic]
    fn still_rejects_coordinates_outside_the_box() {
        let dims = [GridDim::new(-10.759111, 7.240889, 6); 3];
        let grid = SzvGrid::new(&FakeModel { atoms: vec![] }, &dims, 4.0);
        grid.possibilities(Vec3::new(7.241, 0.0, 0.0));
    }

    #[test]
    fn builds_possibility_grid() {
        let mut atom = Atom::default();
        atom.coords = Vec3::new(0.5, 0.5, 0.5);
        atom.base.atom_type = AtomType {
            el: EL_TYPE_C,
            ad: AD_TYPE_C,
            xs: XS_TYPE_C_H,
            sy: 0,
        };
        let dims = [
            GridDim::new(0.0, 3.0, 1),
            GridDim::new(0.0, 3.0, 1),
            GridDim::new(0.0, 3.0, 1),
        ];
        let grid = SzvGrid::new(&FakeModel { atoms: vec![atom] }, &dims, 4.0);
        assert_eq!(grid.possibilities(Vec3::new(0.1, 0.1, 0.1)), &[0]);
        assert_eq!(szv_grid_dims(&dims)[0].n_voxels, 1);
    }

    #[test]
    fn aabb_csr_matches_bruteforce_cell_order_and_packed_atoms() {
        use crate::atom_constants::{XS_TYPE_N_D, XS_TYPE_O_A, XS_TYPE_SIZE};

        let dims = [
            GridDim::new(-7.5, 4.5, 4),
            GridDim::new(1.0, 10.0, 3),
            GridDim::new(-3.0, 6.0, 3),
        ];
        let cutoff_sqr = 16.0;
        let init = Vec3::new(dims[0].begin, dims[1].begin, dims[2].begin);
        let end = Vec3::new(dims[0].end, dims[1].end, dims[2].end);

        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as Fl / (1u64 << 53) as Fl
        };
        let xs_choices = [XS_TYPE_C_H, XS_TYPE_O_A, XS_TYPE_N_D, XS_TYPE_SIZE];
        let atoms: Vec<Atom> = (0..120)
            .map(|i| {
                let mut atom = Atom::default();
                atom.coords = Vec3::new(
                    next() * 24.0 - 13.5,
                    next() * 20.0 - 4.0,
                    next() * 20.0 - 8.5,
                );
                atom.base.atom_type = AtomType {
                    el: EL_TYPE_C,
                    ad: AD_TYPE_C,
                    xs: xs_choices[i % xs_choices.len()],
                    sy: 0,
                };
                atom
            })
            .collect();

        let model = FakeModel {
            atoms: atoms.clone(),
        };
        let grid = SzvGrid::new(&model, &dims, cutoff_sqr);

        let mut total = 0usize;
        for z in 0..dims[2].n_voxels {
            for y in 0..dims[1].n_voxels {
                for x in 0..dims[0].n_voxels {
                    let b = grid.index_to_coord(x, y, z);
                    let e = grid.index_to_coord(x + 1, y + 1, z + 1);
                    let expected: Vec<usize> = atoms
                        .iter()
                        .enumerate()
                        .filter_map(|(i, a)| {
                            if a.base.atom_type.xs < XS_TYPE_SIZE
                                && brick_distance_sqr(init, end, a.coords) < cutoff_sqr
                                && brick_distance_sqr(b, e, a.coords) < cutoff_sqr
                            {
                                Some(i)
                            } else {
                                None
                            }
                        })
                        .collect();
                    let mid = (b + e) * 0.5;
                    let cell = grid.cell_index(mid);
                    assert_eq!(grid.possibilities(mid), expected.as_slice());
                    let packed = grid.possibilities_atoms(mid);
                    assert_eq!(packed, grid.cell_atoms(cell));
                    assert_eq!(packed.len(), expected.len());
                    for (&idx, &sa) in expected.iter().zip(packed.iter()) {
                        assert_eq!(sa.coords, atoms[idx].coords);
                        assert_eq!(sa.xs as usize, atoms[idx].base.atom_type.xs);
                    }
                    total += expected.len();
                }
            }
        }
        let num_cells = dims[0].n_voxels * dims[1].n_voxels * dims[2].n_voxels;
        assert_eq!(
            grid.average_num_possibilities().to_bits(),
            (total as Fl / num_cells as Fl).to_bits()
        );
    }
}
