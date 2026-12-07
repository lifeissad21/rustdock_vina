use crate::atom::Atom;
use crate::common::{cross_product, Fl, Mat3, Vec3, EPSILON_FL, ZERO_VEC};
use crate::conf::{
    Change, Conf, LigandChange, LigandConf, ResidueChange, ResidueConf, RigidChange,
};
use crate::quaternion::{angle_axis_to_quaternion, quaternion_to_r3, Quaternion, QT_IDENTITY};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    origin: Vec3,
    orientation_m: Mat3,
    orientation_q: Quaternion,
}

impl Frame {
    #[inline(always)]
    pub fn new(origin: Vec3) -> Self {
        Self {
            origin,
            orientation_m: quaternion_to_r3(QT_IDENTITY),
            orientation_q: QT_IDENTITY,
        }
    }

    #[inline(always)]
    pub fn from_origin_orientation(origin: Vec3, orientation_q: Quaternion) -> Self {
        Self {
            origin,
            orientation_m: quaternion_to_r3(orientation_q),
            orientation_q,
        }
    }

    #[inline(always)]
    pub fn local_to_lab(&self, local_coords: Vec3) -> Vec3 {
        self.origin + self.orientation_m.mul_vec(local_coords)
    }

    #[inline(always)]
    pub fn local_to_lab_direction(&self, local_direction: Vec3) -> Vec3 {
        self.orientation_m.mul_vec(local_direction)
    }

    #[inline(always)]
    pub fn orientation(&self) -> Quaternion {
        self.orientation_q
    }

    #[inline(always)]
    pub fn origin(&self) -> Vec3 {
        self.origin
    }

    #[inline(always)]
    fn set_origin(&mut self, origin: Vec3) {
        self.origin = origin;
    }

    #[inline(always)]
    fn set_orientation(&mut self, q: Quaternion) {
        self.orientation_q = q;
        self.orientation_m = quaternion_to_r3(q);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtomRange {
    pub begin: usize,
    pub end: usize,
}

impl AtomRange {
    pub const fn new(begin: usize, end: usize) -> Self {
        Self { begin, end }
    }

    pub fn len(self) -> usize {
        self.end - self.begin
    }

    pub fn is_empty(self) -> bool {
        self.begin == self.end
    }

    pub fn transform<F>(&mut self, mut f: F)
    where
        F: FnMut(usize) -> usize,
    {
        let diff = self.end - self.begin;
        self.begin = f(self.begin);
        self.end = self.begin + diff;
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AtomFrame {
    pub frame: Frame,
    pub range: AtomRange,
}

impl AtomFrame {
    pub fn new(origin: Vec3, begin: usize, end: usize) -> Self {
        Self {
            frame: Frame::new(origin),
            range: AtomRange::new(begin, end),
        }
    }

    pub fn set_coords(&self, atoms: &[Atom], coords: &mut [Vec3]) {
        assert!(self.range.end <= atoms.len());
        assert!(self.range.end <= coords.len());
        for i in self.range.begin..self.range.end {
            coords[i] = self.frame.local_to_lab(atoms[i].coords);
        }
    }

    pub fn sum_force_and_torque(&self, coords: &[Vec3], forces: &[Vec3]) -> ForceTorque {
        assert!(self.range.end <= coords.len());
        assert!(self.range.end <= forces.len());
        let mut tmp = ForceTorque::default();
        for i in self.range.begin..self.range.end {
            tmp.force += forces[i];
            tmp.torque += cross_product(coords[i] - self.frame.origin(), forces[i]);
        }
        tmp
    }

    pub fn transform<F>(&mut self, f: F)
    where
        F: FnMut(usize) -> usize,
    {
        self.range.transform(f);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForceTorque {
    pub force: Vec3,
    pub torque: Vec3,
}

impl Default for ForceTorque {
    fn default() -> Self {
        Self {
            force: ZERO_VEC,
            torque: ZERO_VEC,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RigidBody {
    pub atom_frame: AtomFrame,
}

impl RigidBody {
    pub fn new(origin: Vec3, begin: usize, end: usize) -> Self {
        Self {
            atom_frame: AtomFrame::new(origin, begin, end),
        }
    }

    pub fn set_conf(&mut self, atoms: &[Atom], coords: &mut [Vec3], c: &crate::conf::RigidConf) {
        self.atom_frame.frame.set_origin(c.position);
        self.atom_frame.frame.set_orientation(c.orientation);
        self.atom_frame.set_coords(atoms, coords);
    }

    pub fn set_derivative(&self, force_torque: ForceTorque, c: &mut RigidChange) {
        c.position = force_torque.force;
        c.orientation = force_torque.torque;
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AxisFrame {
    pub atom_frame: AtomFrame,
    pub axis: Vec3,
}

impl AxisFrame {
    pub fn new(origin: Vec3, begin: usize, end: usize, axis_root: Vec3) -> Self {
        let diff = origin - axis_root;
        let norm = diff.norm();
        assert!(norm >= EPSILON_FL);
        Self {
            atom_frame: AtomFrame::new(origin, begin, end),
            axis: (1.0 / norm) * diff,
        }
    }

    pub fn set_derivative(&self, force_torque: ForceTorque, c: &mut Fl) {
        *c = force_torque.torque.dot(self.axis);
    }
}

pub trait TreeNode: Clone {
    fn atom_frame(&self) -> &AtomFrame;
    fn atom_frame_mut(&mut self) -> &mut AtomFrame;
    fn set_conf(
        &mut self,
        parent: &Frame,
        atoms: &[Atom],
        coords: &mut [Vec3],
        torsions: &mut dyn Iterator<Item = Fl>,
    );
    fn set_derivative(&self, force_torque: ForceTorque, c: &mut Fl);

    fn count_torsions(&self, out: &mut usize) {
        *out += 1;
    }

    fn transform<F>(&mut self, f: F)
    where
        F: FnMut(usize) -> usize,
    {
        self.atom_frame_mut().transform(f);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub axis_frame: AxisFrame,
    pub relative_axis: Vec3,
    pub relative_origin: Vec3,
}

impl Segment {
    pub fn new(origin: Vec3, begin: usize, end: usize, axis_root: Vec3, parent: &Frame) -> Self {
        assert_eq!(parent.orientation(), QT_IDENTITY);
        let axis_frame = AxisFrame::new(origin, begin, end, axis_root);
        Self {
            relative_axis: axis_frame.axis,
            relative_origin: origin - parent.origin(),
            axis_frame,
        }
    }
}

impl TreeNode for Segment {
    fn atom_frame(&self) -> &AtomFrame {
        &self.axis_frame.atom_frame
    }

    fn atom_frame_mut(&mut self) -> &mut AtomFrame {
        &mut self.axis_frame.atom_frame
    }

    fn set_conf(
        &mut self,
        parent: &Frame,
        atoms: &[Atom],
        coords: &mut [Vec3],
        torsions: &mut dyn Iterator<Item = Fl>,
    ) {
        let torsion = torsions.next().expect("segment torsion missing");
        let origin = parent.local_to_lab(self.relative_origin);
        self.axis_frame.atom_frame.frame.set_origin(origin);
        self.axis_frame.axis = parent.local_to_lab_direction(self.relative_axis);
        let mut q = angle_axis_to_quaternion(self.axis_frame.axis, torsion) * parent.orientation();
        q.normalize_approx(1e-6);
        self.axis_frame.atom_frame.frame.set_orientation(q);
        self.axis_frame.atom_frame.set_coords(atoms, coords);
    }

    fn set_derivative(&self, force_torque: ForceTorque, c: &mut Fl) {
        self.axis_frame.set_derivative(force_torque, c);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FirstSegment {
    pub axis_frame: AxisFrame,
}

impl FirstSegment {
    pub fn new(origin: Vec3, begin: usize, end: usize, axis_root: Vec3) -> Self {
        Self {
            axis_frame: AxisFrame::new(origin, begin, end, axis_root),
        }
    }

    pub fn set_conf(&mut self, atoms: &[Atom], coords: &mut [Vec3], torsion: Fl) {
        self.axis_frame
            .atom_frame
            .frame
            .set_orientation(angle_axis_to_quaternion(self.axis_frame.axis, torsion));
        self.axis_frame.atom_frame.set_coords(atoms, coords);
    }

    pub fn set_derivative(&self, force_torque: ForceTorque, c: &mut Fl) {
        self.axis_frame.set_derivative(force_torque, c);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tree<T: TreeNode> {
    pub node: T,
    pub children: Vec<Tree<Segment>>,
}

impl<T: TreeNode> Tree<T> {
    pub fn new(node: T) -> Self {
        Self {
            node,
            children: Vec::new(),
        }
    }

    pub fn set_conf(
        &mut self,
        parent: &Frame,
        atoms: &[Atom],
        coords: &mut [Vec3],
        torsions: &mut dyn Iterator<Item = Fl>,
    ) {
        self.node.set_conf(parent, atoms, coords, torsions);
        branches_set_conf(
            &mut self.children,
            self.node.atom_frame().frame.clone(),
            atoms,
            coords,
            torsions,
        );
    }

    pub fn derivative(
        &self,
        coords: &[Vec3],
        forces: &[Vec3],
        torsion_changes: &mut dyn Iterator<Item = &mut Fl>,
    ) -> ForceTorque {
        let mut force_torque = self.node.atom_frame().sum_force_and_torque(coords, forces);
        let d = torsion_changes
            .next()
            .expect("segment derivative slot missing");
        branches_derivative(
            &self.children,
            self.node.atom_frame().frame.origin(),
            coords,
            forces,
            &mut force_torque,
            torsion_changes,
        );
        self.node.set_derivative(force_torque, d);
        force_torque
    }
}

pub type Branch = Tree<Segment>;
pub type Branches = Vec<Branch>;

pub fn branches_set_conf(
    branches: &mut [Branch],
    parent: Frame,
    atoms: &[Atom],
    coords: &mut [Vec3],
    torsions: &mut dyn Iterator<Item = Fl>,
) {
    for branch in branches {
        branch.set_conf(&parent, atoms, coords, torsions);
    }
}

pub fn branches_derivative<'a>(
    branches: &[Branch],
    origin: Vec3,
    coords: &[Vec3],
    forces: &[Vec3],
    out: &mut ForceTorque,
    torsion_changes: &mut dyn Iterator<Item = &'a mut Fl>,
) {
    for branch in branches {
        let force_torque = branch.derivative(coords, forces, torsion_changes);
        out.force += force_torque.force;
        let r = branch.node.atom_frame().frame.origin() - origin;
        out.torque += cross_product(r, force_torque.force) + force_torque.torque;
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Heterotree<Node> {
    pub node: Node,
    pub children: Branches,
}

impl<Node> Heterotree<Node> {
    pub fn new(node: Node) -> Self {
        Self {
            node,
            children: Vec::new(),
        }
    }
}

impl Heterotree<RigidBody> {
    pub fn set_ligand_conf(&mut self, atoms: &[Atom], coords: &mut [Vec3], c: &LigandConf) {
        self.node.set_conf(atoms, coords, &c.rigid);
        let mut torsions = c.torsions.iter().copied();
        branches_set_conf(
            &mut self.children,
            self.node.atom_frame.frame.clone(),
            atoms,
            coords,
            &mut torsions,
        );
        assert!(torsions.next().is_none());
    }

    pub fn derivative_ligand(&self, coords: &[Vec3], forces: &[Vec3], c: &mut LigandChange) {
        let mut force_torque = self.node.atom_frame.sum_force_and_torque(coords, forces);
        let mut torsions = c.torsions.iter_mut();
        branches_derivative(
            &self.children,
            self.node.atom_frame.frame.origin(),
            coords,
            forces,
            &mut force_torque,
            &mut torsions,
        );
        self.node.set_derivative(force_torque, &mut c.rigid);
        assert!(torsions.next().is_none());
    }
}

impl Heterotree<FirstSegment> {
    pub fn set_residue_conf(&mut self, atoms: &[Atom], coords: &mut [Vec3], c: &ResidueConf) {
        let mut torsions = c.torsions.iter().copied();
        let first = torsions.next().expect("first segment torsion missing");
        self.node.set_conf(atoms, coords, first);
        branches_set_conf(
            &mut self.children,
            self.node.axis_frame.atom_frame.frame.clone(),
            atoms,
            coords,
            &mut torsions,
        );
        assert!(torsions.next().is_none());
    }

    pub fn derivative_residue(&self, coords: &[Vec3], forces: &[Vec3], c: &mut ResidueChange) {
        let mut force_torque = self
            .node
            .axis_frame
            .atom_frame
            .sum_force_and_torque(coords, forces);
        let mut torsions = c.torsions.iter_mut();
        let first = torsions
            .next()
            .expect("first segment derivative slot missing");
        branches_derivative(
            &self.children,
            self.node.axis_frame.atom_frame.frame.origin(),
            coords,
            forces,
            &mut force_torque,
            &mut torsions,
        );
        self.node.set_derivative(force_torque, first);
        assert!(torsions.next().is_none());
    }
}

pub trait TorsionTree {
    fn count_torsions(&self, out: &mut usize);
}

impl<T: TreeNode> TorsionTree for Tree<T> {
    fn count_torsions(&self, out: &mut usize) {
        self.node.count_torsions(out);
        for child in &self.children {
            child.count_torsions(out);
        }
    }
}

impl TorsionTree for Heterotree<RigidBody> {
    fn count_torsions(&self, out: &mut usize) {
        for child in &self.children {
            child.count_torsions(out);
        }
    }
}

impl TorsionTree for Heterotree<FirstSegment> {
    fn count_torsions(&self, out: &mut usize) {
        *out += 1;
        for child in &self.children {
            child.count_torsions(out);
        }
    }
}

pub fn count_torsions<T: TorsionTree>(tree: &T) -> usize {
    let mut out = 0;
    tree.count_torsions(&mut out);
    out
}

pub type FlexibleBody = Heterotree<RigidBody>;
pub type MainBranch = Heterotree<FirstSegment>;

#[derive(Debug, Clone, PartialEq, Default)]
pub struct VectorMutable<T> {
    pub items: Vec<T>,
}

impl<T> VectorMutable<T> {
    pub fn new(items: Vec<T>) -> Self {
        Self { items }
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

impl VectorMutable<FlexibleBody> {
    pub fn set_conf(&mut self, atoms: &[Atom], coords: &mut [Vec3], confs: &[LigandConf]) {
        assert_eq!(self.items.len(), confs.len());
        for (item, conf) in self.items.iter_mut().zip(confs) {
            item.set_ligand_conf(atoms, coords, conf);
        }
    }

    pub fn derivative(&self, coords: &[Vec3], forces: &[Vec3], changes: &mut [LigandChange]) {
        assert_eq!(self.items.len(), changes.len());
        for (item, change) in self.items.iter().zip(changes) {
            item.derivative_ligand(coords, forces, change);
        }
    }
}

impl VectorMutable<MainBranch> {
    pub fn set_conf(&mut self, atoms: &[Atom], coords: &mut [Vec3], confs: &[ResidueConf]) {
        assert_eq!(self.items.len(), confs.len());
        for (item, conf) in self.items.iter_mut().zip(confs) {
            item.set_residue_conf(atoms, coords, conf);
        }
    }

    pub fn derivative(&self, coords: &[Vec3], forces: &[Vec3], changes: &mut [ResidueChange]) {
        assert_eq!(self.items.len(), changes.len());
        for (item, change) in self.items.iter().zip(changes) {
            item.derivative_residue(coords, forces, change);
        }
    }
}

impl<T: TorsionTree> VectorMutable<T> {
    pub fn count_torsions(&self) -> Vec<usize> {
        self.items.iter().map(count_torsions).collect()
    }
}

pub trait TransformRanges {
    fn transform_ranges<F>(&mut self, f: &mut F)
    where
        F: FnMut(usize) -> usize;
}

impl<T: TreeNode> TransformRanges for Tree<T> {
    fn transform_ranges<F>(&mut self, f: &mut F)
    where
        F: FnMut(usize) -> usize,
    {
        self.node.atom_frame_mut().transform(&mut *f);
        for child in &mut self.children {
            child.transform_ranges(f);
        }
    }
}

impl TransformRanges for Heterotree<RigidBody> {
    fn transform_ranges<F>(&mut self, f: &mut F)
    where
        F: FnMut(usize) -> usize,
    {
        self.node.atom_frame.transform(&mut *f);
        for child in &mut self.children {
            child.transform_ranges(f);
        }
    }
}

impl TransformRanges for Heterotree<FirstSegment> {
    fn transform_ranges<F>(&mut self, f: &mut F)
    where
        F: FnMut(usize) -> usize,
    {
        self.node.axis_frame.atom_frame.transform(&mut *f);
        for child in &mut self.children {
            child.transform_ranges(f);
        }
    }
}

pub fn transform_ranges<T, F>(tree: &mut T, mut f: F)
where
    T: TransformRanges,
    F: FnMut(usize) -> usize,
{
    tree.transform_ranges(&mut f);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlatNodeKind {
    LigandRoot,
    LigandSegment,
    ResidueRoot,
    ResidueSegment,
}

/// One node of the flattened pre-order torsion tree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlatSegment {
    pub kind: FlatNodeKind,
    pub owner_idx: u32,
    pub parent_idx: u32,
    pub atom_begin: u32,
    pub atom_end: u32,
    pub torsion_idx: u32,
    pub relative_origin: Vec3,
    pub relative_axis: Vec3,
    child_begin: u32,
    child_end: u32,
}

/// Per-node runtime frame and lab-space torsion axis scratch entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlatFrame {
    pub frame: Frame,
    pub axis: Vec3,
}

/// Skipped (inactive) movable atom retained only so a full `Model` can reconstruct
/// hydrogen coordinates after optimization when needed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InactiveAtom {
    pub node_idx: u32,
    pub model_atom_idx: u32,
    pub local_coords: Vec3,
}

/// Compiled pre-order representation of all ligand and flexible-residue torsion trees.
///
/// Forward kinematics (`set_conf`) executes as a single flat forward loop with zero
/// recursion, zero `&mut dyn Iterator`, and zero `Frame::clone()`. Backward force/torque
/// accumulation (`write_derivatives`) executes as a single flat reverse loop accumulating
/// direct children in original forward sibling order for 100% bit-exact parity.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatKinematics {
    pub segments: Vec<FlatSegment>,
    pub local_coords: Vec<Vec3>,
    children: Vec<u32>,
    pub ligand_root_nodes: Vec<u32>,
    pub inactive_atoms: Vec<InactiveAtom>,
    num_ligands: usize,
    num_flex: usize,
}

impl FlatKinematics {
    /// Compiles ligand and flexible-residue trees into flat pre-order arrays,
    /// keeping only atoms marked `true` in `is_active` inside the active search
    /// coordinate range (`0..num_active_movable`).
    ///
    /// Preserves the exact ascending atom order of `0..num_movable_atoms`, so every
    /// node's original `AtomRange` maps to a contiguous sub-range `atom_begin..atom_end`.
    pub fn compile(
        ligands: &[&FlexibleBody],
        flex: &[&MainBranch],
        atoms: &[Atom],
        num_movable_atoms: usize,
        is_active: &[bool],
    ) -> Self {
        assert_eq!(is_active.len(), num_movable_atoms);
        assert!(num_movable_atoms <= atoms.len());

        let mut prefix = Vec::with_capacity(num_movable_atoms + 1);
        prefix.push(0u32);
        let mut local_coords = Vec::new();
        for i in 0..num_movable_atoms {
            if is_active[i] {
                local_coords.push(atoms[i].coords);
            }
            prefix.push(u32::try_from(local_coords.len()).expect("active atom count fits u32"));
        }

        let mut builder = FlatKinematics {
            segments: Vec::new(),
            local_coords,
            children: Vec::new(),
            ligand_root_nodes: Vec::with_capacity(ligands.len()),
            inactive_atoms: Vec::new(),
            num_ligands: ligands.len(),
            num_flex: flex.len(),
        };

        for (lig_idx, body) in ligands.iter().enumerate() {
            let root_idx = builder.segments.len();
            builder
                .ligand_root_nodes
                .push(u32::try_from(root_idx).expect("node index fits u32"));
            let range = body.node.atom_frame.range;
            builder.record_inactive(root_idx, range, atoms, is_active);
            builder.segments.push(FlatSegment {
                kind: FlatNodeKind::LigandRoot,
                owner_idx: u32::try_from(lig_idx).expect("ligand index fits u32"),
                parent_idx: u32::MAX,
                atom_begin: prefix[range.begin],
                atom_end: prefix[range.end],
                torsion_idx: u32::MAX,
                relative_origin: body.node.atom_frame.frame.origin(),
                relative_axis: ZERO_VEC,
                child_begin: 0,
                child_end: 0,
            });
            let mut next_torsion = 0u32;
            builder.compile_branches(
                &body.children,
                root_idx,
                FlatNodeKind::LigandSegment,
                u32::try_from(lig_idx).expect("ligand index fits u32"),
                &mut next_torsion,
                atoms,
                is_active,
                &prefix,
            );
        }

        for (flex_idx, branch) in flex.iter().enumerate() {
            let root_idx = builder.segments.len();
            let range = branch.node.axis_frame.atom_frame.range;
            builder.record_inactive(root_idx, range, atoms, is_active);
            builder.segments.push(FlatSegment {
                kind: FlatNodeKind::ResidueRoot,
                owner_idx: u32::try_from(flex_idx).expect("residue index fits u32"),
                parent_idx: u32::MAX,
                atom_begin: prefix[range.begin],
                atom_end: prefix[range.end],
                torsion_idx: 0,
                relative_origin: branch.node.axis_frame.atom_frame.frame.origin(),
                relative_axis: branch.node.axis_frame.axis,
                child_begin: 0,
                child_end: 0,
            });
            let mut next_torsion = 1u32;
            builder.compile_branches(
                &branch.children,
                root_idx,
                FlatNodeKind::ResidueSegment,
                u32::try_from(flex_idx).expect("residue index fits u32"),
                &mut next_torsion,
                atoms,
                is_active,
                &prefix,
            );
        }

        builder
    }

    pub fn compile_all(
        ligands: &[&FlexibleBody],
        flex: &[&MainBranch],
        atoms: &[Atom],
        num_movable_atoms: usize,
    ) -> Self {
        let is_active = vec![true; num_movable_atoms];
        Self::compile(ligands, flex, atoms, num_movable_atoms, &is_active)
    }

    fn record_inactive(
        &mut self,
        node_idx: usize,
        range: AtomRange,
        atoms: &[Atom],
        is_active: &[bool],
    ) {
        let node_idx = u32::try_from(node_idx).expect("node index fits u32");
        for i in range.begin..range.end {
            if !is_active[i] {
                self.inactive_atoms.push(InactiveAtom {
                    node_idx,
                    model_atom_idx: u32::try_from(i).expect("atom index fits u32"),
                    local_coords: atoms[i].coords,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_branches(
        &mut self,
        branches: &[Branch],
        parent_idx: usize,
        kind: FlatNodeKind,
        owner_idx: u32,
        next_torsion: &mut u32,
        atoms: &[Atom],
        is_active: &[bool],
        prefix: &[u32],
    ) {
        let mut direct_children = Vec::with_capacity(branches.len());
        for branch in branches {
            let idx = self.segments.len();
            direct_children.push(u32::try_from(idx).expect("node index fits u32"));
            let torsion_idx = *next_torsion;
            *next_torsion += 1;
            let range = branch.node.axis_frame.atom_frame.range;
            self.record_inactive(idx, range, atoms, is_active);
            self.segments.push(FlatSegment {
                kind,
                owner_idx,
                parent_idx: u32::try_from(parent_idx).expect("parent index fits u32"),
                atom_begin: prefix[range.begin],
                atom_end: prefix[range.end],
                torsion_idx,
                relative_origin: branch.node.relative_origin,
                relative_axis: branch.node.relative_axis,
                child_begin: 0,
                child_end: 0,
            });
            self.compile_branches(
                &branch.children,
                idx,
                kind,
                owner_idx,
                next_torsion,
                atoms,
                is_active,
                prefix,
            );
        }
        let child_begin = u32::try_from(self.children.len()).expect("children offset fits u32");
        self.children.extend_from_slice(&direct_children);
        let child_end = u32::try_from(self.children.len()).expect("children offset fits u32");
        self.segments[parent_idx].child_begin = child_begin;
        self.segments[parent_idx].child_end = child_end;
    }

    #[inline(always)]
    pub fn num_nodes(&self) -> usize {
        self.segments.len()
    }

    #[inline(always)]
    pub fn num_active_atoms(&self) -> usize {
        self.local_coords.len()
    }

    pub fn initial_frames(&self) -> Vec<FlatFrame> {
        self.segments
            .iter()
            .map(|seg| FlatFrame {
                frame: Frame::new(seg.relative_origin),
                axis: seg.relative_axis,
            })
            .collect()
    }

    #[inline]
    pub fn set_conf(&self, conf: &Conf, state: &mut [FlatFrame], coords: &mut [Vec3]) {
        debug_assert_eq!(conf.ligands.len(), self.num_ligands);
        debug_assert_eq!(conf.flex.len(), self.num_flex);
        debug_assert_eq!(state.len(), self.segments.len());
        debug_assert!(self.local_coords.len() <= coords.len());

        for (idx, seg) in self.segments.iter().enumerate() {
            let frame = match seg.kind {
                FlatNodeKind::LigandRoot => {
                    let rigid = &conf.ligands[seg.owner_idx as usize].rigid;
                    let f = Frame::from_origin_orientation(rigid.position, rigid.orientation);
                    state[idx] = FlatFrame {
                        frame: f,
                        axis: ZERO_VEC,
                    };
                    f
                }
                FlatNodeKind::LigandSegment => {
                    let parent = state[seg.parent_idx as usize].frame;
                    let torsion =
                        conf.ligands[seg.owner_idx as usize].torsions[seg.torsion_idx as usize];
                    let origin = parent.local_to_lab(seg.relative_origin);
                    let axis = parent.local_to_lab_direction(seg.relative_axis);
                    let mut q = angle_axis_to_quaternion(axis, torsion) * parent.orientation();
                    q.normalize_approx(1e-6);
                    let f = Frame::from_origin_orientation(origin, q);
                    state[idx] = FlatFrame { frame: f, axis };
                    f
                }
                FlatNodeKind::ResidueRoot => {
                    let torsion = conf.flex[seg.owner_idx as usize].torsions[0];
                    let q = angle_axis_to_quaternion(seg.relative_axis, torsion);
                    let f = Frame::from_origin_orientation(seg.relative_origin, q);
                    state[idx] = FlatFrame {
                        frame: f,
                        axis: seg.relative_axis,
                    };
                    f
                }
                FlatNodeKind::ResidueSegment => {
                    let parent = state[seg.parent_idx as usize].frame;
                    let torsion =
                        conf.flex[seg.owner_idx as usize].torsions[seg.torsion_idx as usize];
                    let origin = parent.local_to_lab(seg.relative_origin);
                    let axis = parent.local_to_lab_direction(seg.relative_axis);
                    let mut q = angle_axis_to_quaternion(axis, torsion) * parent.orientation();
                    q.normalize_approx(1e-6);
                    let f = Frame::from_origin_orientation(origin, q);
                    state[idx] = FlatFrame { frame: f, axis };
                    f
                }
            };

            let begin = seg.atom_begin as usize;
            let end = seg.atom_end as usize;
            for a in begin..end {
                // SAFETY: `end <= self.local_coords.len() <= coords.len()`.
                let local = unsafe { *self.local_coords.get_unchecked(a) };
                unsafe { *coords.get_unchecked_mut(a) = frame.local_to_lab(local) };
            }
        }
    }

    #[inline]
    pub fn sync_inactive_coords(&self, state: &[FlatFrame], model_coords: &mut [Vec3]) {
        for inactive in &self.inactive_atoms {
            let frame = state[inactive.node_idx as usize].frame;
            model_coords[inactive.model_atom_idx as usize] =
                frame.local_to_lab(inactive.local_coords);
        }
    }

    #[inline]
    pub fn write_derivatives(
        &self,
        state: &[FlatFrame],
        coords: &[Vec3],
        forces: &[Vec3],
        node_ft: &mut [ForceTorque],
        change: &mut Change,
    ) {
        debug_assert_eq!(change.ligands.len(), self.num_ligands);
        debug_assert_eq!(change.flex.len(), self.num_flex);
        debug_assert_eq!(state.len(), self.segments.len());
        debug_assert_eq!(node_ft.len(), self.segments.len());
        debug_assert!(self.local_coords.len() <= coords.len());
        debug_assert!(self.local_coords.len() <= forces.len());

        for idx in (0..self.segments.len()).rev() {
            let seg = &self.segments[idx];
            let origin = state[idx].frame.origin();
            let mut ft = ForceTorque::default();
            let begin = seg.atom_begin as usize;
            let end = seg.atom_end as usize;
            for a in begin..end {
                // SAFETY: `end <= self.local_coords.len() <= coords.len(), forces.len()`.
                let f = unsafe { *forces.get_unchecked(a) };
                let c = unsafe { *coords.get_unchecked(a) };
                ft.force += f;
                ft.torque += cross_product(c - origin, f);
            }

            let c_begin = seg.child_begin as usize;
            let c_end = seg.child_end as usize;
            for &child_u32 in &self.children[c_begin..c_end] {
                let child_idx = child_u32 as usize;
                let child_ft = node_ft[child_idx];
                ft.force += child_ft.force;
                let r = state[child_idx].frame.origin() - origin;
                ft.torque += cross_product(r, child_ft.force) + child_ft.torque;
            }
            node_ft[idx] = ft;

            match seg.kind {
                FlatNodeKind::LigandRoot => {
                    let rigid = &mut change.ligands[seg.owner_idx as usize].rigid;
                    rigid.position = ft.force;
                    rigid.orientation = ft.torque;
                }
                FlatNodeKind::LigandSegment => {
                    change.ligands[seg.owner_idx as usize].torsions[seg.torsion_idx as usize] =
                        ft.torque.dot(state[idx].axis);
                }
                FlatNodeKind::ResidueRoot => {
                    change.flex[seg.owner_idx as usize].torsions[0] =
                        ft.torque.dot(state[idx].axis);
                }
                FlatNodeKind::ResidueSegment => {
                    change.flex[seg.owner_idx as usize].torsions[seg.torsion_idx as usize] =
                        ft.torque.dot(state[idx].axis);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{eq_fl, eq_vec};
    use crate::conf::{LigandConf, RigidConf};

    fn atom(x: Fl, y: Fl, z: Fl) -> Atom {
        Atom {
            coords: Vec3::new(x, y, z),
            ..Atom::default()
        }
    }

    #[test]
    fn atom_range_transform_preserves_length() {
        let mut range = AtomRange::new(2, 7);
        range.transform(|i| i + 10);
        assert_eq!(range, AtomRange::new(12, 17));
    }

    #[test]
    fn rigid_body_set_conf_transforms_atoms() {
        let atoms = vec![atom(1.0, 0.0, 0.0)];
        let mut coords = vec![ZERO_VEC];
        let mut body = RigidBody::new(ZERO_VEC, 0, 1);
        body.set_conf(
            &atoms,
            &mut coords,
            &RigidConf {
                position: Vec3::new(1.0, 2.0, 3.0),
                orientation: QT_IDENTITY,
            },
        );
        assert!(eq_vec(coords[0], Vec3::new(2.0, 2.0, 3.0)));
    }

    #[test]
    fn segment_set_conf_uses_parent_frame_and_torsion() {
        let atoms = vec![atom(0.0, 1.0, 0.0)];
        let mut coords = vec![ZERO_VEC];
        let parent = Frame::new(Vec3::new(10.0, 0.0, 0.0));
        let mut segment = Segment::new(Vec3::new(11.0, 0.0, 0.0), 0, 1, parent.origin(), &parent);
        let mut torsions = [core::f64::consts::FRAC_PI_2].into_iter();
        segment.set_conf(&parent, &atoms, &mut coords, &mut torsions);
        assert!(eq_vec(
            segment.axis_frame.atom_frame.frame.origin(),
            Vec3::new(11.0, 0.0, 0.0)
        ));
        assert!(eq_fl(coords[0][0], 11.0));
        assert!(eq_fl(coords[0][1], 0.0));
        assert!(eq_fl(coords[0][2], 1.0));
    }

    #[test]
    fn ligand_derivative_writes_rigid_change() {
        let mut body = FlexibleBody::new(RigidBody::new(ZERO_VEC, 0, 1));
        let atoms = vec![atom(1.0, 0.0, 0.0)];
        let mut coords = vec![ZERO_VEC];
        body.set_ligand_conf(&atoms, &mut coords, &LigandConf::default());
        let mut change = LigandChange::default();
        body.derivative_ligand(&coords, &[Vec3::new(0.0, 1.0, 0.0)], &mut change);
        assert!(eq_vec(change.rigid.position, Vec3::new(0.0, 1.0, 0.0)));
        assert!(eq_vec(change.rigid.orientation, Vec3::new(0.0, 0.0, 1.0)));
    }

    #[test]
    fn counts_torsions_through_children() {
        let parent = Frame::new(ZERO_VEC);
        let mut body = FlexibleBody::new(RigidBody::new(ZERO_VEC, 0, 0));
        body.children.push(Branch::new(Segment::new(
            Vec3::new(1.0, 0.0, 0.0),
            0,
            0,
            ZERO_VEC,
            &parent,
        )));
        body.children[0].children.push(Branch::new(Segment::new(
            Vec3::new(2.0, 0.0, 0.0),
            0,
            0,
            Vec3::new(1.0, 0.0, 0.0),
            &Frame::new(Vec3::new(1.0, 0.0, 0.0)),
        )));
        assert_eq!(count_torsions(&body), 2);
    }

    #[test]
    fn flat_kinematics_matches_recursive_trees_bitwise_with_skipped_atoms() {
        use crate::conf::{ConfSize, ResidueConf};
        use crate::random::Rng64;

        // 10 movable atoms:
        // Ligand root: 0..3 (atom 1 inactive hydrogen)
        // Ligand child A: 3..5 (atom 4 inactive hydrogen)
        // Ligand grandchild A1: 5..6
        // Ligand child B: 6..7
        // Flex root: 7..9 (atom 8 inactive hydrogen)
        // Flex child C: 9..10
        let atoms = vec![
            atom(0.2, -0.3, 0.4),
            atom(0.9, 0.1, -0.2),
            atom(-0.4, 0.5, 0.6),
            atom(0.3, 0.7, -0.1),
            atom(-0.8, 0.2, 0.3),
            atom(0.5, -0.4, 0.9),
            atom(-0.2, -0.6, 0.1),
            atom(0.1, 0.8, -0.5),
            atom(-0.3, -0.2, 0.7),
            atom(0.4, 0.3, 0.8),
        ];
        let is_active = [
            true, false, true, true, false, true, true, true, false, true,
        ];

        let root_frame = Frame::new(Vec3::new(1.0, 2.0, 3.0));
        let mut lig = FlexibleBody::new(RigidBody::new(root_frame.origin(), 0, 3));
        let seg_a = Segment::new(
            Vec3::new(2.0, 2.0, 3.0),
            3,
            5,
            root_frame.origin(),
            &root_frame,
        );
        let seg_a_frame = Frame::new(Vec3::new(2.0, 2.0, 3.0));
        let mut branch_a = Branch::new(seg_a);
        branch_a.children.push(Branch::new(Segment::new(
            Vec3::new(2.0, 3.5, 3.0),
            5,
            6,
            seg_a_frame.origin(),
            &seg_a_frame,
        )));
        let branch_b = Branch::new(Segment::new(
            Vec3::new(1.0, 2.0, 4.5),
            6,
            7,
            root_frame.origin(),
            &root_frame,
        ));
        lig.children.push(branch_a);
        lig.children.push(branch_b);

        let flex_origin = Vec3::new(-2.0, 1.0, 0.5);
        let mut flex = MainBranch::new(FirstSegment::new(
            flex_origin,
            7,
            9,
            Vec3::new(-3.0, 1.0, 0.5),
        ));
        let flex_frame = Frame::new(flex_origin);
        flex.children.push(Branch::new(Segment::new(
            Vec3::new(-2.0, 2.5, 0.5),
            9,
            10,
            flex_origin,
            &flex_frame,
        )));

        let flat = FlatKinematics::compile(&[&lig], &[&flex], &atoms, atoms.len(), &is_active);
        assert_eq!(flat.num_active_atoms(), 7);
        assert_eq!(flat.inactive_atoms.len(), 3);

        let active_to_model: Vec<usize> = is_active
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| a.then_some(i))
            .collect();

        let size = ConfSize {
            ligands: vec![count_torsions(&lig)],
            flex: vec![count_torsions(&flex)],
        };
        let mut rng = Rng64::new(77);
        let mut flat_frames = flat.initial_frames();
        let mut flat_ft = vec![ForceTorque::default(); flat.num_nodes()];
        let mut flat_coords = vec![ZERO_VEC; flat.num_active_atoms()];
        let mut flat_forces = vec![ZERO_VEC; flat.num_active_atoms()];

        let mut ref_lig = lig.clone();
        let mut ref_flex = flex.clone();
        let mut ref_coords = vec![ZERO_VEC; atoms.len()];
        let mut ref_forces = vec![ZERO_VEC; atoms.len()];

        for trial in 0..200 {
            let mut conf = Conf::new(&size);
            conf.randomize(
                Vec3::new(-5.0, -5.0, -5.0),
                Vec3::new(5.0, 5.0, 5.0),
                &mut rng,
            );
            // Also test ResidueConf path explicitly.
            conf.flex[0] = ResidueConf {
                torsions: conf.flex[0].torsions.clone(),
            };

            flat.set_conf(&conf, &mut flat_frames, &mut flat_coords);
            ref_lig.set_ligand_conf(&atoms, &mut ref_coords, &conf.ligands[0]);
            ref_flex.set_residue_conf(&atoms, &mut ref_coords, &conf.flex[0]);

            // Active coordinates match bit-for-bit.
            for (ai, &mi) in active_to_model.iter().enumerate() {
                assert_eq!(
                    flat_coords[ai].data.map(Fl::to_bits),
                    ref_coords[mi].data.map(Fl::to_bits),
                    "active coord mismatch at trial {trial}, atom {mi}"
                );
            }

            // Reconstructed inactive hydrogen coordinates also match bit-for-bit.
            let mut full_coords = vec![ZERO_VEC; atoms.len()];
            for (ai, &mi) in active_to_model.iter().enumerate() {
                full_coords[mi] = flat_coords[ai];
            }
            flat.sync_inactive_coords(&flat_frames, &mut full_coords);
            for i in 0..atoms.len() {
                assert_eq!(
                    full_coords[i].data.map(Fl::to_bits),
                    ref_coords[i].data.map(Fl::to_bits),
                    "full coord mismatch at trial {trial}, atom {i}"
                );
            }

            // Generate arbitrary forces on active atoms, zero on inactive hydrogens.
            ref_forces.fill(ZERO_VEC);
            for (ai, &mi) in active_to_model.iter().enumerate() {
                let f = Vec3::new(
                    ((trial * 13 + ai * 7) as Fl).sin() * 3.5,
                    ((trial * 17 + ai * 11) as Fl).cos() * 2.25,
                    ((trial * 19 + ai * 5) as Fl).sin() * -4.1,
                );
                flat_forces[ai] = f;
                ref_forces[mi] = f;
            }

            let mut flat_change = Change::new(&size);
            let mut ref_change = Change::new(&size);
            flat.write_derivatives(
                &flat_frames,
                &flat_coords,
                &flat_forces,
                &mut flat_ft,
                &mut flat_change,
            );
            ref_lig.derivative_ligand(&ref_coords, &ref_forces, &mut ref_change.ligands[0]);
            ref_flex.derivative_residue(&ref_coords, &ref_forces, &mut ref_change.flex[0]);

            assert_eq!(
                flat_change.ligands[0].rigid.position.data.map(Fl::to_bits),
                ref_change.ligands[0].rigid.position.data.map(Fl::to_bits),
                "rigid force mismatch at trial {trial}"
            );
            assert_eq!(
                flat_change.ligands[0]
                    .rigid
                    .orientation
                    .data
                    .map(Fl::to_bits),
                ref_change.ligands[0]
                    .rigid
                    .orientation
                    .data
                    .map(Fl::to_bits),
                "rigid torque mismatch at trial {trial}"
            );
            for (a, b) in flat_change.ligands[0]
                .torsions
                .iter()
                .zip(&ref_change.ligands[0].torsions)
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "ligand torsion mismatch at {trial}"
                );
            }
            for (a, b) in flat_change.flex[0]
                .torsions
                .iter()
                .zip(&ref_change.flex[0].torsions)
            {
                assert_eq!(a.to_bits(), b.to_bits(), "flex torsion mismatch at {trial}");
            }
        }
    }
}
