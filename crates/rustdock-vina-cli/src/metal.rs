use rustdock_vina_core::vina::Vina;

#[derive(Default, Debug, Clone, Copy)]
pub struct Controls {
    pub lanes: Option<u32>,
    pub steps: Option<u32>,
    pub local_steps: Option<u32>,
}

#[derive(Debug, PartialEq, Eq)]
struct SearchSettings {
    lanes: u32,
    steps: u32,
    local_steps: u32,
}

impl Controls {
    pub fn is_set(&self) -> bool {
        self.lanes.is_some() || self.steps.is_some() || self.local_steps.is_some()
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.lanes.is_some_and(|n| n == 0 || n > 65_536) {
            return Err("--lanes must be between 1 and 65536".into());
        }
        if self.steps == Some(0) || self.local_steps == Some(0) {
            return Err("--steps and --local-steps must be positive integers".into());
        }
        Ok(())
    }
    fn resolve(
        &self,
        exhaustiveness: usize,
        atoms: usize,
        torsions: usize,
    ) -> Result<SearchSettings, String> {
        self.validate()?;
        if exhaustiveness == 0 {
            return Err("Exhaustiveness must be positive".into());
        }
        let global_steps = 105u64 * (50 + atoms as u64 + 10 * (6 + torsions as u64));
        let budget = (exhaustiveness as u64)
            .checked_mul(global_steps)
            .ok_or("Metal search budget overflow")?;
        let target = (budget / 32).clamp(256, 4096) as u32;
        let automatic_lanes = 1 << (31 - target.leading_zeros());
        let lanes = self.lanes.unwrap_or(automatic_lanes);
        let steps = match self.steps {
            Some(n) => n,
            None => u32::try_from(budget.div_ceil(lanes as u64))
                .map_err(|_| "Metal step count exceeds 32-bit limit")?,
        };
        let local_steps = self.local_steps.unwrap_or(
            u32::try_from((25 + atoms) / 3).map_err(|_| "Metal local-step count overflow")?,
        );
        Ok(SearchSettings {
            lanes,
            steps,
            local_steps,
        })
    }
}

fn default_fast_math() -> bool {
    match std::env::var("RUSTDOCK_METAL_FAST_MATH") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "fast"
        ),
        Err(_) => false,
    }
}

pub fn dock(
    engine: &mut Vina,
    exhaustiveness: usize,
    modes: usize,
    min_rmsd: f64,
    max_evals: u32,
    verbosity: u32,
    controls: Controls,
) -> Result<(), String> {
    let fast_math = engine.precision.is_fast() || default_fast_math();
    dock_with_fast_math(
        engine,
        exhaustiveness,
        modes,
        min_rmsd,
        max_evals,
        verbosity,
        controls,
        fast_math,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dock_with_fast_math(
    engine: &mut Vina,
    exhaustiveness: usize,
    modes: usize,
    min_rmsd: f64,
    max_evals: u32,
    verbosity: u32,
    controls: Controls,
    fast_math: bool,
) -> Result<(), String> {
    if max_evals != 0 {
        return Err("Metal does not support --max_evals; use 0 or --metal off".into());
    }
    if exhaustiveness == 0 || modes == 0 || !min_rmsd.is_finite() || min_rmsd <= 0.0 {
        return Err("Exhaustiveness, pose count and minimum RMSD must be positive".into());
    }
    engine.metal_grid()?;
    let settings = controls.resolve(
        exhaustiveness,
        engine.model.num_movable_atoms(),
        engine.model.get_size().ligands[0],
    )?;
    #[cfg(has_metal)]
    {
        let model = engine.model.clone();
        let poses = engine.poses.clone();
        let result = native::dock(engine, modes, min_rmsd, verbosity, settings, fast_math);
        if result.is_err() {
            engine.model = model;
            engine.poses = poses;
        }
        result
    }
    #[cfg(not(has_metal))]
    {
        let _ = (verbosity, settings, fast_math);
        Err("Metal is unavailable in this build. It requires macOS, a Metal device, and the `metal` Cargo feature. CPU builds use --metal off".into())
    }
}

#[cfg(has_metal)]
mod native {
    use super::*;
    use objc2::{rc::Retained, runtime::ProtocolObject};
    use objc2_foundation::{NSArray, NSString, NSURL};
    use objc2_metal::{
        MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLBuffer, MTLCommandBuffer,
        MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineDescriptor,
        MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
        MTLPipelineOption, MTLResourceOptions, MTLSize,
    };
    #[cfg(not(has_precompiled_metallib))]
    use objc2_metal::{MTLCompileOptions, MTLMathMode};
    use rustdock_vina_core::{
        atom_constants::{xs_h_bond_possible, xs_is_hydrophobic, xs_radius},
        cache::{canonical_xs_map_type, Cache},
        common::Vec3,
        conf::OutputType,
        coords::add_to_output_container,
        model::Model,
        quaternion::Quaternion,
        tree::Branch,
    };
    use std::{
        ffi::c_void,
        mem::size_of,
        path::PathBuf,
        ptr::NonNull,
        sync::{Mutex, OnceLock},
        time::Instant,
    };

    #[cfg(has_precompiled_metallib)]
    const EXACT_METALLIB: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/grid_score_exact.metallib"));
    #[cfg(has_precompiled_metallib)]
    const FAST_METALLIB: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/grid_score_fast.metallib"));
    #[cfg(not(has_precompiled_metallib))]
    const SHADER_SOURCE: &str = include_str!("../metal/grid_score.metal");

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct GridParams {
        pub dim_x: u32,
        pub dim_y: u32,
        pub dim_z: u32,
        pub map_count: u32,
        pub atom_count: u32,
        pub pose_count: u32,
        pub spacing: f32,
        pub inv_spacing: f32,
        pub slope: f32,
        pub origin_x: f32,
        pub origin_y: f32,
        pub origin_z: f32,
        pub curl_v: f32,
        pub map_stride: u32,
        pub z_stride: u32,
        pub padding0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct AtomData {
        pub x: f32,
        pub y: f32,
        pub z: f32,
        pub packed_meta: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct SearchParams {
        pub lanes: u32,
        pub steps: u32,
        pub seed: u32,
        pub local_steps: u32,
        pub torsion_count: u32,
        pub pair_count: u32,
        pub center_x: f32,
        pub center_y: f32,
        pub center_z: f32,
        pub padding0: f32,
        pub span_x: f32,
        pub span_y: f32,
        pub span_z: f32,
        pub translation_mutation: f32,
        pub rotation_mutation: f32,
        pub temperature: f32,
        pub gradient_step: f32,
        pub padding1: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct TorsionData {
        pub parent: u32,
        pub child: u32,
        pub mask_low: u32,
        pub mask_high: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct PairData {
        pub a: u32,
        pub b: u32,
        pub optimal_distance: f32,
        pub flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub(super) struct PackedFloat4 {
        pub x: f32,
        pub y: f32,
        pub z: f32,
        pub w: f32,
    }

    /// Wrapper asserting `Send + Sync` for thread-safe Metal protocol objects
    /// (`MTLDevice`, `MTLCommandQueue`, `MTLComputePipelineState`, read-only `MTLBuffer`).
    struct MetalHandle<T>(T);
    // SAFETY: Apple documents MTLDevice, MTLCommandQueue, MTLComputePipelineState,
    // and immutable shared MTLBuffers as thread-safe for concurrent access.
    unsafe impl<T> Send for MetalHandle<T> {}
    unsafe impl<T> Sync for MetalHandle<T> {}

    type DeviceObj = Retained<ProtocolObject<dyn MTLDevice>>;
    type QueueObj = Retained<ProtocolObject<dyn MTLCommandQueue>>;
    type LibraryObj = Retained<ProtocolObject<dyn MTLLibrary>>;
    type PipelineObj = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
    type BufferObj = Retained<ProtocolObject<dyn MTLBuffer>>;

    struct MetalContext {
        device: MetalHandle<DeviceObj>,
        device_name: String,
        queue: MetalHandle<QueueObj>,
        score_pipeline: MetalHandle<PipelineObj>,
        // Bucket 0: <= 24 atoms (`flexibleDock24`), bucket 1: <= 40 (`flexibleDock40`), bucket 2: <= 64 (`flexibleDock`).
        dock_exact_pipelines: [OnceLock<Result<MetalHandle<PipelineObj>, String>>; 3],
        dock_fast_pipelines: [OnceLock<Result<MetalHandle<PipelineObj>, String>>; 3],
        #[cfg(test)]
        eval_grad_pipeline: OnceLock<Result<MetalHandle<PipelineObj>, String>>,
        exact_library: MetalHandle<LibraryObj>,
        fast_library: OnceLock<Result<MetalHandle<LibraryObj>, String>>,
    }

    #[derive(PartialEq, Eq)]
    struct MapFingerprint {
        dims: [u32; 3],
        spacing_bits: u32,
        origin_bits: [u32; 3],
        types: Vec<usize>,
        data_hash: u64,
    }

    struct CachedMaps {
        fingerprint: MapFingerprint,
        buffer: MetalHandle<BufferObj>,
        calibrated: bool,
    }

    static METAL_CONTEXT: OnceLock<Result<MetalContext, String>> = OnceLock::new();
    static MAP_CACHE: Mutex<Option<CachedMaps>> = Mutex::new(None);

    fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
        for &b in bytes {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash
    }

    fn shader_cache_key(device_name: &str, variant: &str) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        #[cfg(has_precompiled_metallib)]
        {
            let bytes = if variant == "fast" {
                FAST_METALLIB
            } else {
                EXACT_METALLIB
            };
            h = fnv1a_update(h, bytes);
        }
        #[cfg(not(has_precompiled_metallib))]
        {
            h = fnv1a_update(h, SHADER_SOURCE.as_bytes());
        }
        h = fnv1a_update(h, device_name.as_bytes());
        h = fnv1a_update(h, variant.as_bytes());
        h
    }

    fn binary_archive_path(device_name: &str, variant: &str, fn_name: &str) -> PathBuf {
        let key = shader_cache_key(device_name, variant);
        std::env::temp_dir()
            .join("rustdock-vina-metal-cache")
            .join(format!("{fn_name}-{variant}-{key:016x}.mtlarc"))
    }

    fn build_library(
        device: &ProtocolObject<dyn MTLDevice>,
        fast_math: bool,
    ) -> Result<LibraryObj, String> {
        #[cfg(has_precompiled_metallib)]
        {
            let bytes = if fast_math {
                FAST_METALLIB
            } else {
                EXACT_METALLIB
            };
            let data = dispatch2::DispatchData::from_static_bytes(bytes);
            device
                .newLibraryWithData_error(&data)
                .map_err(|e| format!("Failed to load precompiled Metal library: {e}"))
        }
        #[cfg(not(has_precompiled_metallib))]
        {
            let source = NSString::from_str(SHADER_SOURCE);
            let options = MTLCompileOptions::new();
            options.setMathMode(if fast_math {
                MTLMathMode::Fast
            } else {
                MTLMathMode::Safe
            });
            device
                .newLibraryWithSource_options_error(&source, Some(&options))
                .map_err(|e| format!("Failed to compile Metal shader: {e}"))
        }
    }

    fn build_pipeline(
        device: &ProtocolObject<dyn MTLDevice>,
        device_name: &str,
        library: &ProtocolObject<dyn MTLLibrary>,
        fn_name: &str,
        variant: &str,
    ) -> Result<PipelineObj, String> {
        let name = NSString::from_str(fn_name);
        let function = library
            .newFunctionWithName(&name)
            .ok_or_else(|| format!("Missing Metal kernel `{fn_name}`"))?;

        let archive_path = binary_archive_path(device_name, variant, fn_name);
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&function));

        // Try loading compiled GPU machine code from our persistent MTLBinaryArchive cache.
        let mut loaded_archive = false;
        if archive_path.is_file() {
            if let Some(path_str) = archive_path.to_str() {
                let url = NSURL::fileURLWithPath(&NSString::from_str(path_str));
                let arch_desc = MTLBinaryArchiveDescriptor::new();
                arch_desc.setUrl(Some(&url));
                if let Ok(archive) = device.newBinaryArchiveWithDescriptor_error(&arch_desc) {
                    let archives = NSArray::from_retained_slice(&[archive]);
                    descriptor.setBinaryArchives(Some(&archives));
                    loaded_archive = true;
                }
            }
        }

        let pipeline = device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|e| format!("Failed to create Metal pipeline `{fn_name}`: {e}"))?;

        // Persist newly compiled pipeline machine code into a binary archive for instant future runs.
        if !loaded_archive {
            if let Some(parent) = archive_path.parent() {
                if std::fs::create_dir_all(parent).is_ok() {
                    let arch_desc = MTLBinaryArchiveDescriptor::new();
                    if let Ok(archive) = device.newBinaryArchiveWithDescriptor_error(&arch_desc) {
                        let save_desc = MTLComputePipelineDescriptor::new();
                        save_desc.setComputeFunction(Some(&function));
                        if archive
                            .addComputePipelineFunctionsWithDescriptor_error(&save_desc)
                            .is_ok()
                        {
                            let tmp_path = archive_path.with_extension(format!(
                                "tmp-{}-{}",
                                std::process::id(),
                                rustdock_vina_core::random::auto_seed()
                            ));
                            if let Some(tmp_str) = tmp_path.to_str() {
                                let url = NSURL::fileURLWithPath(&NSString::from_str(tmp_str));
                                if archive.serializeToURL_error(&url).is_ok() {
                                    let _ = std::fs::rename(&tmp_path, &archive_path);
                                } else {
                                    let _ = std::fs::remove_file(&tmp_path);
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(pipeline)
    }

    impl MetalContext {
        fn init() -> Result<Self, String> {
            let device = MTLCreateSystemDefaultDevice()
                .ok_or_else(|| "No Metal compute device is available".to_string())?;
            let device_name = device.name().to_string();
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| "Failed to create Metal command queue".to_string())?;
            let exact_library = build_library(&device, false)?;
            let score_pipeline =
                build_pipeline(&device, &device_name, &exact_library, "scorePoses", "exact")?;

            Ok(Self {
                device: MetalHandle(device),
                device_name,
                queue: MetalHandle(queue),
                score_pipeline: MetalHandle(score_pipeline),
                dock_exact_pipelines: [OnceLock::new(), OnceLock::new(), OnceLock::new()],
                dock_fast_pipelines: [OnceLock::new(), OnceLock::new(), OnceLock::new()],
                #[cfg(test)]
                eval_grad_pipeline: OnceLock::new(),
                exact_library: MetalHandle(exact_library),
                fast_library: OnceLock::new(),
            })
        }

        fn dock_pipeline(
            &self,
            atom_count: usize,
            fast_math: bool,
        ) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, String> {
            let (bucket, fn_name) = if atom_count <= 24 {
                (0usize, "flexibleDock24")
            } else if atom_count <= 40 {
                (1usize, "flexibleDock40")
            } else {
                (2usize, "flexibleDock")
            };
            if fast_math {
                let fast_lib = self
                    .fast_library
                    .get_or_init(|| build_library(&self.device.0, true).map(MetalHandle))
                    .as_ref()
                    .map_err(Clone::clone)?;
                let pipe = self.dock_fast_pipelines[bucket]
                    .get_or_init(|| {
                        build_pipeline(
                            &self.device.0,
                            &self.device_name,
                            &fast_lib.0,
                            fn_name,
                            "fast",
                        )
                        .map(MetalHandle)
                    })
                    .as_ref()
                    .map_err(Clone::clone)?;
                Ok(&pipe.0)
            } else {
                let pipe = self.dock_exact_pipelines[bucket]
                    .get_or_init(|| {
                        build_pipeline(
                            &self.device.0,
                            &self.device_name,
                            &self.exact_library.0,
                            fn_name,
                            "exact",
                        )
                        .map(MetalHandle)
                    })
                    .as_ref()
                    .map_err(Clone::clone)?;
                Ok(&pipe.0)
            }
        }

        #[cfg(test)]
        fn eval_grad_pipeline(
            &self,
        ) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, String> {
            let pipe = self
                .eval_grad_pipeline
                .get_or_init(|| {
                    build_pipeline(
                        &self.device.0,
                        &self.device_name,
                        &self.exact_library.0,
                        "evalPoseGradient",
                        "exact",
                    )
                    .map(MetalHandle)
                })
                .as_ref()
                .map_err(Clone::clone)?;
            Ok(&pipe.0)
        }
    }

    fn context() -> Result<&'static MetalContext, String> {
        METAL_CONTEXT
            .get_or_init(MetalContext::init)
            .as_ref()
            .map_err(Clone::clone)
    }

    fn make_buffer_from_slice<T>(
        device: &ProtocolObject<dyn MTLDevice>,
        slice: &[T],
    ) -> Result<BufferObj, String> {
        if slice.is_empty() {
            return device
                .newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| "Metal empty buffer allocation failed".into());
        }
        let byte_len = std::mem::size_of_val(slice);
        let ptr = NonNull::new(slice.as_ptr() as *mut c_void)
            .ok_or_else(|| "Null slice pointer".to_string())?;
        // SAFETY: `ptr` points to `byte_len` readable bytes from `slice`, which Metal copies into the new buffer.
        unsafe {
            device
                .newBufferWithBytes_length_options(
                    ptr,
                    byte_len,
                    MTLResourceOptions::StorageModeShared,
                )
                .ok_or_else(|| "Metal buffer allocation failed".into())
        }
    }

    fn make_empty_buffer(
        device: &ProtocolObject<dyn MTLDevice>,
        byte_len: usize,
    ) -> Result<BufferObj, String> {
        device
            .newBufferWithLength_options(byte_len.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| "Metal result buffer allocation failed".into())
    }

    fn compute_maps_fingerprint(
        cache: &Cache,
        dims: [u32; 3],
        spacing: f32,
        origin: [f32; 3],
        types: &[usize],
    ) -> Result<MapFingerprint, String> {
        let mut h = 0xcbf29ce484222325u64;
        for &t in types {
            let g = cache.grid_for_type(t).ok_or("Metal map missing")?;
            let slice = g.data.as_slice();
            h = h.wrapping_mul(0x9e3779b97f4a7c15) ^ (slice.len() as u64);
            for &v in slice {
                h = (h ^ v.to_bits()).wrapping_mul(0x9e3779b97f4a7c15);
            }
        }
        Ok(MapFingerprint {
            dims,
            spacing_bits: spacing.to_bits(),
            origin_bits: origin.map(f32::to_bits),
            types: types.to_vec(),
            data_hash: h,
        })
    }

    fn pack_maps_buffer(
        device: &ProtocolObject<dyn MTLDevice>,
        cache: &Cache,
        types: &[usize],
        map_stride: usize,
    ) -> Result<BufferObj, String> {
        let total_floats = types
            .len()
            .checked_mul(map_stride)
            .ok_or("Metal affinity map size overflow")?;
        let byte_len = total_floats
            .checked_mul(size_of::<f32>())
            .ok_or("Metal affinity map byte size overflow")?;
        let buffer = device
            .newBufferWithLength_options(byte_len.max(16), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| "Metal map buffer allocation failed".to_string())?;
        // SAFETY: `buffer` is `StorageModeShared` with at least `total_floats * 4` bytes and exclusive access here.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(buffer.contents().as_ptr() as *mut f32, total_floats)
        };
        for (map_idx, &t) in types.iter().enumerate() {
            let g = cache.grid_for_type(t).ok_or("Metal map missing")?;
            let src = g.data.as_slice();
            if src.len() != map_stride {
                return Err("Metal map dimensions mismatch".into());
            }
            let out_slice = &mut dst[map_idx * map_stride..(map_idx + 1) * map_stride];
            for (dst_v, &src_v) in out_slice.iter_mut().zip(src.iter()) {
                *dst_v = src_v as f32;
            }
        }
        Ok(buffer)
    }

    pub(super) struct PreparedTopology {
        pub types: Vec<usize>,
        pub atoms: Vec<AtomData>,
        pub torsions: Vec<TorsionData>,
        pub pairs: Vec<PairData>,
    }

    fn subtree_indices(branch: &Branch, out: &mut Vec<usize>) {
        out.extend(
            branch.node.axis_frame.atom_frame.range.begin
                ..branch.node.axis_frame.atom_frame.range.end,
        );
        for child in &branch.children {
            subtree_indices(child, out);
        }
    }

    fn collect_torsions(
        branch: &Branch,
        model: &Model,
        heavy: &[usize],
        out: &mut Vec<TorsionData>,
        masks: &mut Vec<u64>,
    ) -> Result<(), String> {
        let frame = &branch.node.axis_frame;
        let child = model
            .coords
            .iter()
            .position(|p| (*p - frame.atom_frame.frame.origin()).norm() < 1e-7)
            .ok_or("Metal torsion endpoint missing")?;
        let parent = model.atoms[child]
            .bonds
            .iter()
            .find_map(|bond| {
                if !bond.rotatable || bond.connected_atom_index.in_grid {
                    return None;
                }
                let i = bond.connected_atom_index.i;
                let delta = model.coords[child] - model.coords[i];
                (delta.norm() > 1e-8 && (delta * (1.0 / delta.norm()) - frame.axis).norm() < 1e-5)
                    .then_some(i)
            })
            .ok_or("Metal torsion parent bond missing")?;
        let idx = |i| {
            heavy
                .iter()
                .position(|&a| a == i)
                .ok_or("Metal requires heavy-atom torsion axes")
        };
        let mut descendants = Vec::new();
        subtree_indices(branch, &mut descendants);
        let mut mask = 0u64;
        for i in descendants {
            if let Some(h) = heavy.iter().position(|&a| a == i) {
                mask |= 1u64 << h;
            }
        }
        out.push(TorsionData {
            parent: idx(parent)? as u32,
            child: idx(child)? as u32,
            mask_low: mask as u32,
            mask_high: (mask >> 32) as u32,
        });
        masks.push(mask);
        for child in &branch.children {
            collect_torsions(child, model, heavy, out, masks)?;
        }
        Ok(())
    }

    pub(super) fn prepare_topology(model: &Model) -> Result<PreparedTopology, String> {
        let heavy: Vec<usize> = model
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (!a.base.atom_type.is_hydrogen()).then_some(i))
            .collect();
        if heavy.is_empty() || heavy.len() > 64 {
            return Err("Metal currently supports 1 to 64 heavy atoms".into());
        }
        let heavy_index = |i: usize| {
            heavy
                .iter()
                .position(|&a| a == i)
                .ok_or_else(|| "Torsion axis requires a scored heavy atom".to_string())
        };

        let mut types = Vec::new();
        for &i in &heavy {
            let t = canonical_xs_map_type(model.atoms[i].base.atom_type.xs)
                .ok_or("Unsupported Metal atom type")?;
            if !types.contains(&t) {
                types.push(t);
            }
        }

        let mut torsions = Vec::new();
        let mut torsion_masks = Vec::new();
        for branch in &model.ligands[0].body.children {
            collect_torsions(branch, model, &heavy, &mut torsions, &mut torsion_masks)?;
        }
        if torsions.len() > 8 {
            return Err("Metal currently supports at most 8 torsions".into());
        }

        let mut atom_torsion_masks = vec![0u32; heavy.len()];
        for (t, &mask) in torsion_masks.iter().enumerate() {
            for (h, atom_mask) in atom_torsion_masks.iter_mut().enumerate() {
                if (mask & (1u64 << h)) != 0 {
                    *atom_mask |= 1u32 << t;
                }
            }
        }

        let root = model.ligands[0].body.node.atom_frame.frame.origin();
        let atoms: Vec<AtomData> = heavy
            .iter()
            .enumerate()
            .map(|(h, &i)| {
                let p = model.coords[i] - root;
                let t = canonical_xs_map_type(model.atoms[i].base.atom_type.xs).unwrap();
                let map_idx = types.iter().position(|&s| s == t).unwrap() as u32;
                AtomData {
                    x: p[0] as f32,
                    y: p[1] as f32,
                    z: p[2] as f32,
                    packed_meta: (map_idx & 0xff) | ((atom_torsion_masks[h] & 0xff) << 8),
                }
            })
            .collect();

        let pairs: Vec<PairData> = model.ligands[0]
            .pairs
            .iter()
            .filter_map(|p| match (heavy_index(p.a), heavy_index(p.b)) {
                (Ok(a), Ok(b)) => {
                    let ta = model.atoms[p.a].base.atom_type.xs;
                    let tb = model.atoms[p.b].base.atom_type.xs;
                    let optimal_distance = (xs_radius(ta) + xs_radius(tb)) as f32;
                    let hydro = xs_is_hydrophobic(ta) && xs_is_hydrophobic(tb);
                    let hbond = xs_h_bond_possible(ta, tb);
                    let a_tmask = atom_torsion_masks[a];
                    let b_tmask = atom_torsion_masks[b];
                    let pos_mask = a_tmask & !b_tmask;
                    let neg_mask = b_tmask & !a_tmask;
                    let flags = (hydro as u32)
                        | ((hbond as u32) << 1)
                        | ((pos_mask & 0xff) << 8)
                        | ((neg_mask & 0xff) << 16);
                    Some(PairData {
                        a: a as u32,
                        b: b as u32,
                        optimal_distance,
                        flags,
                    })
                }
                _ => None,
            })
            .collect();

        Ok(PreparedTopology {
            types,
            atoms,
            torsions,
            pairs,
        })
    }

    fn run_calibration(
        ctx: &MetalContext,
        maps_buf: &ProtocolObject<dyn MTLBuffer>,
        atoms: &[AtomData],
        grid: &GridParams,
        calibration_position: Vec3,
        expected_grid_energy: f64,
    ) -> Result<f32, String> {
        let cal_atoms: Vec<AtomData> = atoms
            .iter()
            .map(|a| AtomData {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                packed_meta: a.packed_meta,
            })
            .collect();
        let cal_atoms_buf = make_buffer_from_slice(&ctx.device.0, &cal_atoms)?;
        let translations = [PackedFloat4 {
            x: calibration_position[0] as f32,
            y: calibration_position[1] as f32,
            z: calibration_position[2] as f32,
            w: 0.0,
        }];
        let trans_buf = make_buffer_from_slice(&ctx.device.0, &translations)?;
        let out_buf = make_empty_buffer(&ctx.device.0, size_of::<PackedFloat4>())?;

        let cmd = ctx
            .queue
            .0
            .commandBuffer()
            .ok_or("Cannot create Metal calibration command buffer")?;
        let enc = cmd
            .computeCommandEncoder()
            .ok_or("Cannot create Metal calibration compute encoder")?;
        enc.setComputePipelineState(&ctx.score_pipeline.0);
        // SAFETY: Buffers and `grid` outlive command execution (awaited below) and match kernel indices 0..4.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(maps_buf), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&cal_atoms_buf), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&trans_buf), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&out_buf), 0, 3);
            enc.setBytes_length_atIndex(
                NonNull::from(grid).cast::<c_void>(),
                size_of::<GridParams>(),
                4,
            );
        }
        let one = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(one, one);
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        if let Some(err) = cmd.error() {
            return Err(format!("Metal calibration failed: {err}"));
        }

        // SAFETY: Command has completed; `out_buf` is `StorageModeShared` holding at least 1 `PackedFloat4`.
        let score = unsafe { *(out_buf.contents().as_ptr() as *const PackedFloat4) }.w;
        let grid_error = (score - expected_grid_energy as f32).abs();
        if !score.is_finite() || grid_error > 0.002 * atoms.len() as f32 {
            return Err(format!(
                "Metal map calibration differs from Rust by {grid_error} kcal/mol"
            ));
        }
        Ok(grid_error)
    }

    pub fn dock(
        engine: &mut Vina,
        modes: usize,
        min_rmsd: f64,
        verbosity: u32,
        settings: SearchSettings,
        fast_math: bool,
    ) -> Result<(), String> {
        let timing = std::env::var_os("RUSTDOCK_TIMING").is_some();
        let t_prep_start = Instant::now();
        let cache = engine.metal_grid()?;
        let gd = cache.gd();
        let dims = [
            (gd[0].n_voxels + 1) as u32,
            (gd[1].n_voxels + 1) as u32,
            (gd[2].n_voxels + 1) as u32,
        ];
        if dims.iter().any(|&d| d < 2) {
            return Err("Invalid Metal grid dimensions".into());
        }
        let spacing = ((gd[0].end - gd[0].begin) / gd[0].n_voxels as f64) as f32;
        if !(spacing.is_finite() && spacing > 0.0) {
            return Err("Invalid Metal grid spacing".into());
        }
        let origin = [gd[0].begin as f32, gd[1].begin as f32, gd[2].begin as f32];
        let z_stride = dims[0]
            .checked_mul(dims[1])
            .ok_or("Metal grid dimension overflow")?;
        let map_stride = z_stride
            .checked_mul(dims[2])
            .ok_or("Metal grid dimension overflow")?;

        let topo = prepare_topology(&engine.model)?;

        let t_init_start = Instant::now();
        let ctx = context()?;
        let dock_pipeline = ctx.dock_pipeline(topo.atoms.len(), fast_math)?;
        let t_init_ms = t_init_start.elapsed().as_secs_f64() * 1e3;

        let t_maps_start = Instant::now();
        let fingerprint = compute_maps_fingerprint(cache, dims, spacing, origin, &topo.types)?;

        // Reuse the shared GPU affinity-map buffer across batch ligands when identical.
        let (maps_buf, maps_cached, needs_calibration) = {
            let mut guard = MAP_CACHE
                .lock()
                .map_err(|_| "Metal map cache lock poisoned".to_string())?;
            if let Some(cached) = guard.as_ref() {
                if cached.fingerprint == fingerprint {
                    (cached.buffer.0.clone(), true, !cached.calibrated)
                } else {
                    let buf =
                        pack_maps_buffer(&ctx.device.0, cache, &topo.types, map_stride as usize)?;
                    let cloned = buf.clone();
                    *guard = Some(CachedMaps {
                        fingerprint,
                        buffer: MetalHandle(buf),
                        calibrated: false,
                    });
                    (cloned, false, true)
                }
            } else {
                let buf = pack_maps_buffer(&ctx.device.0, cache, &topo.types, map_stride as usize)?;
                let cloned = buf.clone();
                *guard = Some(CachedMaps {
                    fingerprint,
                    buffer: MetalHandle(buf),
                    calibrated: false,
                });
                (cloned, false, true)
            }
        };

        let atom_buf = make_buffer_from_slice(&ctx.device.0, &topo.atoms)?;
        let torsion_buf = make_buffer_from_slice(&ctx.device.0, &topo.torsions)?;
        let pair_buf = make_buffer_from_slice(&ctx.device.0, &topo.pairs)?;

        let mut grid = GridParams {
            dim_x: dims[0],
            dim_y: dims[1],
            dim_z: dims[2],
            map_count: topo.types.len() as u32,
            atom_count: topo.atoms.len() as u32,
            pose_count: 1,
            spacing,
            inv_spacing: 1.0 / spacing,
            slope: 1e6,
            origin_x: origin[0],
            origin_y: origin[1],
            origin_z: origin[2],
            curl_v: 1000.0,
            map_stride,
            z_stride,
            padding0: 0,
        };
        let t_prep_ms =
            ((t_init_start - t_prep_start) + t_maps_start.elapsed()).as_secs_f64() * 1e3;

        // Verify map packing and GPU trilinear interpolation once per cached map buffer.
        let t_cal_start = Instant::now();
        if needs_calibration {
            let calibration_position = Vec3::new(
                (gd[0].begin + gd[0].end) / 2.0,
                (gd[1].begin + gd[1].end) / 2.0,
                (gd[2].begin + gd[2].end) / 2.0,
            );
            let mut calibration = engine.model.clone();
            calibration.coords.fill(calibration_position);
            let expected_grid_energy = cache.eval(&calibration, 1000.0);
            run_calibration(
                ctx,
                &maps_buf,
                &topo.atoms,
                &grid,
                calibration_position,
                expected_grid_energy,
            )?;
            if let Ok(mut guard) = MAP_CACHE.lock() {
                if let Some(cached) = guard.as_mut() {
                    cached.calibrated = true;
                }
            }
        }
        let t_cal_ms = t_cal_start.elapsed().as_secs_f64() * 1e3;

        // Prepare GPU search dispatch buffers.
        let lanes = settings.lanes as usize;
        let poses_buf = make_empty_buffer(&ctx.device.0, lanes * size_of::<PackedFloat4>())?;
        let orientations_buf = make_empty_buffer(&ctx.device.0, lanes * size_of::<PackedFloat4>())?;
        let angles_buf = make_empty_buffer(&ctx.device.0, lanes * 2 * size_of::<PackedFloat4>())?;

        grid.pose_count = settings.lanes;
        grid.curl_v = 10.0;

        let span = [
            (dims[0] - 1) as f32 * spacing,
            (dims[1] - 1) as f32 * spacing,
            (dims[2] - 1) as f32 * spacing,
        ];
        let gyration_radius = engine.model.gyration_radius(0) as f32;
        let search = SearchParams {
            lanes: settings.lanes,
            steps: settings.steps,
            seed: engine.seed as u32,
            local_steps: settings.local_steps,
            torsion_count: topo.torsions.len() as u32,
            pair_count: topo.pairs.len() as u32,
            center_x: origin[0] + span[0] * 0.5,
            center_y: origin[1] + span[1] * 0.5,
            center_z: origin[2] + span[2] * 0.5,
            padding0: 0.0,
            span_x: span[0],
            span_y: span[1],
            span_z: span[2],
            translation_mutation: 2.0,
            rotation_mutation: if gyration_radius > 1e-6 {
                2.0 / gyration_radius
            } else {
                0.0
            },
            temperature: 1.2,
            gradient_step: 0.3,
            padding1: 0.0,
        };

        let cmd = ctx
            .queue
            .0
            .commandBuffer()
            .ok_or("Cannot create Metal docking command buffer")?;
        let enc = cmd
            .computeCommandEncoder()
            .ok_or("Cannot create Metal docking compute encoder")?;
        enc.setComputePipelineState(dock_pipeline);
        // SAFETY: All buffers and stack params outlive command execution (awaited below) and match kernel bindings 0..8.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&maps_buf), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&atom_buf), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&poses_buf), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&orientations_buf), 0, 3);
            enc.setBytes_length_atIndex(
                NonNull::from(&grid).cast::<c_void>(),
                size_of::<GridParams>(),
                4,
            );
            enc.setBytes_length_atIndex(
                NonNull::from(&search).cast::<c_void>(),
                size_of::<SearchParams>(),
                5,
            );
            enc.setBuffer_offset_atIndex(Some(&torsion_buf), 0, 6);
            enc.setBuffer_offset_atIndex(Some(&pair_buf), 0, 7);
            enc.setBuffer_offset_atIndex(Some(&angles_buf), 0, 8);
        }

        let exec_width = dock_pipeline.threadExecutionWidth().max(1);
        let max_threads = dock_pipeline.maxTotalThreadsPerThreadgroup().max(1);
        let target_tg = 128usize.min(max_threads);
        let tg_width = ((target_tg / exec_width) * exec_width)
            .max(exec_width.min(max_threads))
            .min(lanes)
            .max(1);

        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: lanes,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg_width,
                height: 1,
                depth: 1,
            },
        );
        enc.endEncoding();

        let t_search_start = Instant::now();
        cmd.commit();
        cmd.waitUntilCompleted();
        let search_ms = t_search_start.elapsed().as_secs_f64() * 1e3;
        if let Some(err) = cmd.error() {
            return Err(format!("Metal docking failed: {err}"));
        }

        // Lazy CPU candidate decoding: read shared GPU buffers directly, sort by energy first,
        // and only decode `Conf` + set coordinates until `modes` clusters cannot be improved.
        let t_decode_start = Instant::now();
        // SAFETY: GPU command finished; buffers are `StorageModeShared` with lengths `lanes`, `lanes`, and `2 * lanes`.
        let (pose_slice, quat_slice, angle_slice) = unsafe {
            (
                std::slice::from_raw_parts(
                    poses_buf.contents().as_ptr() as *const PackedFloat4,
                    lanes,
                ),
                std::slice::from_raw_parts(
                    orientations_buf.contents().as_ptr() as *const PackedFloat4,
                    lanes,
                ),
                std::slice::from_raw_parts(
                    angles_buf.contents().as_ptr() as *const PackedFloat4,
                    lanes * 2,
                ),
            )
        };

        let torsion_count = topo.torsions.len();
        let mut ranked: Vec<(usize, f32)> = Vec::with_capacity(lanes);
        for lane in 0..lanes {
            let p = pose_slice[lane];
            let q = quat_slice[lane];
            if !(p.x.is_finite()
                && p.y.is_finite()
                && p.z.is_finite()
                && p.w.is_finite()
                && q.x.is_finite()
                && q.y.is_finite()
                && q.z.is_finite()
                && q.w.is_finite())
            {
                continue;
            }
            let q_norm_sq = (q.x as f64) * (q.x as f64)
                + (q.y as f64) * (q.y as f64)
                + (q.z as f64) * (q.z as f64)
                + (q.w as f64) * (q.w as f64);
            if q_norm_sq < 1e-16 {
                continue;
            }
            let a0 = angle_slice[lane * 2];
            let a1 = angle_slice[lane * 2 + 1];
            let ang = [a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w];
            if ang[..torsion_count].iter().any(|v| !v.is_finite()) {
                continue;
            }
            ranked.push((lane, p.w));
        }
        ranked.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        let template = engine.model.get_initial_conf();
        let mut clustered: Vec<OutputType> = Vec::with_capacity(modes);
        let mut decoded_count = 0usize;
        for (lane, energy_f32) in ranked {
            let energy = energy_f32 as f64;
            if clustered.len() >= modes && energy >= clustered[modes - 1].e {
                break;
            }
            let p = pose_slice[lane];
            let q = quat_slice[lane];
            let a0 = angle_slice[lane * 2];
            let a1 = angle_slice[lane * 2 + 1];
            let ang = [a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w];

            let mut c = template.clone();
            c.ligands[0].rigid.position = Vec3::new(p.x as f64, p.y as f64, p.z as f64);
            c.ligands[0].rigid.orientation =
                Quaternion::new(q.w as f64, q.x as f64, q.y as f64, q.z as f64).normalized();
            for (i, angle) in c.ligands[0].torsions.iter_mut().enumerate() {
                *angle = ang[i] as f64;
            }
            engine.model.set(&c);
            let mut pose = OutputType::new(c, energy);
            pose.coords = engine.model.get_heavy_atom_movable_coords();
            add_to_output_container(&mut clustered, pose, min_rmsd, modes);
            decoded_count += 1;
        }
        let t_decode_ms = t_decode_start.elapsed().as_secs_f64() * 1e3;

        let t_refine_start = Instant::now();
        engine.finalize_poses(clustered)?;
        let t_refine_ms = t_refine_start.elapsed().as_secs_f64() * 1e3;

        if timing {
            eprintln!("[timing] metal init/pipeline {:>9.3} ms", t_init_ms);
            eprintln!(
                "[timing] metal prep & maps   {:>9.3} ms ({})",
                t_prep_ms,
                if maps_cached { "cached" } else { "uploaded" }
            );
            eprintln!(
                "[timing] metal calibration   {:>9.3} ms ({})",
                t_cal_ms,
                if needs_calibration { "ran" } else { "cached" }
            );
            eprintln!(
                "[timing] metal gpu search    {:>9.3} ms (tg={}, max_tg={}, fast_math={})",
                search_ms, tg_width, max_threads, fast_math
            );
            eprintln!(
                "[timing] metal decode/clust  {:>9.3} ms ({}/{} lanes decoded)",
                t_decode_ms, decoded_count, lanes
            );
            eprintln!("[timing] metal refine        {:>9.3} ms", t_refine_ms);
        }

        if verbosity > 0 {
            println!(
                "  Metal: {} · {} lanes × {} steps · {} local steps · GPU search {:.2} s · Rust refinement",
                ctx.device_name,
                settings.lanes,
                settings.steps,
                settings.local_steps,
                search_ms / 1000.0
            );
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn eval_gpu_pose_gradient(
        engine: &Vina,
        position: Vec3,
        orientation: Quaternion,
        angles: &[f64],
    ) -> Result<(f64, Vec<f64>), String> {
        let ctx = context()?;
        let pipeline = ctx.eval_grad_pipeline()?;
        let cache = engine.metal_grid()?;
        let gd = cache.gd();
        let dims = [
            (gd[0].n_voxels + 1) as u32,
            (gd[1].n_voxels + 1) as u32,
            (gd[2].n_voxels + 1) as u32,
        ];
        let spacing = ((gd[0].end - gd[0].begin) / gd[0].n_voxels as f64) as f32;
        let origin = [gd[0].begin as f32, gd[1].begin as f32, gd[2].begin as f32];
        let z_stride = dims[0] * dims[1];
        let map_stride = z_stride * dims[2];

        let topo = prepare_topology(&engine.model)?;
        let maps_buf = pack_maps_buffer(&ctx.device.0, cache, &topo.types, map_stride as usize)?;
        let atom_buf = make_buffer_from_slice(&ctx.device.0, &topo.atoms)?;
        let torsion_buf = make_buffer_from_slice(&ctx.device.0, &topo.torsions)?;
        let pair_buf = make_buffer_from_slice(&ctx.device.0, &topo.pairs)?;

        let grid = GridParams {
            dim_x: dims[0],
            dim_y: dims[1],
            dim_z: dims[2],
            map_count: topo.types.len() as u32,
            atom_count: topo.atoms.len() as u32,
            pose_count: 1,
            spacing,
            inv_spacing: 1.0 / spacing,
            slope: 1e6,
            origin_x: origin[0],
            origin_y: origin[1],
            origin_z: origin[2],
            curl_v: 10.0,
            map_stride,
            z_stride,
            padding0: 0,
        };
        let search = SearchParams {
            lanes: 1,
            steps: 1,
            seed: 1,
            local_steps: 1,
            torsion_count: topo.torsions.len() as u32,
            pair_count: topo.pairs.len() as u32,
            center_x: 0.0,
            center_y: 0.0,
            center_z: 0.0,
            padding0: 0.0,
            span_x: 0.0,
            span_y: 0.0,
            span_z: 0.0,
            translation_mutation: 2.0,
            rotation_mutation: 0.5,
            temperature: 1.2,
            gradient_step: 0.3,
            padding1: 0.0,
        };
        let mut pose_in = [0.0f32; 15];
        pose_in[0] = position[0] as f32;
        pose_in[1] = position[1] as f32;
        pose_in[2] = position[2] as f32;
        pose_in[3] = orientation.i as f32;
        pose_in[4] = orientation.j as f32;
        pose_in[5] = orientation.k as f32;
        pose_in[6] = orientation.r as f32;
        for (i, &ang) in angles.iter().take(8).enumerate() {
            pose_in[7 + i] = ang as f32;
        }
        let pose_buf = make_buffer_from_slice(&ctx.device.0, &pose_in)?;
        let out_buf = make_empty_buffer(&ctx.device.0, 15 * size_of::<f32>())?;

        let cmd = ctx
            .queue
            .0
            .commandBuffer()
            .ok_or("Cannot create command buffer")?;
        let enc = cmd
            .computeCommandEncoder()
            .ok_or("Cannot create compute encoder")?;
        enc.setComputePipelineState(pipeline);
        // SAFETY: All buffers and structs outlive command execution and match kernel bindings 0..7.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&maps_buf), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&atom_buf), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&torsion_buf), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&pair_buf), 0, 3);
            enc.setBytes_length_atIndex(
                NonNull::from(&grid).cast::<c_void>(),
                size_of::<GridParams>(),
                4,
            );
            enc.setBytes_length_atIndex(
                NonNull::from(&search).cast::<c_void>(),
                size_of::<SearchParams>(),
                5,
            );
            enc.setBuffer_offset_atIndex(Some(&pose_buf), 0, 6);
            enc.setBuffer_offset_atIndex(Some(&out_buf), 0, 7);
        }
        let one = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreads_threadsPerThreadgroup(one, one);
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        if let Some(err) = cmd.error() {
            return Err(format!("evalPoseGradient failed: {err}"));
        }
        // SAFETY: Command completed; `out_buf` contains 15 `f32` values.
        let out =
            unsafe { std::slice::from_raw_parts(out_buf.contents().as_ptr() as *const f32, 15) };
        let dof = 6 + topo.torsions.len();
        Ok((
            out[0] as f64,
            out[1..1 + dof].iter().map(|&v| v as f64).collect(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn default_budget_matches_existing_scheduler() {
        assert_eq!(
            Controls::default().resolve(8, 40, 8).unwrap(),
            SearchSettings {
                lanes: 4096,
                steps: 48,
                local_steps: 21
            }
        );
    }
    #[test]
    fn independent_overrides_preserve_unspecified_defaults() {
        let c = Controls {
            lanes: Some(1000),
            ..Default::default()
        };
        assert_eq!(
            c.resolve(8, 40, 8).unwrap(),
            SearchSettings {
                lanes: 1000,
                steps: 194,
                local_steps: 21
            }
        );
        let c = Controls {
            steps: Some(10),
            local_steps: Some(4),
            ..Default::default()
        };
        assert_eq!(
            c.resolve(8, 40, 8).unwrap(),
            SearchSettings {
                lanes: 4096,
                steps: 10,
                local_steps: 4
            }
        );
        let c = Controls {
            lanes: Some(8192),
            steps: Some(20),
            local_steps: Some(5),
        };
        assert_eq!(
            c.resolve(8, 40, 8).unwrap(),
            SearchSettings {
                lanes: 8192,
                steps: 20,
                local_steps: 5
            }
        );
    }
    #[test]
    fn invalid_controls_and_budget_overflow_return_errors() {
        for lanes in [0, 65537] {
            assert!(Controls {
                lanes: Some(lanes),
                ..Default::default()
            }
            .validate()
            .is_err());
        }
        assert!(Controls {
            steps: Some(0),
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(Controls {
            local_steps: Some(0),
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(Controls::default().resolve(usize::MAX, 40, 8).is_err());
    }

    #[cfg(has_metal)]
    #[test]
    fn gpu_fused_energy_and_gradient_match_cpu() {
        use rustdock_vina_core::{
            common::Vec3,
            conf::Change,
            model::SearchModel,
            precalculate::PrecalculateByAtom,
            quasi_newton::QuasiNewtonModel,
            quaternion::Quaternion,
            scoring_function::{ScoringFunction, ScoringFunctionChoice},
            vina::Vina,
        };
        use std::path::Path;

        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let receptor = root.join("reference/example/basic_docking/solution/1iep_receptor.pdbqt");
        let ligand = root.join("reference/example/basic_docking/solution/1iep_ligand.pdbqt");
        if !receptor.is_file() || !ligand.is_file() {
            return;
        }

        let mut engine = Vina::new("vina", 4, 42, false).unwrap();
        engine.set_receptor(receptor.to_str().unwrap(), "").unwrap();
        engine
            .set_ligands_from_files(&[ligand.to_str().unwrap().to_string()])
            .unwrap();
        engine
            .compute_vina_maps(
                Vec3::new(15.190, 53.903, 16.917),
                Vec3::new(20.0, 20.0, 20.0),
                0.375,
                false,
            )
            .unwrap();

        let mut conf = engine.model.get_initial_conf();
        let pos = Vec3::new(15.5, 54.1, 16.7);
        let quat = Quaternion::new(0.8, 0.3, -0.4, 0.25).normalized();
        let angles = vec![0.4, -0.7, 1.1, -0.3, 0.9, -1.2, 0.2];
        conf.ligands[0].rigid.position = pos;
        conf.ligands[0].rigid.orientation = quat;
        for (dst, &src) in conf.ligands[0].torsions.iter_mut().zip(angles.iter()) {
            *dst = src;
        }

        // Evaluate GPU fused energy + DoF gradient.
        let (gpu_energy, gpu_grad) =
            native::eval_gpu_pose_gradient(&engine, pos, quat, &angles).unwrap();

        // Evaluate CPU analytical energy + DoF gradient on the exact same Vina grid (curl = 10.0).
        let grid = engine.metal_grid().unwrap();
        let sf = ScoringFunction::new(
            ScoringFunctionChoice::Vina,
            vec![
                -0.035579,
                -0.005156,
                0.840245,
                -0.035069,
                -0.587439,
                50.0,
                5.0 * 0.05846 / 0.1 - 1.0,
            ],
        );
        let precalc = PrecalculateByAtom::new(&sf, &engine.model, 1000.0, 32.0);
        let mut search_model = SearchModel::new(engine.model.clone(), &precalc, grid);
        search_model.set_conf(&conf);
        let mut cpu_change = Change::new(&engine.model.get_size());
        let cpu_energy = search_model.eval_deriv(Vec3::new(10.0, 10.0, 10.0), &mut cpu_change);

        let mut cpu_grad = Vec::with_capacity(6 + angles.len());
        cpu_grad.extend_from_slice(&cpu_change.ligands[0].rigid.position.data);
        cpu_grad.extend_from_slice(&cpu_change.ligands[0].rigid.orientation.data);
        cpu_grad.extend_from_slice(&cpu_change.ligands[0].torsions);

        assert_eq!(gpu_grad.len(), cpu_grad.len());
        assert!(
            (gpu_energy - cpu_energy).abs() < 5e-2,
            "GPU energy {gpu_energy} vs CPU energy {cpu_energy}"
        );
        // Rigid translation & torque gradients (DoF 0..6) depend purely on the affinity grid
        // (intramolecular central forces cancel identically) and must match CPU to f32 precision.
        for i in 0..6 {
            let (g, c) = (gpu_grad[i], cpu_grad[i]);
            let scale = c.abs().max(1.0);
            assert!(
                (g - c).abs() < 1e-3 * scale,
                "Rigid DoF {i} gradient mismatch: gpu={g} cpu={c} (diff={})",
                (g - c).abs()
            );
        }
        // Verify all torsion gradients against central finite differences of the GPU energy.
        // (Note: CPU PrecalculateByAtom uses a 0.5 A smoothing window on intramolecular pairs,
        // whereas Metal evaluates the analytical Vina pair potential directly.)
        let eps = 1e-3f64;
        for t in 0..angles.len() {
            let mut a_plus = angles.clone();
            let mut a_minus = angles.clone();
            a_plus[t] += eps;
            a_minus[t] -= eps;
            let (e_plus, _) = native::eval_gpu_pose_gradient(&engine, pos, quat, &a_plus).unwrap();
            let (e_minus, _) =
                native::eval_gpu_pose_gradient(&engine, pos, quat, &a_minus).unwrap();
            let fd = (e_plus - e_minus) / (2.0 * eps);
            let ana = gpu_grad[6 + t];
            assert!(
                (ana - fd).abs() < 1e-2 * ana.abs().max(1.0),
                "Torsion {t} GPU analytical vs FD mismatch: ana={ana} fd={fd}"
            );
        }

        // Also smoke-test both exact and fast Metal search pipelines and map-buffer caching.
        let small = Controls {
            lanes: Some(64),
            steps: Some(4),
            local_steps: Some(4),
        };
        dock_with_fast_math(&mut engine, 1, 3, 1.0, 0, 0, small, false).unwrap();
        assert!(!engine.poses.is_empty());
        assert!(engine.poses[0].e.is_finite());

        dock_with_fast_math(&mut engine, 1, 3, 1.0, 0, 0, small, true).unwrap();
        assert!(!engine.poses.is_empty());
        assert!(engine.poses[0].e.is_finite());
    }
}
