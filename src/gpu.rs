//! GPU port of [`Table6DAdaptive`] lookups: packed buffers plus WGSL.
//!
//! The table is flattened into two `u32` arrays, since WebGPU allows only a
//! few storage buffers per shader. The WGSL from [`wgsl`] reads them through
//! two functions the caller defines, so it fixes no bindings, and a caller
//! may split the (large) energies over several:
//!
//! ```wgsl
//! @group(0) @binding(0) var<storage, read> words: array<u32>;
//! @group(0) @binding(1) var<storage, read> energies: array<u32>;
//! fn icotable_word(i: u32) -> u32 { return words[i]; }
//! fn icotable_energy_word(i: u32) -> u32 { return energies[i]; }
//! ```
//!
//! Word layout: a header (`HEADER_LEN` words, see the `H_*` indices), one
//! slab record of two words per (R, ω) slab, each R slice's mesh level (for
//! HalfTurn's transported stencil), the tail records, then one
//! level record of `LEVEL_LEN` words per mesh level (scheme tag first),
//! followed by the levels' locator data: a geodesic level's per-cell vertex
//! and face lists, face records (ids and edge normals as f32 bits) and vertex
//! positions (f32 bits), or a lattice level's per-master-face vertex ids (its
//! classifier geometry is WGSL constants); then, for HalfTurn's transport,
//! every level's vertex positions followed by their frame axes (f32 bits).
//! Energies hold the mesh slab energies, indexed by slab offsets as on the
//! CPU: one f32 per word, or two f16 per word (low half first). They are u32
//! because two f16 stored as one f32 can read back as a NaN or a flushed
//! denormal.
//!
//! The lookup runs in f32. It agrees with the CPU except in rare edge cases:
//! directions within ~1e-3 rad of a body's −z axis (where ω is ill-defined
//! and the anti-parallel branch differs), R within an f32 ulp of a bin edge,
//! near-ties between nearest vertices, and on HalfTurn tables ω within ~1e-5
//! rad of a bin beside one many kT deeper: f32's ~1e-6 rad noise in ω is
//! amplified by e^{βΔu} there (kT at Δu = 20 kT and 1e-6 rad).

use crate::adaptive::{SlabResolution, Table6DAdaptive};
use crate::{subdivision, PointGroup};
use anyhow::{ensure, Result};
use half::f16;

/// Energies at or above this are repulsive. WGSL may not represent infinity,
/// so packing replaces +∞ and larger values by it.
pub const REPULSIVE: f32 = 1e30;

const H_N_R: usize = 0;
const H_N_OMEGA: usize = 1;
const H_RMIN: usize = 2;
const H_RMAX: usize = 3;
const H_DR: usize = 4;
const H_OMEGA_STEP: usize = 5;
const H_SLABS: usize = 6;
const H_LEVELS: usize = 7;
/// Start and count of the tail records: three words each, the coefficient
/// (times the electric prefactor) and κ as f32 bits, then the power.
const H_TAIL: usize = 8;
const H_N_TAIL: usize = 9;
/// How an exchange-symmetric table is looked up: one of the `EXCHANGE_*`.
const H_EXCHANGE: usize = 10;
/// One lookup, as the table's order.
const EXCHANGE_NONE: u32 = 0;
/// Legacy twist: both lookup orders, Boltzmann-combined.
const EXCHANGE_TWO_ORDERS: u32 = 1;
/// HalfTurn twist: one lookup in a canonical body order.
const EXCHANGE_HALF_TURN: u32 = 2;
/// 1 when energies are packed as f16 pairs.
const H_HALF: usize = 11;
/// Start of one word per R slice: its mesh level, for HalfTurn's transport.
const H_SLICE_LEVELS: usize = 12;
const HEADER_LEN: usize = 13;
const TAIL_LEN: usize = 3;
/// Highest tail power the GPU evaluates (one multiply each).
const MAX_TAIL_POWER: u32 = 32;
/// Words per level record, as returned by `Locator::pack`.
const LEVEL_LEN: usize = subdivision::GPU_LEVEL_LEN;

/// Slab kinds in the low bits of each slab record's first word; the mesh
/// level sits above `LEVEL_SHIFT`.
const KIND_REPULSIVE: u32 = 0;
const KIND_SCALAR: u32 = 1;
const KIND_NEAREST: u32 = 2;
const KIND_INTERPOLATE: u32 = 3;
const LEVEL_SHIFT: u32 = 8;

/// The lookup functions, to append to a shader that defines the accessors.
/// The layout constants are generated from this file's, so the two sides
/// can't drift apart.
pub fn wgsl() -> String {
    let constants = [
        ("H_N_R", H_N_R as u32),
        ("H_N_OMEGA", H_N_OMEGA as u32),
        ("H_RMIN", H_RMIN as u32),
        ("H_RMAX", H_RMAX as u32),
        ("H_DR", H_DR as u32),
        ("H_OMEGA_STEP", H_OMEGA_STEP as u32),
        ("H_SLABS", H_SLABS as u32),
        ("H_LEVELS", H_LEVELS as u32),
        ("H_TAIL", H_TAIL as u32),
        ("H_N_TAIL", H_N_TAIL as u32),
        ("H_EXCHANGE", H_EXCHANGE as u32),
        ("H_HALF", H_HALF as u32),
        ("H_SLICE_LEVELS", H_SLICE_LEVELS as u32),
        ("TAIL_LEN", TAIL_LEN as u32),
        ("LEVEL_LEN", LEVEL_LEN as u32),
        ("KIND_REPULSIVE", KIND_REPULSIVE),
        ("KIND_SCALAR", KIND_SCALAR),
        ("KIND_NEAREST", KIND_NEAREST),
        ("KIND_INTERPOLATE", KIND_INTERPOLATE),
        ("LEVEL_SHIFT", LEVEL_SHIFT),
        ("KIND_MASK", (1 << LEVEL_SHIFT) - 1),
        ("EXCHANGE_NONE", EXCHANGE_NONE),
        ("EXCHANGE_TWO_ORDERS", EXCHANGE_TWO_ORDERS),
        ("EXCHANGE_HALF_TURN", EXCHANGE_HALF_TURN),
        ("SCHEME_GEODESIC", subdivision::GPU_SCHEME_GEODESIC),
        ("FACE_LEN", subdivision::GPU_FACE_LEN as u32),
        ("SCHEME_LATTICE", subdivision::GPU_SCHEME_LATTICE),
    ];
    let mut prelude: String = constants
        .iter()
        .map(|(name, value)| format!("const ICOTABLE_{name}: u32 = {value}u;\n"))
        .collect();
    prelude += &format!("const ICOTABLE_REPULSIVE: f32 = {REPULSIVE:e};\n");
    prelude += &format!("const ICOTABLE_HALF_MAX: f32 = {:e};\n", f16::MAX.to_f32());
    prelude += &subdivision::lattice::wgsl_constants();
    prelude += &crate::orient::frame_wgsl_constants();
    prelude + include_str!("gpu.wgsl")
}

/// How mesh slab energies are stored on the GPU. The lookup itself runs in
/// f32 either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// Full precision; the default.
    #[default]
    F32,
    /// Half the memory, for tables over the GPU's binding limits. Values
    /// carry f16 rounding (2⁻¹¹ relative); those rounding to the f16 maximum,
    /// 65504 (so from about 65496), are repulsive. Read with WGSL's core `unpack2x16float`, so no `shader-f16`.
    F16,
}

/// A table packed for the GPU; upload both arrays as storage buffers. Large
/// tables can exceed WebGPU's default 128 MiB binding limit, so check both
/// arrays' byte sizes against the adapter's `max_storage_buffer_binding_size`.
/// Energies dominate: split them or use [`Precision::F16`].
///
/// Read-only, so the arrays can't disagree with the header that tells the
/// shader how energies are packed.
#[derive(Clone, Debug)]
pub struct GpuTable {
    words: Vec<u32>,
    energies: Vec<u32>,
}

impl GpuTable {
    /// Header, slab and level records, tail terms, locator grids and vertex
    /// positions.
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// Mesh slab energies at [`Self::precision`]; at least one word, as
    /// WebGPU rejects empty bindings.
    pub fn energies(&self) -> &[u32] {
        &self.energies
    }

    /// How [`Self::energies`] is packed.
    pub fn precision(&self) -> Precision {
        // From the header, the one place the shader reads it.
        if self.words[H_HALF] == 0 {
            Precision::F32
        } else {
            Precision::F16
        }
    }

    /// As [`Self::new_with`] at f32.
    pub fn new(table: &Table6DAdaptive<f32>) -> Result<Self> {
        Self::new_with(table, Precision::F32)
    }

    /// Fails for an inconsistent grid or slab layout, for tables
    /// holding NaN or −∞, which would otherwise pass as
    /// repulsive and hide broken data, at f16 for energies below −65504,
    /// which it can't represent, and for tail coefficients beyond f32.
    pub fn new_with(table: &Table6DAdaptive<f32>, precision: Precision) -> Result<Self> {
        // As on load: the shader trusts the grid and slab offsets blindly.
        table.check_grid()?;
        table.check_slabs()?;
        table.check_exchange_symmetry()?;
        let scalars = table.slab_res.iter().filter_map(|res| match res {
            SlabResolution::Scalar(u) => Some(*u),
            _ => None,
        });
        let invalid = |u: f32| u.is_nan() || u == f32::NEG_INFINITY;
        ensure!(
            !table.data.iter().copied().chain(scalars).any(invalid),
            "table holds NaN or -inf energies"
        );
        let energies = pack_energies(&table.data, precision)?;
        let mut words = vec![0u32; HEADER_LEN];
        write_header(&mut words, table);
        words[H_HALF] = u32::from(precision == Precision::F16);
        words[H_SLABS] = words.len() as u32;
        for (res, &offset) in table.slab_res.iter().zip(&table.slab_offsets) {
            words.extend(slab_record(res, offset));
        }
        words[H_SLICE_LEVELS] = words.len() as u32;
        words.extend((0..table.n_r).map(|ri| u32::from(table.slice_level(ri))));
        write_metadata(&mut words, table)?;
        words[H_LEVELS] = words.len() as u32;
        let levels_start = words.len();
        // A table without a mesh gets transport's fixed fallback level.
        let levels = table.transport_levels();
        words.resize(levels_start + LEVEL_LEN * levels.len(), 0);
        for (i, level) in levels.iter().enumerate() {
            let record = level.gpu_pack(&mut words)?;
            let at = levels_start + LEVEL_LEN * i;
            words[at..at + LEVEL_LEN].copy_from_slice(&record);
        }
        Ok(Self { words, energies })
    }
}

/// Never empty: WebGPU rejects zero-size bindings, and an all-scalar table
/// has no mesh energies.
fn pack_energies(data: &[f32], precision: Precision) -> Result<Vec<u32>> {
    let mut packed: Vec<u32> = match precision {
        Precision::F32 => data.iter().map(|&u| sanitize(u).to_bits()).collect(),
        Precision::F16 => {
            let lowest = -f16::MAX.to_f32();
            ensure!(
                data.iter().all(|&u| u >= lowest),
                "energies below {lowest} don't fit in f16"
            );
            // At or above f16::MAX is the wall; clamping first keeps it finite.
            let half = |u: f32| f16::from_f32(u.min(f16::MAX.to_f32())).to_bits() as u32;
            data.chunks(2)
                .map(|pair| half(pair[0]) | pair.get(1).map_or(0, |&u| half(u)) << 16)
                .collect()
        }
    };
    if packed.is_empty() {
        packed.push(0);
    }
    Ok(packed)
}

fn write_header(words: &mut [u32], table: &Table6DAdaptive<f32>) {
    words[H_N_R] = table.n_r as u32;
    words[H_N_OMEGA] = table.n_omega as u32;
    words[H_RMIN] = (table.rmin as f32).to_bits();
    words[H_RMAX] = (table.rmax as f32).to_bits();
    words[H_DR] = (table.dr as f32).to_bits();
    words[H_OMEGA_STEP] = (table.omega_step as f32).to_bits();
}

fn write_metadata(words: &mut Vec<u32>, table: &Table6DAdaptive<f32>) -> Result<()> {
    let Some(meta) = &table.metadata else {
        return Ok(());
    };
    // Terms without a prefactor are invalid on the CPU too.
    meta.validate()?;
    words[H_EXCHANGE] = match meta.point_group {
        PointGroup::Asymmetric => EXCHANGE_NONE,
        PointGroup::Exchange => EXCHANGE_TWO_ORDERS,
        PointGroup::ExchangeHalfTurn => EXCHANGE_HALF_TURN,
    };
    let prefactor = meta.electric_prefactor.unwrap_or(0.0);
    words[H_TAIL] = words.len() as u32;
    words[H_N_TAIL] = meta.tail_terms.len() as u32;
    for t in &meta.tail_terms {
        let coefficient = (prefactor * t.coefficient) as f32;
        let kappa = t.kappa as f32;
        ensure!(
            coefficient.is_finite() && kappa.is_finite(),
            "tail term {coefficient}·exp(−{kappa}·r) is not finite in f32"
        );
        // The shader multiplies once per power; bound its work.
        ensure!(
            t.power <= MAX_TAIL_POWER,
            "tail power {} exceeds the GPU's {MAX_TAIL_POWER}",
            t.power
        );
        words.extend([coefficient.to_bits(), kappa.to_bits(), t.power]);
    }
    Ok(())
}

fn slab_record(res: &SlabResolution, offset: u32) -> [u32; 2] {
    match *res {
        SlabResolution::Repulsive => [KIND_REPULSIVE, 0],
        SlabResolution::Scalar(u) => [KIND_SCALAR, sanitize(u).to_bits()],
        SlabResolution::Mesh { level, interpolate } => {
            let kind = if interpolate {
                KIND_INTERPOLATE
            } else {
                KIND_NEAREST
            };
            [kind | (level as u32) << LEVEL_SHIFT, offset]
        }
    }
}

/// +∞ and huge energies become the repulsive sentinel (NaN and −∞ are
/// rejected earlier).
fn sanitize(u: f32) -> f32 {
    if u < REPULSIVE {
        u
    } else {
        REPULSIVE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adaptive::AdaptiveBuilder;
    use crate::Subdivision;
    use crate::Vector3;
    use wgpu::util::DeviceExt;

    /// Evaluates `icotable_lookup` for a batch of queries on the GPU.
    struct Runner {
        device: wgpu::Device,
        queue: wgpu::Queue,
        pipeline: wgpu::ComputePipeline,
    }

    /// One query: (r, ω, β) and the two body-frame directions.
    struct Query {
        r: f32,
        omega: f32,
        beta: f32,
        dir_a: [f32; 3],
        dir_b: [f32; 3],
    }

    /// Bindings shared by every test shader; each adds its own `main`.
    const BINDINGS: &str = "
        @group(0) @binding(0) var<storage, read> words: array<u32>;
        @group(0) @binding(1) var<storage, read> energies: array<u32>;
        @group(0) @binding(2) var<storage, read> queries: array<vec4<f32>>;
        @group(0) @binding(3) var<storage, read_write> out: array<f32>;
        fn icotable_word(i: u32) -> u32 { return words[i]; }
        fn icotable_energy_word(i: u32) -> u32 { return energies[i]; }
    ";

    const LOOKUP_MAIN: &str = "
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            let i = id.x;
            if 2u * i >= arrayLength(&out) { return; }
            let q = queries[3u * i];
            let v = icotable_lookup(q.x, q.y, queries[3u * i + 1u].xyz, queries[3u * i + 2u].xyz, q.z);
            out[2u * i] = v.energy;
            out[2u * i + 1u] = f32(v.repulsive);
        }
    ";

    impl Runner {
        /// `None` without a GPU adapter, so tests can skip.
        fn new(main: &str) -> Option<Self> {
            let instance = wgpu::Instance::default();
            let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
            let (device, queue) =
                pollster::block_on(adapter.request_device(&Default::default())).ok()?;
            let source = format!("{BINDINGS}\n{main}\n{}", wgsl());
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("icotable-test"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("icotable-test"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            Some(Self {
                device,
                queue,
                pipeline,
            })
        }

        fn storage(&self, contents: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: wgpu::BufferUsages::STORAGE | usage,
                })
        }

        /// (energy, repulsive) per query.
        fn run(&self, table: &GpuTable, queries: &[Query]) -> Vec<(f32, bool)> {
            let packed: Vec<f32> = queries
                .iter()
                .flat_map(|q| {
                    let [ax, ay, az] = q.dir_a;
                    let [bx, by, bz] = q.dir_b;
                    [q.r, q.omega, q.beta, 0.0, ax, ay, az, 0.0, bx, by, bz, 0.0]
                })
                .collect();
            let out = self.run_raw(table, &packed, queries.len(), 2);
            out.chunks(2).map(|v| (v[0], v[1] != 0.0)).collect()
        }

        /// Runs the shader over `n` queries packed as three vec4 each and
        /// returns `width` floats per query.
        fn run_raw(&self, table: &GpuTable, packed: &[f32], n: usize, width: usize) -> Vec<f32> {
            let out_size = (n * width * 4) as u64;
            let none = wgpu::BufferUsages::empty();
            let words = self.storage(bytemuck::cast_slice(&table.words), none);
            let energies = self.storage(bytemuck::cast_slice(&table.energies), none);
            let input = self.storage(bytemuck::cast_slice(packed), none);
            let out = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: out_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: out_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let layout = self.pipeline.get_bind_group_layout(0);
            fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }
            }
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &[
                    entry(0, &words),
                    entry(1, &energies),
                    entry(2, &input),
                    entry(3, &out),
                ],
            });
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
            }
            encoder.copy_buffer_to_buffer(&out, 0, &read, 0, out_size);
            self.queue.submit([encoder.finish()]);
            read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            let data = read.slice(..).get_mapped_range();
            bytemuck::cast_slice(&data).to_vec()
        }
    }

    fn runner() -> Option<Runner> {
        runner_with(LOOKUP_MAIN)
    }

    fn runner_with(main: &str) -> Option<Runner> {
        let runner = Runner::new(main);
        if runner.is_none() {
            eprintln!("no GPU adapter; skipping");
        }
        runner
    }

    fn query(r: f64, omega: f64, a: Vector3, b: Vector3, beta: f64) -> Query {
        let (a, b) = (a.normalize(), b.normalize());
        Query {
            r: r as f32,
            omega: omega as f32,
            beta: beta as f32,
            dir_a: [a.x as f32, a.y as f32, a.z as f32],
            dir_b: [b.x as f32, b.y as f32, b.z as f32],
        }
    }

    /// Constant energy with a huge gradient threshold: every slab is scalar.
    fn constant_table(value: f64) -> Table6DAdaptive<f32> {
        let mut builder =
            AdaptiveBuilder::new(5.0, 10.0, 1.0, std::f64::consts::TAU / 8.0, 2, 1e10, 0.4);
        for ri in 0..builder.n_r() {
            let n_v = builder.current_n_vertices();
            for oi in 0..builder.n_omega() {
                builder.set_slab(ri, oi, &vec![value; n_v * n_v]);
            }
            builder.finish_r_slice(ri);
        }
        builder.build()
    }

    /// Smooth anisotropic energy, repulsive in the innermost R bin; the
    /// gradient threshold decides between interpolated and nearest slabs.
    fn anisotropic_table(gradient_threshold: f64) -> Table6DAdaptive<f32> {
        anisotropic_table_with(Subdivision::Geodesic, gradient_threshold)
    }

    fn anisotropic_table_with(
        subdivision: Subdivision,
        gradient_threshold: f64,
    ) -> Table6DAdaptive<f32> {
        table_with(subdivision, gradient_threshold, |r, _, a, b| {
            2.0 * a.x - 1.5 * b.y + a.z * b.z + 0.3 * r
        })
    }

    /// Exchange-symmetric and ω-dependent, as a HalfTurn homodimer table.
    fn half_turn_table(subdivision: Subdivision) -> Table6DAdaptive<f32> {
        let table = table_with(subdivision, 1e-9, |r, omega, a, b| {
            a.x + b.x + 2.0 * a.z * b.z + 0.8 * omega.cos() + 0.3 * r
        });
        with_point_group(table, crate::PointGroup::ExchangeHalfTurn)
    }

    /// Energy `u(r, ω, a, b)`, repulsive in the innermost R bin; the gradient
    /// threshold decides between interpolated and nearest slabs.
    fn table_with(
        subdivision: Subdivision,
        gradient_threshold: f64,
        u: impl Fn(f64, f64, &Vector3, &Vector3) -> f64,
    ) -> Table6DAdaptive<f32> {
        let omega_step = std::f64::consts::TAU / 8.0;
        let mut builder = AdaptiveBuilder::with_subdivision(
            subdivision,
            5.0,
            10.0,
            1.0,
            omega_step,
            2,
            gradient_threshold,
            0.4,
        );
        for ri in 0..builder.n_r() {
            let r = 5.0 + ri as f64;
            let n_v = builder.current_n_vertices();
            let verts = builder.vertex_directions(builder.current_level()).to_vec();
            for oi in 0..builder.n_omega() {
                let omega = builder.omega_value(oi);
                let data: Vec<f64> = (0..n_v * n_v)
                    .map(|k| {
                        let (a, b) = (Vector3::from(verts[k / n_v]), Vector3::from(verts[k % n_v]));
                        if r < 5.5 {
                            1e4
                        } else {
                            u(r, omega, &a, &b)
                        }
                    })
                    .collect();
                builder.set_slab(ri, oi, &data);
            }
            builder.finish_r_slice(ri);
        }
        builder.build()
    }

    fn has_kind(table: &Table6DAdaptive<f32>, kind: impl Fn(&SlabResolution) -> bool) -> bool {
        table.slab_res.iter().any(kind)
    }

    /// GPU and CPU lookups agree on random poses, to f32 precision.
    fn assert_matches_cpu(table: &Table6DAdaptive<f32>) {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let mut dir = || Vector3::from_fn(|_, _| rng.gen_range(-1.0..1.0)).normalize();
        let mut cases = Vec::new();
        for i in 0..2000 {
            let r = 5.0 + 5.0 * (i as f64 / 2000.0);
            cases.push((r, 0.37 * i as f64, dir(), dir()));
        }
        assert_cases_match_cpu(table, &cases);
    }

    fn assert_cases_match_cpu(
        table: &Table6DAdaptive<f32>,
        cases: &[(f64, f64, Vector3, Vector3)],
    ) {
        let Some(gpu) = runner() else { return };
        let queries: Vec<Query> = cases
            .iter()
            .map(|&(r, w, a, b)| query(r, w, a, b, 0.4))
            .collect();
        let results = gpu.run(&GpuTable::new(table).unwrap(), &queries);
        for ((r, w, a, b), (energy, repulsive)) in cases.iter().zip(results) {
            let expected = table.lookup_boltzmann(*r, *w, a, b, 0.4).energy;
            assert_agrees(energy, repulsive, expected, 2e-4, &format!("r={r} ω={w}"));
        }
    }

    #[test]
    fn interpolated_slabs_match_the_cpu() {
        let table = anisotropic_table(1e-9);
        assert!(has_kind(&table, |s| matches!(
            s,
            SlabResolution::Mesh {
                interpolate: true,
                ..
            }
        )));
        assert!(has_kind(&table, |s| matches!(s, SlabResolution::Repulsive)));
        assert_matches_cpu(&table);
    }

    #[test]
    fn nearest_vertex_slabs_match_the_cpu() {
        let table = anisotropic_table(5.0);
        assert!(has_kind(&table, |s| matches!(
            s,
            SlabResolution::Mesh {
                interpolate: false,
                ..
            }
        )));
        assert_matches_cpu(&table);
    }

    #[test]
    fn lattice_interpolated_slabs_match_the_cpu() {
        let table = anisotropic_table_with(Subdivision::Lattice, 1e-9);
        assert_matches_cpu(&table);
    }

    #[test]
    fn lattice_nearest_vertex_slabs_match_the_cpu() {
        let table = anisotropic_table_with(Subdivision::Lattice, 5.0);
        assert!(has_kind(&table, |s| matches!(
            s,
            SlabResolution::Mesh {
                interpolate: false,
                ..
            }
        )));
        assert_matches_cpu(&table);
    }

    /// Invariant: the GPU locator stays in range and agrees with the CPU
    /// where f32 classification is least sure: on vertices, edges (lattice
    /// master-face and sub-triangle; geodesic face edges) and cube-map seams
    /// (the geodesic grid's cell borders), each also nudged off by about an
    /// f32 ulp.
    fn assert_boundaries_match_cpu(subdivision: Subdivision) {
        use rand::{Rng, SeedableRng};
        let table = anisotropic_table_with(subdivision, 1e-9);
        let level = table.levels.last().unwrap();
        let vertices: Vec<Vector3> = level.vertices.iter().map(|&v| Vector3::from(v)).collect();
        let mut dirs = Vec::new();
        for (i, v) in vertices.iter().enumerate() {
            dirs.push(*v);
            for &n in &level.neighbors[i] {
                dirs.push((v + vertices[n as usize]).normalize());
            }
        }
        // Cube-map seams: two equal-magnitude components.
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for _ in 0..200 {
            let a: f64 = rng.gen_range(0.2..1.0);
            let b: f64 = rng.gen_range(-1.0..1.0);
            let s = if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
            dirs.push(Vector3::new(a, s * a, b).normalize());
            dirs.push(Vector3::new(b, a, -s * a).normalize());
        }
        let nudges = [
            Vector3::zeros(),
            Vector3::new(1e-7, -1e-7, 1e-7),
            Vector3::new(-1e-7, 1e-7, -1e-7),
        ];
        let cases: Vec<_> = dirs
            .iter()
            .flat_map(|d| nudges.iter().map(move |e| (d + e).normalize()))
            .enumerate()
            .map(|(i, d)| (7.0, 0.1, d, dirs[(i * 7) % dirs.len()]))
            .collect();
        assert!(cases.len() > 1000);
        assert_cases_match_cpu(&table, &cases);
    }

    /// Invariant: near an icosahedron corner (level 0's vertices in both
    /// schemes), where f32 noise can put a direction outside several faces'
    /// edges at once, the GPU still picks a face containing it.
    fn assert_corner_clouds_match_cpu(subdivision: Subdivision) {
        use rand::{Rng, SeedableRng};
        let table = anisotropic_table_with(subdivision, 1e-9);
        let corners: Vec<Vector3> = table.levels[0]
            .vertices
            .iter()
            .map(|&v| Vector3::from(v))
            .collect();
        assert_eq!(corners.len(), 12);
        let mut rng = rand::rngs::StdRng::seed_from_u64(12);
        let mut cases = Vec::new();
        for c in &corners {
            for _ in 0..300 {
                let scale = 10f64.powf(rng.gen_range(-8.0..-5.0));
                let e = Vector3::from_fn(|_, _| rng.gen_range(-1.0..1.0)) * scale;
                let d = (c + e).normalize();
                cases.push((7.0, 0.1, d, corners[cases.len() % 12]));
            }
        }
        assert_cases_match_cpu(&table, &cases);
    }

    #[test]
    fn lattice_boundaries_match_the_cpu() {
        assert_boundaries_match_cpu(Subdivision::Lattice);
    }

    #[test]
    fn lattice_corner_clouds_match_the_cpu() {
        assert_corner_clouds_match_cpu(Subdivision::Lattice);
    }

    #[test]
    fn geodesic_boundaries_match_the_cpu() {
        assert_boundaries_match_cpu(Subdivision::Geodesic);
    }

    #[test]
    fn geodesic_corner_clouds_match_the_cpu() {
        assert_corner_clouds_match_cpu(Subdivision::Geodesic);
    }

    #[test]
    fn lattice_half_precision_matches_the_cpu_to_f16_rounding() {
        let table = with_point_group(
            anisotropic_table_with(Subdivision::Lattice, 1e-9),
            crate::PointGroup::Exchange,
        );
        let pairs = random_pairs(2000, 5.0, 10.0, 16);
        assert_pairs_within(&table, Precision::F16, 2.2e-3, &pairs, 0.4);
        assert_pairs_match_cpu(&table, &pairs, 0.4);
    }

    /// I8: a lattice level whose `n_div` disagrees with its mesh would make
    /// the GPU stride and vertex ids exceed the level's slab data (check_slabs
    /// bounds slabs by `n_vertices`), so packing must refuse it, as the
    /// geodesic path is safe by construction (it packs from `vertices`).
    #[test]
    fn i8_lattice_level_inconsistent_with_mesh_is_rejected() {
        let mut table = anisotropic_table_with(Subdivision::Lattice, 1e-9);
        let mut level = crate::adaptive::MeshLevel::with_subdivision(Subdivision::Lattice, 0);
        level.n_div = 1; // mesh, n_vertices and weights stay at 12 vertices
        table.levels[0] = level;
        assert!(
            GpuTable::new(&table).is_err(),
            "packed a lattice level whose ids reach 42 vertices over 12-vertex slabs"
        );
    }

    /// A level whose frequency is past the u16 vertex-id limit is an error,
    /// not a panic while building its locator.
    #[test]
    fn i8_lattice_level_past_the_id_limit_is_rejected() {
        let mut table = anisotropic_table_with(Subdivision::Lattice, 1e-9);
        table.levels[0].n_div = 80;
        assert!(GpuTable::new(&table).is_err());
    }

    const ORIENT_MAIN: &str = "
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            let i = id.x;
            if 8u * i >= arrayLength(&out) { return; }
            _ = icotable_word(0u) + icotable_energy_word(0u); // keep the shared bindings
            let p = icotable_inverse_orient(
                queries[3u * i].xyz, queries[3u * i + 1u], queries[3u * i + 2u],
            );
            let values = array<f32, 8>(p.r, p.omega, p.dir_a.x, p.dir_a.y, p.dir_a.z,
                                       p.dir_b.x, p.dir_b.y, p.dir_b.z);
            for (var k = 0u; k < 8u; k++) { out[8u * i + k] = values[k]; }
        }
    ";

    /// The GPU recovers the same table coordinates as `inverse_orient`, so
    /// lab-frame poses look up the same entries on both.
    #[test]
    fn inverse_orient_matches_the_cpu() {
        let Some(gpu) = runner_with(ORIENT_MAIN) else {
            return;
        };
        let cases = random_pairs(1000, 1.0, 9.0, 5);
        let table = GpuTable::new(&constant_table(1.0)).unwrap();
        let out = gpu.run_raw(&table, &pack_pairs(&cases, 0.0), cases.len(), 8);
        for ((sep, qa, qb), got) in cases.iter().zip(out.chunks(8)) {
            let (r, omega, dir_a, dir_b) = crate::inverse_orient(sep, qa, qb);
            approx::assert_relative_eq!(got[0] as f64, r, max_relative = 1e-5);
            let dw = (got[1] as f64 - omega).rem_euclid(std::f64::consts::TAU);
            assert!(
                dw.min(std::f64::consts::TAU - dw) < 1e-3,
                "ω {} vs {omega}",
                got[1]
            );
            for k in 0..3 {
                approx::assert_abs_diff_eq!(got[2 + k] as f64, dir_a[k], epsilon = 1e-4);
                approx::assert_abs_diff_eq!(got[5 + k] as f64, dir_b[k], epsilon = 1e-4);
            }
        }
    }

    const PAIR_MAIN: &str = "
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            let i = id.x;
            if 2u * i >= arrayLength(&out) { return; }
            let s = queries[3u * i];
            let v = icotable_pair_energy(s.xyz, queries[3u * i + 1u], queries[3u * i + 2u], s.w);
            out[2u * i] = v.energy;
            out[2u * i + 1u] = f32(v.repulsive);
        }
    ";

    /// A lab-frame pair: B's offset from A and both orientations.
    type Pair = (Vector3, crate::UnitQuaternion, crate::UnitQuaternion);

    /// `icotable_pair_energy` on the GPU, as (energy, repulsive) per pair.
    fn gpu_pair_energies(
        gpu: &Runner,
        table: &GpuTable,
        pairs: &[Pair],
        beta: f64,
    ) -> Vec<(f32, bool)> {
        let out = gpu.run_raw(table, &pack_pairs(pairs, beta), pairs.len(), 2);
        out.chunks(2).map(|v| (v[0], v[1] != 0.0)).collect()
    }

    /// Three vec4 per pair: (separation, `w`), then both quaternions as
    /// (i, j, k, w), the order the WGSL expects.
    fn pack_pairs(pairs: &[Pair], w: f64) -> Vec<f32> {
        pairs
            .iter()
            .flat_map(|(sep, qa, qb)| {
                let (a, b) = (qa.quaternion(), qb.quaternion());
                [
                    sep.x, sep.y, sep.z, w, a.i, a.j, a.k, a.w, b.i, b.j, b.k, b.w,
                ]
                .map(|x| x as f32)
            })
            .collect()
    }

    /// The same repulsive verdict, and energies within `epsilon` (or 1e-4
    /// relative).
    fn assert_agrees(energy: f32, repulsive: bool, expected: f64, epsilon: f64, ctx: &str) {
        if expected.is_infinite() {
            assert!(repulsive, "{ctx}: GPU {energy}, CPU repulsive");
        } else {
            assert!(!repulsive, "{ctx}: GPU repulsive, CPU {expected}");
            approx::assert_relative_eq!(
                energy as f64,
                expected,
                epsilon = epsilon,
                max_relative = 1e-4
            );
        }
    }

    /// GPU `icotable_pair_energy` agrees with CPU `Lookup6D::pair_energy` to
    /// f32 precision.
    fn assert_pairs_match_cpu(table: &Table6DAdaptive<f32>, pairs: &[Pair], beta: f64) {
        assert_pairs_within(table, Precision::F32, 2e-4, pairs, beta);
    }

    fn assert_pairs_within(
        table: &Table6DAdaptive<f32>,
        precision: Precision,
        epsilon: f64,
        pairs: &[Pair],
        beta: f64,
    ) {
        use crate::lookup::Lookup6D;
        let Some(gpu) = runner_with(PAIR_MAIN) else {
            return;
        };
        let packed = GpuTable::new_with(table, precision).unwrap();
        let results = gpu_pair_energies(&gpu, &packed, pairs, beta);
        for ((sep, qa, qb), (energy, repulsive)) in pairs.iter().zip(results) {
            let expected = table.pair_energy(sep, qa, qb, beta).energy;
            assert_agrees(
                energy,
                repulsive,
                expected,
                epsilon,
                &format!("r={}", sep.norm()),
            );
        }
    }

    /// Random lab-frame pairs with separations spread over [r_lo, r_hi].
    fn random_pairs(n: usize, r_lo: f64, r_hi: f64, seed: u64) -> Vec<Pair> {
        use crate::UnitQuaternion;
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        (0..n)
            .map(|_| {
                let dir = Vector3::from_fn(|_, _| rng.gen_range(-1.0..1.0)).normalize();
                let r = rng.gen_range(r_lo..r_hi);
                let mut turn = || {
                    UnitQuaternion::from_scaled_axis(Vector3::from_fn(|_, _| {
                        rng.gen_range(-2.0..2.0)
                    }))
                };
                (dir * r, turn(), turn())
            })
            .collect()
    }

    /// Bodies inside the table's start can't pass through each other.
    #[test]
    fn pair_below_rmin_is_repulsive() {
        let table = anisotropic_table(1e-9);
        assert_pairs_match_cpu(&table, &random_pairs(200, 0.5, 4.99, 11), 0.4);
    }

    fn tail_term(coefficient: f64, kappa: f64, power: u32) -> crate::TailCorrectionTerm {
        crate::TailCorrectionTerm {
            coefficient,
            kappa,
            power,
        }
    }

    fn with_tail(
        mut table: Table6DAdaptive<f32>,
        terms: Vec<crate::TailCorrectionTerm>,
    ) -> Table6DAdaptive<f32> {
        let meta = table.metadata.get_or_insert_with(Default::default);
        meta.tail_terms = terms;
        meta.electric_prefactor = Some(2.5);
        table
    }

    /// A NaN separation would pass both range checks and read the contact
    /// bin; the CPU panics, so the GPU, which can't, must at least reject it.
    #[test]
    fn nan_separation_is_repulsive() {
        let Some(gpu) = runner_with(PAIR_MAIN) else {
            return;
        };
        // Its contact bin is finite, so reading it can't pass for a wall.
        let table = GpuTable::new(&constant_table(2.5)).unwrap();
        let id = crate::UnitQuaternion::identity();
        let pair = (Vector3::new(f64::NAN, 0.0, 6.0), id, id);
        let results = gpu_pair_energies(&gpu, &table, &[pair], 0.4);
        assert!(results[0].1, "NaN gave {:?}", results[0]);
    }

    /// Beyond rmax the pair feels only the metadata's tail correction.
    #[test]
    fn pair_beyond_rmax_is_the_tail() {
        let Some(gpu) = runner_with(PAIR_MAIN) else {
            return;
        };
        let table = with_tail(anisotropic_table(1e-9), vec![tail_term(100.0, 0.1, 1)]);
        let id = crate::UnitQuaternion::identity();
        let pair = (Vector3::new(0.0, 0.0, 20.0), id, id);
        let packed = GpuTable::new(&table).unwrap();
        let [(energy, repulsive)] = gpu_pair_energies(&gpu, &packed, &[pair], 0.4)[..] else {
            panic!("one result")
        };
        let by_hand = 2.5 * 100.0 * (-2.0_f64).exp() / 20.0;
        assert!(!repulsive);
        approx::assert_relative_eq!(energy as f64, by_hand, max_relative = 1e-6);

        let two_terms = vec![tail_term(100.0, 0.1, 1), tail_term(-40.0, 0.0, 3)];
        let table = with_tail(anisotropic_table(1e-9), two_terms);
        assert_pairs_match_cpu(&table, &random_pairs(200, 10.01, 40.0, 12), 0.4);
    }

    fn with_point_group(
        mut table: Table6DAdaptive<f32>,
        point_group: crate::PointGroup,
    ) -> Table6DAdaptive<f32> {
        table
            .metadata
            .get_or_insert_with(Default::default)
            .point_group = point_group;
        table
    }

    /// Both lookup orders of an exchange table are Boltzmann-combined, as on
    /// the CPU; this table's two orders differ, so a single lookup fails.
    #[test]
    fn exchange_pairs_combine_both_orders() {
        let table = with_point_group(anisotropic_table(1e-9), crate::PointGroup::Exchange);
        assert_pairs_match_cpu(&table, &random_pairs(2000, 5.0, 10.0, 13), 0.4);
    }

    /// Without exchange symmetry the pair is one lookup, A then B: with or
    /// without metadata.
    #[test]
    fn asymmetric_pairs_are_one_lookup() {
        let pairs = random_pairs(2000, 5.0, 10.0, 15);
        let table = with_point_group(anisotropic_table(1e-9), crate::PointGroup::Asymmetric);
        assert_pairs_match_cpu(&table, &pairs, 0.4);
        assert_pairs_match_cpu(&anisotropic_table(1e-9), &pairs, 0.4);
    }

    /// Walls inside mesh slabs make one order repulsive while the other
    /// isn't; that order must carry no weight, as on the CPU.
    #[test]
    fn exchange_pairs_with_one_order_walled() {
        let mut table = anisotropic_table(1e-9);
        for u in table.data.iter_mut().filter(|u| **u > 3.0) {
            *u = f32::INFINITY;
        }
        let table = with_point_group(table, crate::PointGroup::Exchange);
        assert_pairs_match_cpu(&table, &random_pairs(2000, 5.5, 10.0, 14), 0.4);
    }

    /// Invariant I6 on the GPU: a HalfTurn table is one lookup that matches
    /// the CPU, on both subdivisions.
    #[test]
    fn half_turn_pairs_match_the_cpu() {
        for s in [Subdivision::Geodesic, Subdivision::Lattice] {
            let table = half_turn_table(s);
            assert_pairs_match_cpu(&table, &random_pairs(2000, 5.0, 10.0, 21), 0.4);
        }
    }

    /// The GPU agrees with the CPU around the HalfTurn pole −p and ±z:
    /// deterministic rings of A directions down to 1e-3 rad.
    #[test]
    fn half_turn_pole_rings_match_the_cpu() {
        use crate::Twist;
        let table = half_turn_table(Subdivision::Lattice);
        let p = -Vector3::from(crate::orient::FRAME_AXIS);
        let mut pairs = Vec::new();
        for centre in [p, Vector3::z(), -Vector3::z()] {
            for theta in [1e-3f64, 0.05, 0.2] {
                for (k, a) in crate::orient::ring_dirs(centre, theta, 48).into_iter().enumerate() {
                    let b = Vector3::new(0.6, -0.3, 0.74).normalize();
                    let omega = std::f64::consts::FRAC_PI_4 * (k % 8) as f64 + 0.1;
                    let (q_a, q_b, sep) = Twist::HalfTurn.orient(7.0, omega, &a, &b);
                    pairs.push((sep, q_a, q_b));
                    pairs.push((-sep, q_b, q_a));
                }
            }
        }
        assert_pairs_match_cpu(&table, &pairs, 0.4);
    }

    /// Invariant I3 on the GPU: swapping the bodies gives the identical f32
    /// energy, as the canonical order runs the same arithmetic.
    #[test]
    fn half_turn_pairs_are_swap_exact() {
        let Some(gpu) = runner_with(PAIR_MAIN) else {
            return;
        };
        let table = GpuTable::new(&half_turn_table(Subdivision::Lattice)).unwrap();
        let pairs = random_pairs(2000, 5.0, 10.0, 22);
        let swapped: Vec<Pair> = pairs.iter().map(|(s, a, b)| (-s, *b, *a)).collect();
        assert_eq!(
            gpu_pair_energies(&gpu, &table, &pairs, 0.4),
            gpu_pair_energies(&gpu, &table, &swapped, 0.4)
        );
    }

    /// Approaching −p with the bodies' orientations fixed, so ω varies
    /// freely with the azimuth: the GPU picks the same bins as the CPU.
    #[test]
    fn half_turn_fixed_pose_approach_matches_the_cpu() {
        use crate::UnitQuaternion;
        let table = half_turn_table(Subdivision::Lattice);
        let p = -Vector3::from(crate::orient::FRAME_AXIS);
        let poses = [
            (UnitQuaternion::from_euler_angles(0.3, -1.1, 2.0), UnitQuaternion::from_euler_angles(-0.7, 0.4, 1.3)),
            (UnitQuaternion::from_euler_angles(2.2, 0.9, -0.4), UnitQuaternion::from_euler_angles(0.1, -2.5, 0.8)),
            (UnitQuaternion::identity(), UnitQuaternion::from_euler_angles(1.7, 0.2, -2.9)),
        ];
        let mut pairs = Vec::new();
        for (q_a, q_b) in poses {
            for theta in [1e-2, 0.05, 0.2] {
                for a in crate::orient::ring_dirs(p, theta, 48) {
                    let sep = q_a.transform_vector(&a) * 7.0;
                    pairs.push((sep, q_a, q_b));
                    pairs.push((-sep, q_b, q_a));
                }
            }
        }
        assert_pairs_match_cpu(&table, &pairs, 0.4);
    }

    /// Agreement holds to 1e-7 rad from −p, ω near a bin edge: the pair path
    /// hands the shader Q_a⁻¹Q_b, so no f32 frame at the query enters.
    #[test]
    fn half_turn_matches_the_cpu_at_the_pole() {
        use crate::Twist;
        let table = half_turn_table(Subdivision::Lattice);
        let p = -Vector3::from(crate::orient::FRAME_AXIS);
        let step = std::f64::consts::FRAC_PI_4;
        let mut pairs = Vec::new();
        for theta in [1e-7f64, 1e-5, 3e-5] {
            for (k, a) in crate::orient::ring_dirs(p, theta, 48)
                .into_iter()
                .enumerate()
            {
                let b = Vector3::new(0.6, -0.3, 0.74).normalize();
                let omega = step * ((k % 8) as f64 + 0.5) + if k % 2 == 0 { 0.02 } else { -0.02 };
                let (q_a, q_b, sep) = Twist::HalfTurn.orient(7.0, omega, &a, &b);
                pairs.push((sep, q_a, q_b));
            }
        }
        assert_pairs_match_cpu(&table, &pairs, 0.4);
    }

    /// Half precision halves the energy store and costs only the f16 rounding.
    /// This table's |u| < 8, where f16 steps are 2⁻⁸, so each stencil value
    /// is off by at most 2⁻⁹ ≈ 2e-3, and so is any Boltzmann average of them.
    #[test]
    fn half_precision_matches_the_cpu_to_f16_rounding() {
        let table = with_point_group(anisotropic_table(1e-9), crate::PointGroup::Exchange);
        let full = GpuTable::new(&table).unwrap();
        let half = GpuTable::new_with(&table, Precision::F16).unwrap();
        assert_eq!(half.precision(), Precision::F16);
        assert_eq!(half.energies().len(), full.energies().len().div_ceil(2));
        let pairs = random_pairs(2000, 5.0, 10.0, 16);
        assert_pairs_within(&table, Precision::F16, 2.2e-3, &pairs, 0.4);
    }

    /// f16 tops out at 65504: anything above is a wall, as in duello's grid
    /// maps; anything below −65504 can't be stored and is an error.
    #[test]
    fn half_precision_range() {
        let Some(gpu) = runner() else { return };
        let (x, y) = (Vector3::x(), Vector3::y());
        let mut high = anisotropic_table(1e-9);
        high.data.fill(7e4); // mesh slabs, so the energy store holds it
        let at = [query(7.0, 1.0, x, y, 0.4)];
        let full = gpu.run(&GpuTable::new(&high).unwrap(), &at);
        assert_eq!(full, [(7e4, false)]);
        let half = gpu.run(&GpuTable::new_with(&high, Precision::F16).unwrap(), &at);
        assert!(half[0].1, "7e4 should be repulsive in f16");
        let mut deep = anisotropic_table(1e-9);
        *deep.data.last_mut().unwrap() = -7e4;
        assert!(GpuTable::new_with(&deep, Precision::F16).is_err());
    }

    /// NaN or −∞ means broken data; packing it as repulsive would hide that.
    #[test]
    fn broken_energies_are_rejected() {
        for bad in [f32::NAN, f32::NEG_INFINITY] {
            let mut table = anisotropic_table(1e-9);
            *table.data.last_mut().unwrap() = bad;
            assert!(GpuTable::new(&table).is_err());
        }
    }

    #[test]
    fn scalar_slabs_and_out_of_range() {
        let Some(gpu) = runner() else { return };
        // Small enough at β = 0.4 to stay scalar rather than repulsive.
        let cpu = constant_table(2.5);
        let (x, y) = (Vector3::x(), Vector3::y());
        assert_eq!(cpu.lookup_boltzmann(7.0, 1.0, &x, &y, 0.4).energy, 2.5);
        let table = GpuTable::new(&cpu).unwrap();
        let results = gpu.run(
            &table,
            &[query(7.0, 1.0, x, y, 0.4), query(3.0, 1.0, x, y, 0.4)],
        );
        assert_eq!(results, [(2.5, false), (0.0, false)]);
    }

    /// As `zero_weight_vertices_do_not_shift_the_minimum`, at every vertex:
    /// with -300 off the diagonal and 0 on it, (a, b) = (v_i, v_i) must read
    /// 0 on CPU and GPU. A ~1e-17 (CPU) or ~1e-6 (GPU f32) weight on a
    /// neighbour lets the -300 well dominate the Boltzmann average.
    #[test]
    fn every_vertex_weighs_only_itself() {
        let mut cpu = anisotropic_table(1e-9);
        let slab = 2 * cpu.n_omega; // r = 7
        let SlabResolution::Mesh { level, .. } = cpu.slab_res[slab] else {
            panic!("slab should be a mesh")
        };
        let lv = &cpu.levels[level as usize];
        let n = lv.n_vertices;
        let verts: Vec<Vector3> = lv.vertices.iter().map(|&v| Vector3::from(v)).collect();
        let base = cpu.slab_offsets[slab] as usize;
        for i in 0..n {
            for j in 0..n {
                cpu.data[base + i * n + j] = if i == j { 0.0 } else { -300.0 };
            }
        }
        let cpu_bad: Vec<(usize, f64)> = verts
            .iter()
            .enumerate()
            .map(|(i, v)| (i, cpu.lookup_boltzmann(7.0, 0.0, v, v, 0.4).energy))
            .filter(|&(_, e)| e.abs() > 1e-3)
            .collect();
        let gpu_bad: Vec<(usize, f32)> = match runner() {
            None => Vec::new(),
            Some(gpu) => {
                let queries: Vec<Query> =
                    verts.iter().map(|&v| query(7.0, 0.0, v, v, 0.4)).collect();
                gpu.run(&GpuTable::new(&cpu).unwrap(), &queries)
                    .into_iter()
                    .enumerate()
                    .map(|(i, (e, _))| (i, e))
                    .filter(|&(_, e)| e.abs() > 1e-2)
                    .collect()
            }
        };
        assert!(
            cpu_bad.is_empty() && gpu_bad.is_empty(),
            "of {n}: cpu {} bad e.g. {:?}; gpu {} bad e.g. {:?}",
            cpu_bad.len(),
            &cpu_bad[..cpu_bad.len().min(3)],
            gpu_bad.len(),
            &gpu_bad[..gpu_bad.len().min(3)]
        );
    }

    /// Beside an ω bin 20 kT deeper the Boltzmann interpolant is steepest,
    /// so nothing may snap ω onto a bin there: no jump, no dropped weight.
    /// Walking ω off a bin toward the well, the CPU falls steadily, and the
    /// GPU matches it up to f32's ω noise: it lies between the CPU's energies
    /// 1e-6 rad either side. Offsets straddle the 2e-6 rad snap this replaces.
    #[test]
    fn half_turn_deep_omega_well_survives_beside_a_bin() {
        use crate::lookup::Lookup6D;
        use crate::Twist;
        use rand::{Rng, SeedableRng};
        let step = std::f64::consts::TAU / 8.0;
        // The well above bin 0, or below it across the 2π seam.
        let cases = [Subdivision::Lattice, Subdivision::Geodesic]
            .into_iter()
            .flat_map(|s| [(s, 1usize, 1.0f64), (s, 7, -1.0)]);
        for (subdivision, well_bin, sign) in cases {
            let table = with_point_group(
                table_with(subdivision, 1e-9, |_, omega, a, b| {
                    let well = if (omega - well_bin as f64 * step).abs() < 1e-9 {
                        -20.0
                    } else {
                        0.0
                    };
                    well + 0.1 * (a.x + b.x)
                }),
                crate::PointGroup::ExchangeHalfTurn,
            );
            let lv = table.mesh_level_at_r(2).unwrap();
            let (a, b) = (
                Vector3::from(lv.vertices[3]),
                Vector3::from(lv.vertices[11]),
            );
            let mut rng = rand::rngs::StdRng::seed_from_u64(5);
            let turn = crate::UnitQuaternion::from_scaled_axis(Vector3::from_fn(|_, _| {
                rng.gen_range(-2.0..2.0)
            }));
            let pose = |omega: f64| {
                let (q_a, q_b, sep) = Twist::HalfTurn.orient(7.0, omega, &a, &b);
                (turn * sep, turn * q_a, turn * q_b)
            };
            let cpu = |d: f64| {
                let (sep, q_a, q_b) = pose(sign * d);
                table.pair_energy(&sep, &q_a, &q_b, 1.0).energy
            };
            let offsets = [0.0, 2e-7, 5e-7, 1e-6, 1.5e-6, 2.5e-6, 5e-6, 1e-4, 1e-2];
            let energies: Vec<f64> = offsets.iter().map(|&d| cpu(d)).collect();
            assert!(energies.windows(2).all(|e| e[1] < e[0]), "{energies:?}");
            assert!(
                energies[4] < energies[0] - 5.0,
                "the well's weight: {energies:?}"
            );
            let Some(gpu) = runner_with(PAIR_MAIN) else {
                return;
            };
            let pairs: Vec<Pair> = offsets.iter().map(|&d| pose(sign * d)).collect();
            let packed = GpuTable::new(&table).unwrap();
            for (&d, (e, _)) in offsets
                .iter()
                .zip(gpu_pair_energies(&gpu, &packed, &pairs, 1.0))
            {
                let (hi, lo) = (cpu(d - 1e-6), cpu(d + 1e-6));
                let e = e as f64;
                assert!(
                    (lo - 1e-3..=hi + 1e-3).contains(&e),
                    "{subdivision:?} well {well_bin}, d {d:e}: GPU {e}, CPU {lo}..{hi}"
                );
            }
        }
    }

    const BRACKET_MAIN: &str = "
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            let i = id.x;
            if 4u * i >= arrayLength(&out) { return; }
            // Keep the table bindings the runner sets.
            _ = words[0];
            _ = energies[0];
            let q = queries[i];
            let br = icotable_omega_bracket(q.x, q.y, 1.0 / q.y, u32(q.z));
            out[4u * i] = f32(br.lo);
            out[4u * i + 1u] = f32(br.hi);
            out[4u * i + 2u] = br.w_lo;
            out[4u * i + 3u] = br.w_hi;
        }
    ";

    /// The shader's ω bracket keeps a small weight on either side of a bin,
    /// across the 2π seam too, where 2π + ω in f32 would round ω away, and
    /// on the bin itself gives that bin all the weight.
    #[test]
    fn omega_bracket_keeps_small_weights_at_the_seam() {
        let Some(gpu) = runner_with(BRACKET_MAIN) else {
            return;
        };
        let step = std::f32::consts::TAU / 8.0;
        let xs = [-2e-7f32, -1e-30, 0.0, 2e-7, step - 2e-7, step];
        let packed: Vec<f32> = xs.iter().flat_map(|&x| [x, step, 8.0, 0.0]).collect();
        let table =
            GpuTable::new(&table_with(Subdivision::Lattice, 1e-9, |_, _, _, _| 0.0)).unwrap();
        let out = gpu.run_raw(&table, &packed, xs.len(), 4);
        let want = [
            (7.0, 0.0, 2e-7 / step, 1.0),
            (7.0, 0.0, 1e-30 / step, 1.0),
            (0.0, 1.0, 1.0, 0.0),
            (0.0, 1.0, 1.0, 2e-7 / step),
            // f32 rounds step − 2e-7 to 1.79e-7 below the bin.
            (0.0, 1.0, (step - xs[4]) / step, 1.0),
            (1.0, 2.0, 1.0, 0.0),
        ];
        for ((x, got), w) in xs.iter().zip(out.chunks(4)).zip(want) {
            assert_eq!((got[0], got[1]), (w.0, w.1), "x {x}");
            for (g, e) in [(got[2], w.2), (got[3], w.3)] {
                assert!(
                    (g - e).abs() <= 1e-6 * e.max(1e-30) + 1e-7 * (e >= 0.5) as u8 as f32,
                    "x {x}: {got:?}"
                );
            }
        }
    }

    /// Exact grid nodes, at every ω bin including both sides of the seam,
    /// read their stored entry on the GPU as on the CPU. The contrast between
    /// bins is 5 kT: beside much deeper bins no f32 lookup can, as rounding
    /// the pose to f32 alone moves ω ~1e-7 rad, worth kT there.
    #[test]
    fn half_turn_nodes_match_the_cpu() {
        use crate::Twist;
        let step = std::f64::consts::TAU / 8.0;
        let table = with_point_group(
            table_with(Subdivision::Lattice, 1e-9, |_, omega, a, b| {
                -5.0 * ((omega / step).round() as i32 % 2) as f64 + 0.1 * (a.x + b.x)
            }),
            crate::PointGroup::ExchangeHalfTurn,
        );
        let lv = table.mesh_level_at_r(2).unwrap();
        let n = lv.n_vertices;
        let pairs: Vec<Pair> = (0..8)
            .flat_map(|oi| (0..20).map(move |k| (oi, k)))
            .map(|(oi, k)| {
                let (a, b) = (
                    Vector3::from(lv.vertices[k % n]),
                    Vector3::from(lv.vertices[(7 * k + 3) % n]),
                );
                let (q_a, q_b, sep) = Twist::HalfTurn.orient(7.0, oi as f64 * step, &a, &b);
                (sep, q_a, q_b)
            })
            .collect();
        assert_pairs_match_cpu(&table, &pairs, 1.0);
    }

    /// A table may hold no mesh at all, every slab scalar: lookups read the
    /// scalars, on CPU and GPU, rather than a mesh level that isn't there.
    #[test]
    fn half_turn_without_a_mesh_reads_its_scalars() {
        use crate::lookup::Lookup6D;
        let mut table = with_point_group(
            table_with(Subdivision::Lattice, 1e-9, |_, _, _, _| 2.5),
            crate::PointGroup::ExchangeHalfTurn,
        );
        table.levels.clear();
        // Still a valid table: it saves and loads.
        let table = Table6DAdaptive::<f32>::from_bytes(&table.to_bytes().unwrap()).unwrap();
        let pairs = random_pairs(200, 5.5, 10.0, 31);
        for (sep, q_a, q_b) in &pairs {
            approx::assert_relative_eq!(
                table.pair_energy(sep, q_a, q_b, 1.0).energy,
                2.5,
                epsilon = 1e-12
            );
        }
        assert_pairs_match_cpu(&table, &pairs, 1.0);
    }

    /// Without a mesh, scalars that vary with ω are still read through
    /// transport (on a fixed fallback mesh), so the frame pole −p doesn't
    /// return: every path in agrees, on CPU and GPU.
    #[test]
    fn half_turn_without_a_mesh_is_continuous_at_the_pole() {
        use crate::lookup::Lookup6D;
        let mut table = with_point_group(
            table_with(Subdivision::Lattice, 1e-9, |_, omega, _, _| {
                10.0 * omega.cos()
            }),
            crate::PointGroup::ExchangeHalfTurn,
        );
        table.levels.clear();
        let p = -Vector3::from(crate::orient::FRAME_AXIS);
        let q_b = crate::UnitQuaternion::from_euler_angles(1.7, 0.2, -2.9);
        let pairs: Vec<Pair> = crate::orient::ring_dirs(p, 1e-9, 24)
            .into_iter()
            .map(|a| (a * 7.0, crate::UnitQuaternion::identity(), q_b))
            .collect();
        let energies: Vec<f64> = pairs
            .iter()
            .map(|(s, q_a, q_b)| table.pair_energy(s, q_a, q_b, 1.0).energy)
            .collect();
        let (lo, hi) = energies
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &e| {
                (l.min(e), h.max(e))
            });
        assert!(hi - lo < 1e-6, "{lo}..{hi}");
        assert_pairs_match_cpu(&table, &pairs, 1.0);
    }

    /// A small but genuine weight survives on the GPU: just off a vertex,
    /// toward a neighbour holding a deep well, the well still dominates the
    /// Boltzmann average as on the CPU. (Off-diagonal −300, diagonal 0, as
    /// `every_vertex_weighs_only_itself`; `a` is `t` of the way to a
    /// neighbour, `b` is on the vertex.)
    #[test]
    fn near_vertex_deep_well_matches_the_cpu() {
        let mut cpu = anisotropic_table(1e-9);
        let slab = 2 * cpu.n_omega; // r = 7
        let SlabResolution::Mesh { level, .. } = cpu.slab_res[slab] else {
            panic!("slab should be a mesh")
        };
        let lv = &cpu.levels[level as usize];
        let n = lv.n_vertices;
        let verts: Vec<Vector3> = lv.vertices.iter().map(|&v| Vector3::from(v)).collect();
        let neighbors = lv.neighbors.clone();
        let base = cpu.slab_offsets[slab] as usize;
        for i in 0..n {
            for j in 0..n {
                cpu.data[base + i * n + j] = if i == j { 0.0 } else { -300.0 };
            }
        }
        let mut cases = Vec::new();
        for (i, nbrs) in neighbors.iter().enumerate() {
            for &j in nbrs {
                for t in [5e-6, 5e-5] {
                    let a = verts[i].lerp(&verts[j as usize], t).normalize();
                    cases.push((a, verts[i]));
                }
            }
        }
        let expected: Vec<f64> = cases
            .iter()
            .map(|(a, b)| cpu.lookup_boltzmann(7.0, 0.0, a, b, 0.4).energy)
            .collect();
        // Weight t on the well: E ≈ −300 − ln(t)/β, so the CPU keeps it too.
        assert!(expected.iter().all(|&e| e < -200.0), "CPU dropped a weight");
        let Some(gpu) = runner() else { return };
        let queries: Vec<Query> = cases
            .iter()
            .map(|&(a, b)| query(7.0, 0.0, a, b, 0.4))
            .collect();
        let results = gpu.run(&GpuTable::new(&cpu).unwrap(), &queries);
        for (u, (e, _)) in expected.iter().zip(results) {
            assert!((e as f64 - u).abs() < 0.5, "gpu {e} vs cpu {u}");
        }
    }

    /// At a mesh vertex the other face vertices weigh nothing; a deep well
    /// there must not shift the f32 exponentials into underflow.
    #[test]
    fn zero_weight_vertices_do_not_shift_the_minimum() {
        let Some(gpu) = runner() else { return };
        let mut cpu = anisotropic_table(1e-9);
        cpu.data.fill(0.0);
        let slab = 2 * cpu.n_omega; // r = 7
        let SlabResolution::Mesh { level, .. } = cpu.slab_res[slab] else {
            panic!("slab should be a mesh")
        };
        let lv = &cpu.levels[level as usize];
        let a = Vector3::from(lv.vertices[0]);
        let (face, bary) = lv.locate(&a);
        let unweighted = bary.iter().position(|&w| w == 0.0).expect("a vertex");
        let base = cpu.slab_offsets[slab] as usize;
        let row = base + face[unweighted] * lv.n_vertices;
        cpu.data[row..row + lv.n_vertices].fill(-300.0);
        let b = Vector3::y();
        assert_eq!(cpu.lookup_boltzmann(7.0, 0.0, &a, &b, 0.4).energy, 0.0);
        let table = GpuTable::new(&cpu).unwrap();
        let results = gpu.run(&table, &[query(7.0, 0.0, a, b, 0.4)]);
        assert_eq!(results, [(0.0, false)]);
    }

    /// Adversarial: a corrupt table header (deserialized from disk) must be
    /// rejected; NaN rmin walls every pair on the GPU while the CPU looks up.
    #[test]
    fn malformed_header_is_rejected() {
        let mut nan_rmin = anisotropic_table(1e-9);
        nan_rmin.rmin = f64::NAN;
        assert!(GpuTable::new(&nan_rmin).is_err(), "NaN rmin packed");
        let mut zero_dr = anisotropic_table(1e-9);
        zero_dr.dr = 0.0;
        assert!(GpuTable::new(&zero_dr).is_err(), "zero dr packed");
    }

    /// A growing tail (κ < 0) is invalid everywhere. High powers stay valid
    /// on the CPU (r^-17 decays fine); only GPU packing bounds them, since
    /// the shader loops once per power.
    #[test]
    fn tails_valid_on_the_cpu_and_bounded_on_the_gpu() {
        let growing = with_tail(anisotropic_table(1e-9), vec![tail_term(1.0, -1.0, 1)]);
        assert!(growing.validate_metadata().is_err());
        assert!(GpuTable::new(&growing).is_err());
        let steep = with_tail(anisotropic_table(1e-9), vec![tail_term(1.0, 0.1, 17)]);
        assert!(steep.validate_metadata().is_ok());
        assert!(GpuTable::new(&steep).is_ok());
        let absurd = with_tail(anisotropic_table(1e-9), vec![tail_term(1.0, 0.1, 1000)]);
        assert!(absurd.validate_metadata().is_ok());
        assert!(GpuTable::new(&absurd).is_err());
    }

    /// Nearest-vertex slabs, 2 kJ/mol or a wall: one blocked order must give
    /// 2 + ln2/β (6.9e29 at β = 1e-30, finite), however tiny or large β is;
    /// a wall's sentinel must never enter the Boltzmann sum.
    #[test]
    fn one_blocked_order_at_extreme_beta() {
        let mut table = anisotropic_table(5.0);
        for u in table.data.iter_mut() {
            *u = if *u > 3.0 { f32::INFINITY } else { 2.0 };
        }
        let table = with_point_group(table, crate::PointGroup::Exchange);
        let pairs = random_pairs(2000, 5.5, 10.0, 31);
        for beta in [1e-30, 1e10] {
            assert_pairs_match_cpu(&table, &pairs, beta);
        }
    }

    /// C·r^-16 with C = 1e-30 is 1.53e13 at r = 0.002, but (1/r)^16 alone
    /// overflows f32; the tail must stay in range term by term.
    #[test]
    fn steep_tail_with_tiny_coefficient_stays_finite() {
        let Some(gpu) = runner_with(PAIR_MAIN) else {
            return;
        };
        let mut builder = AdaptiveBuilder::new(5e-4, 1.5e-3, 5e-4, std::f64::consts::TAU / 4.0, 1, 1e10, 0.4);
        for ri in 0..builder.n_r() {
            let n_v = builder.current_n_vertices();
            for oi in 0..builder.n_omega() {
                builder.set_slab(ri, oi, &vec![0.0; n_v * n_v]);
            }
            builder.finish_r_slice(ri);
        }
        // with_tail multiplies by its prefactor of 2.5.
        let table = with_tail(builder.build(), vec![tail_term(4e-31, 0.0, 16)]);
        let id = crate::UnitQuaternion::identity();
        let pair = (Vector3::new(0.0, 0.0, 0.002), id, id);
        let packed = GpuTable::new(&table).unwrap();
        let [(energy, repulsive)] = gpu_pair_energies(&gpu, &packed, &[pair], 0.4)[..] else {
            panic!("one result")
        };
        let by_hand = 1e-30 / 0.002f64.powi(16);
        assert!(!repulsive, "{energy}");
        approx::assert_relative_eq!(energy as f64, by_hand, max_relative = 1e-5);
    }

    /// Exchange walls at extreme β, on a table with several
    /// mesh levels (vertex positions now live in the word array).
    #[test]
    fn exchange_walls_at_extreme_beta_and_mixed_levels() {
        let mut table = decaying_table(1.0);
        let levels: std::collections::BTreeSet<u8> = table
            .slab_res
            .iter()
            .filter_map(|s| match s {
                SlabResolution::Mesh { level, .. } => Some(*level),
                _ => None,
            })
            .collect();
        for u in table.data.iter_mut().filter(|u| **u > 3.0) {
            *u = f32::INFINITY;
        }
        let table = with_point_group(table, crate::PointGroup::Exchange);
        let pairs = random_pairs(2000, 5.5, 10.0, 22);
        for beta in [0.01, 5.0] {
            assert_pairs_match_cpu(&table, &pairs, beta);
            assert_pairs_within(&table, Precision::F16, 2.2e-3, &pairs, beta);
        }
        assert!(levels.len() > 1, "mesh levels {levels:?}");
    }

    /// Anisotropy decaying with R, so coarser mesh levels take over outward.
    fn decaying_table(gradient_threshold: f64) -> Table6DAdaptive<f32> {
        let omega_step = std::f64::consts::TAU / 8.0;
        let mut builder =
            AdaptiveBuilder::new(5.0, 10.0, 1.0, omega_step, 3, gradient_threshold, 0.4);
        for ri in 0..builder.n_r() {
            let r = 5.0 + ri as f64;
            let amp = 4.0 * (-(r - 5.5)).exp();
            let n_v = builder.current_n_vertices();
            let verts = builder.vertex_directions(builder.current_level()).to_vec();
            let data: Vec<f64> = (0..n_v * n_v)
                .map(|k| {
                    let (a, b) = (Vector3::from(verts[k / n_v]), Vector3::from(verts[k % n_v]));
                    if r < 5.5 {
                        1e4
                    } else {
                        amp * (2.0 * a.x - 1.5 * b.y + a.z * b.z) + 0.3 * r
                    }
                })
                .collect();
            for oi in 0..builder.n_omega() {
                builder.set_slab(ri, oi, &data);
            }
            builder.finish_r_slice(ri);
        }
        builder.build()
    }
}
