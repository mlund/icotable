// SPDX-License-Identifier: Apache-2.0

//! A second quantity tabulated on an existing [`Table6DAdaptive`]'s own layout.
//!
//! Lookups Boltzmann-interpolate the stored energy, so an additive energy term
//! must be summed per pose *before* any average. That requires the term on
//! the base table's own slabs and levels, which only the base table can
//! guarantee.

use crate::adaptive::{SlabResolution, Table6DAdaptive};
use anyhow::{ensure, Context, Result};

/// How finely, and where, to tabulate a companion.
#[derive(Clone, Copy, Debug)]
pub struct CompanionSpec {
    /// Radial bins to cover from `rmin`; lookups beyond read zero.
    pub n_r: usize,
    /// Finest subdivision to evaluate the quantity on. A slab on a finer mesh
    /// gets values interpolated from this one.
    pub max_n_div: usize,
    /// Poses whose base energy exceeds this have zero Boltzmann weight; they
    /// read zero and cost no evaluation. `f64::INFINITY` evaluates all.
    pub max_energy: f64,
}

/// One slab's vertex pairs to evaluate: the caller returns one value per pair.
pub struct SlabRequest<'a> {
    /// Radial distance of the slab.
    pub r: f64,
    /// Dihedral angle of the slab.
    pub omega: f64,
    /// Unit directions of the mesh's vertices.
    pub vertices: &'a [[f64; 3]],
    /// `[vertex of A, vertex of B]` pairs to evaluate.
    pub pairs: &'a [[usize; 2]],
}

/// A companion tabulated one slab at a time, so the caller sets the pace:
/// [`next`](Self::next) asks for a slab, [`submit`](Self::submit) answers it,
/// and [`finish`](Self::finish) builds the table once all are answered.
pub struct CompanionPass {
    max_energy: f64,
    symmetric: bool,
    coarse_level: Vec<u8>,
    /// Slabs with poses to evaluate, in order, with their vertex pairs.
    queue: Vec<(usize, Vec<[usize; 2]>)>,
    done: usize,
    /// Vertex pairs answered so far, and in all.
    pairs_done: usize,
    pairs_total: usize,
    /// Filled as slabs are answered; zero where nothing was asked.
    coarse: Table6DAdaptive<f32>,
    /// The base's slabs in range, so `finish` refuses another table.
    base_res: Vec<SlabResolution>,
}

impl CompanionPass {
    /// The next slab to evaluate; None once all are answered.
    pub fn next(&self) -> Option<SlabRequest<'_>> {
        let (slab_idx, pairs) = self.queue.get(self.done)?;
        let n_omega = self.coarse.n_omega;
        let (ri, oi) = (slab_idx / n_omega, slab_idx % n_omega);
        Some(SlabRequest {
            r: self.coarse.r_at(ri),
            omega: oi as f64 * self.coarse.omega_step,
            vertices: &self.coarse.levels[self.coarse_level[ri] as usize].vertices,
            pairs,
        })
    }

    /// Answers the slab [`next`](Self::next) gave, one value per pair.
    ///
    /// # Errors
    /// If no slab is pending or `values` has the wrong length.
    pub fn submit(&mut self, values: &[f64]) -> Result<()> {
        let (slab_idx, pairs) = self.queue.get(self.done).context("no slab pending")?;
        ensure!(
            values.len() == pairs.len(),
            "{} values for {} vertex pairs",
            values.len(),
            pairs.len()
        );
        let ri = slab_idx / self.coarse.n_omega;
        let level = self.coarse_level[ri];
        let n_v = self.coarse.levels[level as usize].n_vertices;
        let offset = self.coarse.data.len();
        self.coarse.data.resize(offset + n_v * n_v, 0.0);
        let slab = &mut self.coarse.data[offset..];
        for (&[i, j], &v) in pairs.iter().zip(values) {
            slab[i * n_v + j] = v as f32;
            if self.symmetric {
                slab[j * n_v + i] = v as f32;
            }
        }
        self.coarse.slab_offsets[*slab_idx] = offset as u32;
        self.coarse.slab_res[*slab_idx] = SlabResolution::Mesh {
            level,
            interpolate: true,
        };
        self.done += 1;
        self.pairs_done += values.len();
        Ok(())
    }

    /// Vertex pairs answered so far, and in all.
    pub fn progress(&self) -> (usize, usize) {
        (self.pairs_done, self.pairs_total)
    }

    /// The companion on `base`'s layout, `base` being the table the pass
    /// came from.
    ///
    /// # Errors
    /// If a slab is unanswered or `base` is another table.
    pub fn finish(self, base: &Table6DAdaptive<f32>) -> Result<Table6DAdaptive<f32>> {
        ensure!(self.done == self.queue.len(), "companion pass unfinished");
        let n_slabs = self.base_res.len();
        ensure!(
            base.n_omega == self.coarse.n_omega
                && base.levels.len() == self.coarse.levels.len()
                && base.rmin == self.coarse.rmin
                && base.dr == self.coarse.dr
                && base.slab_res.get(..n_slabs) == Some(&self.base_res[..]),
            "companion pass finished on another table"
        );
        Ok(base.expand(
            &self.coarse,
            &self.coarse_level,
            self.max_energy,
            self.symmetric,
        ))
    }
}

impl Table6DAdaptive<f32> {
    /// Tabulate a quantity on this table's layout; see [`CompanionSpec`].
    ///
    /// Each R slice is evaluated on the coarser of its own mesh and
    /// `max_n_div`, then interpolated onto this table's vertices as a lookup
    /// would. A Scalar slab keeps the coarse mesh, as the quantity need not be
    /// as flat as the energy; [`add_scaled`](Self::add_scaled) Boltzmann-averages
    /// it back to one value. Repulsive slabs are never filled: they stay
    /// infinite in any sum. Exchange-symmetric tables get symmetric slabs, and
    /// only one of each mirrored pair is requested.
    ///
    /// # Panics
    /// If `fill` returns other than one value per pair.
    pub fn companion(
        &self,
        spec: CompanionSpec,
        mut fill: impl FnMut(SlabRequest) -> Vec<f64>,
    ) -> Self {
        let mut pass = self.companion_pass(spec);
        while let Some(request) = pass.next() {
            let values = fill(request);
            pass.submit(&values)
                .expect("fill must return one value per pair");
        }
        pass.finish(self).expect("the pass's own table")
    }

    /// [`companion`](Self::companion) a slab at a time.
    pub fn companion_pass(&self, spec: CompanionSpec) -> CompanionPass {
        let n_r = spec.n_r.clamp(1, self.n_r);
        let n_slabs = n_r * self.n_omega;
        let symmetric = self
            .metadata
            .as_ref()
            .is_some_and(|m| m.point_group.needs_symmetric_slabs());
        let max_n_div = u8::try_from(spec.max_n_div).unwrap_or(u8::MAX);
        let coarse_level: Vec<u8> = (0..n_r)
            .map(|ri| self.fine_level(ri).min(max_n_div))
            .collect();
        let needed = self.needed_pairs(&spec, n_slabs, &coarse_level, symmetric);
        let queue: Vec<_> = (needed.into_iter().enumerate())
            .filter(|(_, pairs)| !pairs.is_empty())
            .collect();
        let pairs_total = queue.iter().map(|(_, pairs)| pairs.len()).sum();
        // The coarse table: a Mesh slab wherever anything is needed, else zero.
        let coarse = Self {
            rmin: self.rmin,
            rmax: (n_r as f64).mul_add(self.dr, self.rmin),
            dr: self.dr,
            n_r,
            omega_step: self.omega_step,
            n_omega: self.n_omega,
            levels: self.levels.clone(),
            slab_res: vec![SlabResolution::Scalar(0.0); n_slabs],
            slab_offsets: vec![u32::MAX; n_slabs],
            data: Vec::new(),
            // Its twist, so lookups interpolate as this table's do.
            metadata: self.metadata.clone(),
        };
        CompanionPass {
            max_energy: spec.max_energy,
            symmetric,
            coarse_level,
            queue,
            done: 0,
            pairs_done: 0,
            pairs_total,
            coarse,
            base_res: self.slab_res[..n_slabs].to_vec(),
        }
    }

    /// Per slab, the coarse vertex pairs some pose within `max_energy` reads.
    fn needed_pairs(
        &self,
        spec: &CompanionSpec,
        n_slabs: usize,
        coarse_level: &[u8],
        symmetric: bool,
    ) -> Vec<Vec<[usize; 2]>> {
        let canonical = |i: usize, j: usize| {
            if symmetric {
                [i.min(j), i.max(j)]
            } else {
                [i, j]
            }
        };
        let half_turn = self
            .metadata
            .as_ref()
            .is_some_and(|m| m.point_group.twist() == crate::Twist::HalfTurn);
        let mut marks: Vec<std::collections::BTreeSet<[usize; 2]>> =
            vec![Default::default(); n_slabs];
        let mut faces: std::collections::HashMap<(u8, u8), Vec<crate::Face>> = Default::default();
        for (slab_idx, res) in self.slab_res[..n_slabs].iter().enumerate() {
            let (ri, oi) = (slab_idx / self.n_omega, slab_idx % self.n_omega);
            let coarse = coarse_level[ri];
            let n_c = self.levels[coarse as usize].n_vertices;
            let every = |marks: &mut std::collections::BTreeSet<[usize; 2]>| {
                for i in 0..n_c {
                    for j in 0..n_c {
                        marks.insert(canonical(i, j));
                    }
                }
            };
            match res {
                SlabResolution::Repulsive => {}
                SlabResolution::Scalar(u) => {
                    if f64::from(*u) <= spec.max_energy {
                        every(&mut marks[slab_idx]);
                    }
                }
                SlabResolution::Mesh { level, .. } => {
                    let n_f = self.levels[*level as usize].n_vertices;
                    let offset = self.slab_offsets[slab_idx] as usize;
                    let energies = &self.data[offset..offset + n_f * n_f];
                    let located = faces.entry((*level, coarse)).or_insert_with(|| {
                        let coarse_mesh = &self.levels[coarse as usize];
                        self.levels[*level as usize]
                            .vertices
                            .iter()
                            .map(|v| coarse_mesh.locate(&crate::Vector3::from(*v)).0)
                            .collect()
                    });
                    // A HalfTurn lookup transports ω to each stencil vertex, so
                    // it can read a neighbouring ω bin too.
                    let bins: &[usize] = if half_turn && *level != coarse {
                        &[self.n_omega - 1, 0, 1]
                    } else {
                        &[0]
                    };
                    for (k, &u) in energies.iter().enumerate() {
                        if f64::from(u) > spec.max_energy {
                            continue;
                        }
                        let (vi, vj) = (k / n_f, k % n_f);
                        for &shift in bins {
                            let target = ri * self.n_omega + (oi + shift) % self.n_omega;
                            if *level == coarse {
                                marks[target].insert(canonical(vi, vj));
                            } else {
                                for &a in &located[vi] {
                                    for &b in &located[vj] {
                                        marks[target].insert(canonical(a, b));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        marks.into_iter().map(|m| m.into_iter().collect()).collect()
    }

    /// `coarse` on this table's layout: each fine vertex pair reads `coarse`
    /// as a lookup would, and a Scalar slab keeps the coarse mesh.
    fn expand(&self, coarse: &Self, coarse_level: &[u8], max_energy: f64, symmetric: bool) -> Self {
        use crate::lookup::Lookup6D;
        let n_slabs = coarse.n_r * self.n_omega;
        let mut slab_res = Vec::with_capacity(n_slabs);
        let mut slab_offsets = vec![u32::MAX; n_slabs];
        let mut data: Vec<f32> = Vec::new();
        for (slab_idx, res) in self.slab_res[..n_slabs].iter().enumerate() {
            let (ri, oi) = (slab_idx / self.n_omega, slab_idx % self.n_omega);
            let level = match res {
                SlabResolution::Repulsive => {
                    slab_res.push(SlabResolution::Repulsive);
                    continue;
                }
                SlabResolution::Scalar(_) => coarse_level[ri],
                SlabResolution::Mesh { level, .. } => *level,
            };
            let mesh = &self.levels[level as usize];
            let n = mesh.n_vertices;
            let offset = data.len();
            if level == coarse_level[ri] {
                match coarse.slab_res[slab_idx] {
                    SlabResolution::Mesh { .. } => {
                        let from = coarse.slab_offsets[slab_idx] as usize;
                        data.extend_from_slice(&coarse.data[from..from + n * n]);
                    }
                    _ => data.resize(offset + n * n, 0.0),
                }
            } else {
                let from = self.slab_offsets[slab_idx] as usize;
                let energies = &self.data[from..from + n * n];
                let (r, omega) = (self.r_at(ri), oi as f64 * self.omega_step);
                let dirs: Vec<crate::Vector3> = mesh
                    .vertices
                    .iter()
                    .map(|v| crate::Vector3::from(*v))
                    .collect();
                data.extend(energies.iter().enumerate().map(|(k, &u)| {
                    if f64::from(u) > max_energy {
                        return 0.0;
                    }
                    let value = coarse.interpolate(r, omega, &dirs[k / n], &dirs[k % n], None);
                    value.energy as f32
                }));
                if symmetric {
                    let slab = &mut data[offset..];
                    for i in 0..n {
                        for j in i + 1..n {
                            let mean = 0.5 * (slab[i * n + j] + slab[j * n + i]);
                            slab[i * n + j] = mean;
                            slab[j * n + i] = mean;
                        }
                    }
                }
            }
            slab_offsets[slab_idx] = offset as u32;
            slab_res.push(SlabResolution::Mesh {
                level,
                interpolate: false,
            });
        }
        Self {
            rmin: self.rmin,
            rmax: coarse.rmax,
            dr: self.dr,
            n_r: coarse.n_r,
            omega_step: self.omega_step,
            n_omega: self.n_omega,
            levels: self.levels.clone(),
            slab_res,
            slab_offsets,
            data,
            metadata: None,
        }
    }

    fn r_at(&self, ri: usize) -> f64 {
        (ri as f64).mul_add(self.dr, self.rmin)
    }

    /// Mesh level of R slice `ri`. A slice of Scalar slabs stores none: the
    /// finest at this or an earlier R bounds it, as levels only coarsen
    /// outwards.
    fn fine_level(&self, ri: usize) -> u8 {
        (0..=ri)
            .rev()
            .flat_map(|i| &self.slab_res[i * self.n_omega..(i + 1) * self.n_omega])
            .find_map(|res| match res {
                SlabResolution::Mesh { level, .. } => Some(*level),
                _ => None,
            })
            .unwrap_or(self.levels.len().saturating_sub(1) as u8)
    }

    /// This table's energy U plus `scale` times `companion`, per pose. The
    /// result keeps this table's resolution, tail metadata and every value
    /// beyond the companion's range.
    ///
    /// A Scalar slab stays one value, the Boltzmann average at inverse
    /// temperature `beta`: U − ln⟨e^{−β·scale·c}⟩/β over its mesh, since a
    /// plain mean of c would understate any attraction.
    ///
    /// # Errors
    /// If `companion` was not made by [`companion`](Self::companion) on a table
    /// with this layout.
    pub fn add_scaled(&self, companion: &Self, scale: f32, beta: f64) -> Result<Self> {
        self.check_companion(companion)?;
        let mut merged = self.clone();
        for (slab_idx, (res, other)) in merged
            .slab_res
            .iter_mut()
            .zip(&companion.slab_res)
            .enumerate()
        {
            let SlabResolution::Mesh { level, .. } = other else {
                continue; // Repulsive: checked equal, stays infinite
            };
            let mesh = &self.levels[*level as usize];
            let n = mesh.n_vertices * mesh.n_vertices;
            let from = companion.slab_offsets[slab_idx] as usize;
            let c = &companion.data[from..from + n];
            match res {
                SlabResolution::Scalar(u) => {
                    let shift = boltzmann_shift(c, &mesh.weights, f64::from(scale), beta);
                    *u = (f64::from(*u) + shift) as f32;
                }
                _ => {
                    let to = self.slab_offsets[slab_idx] as usize;
                    for (u, c) in merged.data[to..to + n].iter_mut().zip(c) {
                        *u += scale * c;
                    }
                }
            }
        }
        Ok(merged)
    }

    /// Whether `companion` was made by [`companion`](Self::companion) on a
    /// table with this layout.
    ///
    /// # Errors
    /// If it was not.
    pub fn check_companion(&self, companion: &Self) -> Result<()> {
        // A companion slab is a Mesh wherever this one is Mesh (same level) or
        // Scalar, and Repulsive where this one is.
        let compatible = |(own, other): (&SlabResolution, &SlabResolution)| match (own, other) {
            (SlabResolution::Mesh { level: a, .. }, SlabResolution::Mesh { level: b, .. }) => {
                a == b
            }
            (SlabResolution::Scalar(_), SlabResolution::Mesh { .. })
            | (SlabResolution::Repulsive, SlabResolution::Repulsive) => true,
            _ => false,
        };
        ensure!(
            companion.rmin == self.rmin
                && companion.dr == self.dr
                && companion.n_omega == self.n_omega
                && companion.n_r <= self.n_r
                && companion.levels.len() == self.levels.len()
                && companion
                    .levels
                    .iter()
                    .zip(&self.levels)
                    .all(|(a, b)| a.n_div == b.n_div && a.n_vertices == b.n_vertices)
                && self
                    .slab_res
                    .iter()
                    .zip(&companion.slab_res)
                    .all(compatible),
            "companion table does not share this table's layout"
        );
        Ok(())
    }
}

/// −ln⟨e^{−β·s·c}⟩/β over vertex pairs weighted by both vertices' solid
/// angles.
fn boltzmann_shift(c: &[f32], weights: &[f64], scale: f64, beta: f64) -> f64 {
    if scale == 0.0 {
        return 0.0;
    }
    let norm = weights.iter().sum::<f64>().powi(2);
    let pair_weights: Vec<f64> = (weights.iter())
        .flat_map(|wi| weights.iter().map(move |wj| wi * wj / norm))
        .collect();
    let parts: Vec<_> = (c.iter())
        .map(|&ck| crate::boltzmann::Interpolated::exact(scale * f64::from(ck)))
        .collect();
    crate::boltzmann::combine(&pair_weights, &parts, beta).energy
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adaptive::AdaptiveBuilder;
    use crate::{PointGroup, TableMetadata, Vector3};

    /// Four R-bins of four ω-slabs at most level 2. `energy(ri, a, b)` gives
    /// each vertex pair's energy, `None` a wall; a flatter field coarsens.
    fn table(
        threshold: f64,
        energy: impl Fn(usize, &[f64; 3], &[f64; 3]) -> Option<f64>,
    ) -> Table6DAdaptive<f32> {
        let mut builder = AdaptiveBuilder::new(
            5.0,
            9.0,
            1.0,
            std::f64::consts::TAU / 4.0,
            2,
            threshold,
            1.0,
        );
        for ri in 0..builder.n_r() {
            let n_v = builder.current_n_vertices();
            let verts = builder.vertex_directions(builder.current_level()).to_vec();
            for oi in 0..builder.n_omega() {
                let mut data = vec![0.0; n_v * n_v];
                for vi in 0..n_v {
                    for vj in 0..n_v {
                        data[vi * n_v + vj] = energy(ri, &verts[vi], &verts[vj]).unwrap_or(1e6);
                    }
                }
                builder.set_slab(ri, oi, &data);
            }
            builder.finish_r_slice(ri);
        }
        builder.build()
    }

    /// Repulsive, anisotropic (Mesh), isotropic (Scalar), anisotropic.
    fn mixed() -> Table6DAdaptive<f32> {
        table(1e-9, |ri, a, b| {
            [None, Some(1.0), Some(0.0), Some(1.0)][ri].map(|s| 0.5 + s * (a[0] + 2.0 * b[1]))
        })
    }

    fn all(n_r: usize, max_n_div: usize) -> CompanionSpec {
        CompanionSpec {
            n_r,
            max_n_div,
            max_energy: f64::INFINITY,
        }
    }

    fn ones(table: &Table6DAdaptive<f32>, n_r: usize) -> Table6DAdaptive<f32> {
        table.companion(all(n_r, 2), |req| vec![1.0; req.pairs.len()])
    }

    fn lookup(table: &Table6DAdaptive<f32>, r: f64) -> f64 {
        let (a, b) = (
            Vector3::new(0.3, -0.5, 0.8).normalize(),
            Vector3::new(-0.6, 0.2, 0.7).normalize(),
        );
        table.lookup(r, 1.0, &a, &b)
    }

    /// The companion's value at every vertex pair of slab `idx`.
    fn slab(c: &Table6DAdaptive<f32>, idx: usize) -> (&[f32], &crate::adaptive::MeshLevel) {
        let SlabResolution::Mesh { level, .. } = c.slab_res[idx] else {
            panic!("slab {idx} is not a mesh");
        };
        let mesh = &c.levels[level as usize];
        let offset = c.slab_offsets[idx] as usize;
        (&c.data[offset..offset + mesh.n_vertices.pow(2)], mesh)
    }

    fn smooth(a: &[f64; 3], b: &[f64; 3]) -> f64 {
        2.0 + a[0] - 0.5 * b[2]
    }

    #[test]
    fn fixture_has_every_slab_kind() {
        let t = mixed();
        assert!(matches!(t.slab_res[0], SlabResolution::Repulsive));
        assert!(matches!(t.slab_res[4], SlabResolution::Mesh { .. }));
        assert!(matches!(t.slab_res[8], SlabResolution::Scalar(_)));
    }

    // Mesh and Scalar slabs within range gain s·c, Repulsive stays infinite,
    // and bins beyond the companion and the metadata are untouched.
    #[test]
    fn add_scaled_shifts_only_finite_slabs_in_range() {
        let mut base = mixed();
        base.metadata = Some(Default::default());
        let merged = base.add_scaled(&ones(&base, 3), -2.0, 1.0).unwrap();
        assert_eq!(lookup(&merged, 5.0), f64::INFINITY);
        for r in [6.0, 7.0] {
            assert!(
                (lookup(&merged, r) - (lookup(&base, r) - 2.0)).abs() < 1e-5,
                "r = {r}"
            );
        }
        assert_eq!(lookup(&merged, 8.0), lookup(&base, 8.0));
        assert!(merged.metadata.is_some());
    }

    /// Weak coupling: the Boltzmann shift tends to s·⟨c⟩ over the sphere,
    /// here ⟨z²⟩ = 1/3. Icosphere vertices crowd unevenly, so an unweighted
    /// mean misses it by ~3e-4, the weighted one by ~4e-5.
    #[test]
    fn scalar_shift_is_solid_angle_weighted() {
        let level = &mixed().levels[2];
        let n = level.vertices.len();
        let c: Vec<f32> = (0..n * n)
            .map(|k| level.vertices[k / n][2].powi(2) as f32)
            .collect();
        let shift = boltzmann_shift(&c, &level.weights, 1e-6, 1.0) / 1e-6;
        assert!((shift - 1.0 / 3.0).abs() < 1e-4, "{shift}");
    }

    /// Strong coupling: an attraction on a few poses dominates the average,
    /// so the shift lies far below s·⟨c⟩ and approaches s·max(c) + ln(fraction)/β.
    #[test]
    fn scalar_shift_is_a_boltzmann_average_not_a_mean() {
        let weights = [1.0, 1.0];
        let c = [10.0, 0.0, 0.0, 0.0]; // one pose of four
        let shift = boltzmann_shift(&c, &weights, -1.0, 1.0);
        let expected = -((f64::exp(10.0) + 3.0) / 4.0).ln();
        assert!((shift - expected).abs() < 1e-9, "{shift} vs mean {}", -2.5);
    }

    // At its own level each Mesh slab holds the fill at its own vertices.
    #[test]
    fn companion_fills_each_slab_at_its_own_level() {
        // Steep enough to stay a mesh, flat enough to coarsen outwards.
        let base = table(20.0, |_, a, b| Some(0.5 + a[0] + 2.0 * b[1]));
        let c = base.companion(all(base.n_r, 2), |req| {
            let v = req.vertices;
            req.pairs
                .iter()
                .map(|&[i, j]| smooth(&v[i], &v[j]))
                .collect()
        });
        let mut levels = std::collections::BTreeSet::new();
        for idx in 0..c.slab_res.len() {
            let (values, mesh) = slab(&c, idx);
            levels.insert(mesh.n_div);
            let n = mesh.n_vertices;
            for (k, &v) in values.iter().enumerate() {
                let exact = smooth(&mesh.vertices[k / n], &mesh.vertices[k % n]);
                assert!((f64::from(v) - exact).abs() < 1e-6);
            }
        }
        assert!(levels.len() > 1, "fixture must coarsen: {levels:?}");
    }

    // A coarser evaluation is interpolated onto the slab's own vertices, with
    // far fewer evaluations.
    #[test]
    fn coarse_companion_interpolates_onto_fine_vertices() {
        let base = table(1e-9, |_, a, b| Some(smooth(a, b)));
        let mut calls = 0;
        let c = base.companion(all(1, 1), |req| {
            calls += req.pairs.len();
            let v = req.vertices;
            req.pairs
                .iter()
                .map(|&[i, j]| smooth(&v[i], &v[j]))
                .collect()
        });
        assert_eq!(calls, 4 * 42 * 42, "one evaluation per level-1 vertex pair");
        let (values, mesh) = slab(&c, 0);
        assert_eq!(mesh.n_div, 2);
        let n = mesh.n_vertices;
        let worst = values
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                (f64::from(v) - smooth(&mesh.vertices[k / n], &mesh.vertices[k % n])).abs()
            })
            .fold(0.0, f64::max);
        // Flat facets cut inside the sphere; a level-1 chord sags ~4% of the radius.
        assert!(worst < 0.1, "worst interpolation error {worst}");
    }

    // Poses above `max_energy` read zero and are never evaluated; the rest
    // are exact at their own level.
    #[test]
    fn high_energy_poses_are_skipped() {
        let energy = |a: &[f64; 3], _: &[f64; 3]| 10.0 * a[2];
        let base = table(1e-9, |_, a, b| Some(energy(a, b)));
        let spec = CompanionSpec {
            max_energy: 0.0,
            ..all(1, 2)
        };
        let mut calls = 0;
        let c = base.companion(spec, |req| {
            calls += req.pairs.len();
            vec![1.0; req.pairs.len()]
        });
        let (values, mesh) = slab(&c, 0);
        let n = mesh.n_vertices;
        let mut kept = 0;
        for (k, &v) in values.iter().enumerate() {
            let low = energy(&mesh.vertices[k / n], &mesh.vertices[k % n]) <= 0.0;
            kept += usize::from(low);
            assert_eq!(v, if low { 1.0 } else { 0.0 }, "pair {k}");
        }
        assert_eq!(calls, 4 * kept);
        assert!(kept < n * n * 3 / 4);
    }

    // An exchange table's companion is symmetric and requests each mirrored
    // pair once.
    #[test]
    fn exchange_companion_is_symmetric() {
        let mut base = table(1e-9, |_, a, b| Some(smooth(a, b) + smooth(b, a)));
        base.metadata = Some(TableMetadata {
            point_group: PointGroup::ExchangeHalfTurn,
            ..Default::default()
        });
        let mut requested = std::collections::HashSet::new();
        let c = base.companion(all(1, 1), |req| {
            let v = req.vertices;
            for &[i, j] in req.pairs {
                assert!(i <= j && requested.insert((req.omega.to_bits(), i, j)));
            }
            req.pairs
                .iter()
                .map(|&[i, j]| smooth(&v[i], &v[j]))
                .collect()
        });
        for idx in 0..4 {
            let (values, mesh) = slab(&c, idx);
            assert!(crate::flat::slab_is_symmetric(values, mesh.n_vertices));
        }
    }

    // Progress counts requested slabs and ends at the total.
    #[test]
    fn progress_reaches_total() {
        let base = mixed();
        let mut pass = base.companion_pass(all(base.n_r, 2));
        let (mut slabs, mut pairs) = (0, 0);
        while let Some(n) = pass.next().map(|req| req.pairs.len()) {
            pass.submit(&vec![0.0; n]).unwrap();
            (slabs, pairs) = (slabs + 1, pairs + n);
            assert_eq!(pass.progress().0, pairs);
        }
        assert_eq!(pass.progress(), (pairs, pairs));
        assert_eq!(slabs, 12, "three non-repulsive R-bins of four slabs");
    }

    // A companion of another layout is refused.
    #[test]
    fn add_scaled_rejects_foreign_layout() {
        let base = mixed();
        // A Repulsive slab where the base has a Scalar one.
        let other = table(1e-9, |ri, a, b| {
            [None, Some(1.0), None, Some(1.0)][ri].map(|s| 0.5 + s * (a[0] + 2.0 * b[1]))
        });
        assert!(base.add_scaled(&ones(&other, 3), 1.0, 1.0).is_err());
    }

    // A pass yields a table only once every slab is answered, and only on
    // the table it came from.
    #[test]
    fn pass_finishes_only_complete_and_on_its_own_table() {
        let base = mixed();
        let unanswered = base.companion_pass(all(base.n_r, 2));
        assert!(unanswered.finish(&base).is_err());

        let mut pass = base.companion_pass(all(base.n_r, 2));
        while let Some(n) = pass.next().map(|req| req.pairs.len()) {
            assert!(
                pass.submit(&vec![1.0; n + 1]).is_err(),
                "one value per pair"
            );
            pass.submit(&vec![1.0; n]).unwrap();
        }
        assert!(pass.submit(&[]).is_err(), "nothing pending");
        let other = table(1e-9, |ri, a, b| {
            [None, Some(1.0), None, Some(1.0)][ri].map(|s| 0.5 + s * (a[0] + 2.0 * b[1]))
        });
        let mut on_other = base.companion_pass(all(base.n_r, 2));
        while let Some(n) = on_other.next().map(|req| req.pairs.len()) {
            on_other.submit(&vec![1.0; n]).unwrap();
        }
        assert!(on_other.finish(&other).is_err());
        assert!(pass.finish(&base).is_ok());
    }
}
