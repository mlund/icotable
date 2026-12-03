//! Scheme-independent lookup traits for tabulated interaction tables.
//!
//! A caller queries an energy table through these traits without knowing how it
//! is stored or which icosphere subdivision it uses. This keeps the subdivision
//! and interpolation scheme an implementation detail, so a table backed by a
//! different scheme can be substituted behind the same interface.

use crate::boltzmann::combine;
pub use crate::boltzmann::Interpolated;
use crate::{TableMetadata, Twist, UnitQuaternion, Vector3};

/// Properties shared by every tabulated interaction table, independent of
/// dimensionality and subdivision scheme.
pub trait TabulatedInteraction {
    /// The inclusive radial range `[rmin, rmax]` the table covers.
    fn r_range(&self) -> (f64, f64);

    /// Metadata (charges, dipole moments, tail corrections, …) if the table
    /// carries any. Defaults to `None` for tables that store none.
    fn metadata(&self) -> Option<&TableMetadata> {
        None
    }

    /// Long-range tail-correction energy at separation `r`, derived from the
    /// table's metadata (zero when there is none).
    fn tail_energy(&self, r: f64) -> f64 {
        self.metadata().map_or(0.0, |meta| meta.tail_energy(r))
    }
}

/// Lookup over a 6D molecule–molecule table: separation, dihedral, and the two
/// molecules' body-frame orientations.
pub trait Lookup6D: TabulatedInteraction {
    /// The convention mapping this table's (r, ω, dir_a, dir_b) to poses,
    /// from its point group. Ask the table, not a free function, wherever a
    /// pose meets its coordinates: placing a table entry, or reading one.
    fn twist(&self) -> Twist {
        self.metadata().map_or(Twist::Legacy, |m| m.point_group.twist())
    }

    /// Interpolated free and mean energy at separation `r`, dihedral angle
    /// `omega`, and body-frame directions `dir_a`, `dir_b`.
    ///
    /// `beta = Some(β)` applies Boltzmann weighting across the interpolation
    /// stencil; `None` is plain linear interpolation, where the two energies are
    /// equal. Boltzmann weighting reduces to linear interpolation as β→0.
    fn interpolate(
        &self,
        r: f64,
        omega: f64,
        dir_a: &Vector3,
        dir_b: &Vector3,
        beta: Option<f64>,
    ) -> Interpolated;

    /// On a HalfTurn table, [`Self::interpolate`] from B's orientation
    /// relative to A, `q` = Q_a⁻¹Q_b, rather than ω: it reads no frame at
    /// (a, b), so `pair_energy` passes it straight through. The default
    /// converts to ω.
    #[doc(hidden)]
    fn interpolate_relative(
        &self,
        r: f64,
        q: &UnitQuaternion,
        dir_a: &Vector3,
        dir_b: &Vector3,
        beta: Option<f64>,
    ) -> Interpolated {
        let omega = crate::orient::half_turn_omega(q, dir_a, dir_b);
        self.interpolate(r, omega, dir_a, dir_b, beta)
    }

    /// The free energy of [`Self::interpolate`].
    fn lookup(
        &self,
        r: f64,
        omega: f64,
        dir_a: &Vector3,
        dir_b: &Vector3,
        beta: Option<f64>,
    ) -> f64 {
        self.interpolate(r, omega, dir_a, dir_b, beta).energy
    }

    /// Energy of a rigid pair, Boltzmann-interpolated at `beta`, from B's
    /// lab-frame offset `separation` (b − a) and both lab orientations.
    ///
    /// Below `rmin` it is +∞, so bodies can't pass through each other, and
    /// beyond `rmax` the tail correction.
    ///
    /// For [`PointGroup::Exchange`] tables E(A,B) = E(B,A), but the two lookup
    /// orders read different dihedral bins and faces, and near walls can differ
    /// by thousands of kT. Both are combined as two equally likely stencils: the
    /// result is the same whichever body comes first, as detailed balance needs,
    /// and keeps each order's orientational average of exp(−βu), which the
    /// table's PMF is. Averaging energies would underweight every pose where
    /// they disagree.
    ///
    /// [`PointGroup::ExchangeHalfTurn`] tables need neither: exchange only
    /// swaps their directions, so one lookup in a canonical body order gives
    /// the same energy, bit for bit, whichever body comes first.
    ///
    /// # Panics
    /// If `separation` isn't finite, or `beta` isn't finite and positive.
    fn pair_energy(
        &self,
        separation: &Vector3,
        q_a: &UnitQuaternion,
        q_b: &UnitQuaternion,
        beta: f64,
    ) -> PairEnergy {
        if let Some(outside) = outside_table(self, separation, beta) {
            return outside;
        }
        let twist = self.twist();
        let exchange = self.metadata().is_some_and(|m| m.point_group.is_exchange());
        let ordered = |sep: &Vector3, q_a, q_b| {
            let (r, omega, dir_a, dir_b) = twist.inverse_orient(sep, q_a, q_b);
            self.interpolate(r, omega, &dir_a, &dir_b, Some(beta))
        };
        if !exchange {
            return PairEnergy::single(ordered(separation, q_a, q_b));
        }
        if twist == Twist::HalfTurn {
            // Exchange only swaps the directions, and the slab is symmetric:
            // one lookup in a canonical body order, the same bits either way.
            let (r, q, dir_a, dir_b) = crate::orient::canonical_half_turn(separation, q_a, q_b);
            return PairEnergy::single(self.interpolate_relative(
                r,
                &q,
                &dir_a,
                &dir_b,
                Some(beta),
            ));
        }
        let forward = ordered(separation, q_a, q_b);
        let reverse = ordered(&-separation, q_b, q_a);
        let both = combine(&[0.5, 0.5], &[forward, reverse], beta);
        PairEnergy {
            energy: both.energy,
            mean_energy: both.mean_energy,
            order_mismatch: order_mismatch(forward.energy, reverse.energy, beta),
        }
    }
}

/// Result of [`Lookup6D::pair_energy`] and [`Lookup3D::pair_energy`], in the
/// table's energy unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairEnergy {
    /// Free energy w. Use for MC acceptance, not for ⟨U⟩.
    pub energy: f64,
    /// ⟨u⟩ = ∂(βw)/∂β. Sum this to report ⟨U⟩.
    pub mean_energy: f64,
    /// |exp(−βu₁) − exp(−βu₂)| between the two lookup orders of an exchange
    /// table: how much they disagree at this pose. Zero for one lookup. Orders
    /// that agree can still both be wrong, so this bounds no error.
    pub order_mismatch: f64,
}

impl PairEnergy {
    const fn single(e: Interpolated) -> Self {
        Self {
            energy: e.energy,
            mean_energy: e.mean_energy,
            order_mismatch: 0.0,
        }
    }
}

/// Lookup over a 3D molecule–atom table: separation and one body-frame direction.
pub trait Lookup3D: TabulatedInteraction {
    /// Interpolated free and mean energy at separation `r` and body-frame
    /// direction `dir`. `beta` behaves as in [`Lookup6D::interpolate`].
    fn interpolate(&self, r: f64, dir: &Vector3, beta: Option<f64>) -> Interpolated;

    /// The free energy of [`Self::interpolate`].
    fn lookup(&self, r: f64, dir: &Vector3, beta: Option<f64>) -> f64 {
        self.interpolate(r, dir, beta).energy
    }

    /// Energy of a rigid molecule and an atom at lab-frame offset `separation`
    /// (atom − molecule), with the molecule's lab orientation `q`, Boltzmann-
    /// interpolated at `beta`. Range rules as in [`Lookup6D::pair_energy`].
    ///
    /// # Panics
    /// If `separation` isn't finite, or `beta` isn't finite and positive.
    fn pair_energy(&self, separation: &Vector3, q: &UnitQuaternion, beta: f64) -> PairEnergy {
        if let Some(outside) = outside_table(self, separation, beta) {
            return outside;
        }
        let r = separation.norm();
        let dir = q.inverse_transform_vector(separation) / r;
        PairEnergy::single(self.interpolate(r, &dir, Some(beta)))
    }
}

/// The pair energy where no lookup is needed: +∞ below the table, so bodies
/// can't pass through each other, and the tail beyond it.
fn outside_table<T: TabulatedInteraction + ?Sized>(
    table: &T,
    separation: &Vector3,
    beta: f64,
) -> Option<PairEnergy> {
    assert!(
        beta.is_finite() && beta > 0.0,
        "beta must be finite and positive, got {beta}"
    );
    let r = separation.norm();
    // NaN would pass both range checks and read the contact bin.
    assert!(r.is_finite(), "pair separation must be finite, got {r}");
    let (rmin, rmax) = table.r_range();
    let exact = |u| Some(PairEnergy::single(Interpolated::exact(u)));
    if r < rmin {
        exact(f64::INFINITY)
    } else if r > rmax {
        exact(table.tail_energy(r))
    } else {
        None
    }
}

/// See [`PairEnergy::order_mismatch`].
fn order_mismatch(forward: f64, reverse: f64, beta: f64) -> f64 {
    let low = forward.min(reverse);
    if low == f64::INFINITY {
        return 0.0;
    }
    // Relative to the lower energy, so deep wells don't overflow.
    let gap = ((-beta * (forward - low)).exp() - (-beta * (reverse - low)).exp()).abs();
    // Equal deep wells would give ∞ × 0.
    if gap == 0.0 {
        0.0
    } else {
        (-beta * low).exp() * gap
    }
}

#[cfg(test)]
mod tests {
    use super::{Lookup3D, Lookup6D};
    use crate::{Table3DAdaptive, Table3DFlat, Table6DAdaptive, Table6DFlat};

    use super::{Interpolated, PairEnergy};
    use crate::{
        AdaptiveBuilder, PointGroup, TableMetadata, TailCorrectionTerm, Twist, UnitQuaternion,
        Vector3,
    };
    use approx::assert_relative_eq;
    use rand::{Rng, SeedableRng};

    /// Energies are in kT at the temperature the test tables were scanned at.
    const SCAN_BETA: f64 = 1.0;
    /// Lookups may run at any temperature; β = 1 alone would hide a stray factor of β.
    const BETAS: [f64; 3] = [0.4, 1.0, 2.5];
    const RMIN: f64 = 5.0;
    const RMAX: f64 = 8.0;

    /// Exchange symmetric; steep in the directions and in the dihedral, so the
    /// two lookup orders disagree by many kT on a coarse table.
    fn exact(separation: &Vector3, q_a: &UnitQuaternion, q_b: &UnitQuaternion) -> f64 {
        let g = |v: &Vector3| v.x + 2.0 * v.y + 3.0 * v.z;
        let d = separation.normalize();
        let twist = (q_a * Vector3::x()).dot(&(q_b * Vector3::x()));
        2.0 * (g(&(q_a.inverse() * d)) + g(&(q_b.inverse() * -d))) + 12.0 * twist
    }

    /// Each entry is the energy of the poses `orient` builds for it, as a scan
    /// fills a table, so both lookup orders describe one configuration.
    fn table(point_group: PointGroup) -> crate::Table6DAdaptive<f32> {
        table_at(point_group, 2)
    }

    /// As [`table`], interpolated on a geodesic mesh of `n_div`.
    fn table_at(point_group: PointGroup, n_div: usize) -> crate::Table6DAdaptive<f32> {
        let omega_step = std::f64::consts::TAU / 64.0;
        let mut builder = AdaptiveBuilder::new(RMIN, RMAX, 1.0, omega_step, n_div, 1e-9, SCAN_BETA);
        let twist = point_group.twist();
        for ri in 0..builder.n_r() {
            let r = builder.r_value(ri);
            let verts: Vec<Vector3> = builder
                .vertex_directions(builder.current_level())
                .iter()
                .map(|&v| Vector3::from(v))
                .collect();
            for oi in 0..builder.n_omega() {
                let omega = builder.omega_value(oi);
                let n = verts.len();
                let mut data = vec![0.0; n * n];
                // A HalfTurn slab is one triangle, mirrored, as a homodimer
                // scan generates it.
                let half = point_group.needs_symmetric_slabs();
                for i in 0..n {
                    for j in if half { i..n } else { 0..n } {
                        let (q_a, q_b, sep) = twist.orient(r, omega, &verts[i], &verts[j]);
                        data[i * n + j] = exact(&sep, &q_a, &q_b);
                        if half {
                            data[j * n + i] = data[i * n + j];
                        }
                    }
                }
                builder.set_slab(ri, oi, &data);
            }
            builder.finish_r_slice(ri);
        }
        let mut table = builder.build();
        table.metadata = Some(TableMetadata {
            tail_terms: vec![TailCorrectionTerm {
                coefficient: -10.0,
                kappa: 0.0,
                power: 1,
            }],
            electric_prefactor: Some(1.0),
            point_group,
            ..Default::default()
        });
        table
    }

    fn random_pose(rng: &mut impl Rng, r: f64) -> (Vector3, UnitQuaternion, UnitQuaternion) {
        let mut quat = || {
            let (u1, u2, u3): (f64, f64, f64) = (rng.gen(), rng.gen(), rng.gen());
            let tau = std::f64::consts::TAU;
            let (a, b) = ((1.0 - u1).sqrt(), u1.sqrt());
            UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
                a * (tau * u2).sin(),
                a * (tau * u2).cos(),
                b * (tau * u3).sin(),
                b * (tau * u3).cos(),
            ))
        };
        let (q_a, q_b, q_dir) = (quat(), quat(), quat());
        (q_dir * Vector3::z() * r, q_a, q_b)
    }

    #[test]
    fn point_group_twist_and_exchange() {
        assert_eq!(PointGroup::Asymmetric.twist(), Twist::Legacy);
        assert_eq!(PointGroup::Exchange.twist(), Twist::Legacy);
        assert_eq!(PointGroup::ExchangeHalfTurn.twist(), Twist::HalfTurn);
        assert!(!PointGroup::Asymmetric.is_exchange());
        assert!(PointGroup::Exchange.is_exchange());
        assert!(PointGroup::ExchangeHalfTurn.is_exchange());
    }

    /// Invariant I3/I6: on a HalfTurn table, swapping the bodies gives the
    /// identical energy from one lookup, with nothing to disagree.
    #[test]
    fn half_turn_pair_energy_is_swap_exact() {
        let t = table(PointGroup::ExchangeHalfTurn);
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        for _ in 0..2000 {
            let r = rng.gen_range(RMIN..RMAX);
            let (sep, q_a, q_b) = random_pose(&mut rng, r);
            let e = t.pair_energy(&sep, &q_a, &q_b, SCAN_BETA);
            let swapped = t.pair_energy(&-sep, &q_b, &q_a, SCAN_BETA);
            assert_eq!(e, swapped);
            assert_eq!(e.order_mismatch, 0.0);
        }
    }

    /// Fixed lab orientations, body A's direction to B on a ring of `k`
    /// azimuths at angle `theta` about `centre`: the poses of every path into
    /// `centre` at that distance.
    fn ring_poses(
        centre: Vector3,
        theta: f64,
        k: usize,
    ) -> Vec<(Vector3, UnitQuaternion, UnitQuaternion)> {
        let poses = [
            (UnitQuaternion::from_euler_angles(0.3, -1.1, 2.0), UnitQuaternion::from_euler_angles(-0.7, 0.4, 1.3)),
            (UnitQuaternion::from_euler_angles(2.2, 0.9, -0.4), UnitQuaternion::from_euler_angles(0.1, -2.5, 0.8)),
            (UnitQuaternion::identity(), UnitQuaternion::from_euler_angles(1.7, 0.2, -2.9)),
        ];
        poses
            .iter()
            .flat_map(|&(q_a, q_b)| {
                crate::orient::ring_dirs(centre, theta, k)
                    .into_iter()
                    .map(move |a| (q_a.transform_vector(&a) * 6.0, q_a, q_b))
            })
            .collect()
    }

    /// Invariant: a HalfTurn lookup is continuous through the frame pole −p,
    /// where ω's frame jumps: every path in reaches one value, at every mesh
    /// level, and that value nears the exact energy as the mesh refines.
    /// (Without transport the paths disagree by ~15 kT at any level.)
    #[test]
    fn half_turn_is_continuous_through_the_frame_pole() {
        let p = -Vector3::from(crate::orient::FRAME_AXIS);
        let mut errors = Vec::new();
        for n_div in [1, 3] {
            let t = table_at(PointGroup::ExchangeHalfTurn, n_div);
            let mut worst_error = 0.0f64;
            for theta in [1e-9, 1e-6] {
                let rings = ring_poses(p, theta, 24);
                for ring in rings.chunks(24) {
                    let e: Vec<f64> = ring
                        .iter()
                        .map(|(s, q_a, q_b)| t.pair_energy(s, q_a, q_b, SCAN_BETA).energy)
                        .collect();
                    let (lo, hi) = e
                        .iter()
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
                            (lo.min(x), hi.max(x))
                        });
                    // The ring spans 2θ, over which the energy may vary by its slope.
                    assert!(
                        hi - lo < 1e3 * theta + 1e-7,
                        "n_div {n_div}, θ {theta}: {lo}..{hi}"
                    );
                    let (s, q_a, q_b) = &ring[0];
                    worst_error = worst_error.max((e[0] - exact(s, q_a, q_b)).abs());
                }
            }
            errors.push(worst_error);
        }
        assert!(
            errors[1] < errors[0],
            "error at −p doesn't fall with refinement: {errors:?}"
        );
    }

    /// Directions needn't be unit length, on either twist.
    #[test]
    fn lookup_ignores_direction_length() {
        for pg in [PointGroup::Exchange, PointGroup::ExchangeHalfTurn] {
            let t = table(pg);
            let a = Vector3::new(0.3, -0.5, 0.8).normalize();
            let b = Vector3::new(-0.6, 0.2, 0.4).normalize();
            let e1 = t.interpolate(6.0, 1.3, &a, &b, Some(SCAN_BETA)).energy;
            let e2 = t
                .interpolate(6.0, 1.3, &(a * 2.0), &(b * 0.5), Some(SCAN_BETA))
                .energy;
            assert_relative_eq!(e1, e2, epsilon = 1e-9);
        }
    }

    /// Invariant: a HalfTurn lookup is continuous in ω, across every bin edge
    /// and the 2π seam: turning B about the separation in 1e-4 rad steps never
    /// jumps, where a nearest-bin read would by up to the bins' difference.
    #[test]
    fn half_turn_is_continuous_in_omega() {
        let t = table(PointGroup::ExchangeHalfTurn);
        let (sep, q_a, q_b) = random_pose(&mut rand::rngs::StdRng::seed_from_u64(4), 6.0);
        let axis = nalgebra::Unit::new_normalize(sep);
        let n = (std::f64::consts::TAU / 1e-4) as usize;
        let energy = |k: usize| {
            let turn = UnitQuaternion::from_axis_angle(&axis, k as f64 * 1e-4);
            t.pair_energy(&sep, &q_a, &(turn * q_b), SCAN_BETA).energy
        };
        let mut previous = energy(0);
        for k in 1..=n {
            let e = energy(k);
            assert!(
                (e - previous).abs() < 1e-2,
                "jump {previous} → {e} at step {k}"
            );
            previous = e;
        }
    }

    /// Invariant: transport changes nothing on the grid. A pose built from
    /// vertex directions and a bin's own ω reads that entry exactly.
    #[test]
    fn half_turn_reads_grid_nodes_exactly() {
        let t = table(PointGroup::ExchangeHalfTurn);
        let level = t.mesh_level_at_r(1).unwrap();
        let n = level.n_vertices;
        let dirs: Vec<Vector3> = level.vertices.iter().map(|&v| Vector3::from(v)).collect();
        let r = RMIN + 1.0;
        let slab = t.n_omega; // ri = 1, oi = 0
        for oi in [0, 1, 17, t.n_omega - 1] {
            let omega = oi as f64 * t.omega_step;
            let base = t.slab_offsets[slab + oi] as usize;
            for (i, j) in [(0, 1), (3, 7), (7, 3), (2, 2), (5, n - 1)] {
                let (q_a, q_b, sep) = Twist::HalfTurn.orient(r, omega, &dirs[i], &dirs[j]);
                let stored: f64 = t.data[base + i * n + j].into();
                let e = t.pair_energy(&sep, &q_a, &q_b, SCAN_BETA).energy;
                assert_relative_eq!(e, stored, epsilon = 1e-6);
            }
        }
    }

    /// Between a repulsive ω bin and a finite one, the wall takes its share
    /// of the weight and nothing else: u − ln(1 − t)/β, rising to the wall.
    #[test]
    fn half_turn_interpolates_against_a_repulsive_bin() {
        let omega_step = std::f64::consts::TAU / 8.0;
        let mut builder = AdaptiveBuilder::new(RMIN, RMAX, 1.0, omega_step, 1, 1e-9, SCAN_BETA);
        for ri in 0..builder.n_r() {
            let n = builder.current_n_vertices();
            for oi in 0..builder.n_omega() {
                let u = if oi == 1 { 1e4 } else { 2.0 };
                builder.set_slab(ri, oi, &vec![u; n * n]);
            }
            builder.finish_r_slice(ri);
        }
        let mut t = builder.build();
        t.metadata = Some(TableMetadata {
            point_group: PointGroup::ExchangeHalfTurn,
            ..Default::default()
        });
        assert!(matches!(
            t.slab_res[1],
            crate::adaptive::SlabResolution::Repulsive
        ));
        // Mesh vertices, where transport turns ω by nothing.
        let level = &t.levels[0];
        let (a, b) = (
            Vector3::from(level.vertices[2]),
            Vector3::from(level.vertices[7]),
        );
        for frac in [0.0, 0.25, 0.5, 0.9] {
            let e = t
                .interpolate(RMIN, frac * omega_step, &a, &b, Some(SCAN_BETA))
                .energy;
            assert_relative_eq!(e, 2.0 - (1.0 - frac).ln() / SCAN_BETA, epsilon = 1e-6);
        }
        // On the wall's own bin, rounding leaves ~1e-15 of weight beside it.
        let at_wall = t
            .interpolate(RMIN, omega_step, &a, &b, Some(SCAN_BETA))
            .energy;
        assert!(at_wall > 30.0, "{at_wall}");
    }

    /// The convention's whole path: generate a table in the twist its point
    /// group names, serialize and reload it, place grid entries' poses with
    /// the reloaded table's own `twist()`, and read them back: the pose maps to
    /// its entry, and on a HalfTurn table `pair_energy` returns the stored
    /// value whichever body is first. (Legacy's reverse order is off-grid,
    /// which is why it averages two lookups.)
    #[test]
    fn scan_serialize_lookup_reconstruct() {
        for pg in [PointGroup::Exchange, PointGroup::ExchangeHalfTurn] {
            let built = table(pg);
            let t = Table6DAdaptive::<f32>::from_bytes(&built.to_bytes().unwrap()).unwrap();
            assert_eq!(t.twist(), pg.twist());
            let level = t.mesh_level_at_r(0).unwrap();
            let dirs: Vec<Vector3> = level.vertices.iter().map(|&v| Vector3::from(v)).collect();
            let r = RMIN + 1.0;
            for omega in [t.omega_step, 5.0 * t.omega_step] {
                for (i, j) in [(0, 1), (3, 7), (7, 3), (2, 2)] {
                    let (q_a, q_b, sep) = t.twist().orient(r, omega, &dirs[i], &dirs[j]);
                    let stored = t.interpolate(r, omega, &dirs[i], &dirs[j], None).energy;
                    let (r2, w2, a2, b2) = t.twist().inverse_orient(&sep, &q_a, &q_b);
                    let read = t.interpolate(r2, w2, &a2, &b2, None).energy;
                    assert_relative_eq!(read, stored, epsilon = 1e-9);
                    if pg == PointGroup::ExchangeHalfTurn {
                        for (s, a, b) in [(sep, q_a, q_b), (-sep, q_b, q_a)] {
                            let e = t.pair_energy(&s, &a, &b, 1e-9).energy;
                            assert_relative_eq!(e, stored, epsilon = 1e-6);
                        }
                    }
                }
            }
        }
    }

    /// Mean |table − exact| over a deterministic sweep with body A's direction
    /// at angle `theta` from `centre`, every azimuth, against fixed B
    /// directions and ω. β → 0 makes the lookup plain interpolation.
    fn pole_sweep_error(t: &Table6DAdaptive<f32>, centre: Vector3, theta: f64) -> f64 {
        let twist = t.twist();
        let bs = [
            Vector3::new(0.6, -0.3, 0.74),
            Vector3::new(-0.8, 0.5, 0.1),
            Vector3::new(0.1, 0.2, -0.97),
        ];
        let (mut err, mut n) = (0.0, 0);
        for a in crate::orient::ring_dirs(centre, theta, 48) {
            for b in &bs {
                for w in [0.4, 1.9, 3.3, 5.1] {
                    let (q_a, q_b, sep) = twist.orient(6.0, w, &a, &b.normalize());
                    err += (t.pair_energy(&sep, &q_a, &q_b, 1e-6).energy - exact(&sep, &q_a, &q_b)).abs();
                    n += 1;
                }
            }
        }
        err / n as f64
    }

    /// Mean and worst |table − exact| as body A's direction approaches
    /// `centre` from `k` azimuths at angle `theta`, both lab orientations
    /// held fixed: only the separation turns. The exact energy has one limit
    /// along every path; the table can pick a different twist bin on each.
    fn fixed_pose_approach(t: &Table6DAdaptive<f32>, centre: Vector3, theta: f64) -> (f64, f64) {
        let poses = [
            (
                UnitQuaternion::from_euler_angles(0.3, -1.1, 2.0),
                UnitQuaternion::from_euler_angles(-0.7, 0.4, 1.3),
            ),
            (
                UnitQuaternion::from_euler_angles(2.2, 0.9, -0.4),
                UnitQuaternion::from_euler_angles(0.1, -2.5, 0.8),
            ),
            (
                UnitQuaternion::identity(),
                UnitQuaternion::from_euler_angles(1.7, 0.2, -2.9),
            ),
        ];
        let (mut sum, mut worst, mut n) = (0.0f64, 0.0f64, 0);
        for (q_a, q_b) in &poses {
            for a in crate::orient::ring_dirs(centre, theta, 48) {
                let sep = q_a.transform_vector(&a) * 6.0;
                let e = (t.pair_energy(&sep, q_a, q_b, 1e-6).energy - exact(&sep, q_a, q_b)).abs();
                sum += e;
                worst = worst.max(e);
                n += 1;
            }
        }
        (sum / n as f64, worst)
    }

    /// Approaching each convention's poles with the bodies' orientations
    /// fixed, within 0.2 rad. Transport leaves HalfTurn no pole: at its frame
    /// pole −p the error is a generic direction's, and at ±z below legacy's.
    #[test]
    fn half_turn_fixed_pose_approach_to_the_poles() {
        let legacy = table(PointGroup::Exchange);
        let half = table(PointGroup::ExchangeHalfTurn);
        let p = -Vector3::from(crate::orient::FRAME_AXIS);
        let generic = Vector3::new(0.7, 0.1, -0.7).normalize();
        let peak = |t: &Table6DAdaptive<f32>, centre: Vector3| {
            [1e-4, 1e-2, 0.05, 0.2]
                .map(|theta| fixed_pose_approach(t, centre, theta))
                .into_iter()
                .fold((0.0f64, 0.0f64), |(m, w), (mi, wi)| (m.max(mi), w.max(wi)))
        };
        let at_z = [Vector3::z(), -Vector3::z()].map(|c| (peak(&legacy, c), peak(&half, c)));
        let legacy_mean = at_z.iter().map(|((m, _), _)| *m).fold(0.0, f64::max);
        let legacy_worst = at_z.iter().map(|((_, w), _)| *w).fold(0.0, f64::max);
        let (mean, worst) = peak(&half, p);
        let (generic_mean, generic_worst) = peak(&half, generic);
        assert!(
            worst < 1.5 * generic_worst,
            "worst {worst} vs generic {generic_worst}"
        );
        assert!(
            mean < 1.5 * generic_mean,
            "mean {mean} vs generic {generic_mean}"
        );
        assert!(
            mean < 0.2 * legacy_mean,
            "mean {mean} vs legacy {legacy_mean}"
        );
        assert!(
            worst < 0.2 * legacy_worst,
            "worst {worst} vs legacy {legacy_worst}"
        );
        for ((_, lw), (_, w)) in at_z {
            assert!(w < lw, "at ±z HalfTurn worst {w} vs legacy {lw}");
        }
    }

    /// Where each convention's frame poles are, sweeping body A's direction
    /// around a centre against the exact energy. Legacy's ±z raise the
    /// error; HalfTurn's frame pole −p doesn't, since transport keeps any
    /// frame at the query out of the lookup.
    #[test]
    fn half_turn_pole_sweeps() {
        let legacy = table(PointGroup::Exchange);
        let half = table(PointGroup::ExchangeHalfTurn);
        let p = -Vector3::from(crate::orient::FRAME_AXIS);
        let generic = Vector3::new(0.7, 0.1, -0.7).normalize();
        let baseline = pole_sweep_error(&legacy, generic, 0.05);
        for c in [Vector3::z(), -Vector3::z()] {
            let (near, away) = (pole_sweep_error(&half, c, 0.05), pole_sweep_error(&half, c, 1.0));
            assert!(near < 1.5 * away, "HalfTurn grows toward {c:?}: {near} vs {away}");
            assert!(pole_sweep_error(&legacy, c, 0.05) > 3.0 * baseline, "legacy pole at {c:?}");
        }
        let at_pole = pole_sweep_error(&half, p, 0.05);
        let at_generic = pole_sweep_error(&half, generic, 0.05);
        assert!(
            at_pole < 1.5 * at_generic,
            "−p {at_pole} vs generic {at_generic}"
        );
        let (off_pole, off_generic) = (
            pole_sweep_error(&half, p, 1.0),
            pole_sweep_error(&half, generic, 1.0),
        );
        assert!(
            off_pole < 1.5 * off_generic,
            "a radian from −p: {off_pole} vs {off_generic}"
        );
    }

    /// Over all poses one HalfTurn lookup is no further from the exact energy
    /// than legacy's two orders combined. (Their Boltzmann averages differ by
    /// less than this sampling resolves; each is held to 5% on its own.)
    #[test]
    fn half_turn_is_globally_no_worse_than_two_orders() {
        let mean_error = |pg: PointGroup| {
            let t = table(pg);
            let mut rng = rand::rngs::StdRng::seed_from_u64(9);
            (0..20_000)
                .map(|_| {
                    let (sep, q_a, q_b) = random_pose(&mut rng, 6.0);
                    let e = t.pair_energy(&sep, &q_a, &q_b, SCAN_BETA).energy;
                    (e - exact(&sep, &q_a, &q_b)).abs()
                })
                .sum::<f64>()
        };
        let (legacy, half) = (mean_error(PointGroup::Exchange), mean_error(PointGroup::ExchangeHalfTurn));
        assert!(half <= legacy, "mean |err| {half} vs {legacy}");
    }

    /// One HalfTurn lookup keeps the PMF's orientational average, as the two
    /// legacy orders combined do.
    #[test]
    fn half_turn_pair_energy_keeps_the_boltzmann_average() {
        let t = table(PointGroup::ExchangeHalfTurn);
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let (mut table_sum, mut exact_sum) = (0.0, 0.0);
        for _ in 0..20_000 {
            let (sep, q_a, q_b) = random_pose(&mut rng, 6.0);
            table_sum += (-SCAN_BETA * t.pair_energy(&sep, &q_a, &q_b, SCAN_BETA).energy).exp();
            exact_sum += (-SCAN_BETA * exact(&sep, &q_a, &q_b)).exp();
        }
        assert_relative_eq!(table_sum, exact_sum, max_relative = 0.05);
    }

    /// Random poses at fixed R must average exp(−βu) to the exact value, as the
    /// table's PMF does. Averaging the two orders' energies instead reads 0.81 of it.
    #[test]
    fn exchange_pair_energy_keeps_the_boltzmann_average() {
        let t = table(PointGroup::Exchange);
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let (mut table_sum, mut exact_sum) = (0.0, 0.0);
        for _ in 0..20_000 {
            let (sep, q_a, q_b) = random_pose(&mut rng, 6.0);
            table_sum += (-SCAN_BETA * t.pair_energy(&sep, &q_a, &q_b, SCAN_BETA).energy).exp();
            exact_sum += (-SCAN_BETA * exact(&sep, &q_a, &q_b)).exp();
        }
        assert_relative_eq!(table_sum, exact_sum, max_relative = 0.05);
    }

    /// Detailed balance needs one energy per pair, whichever body comes first.
    #[test]
    fn exchange_pair_energy_ignores_which_body_comes_first() {
        let t = table(PointGroup::Exchange);
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        for _ in 0..200 {
            let (sep, q_a, q_b) = random_pose(&mut rng, 6.3);
            let ab = t.pair_energy(&sep, &q_a, &q_b, SCAN_BETA);
            let ba = t.pair_energy(&-sep, &q_b, &q_a, SCAN_BETA);
            assert_relative_eq!(ab.energy, ba.energy, max_relative = 1e-12);
            assert_relative_eq!(ab.order_mismatch, ba.order_mismatch, max_relative = 1e-12);
        }
    }

    /// Different bodies have no exchange partner: one lookup, as tabulated.
    #[test]
    fn asymmetric_pair_energy_is_the_single_lookup() {
        let t = table(PointGroup::Asymmetric);
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let (sep, q_a, q_b) = random_pose(&mut rng, 6.0);
        let (r, omega, dir_a, dir_b) = crate::inverse_orient(&sep, &q_a, &q_b);
        let single = Lookup6D::interpolate(&t, r, omega, &dir_a, &dir_b, Some(SCAN_BETA));
        let pair = t.pair_energy(&sep, &q_a, &q_b, SCAN_BETA);
        assert_eq!(
            pair,
            PairEnergy {
                energy: single.energy,
                mean_energy: single.mean_energy,
                order_mismatch: 0.0
            }
        );
    }

    /// The table's own lookup returns 0 outside its range, which would let
    /// bodies pass through each other.
    #[test]
    fn pair_energy_is_a_wall_below_and_the_tail_beyond_the_range() {
        let t = table(PointGroup::Exchange);
        let q = UnitQuaternion::identity();
        let below = t.pair_energy(&Vector3::new(0.0, 0.0, 4.0), &q, &q, SCAN_BETA);
        assert_eq!(below.energy, f64::INFINITY);
        let beyond = t.pair_energy(&Vector3::new(0.0, 0.0, 20.0), &q, &q, SCAN_BETA);
        assert_relative_eq!(beyond.energy, -10.0 / 20.0);
        assert_eq!(beyond.order_mismatch, 0.0);
    }

    /// A NaN distance would pass both range checks and read the contact bin.
    #[test]
    #[should_panic(expected = "finite")]
    fn non_finite_separation_is_a_bug_not_an_energy() {
        let t = table(PointGroup::Exchange);
        let q = UnitQuaternion::identity();
        t.pair_energy(&Vector3::new(f64::NAN, 0.0, 6.0), &q, &q, SCAN_BETA);
    }

    /// Exchange table whose energy depends only on which way the separation
    /// points in the first body's frame: `ahead` along +z, `behind` otherwise.
    /// With both bodies unrotated and B on +z, the two lookup orders read one each.
    struct ByOrder {
        ahead: f64,
        behind: f64,
        metadata: TableMetadata,
    }

    impl ByOrder {
        fn new(ahead: f64, behind: f64) -> Self {
            let metadata = TableMetadata {
                point_group: PointGroup::Exchange,
                ..Default::default()
            };
            Self {
                ahead,
                behind,
                metadata,
            }
        }

        fn at_contact(&self, beta: f64) -> PairEnergy {
            let q = UnitQuaternion::identity();
            self.pair_energy(&Vector3::new(0.0, 0.0, 6.0), &q, &q, beta)
        }
    }

    impl super::TabulatedInteraction for ByOrder {
        fn r_range(&self) -> (f64, f64) {
            (RMIN, RMAX)
        }
        fn metadata(&self) -> Option<&TableMetadata> {
            Some(&self.metadata)
        }
    }

    impl Lookup6D for ByOrder {
        fn interpolate(
            &self,
            _: f64,
            _: f64,
            dir_a: &Vector3,
            _: &Vector3,
            _: Option<f64>,
        ) -> Interpolated {
            Interpolated::exact(if dir_a.z > 0.0 {
                self.ahead
            } else {
                self.behind
            })
        }
    }

    /// The two orders are two states of equal prior weight, so the mean energy
    /// is their Boltzmann-weighted average, whichever order comes first.
    #[test]
    fn exchange_mean_energy_weights_each_order_by_its_boltzmann_factor() {
        let (a, b) = (0.0, 1.5);
        for beta in BETAS {
            let (xa, xb) = ((-beta * a).exp(), (-beta * b).exp());
            let expected = (a * xa + b * xb) / (xa + xb);
            for t in [ByOrder::new(a, b), ByOrder::new(b, a)] {
                let got = t.at_contact(beta).mean_energy;
                assert_relative_eq!(got, expected, max_relative = 1e-14);
            }
        }
    }

    /// Half the orders see a wall, so half the Boltzmann weight survives:
    /// u = ln 2 / β, in either order. An energy mean would give +∞.
    #[test]
    fn a_wall_in_one_order_halves_the_boltzmann_factor() {
        let beta = 2.0;
        for t in [
            ByOrder::new(0.0, f64::INFINITY),
            ByOrder::new(f64::INFINITY, 0.0),
        ] {
            let pair = t.at_contact(beta);
            assert_relative_eq!(pair.energy, std::f64::consts::LN_2 / beta);
            assert_relative_eq!(pair.order_mismatch, 1.0);
        }
    }

    #[test]
    fn walls_in_both_orders_stay_a_wall() {
        let pair = ByOrder::new(f64::INFINITY, f64::INFINITY).at_contact(SCAN_BETA);
        assert_eq!(pair.energy, f64::INFINITY);
        assert_eq!(pair.order_mismatch, 0.0);
    }

    /// exp(−βu) overflows here; the shifted sum must not.
    #[test]
    fn equal_deep_wells_agree_without_overflow() {
        let pair = ByOrder::new(-1000.0, -1000.0).at_contact(SCAN_BETA);
        assert_relative_eq!(pair.energy, -1000.0);
        assert_eq!(pair.order_mismatch, 0.0);
    }

    #[test]
    #[should_panic(expected = "beta")]
    fn non_positive_beta_is_a_bug() {
        ByOrder::new(0.0, 0.0).at_contact(0.0);
    }

    /// ∂(βw)/∂β by central difference: the mean energy, independently of how
    /// the lookup computes it.
    fn beta_derivative(beta: f64, beta_w: impl Fn(f64) -> f64) -> f64 {
        let h = 1e-4;
        (beta_w(beta + h) - beta_w(beta - h)) / (2.0 * h)
    }

    /// The mean energy at `beta` is the β-derivative of βw, and never above w (Gibbs).
    fn assert_mean_energy(beta: f64, pair: PairEnergy, free_energy_at: impl Fn(f64) -> f64) {
        let expected = beta_derivative(beta, |b| b * free_energy_at(b));
        assert_relative_eq!(pair.mean_energy, expected, epsilon = 1e-6);
        assert!(pair.mean_energy <= pair.energy + 1e-12);
    }

    #[test]
    fn exchange_mean_energy_is_the_beta_derivative_in_either_order() {
        let t = table(PointGroup::Exchange);
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        for _ in 0..50 {
            let r = rng.gen_range(5.5..7.5);
            let (sep, q_a, q_b) = random_pose(&mut rng, r);
            for (sep, q_a, q_b) in [(sep, q_a, q_b), (-sep, q_b, q_a)] {
                for beta in BETAS {
                    let pair = t.pair_energy(&sep, &q_a, &q_b, beta);
                    assert_mean_energy(beta, pair, |b| t.pair_energy(&sep, &q_a, &q_b, b).energy);
                }
            }
        }
    }

    /// Steep in the body-frame direction, like the 6D test table.
    fn table_3d() -> crate::Table3DAdaptive<f32> {
        let mut builder = crate::Adaptive3DBuilder::new(RMIN, RMAX, 1.0, 2, 1e-9, SCAN_BETA);
        for ri in 0..builder.n_r() {
            let data: Vec<f64> = builder
                .vertex_directions(builder.current_level())
                .iter()
                .map(|v| 2.0 * (v[0] + 2.0 * v[1] + 3.0 * v[2]))
                .collect();
            builder.set_slab(ri, &data);
            builder.finish_r_slice(ri);
        }
        let mut t = builder.build();
        t.metadata = table(PointGroup::Asymmetric).metadata;
        t
    }

    #[test]
    fn three_d_mean_energy_is_the_beta_derivative() {
        let t = table_3d();
        let mut rng = rand::rngs::StdRng::seed_from_u64(13);
        for _ in 0..50 {
            let r = rng.gen_range(5.5..7.5);
            let (sep, q, _) = random_pose(&mut rng, r);
            for beta in BETAS {
                let pair = t.pair_energy(&sep, &q, beta);
                assert_mean_energy(beta, pair, |b| t.pair_energy(&sep, &q, b).energy);
                assert_eq!(pair.order_mismatch, 0.0);
            }
        }
    }

    #[test]
    fn three_d_pair_energy_is_a_wall_below_and_the_tail_beyond_the_range() {
        let t = table_3d();
        let q = UnitQuaternion::identity();
        let below = t.pair_energy(&Vector3::new(0.0, 0.0, 4.0), &q, SCAN_BETA);
        assert_eq!(below.energy, f64::INFINITY);
        assert_eq!(below.mean_energy, f64::INFINITY);
        let beyond = t.pair_energy(&Vector3::new(0.0, 0.0, 20.0), &q, SCAN_BETA);
        assert_relative_eq!(beyond.energy, -10.0 / 20.0);
        assert_relative_eq!(beyond.mean_energy, -10.0 / 20.0);
    }

    /// Linear interpolation has no Boltzmann weights, so nothing separates the two.
    #[test]
    fn linear_interpolation_has_equal_free_and_mean_energy() {
        let (t6, t3) = (table(PointGroup::Exchange), table_3d());
        let dir = Vector3::new(0.3, -0.5, 0.8).normalize();
        let six = Lookup6D::interpolate(&t6, 6.2, 0.7, &dir, &-dir, None);
        let three = Lookup3D::interpolate(&t3, 6.2, &dir, None);
        for e in [six, three] {
            assert_eq!(e.mean_energy, e.energy);
        }
    }

    /// Compile-time proof that every concrete table implements the lookup traits,
    /// so callers can be generic or `dyn` over them regardless of scheme.
    #[allow(dead_code)]
    fn all_tables_implement_the_traits() {
        fn is_6d<T: Lookup6D>() {}
        fn is_3d<T: Lookup3D>() {}
        is_6d::<Table6DFlat<f32>>();
        is_6d::<Table6DAdaptive<f32>>();
        is_3d::<Table3DFlat<f32>>();
        is_3d::<Table3DAdaptive<f32>>();
    }
}
