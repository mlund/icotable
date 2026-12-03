//! Forward and inverse coordinate transforms between 6D table coordinates
//! and quaternion + separation representations used in simulations.

use crate::{UnitQuaternion, Vector3};
use nalgebra::{Quaternion, UnitVector3};

const Z: Vector3 = Vector3::new(0.0, 0.0, 1.0);
const NEG_Z: Vector3 = Vector3::new(0.0, 0.0, -1.0);

/// Rotation that maps `from` to `to` (both assumed unit-length).
///
/// Uses the half-angle quaternion formula `q = (1 + dot, cross)` normalised,
/// which avoids the `acos` / `sin` / `cos` calls inside nalgebra's
/// `rotation_between`.  The anti-parallel case (dot ≈ −1) is handled by
/// choosing an arbitrary perpendicular axis.
fn robust_rotation_between(from: &Vector3, to: &Vector3) -> UnitQuaternion {
    let d = from.dot(to);
    if d < -1.0 + 1e-12 {
        // Anti-parallel: 180° rotation around any perpendicular axis
        let perp = if from.x.abs() < 0.9 {
            Vector3::x()
        } else {
            Vector3::y()
        };
        let axis = UnitVector3::new_normalize(from.cross(&perp));
        // For a π rotation the half-angle quaternion is (0, axis).
        return UnitQuaternion::new_unchecked(Quaternion::new(0.0, axis.x, axis.y, axis.z));
    }
    // q = (1 + dot, cross), then normalise.  Norm = sqrt(2 + 2*dot).
    let c = from.cross(to);
    UnitQuaternion::new_normalize(Quaternion::new(1.0 + d, c.x, c.y, c.z))
}

/// How table coordinates (r, ω, dir_a, dir_b) map to a rigid pair's pose.
/// A table's [`crate::PointGroup::twist`] says which it was generated in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Twist {
    /// ω about body B's own axis: [`orient`] and [`inverse_orient`].
    /// Swapping the bodies changes ω, so exchange tables need two lookups.
    #[default]
    Legacy,
    /// The relative rotation `S = F(a)⁻¹ Q_a⁻¹ Q_b F(b)` between the bodies'
    /// frames, with `F(d)` taking +z to `d`. S sends +z to −z, so it is
    /// `R_z(ω) R_x(π)`, a half-turn and its own inverse: swapping the bodies
    /// gives (r, ω, b, a). One lookup suffices on a symmetric table.
    HalfTurn,
}

impl Twist {
    /// Table coordinates → (q_a, q_b, separation), with A at the origin
    /// unrotated.
    pub fn orient(
        self,
        r: f64,
        omega: f64,
        dir_a: &Vector3,
        dir_b: &Vector3,
    ) -> (UnitQuaternion, UnitQuaternion, Vector3) {
        match self {
            Self::Legacy => orient(r, omega, dir_a, dir_b),
            Self::HalfTurn => {
                let (a, b) = (dir_a.normalize(), dir_b.normalize());
                let q_b = frame(&a) * half_turn(omega) * frame(&b).inverse();
                (UnitQuaternion::identity(), q_b, a * r)
            }
        }
    }

    /// Lab pose → table coordinates (r, ω, dir_a, dir_b), ω in [0, 2π).
    pub fn inverse_orient(
        self,
        separation: &Vector3,
        q_a: &UnitQuaternion,
        q_b: &UnitQuaternion,
    ) -> (f64, f64, Vector3, Vector3) {
        match self {
            Self::Legacy => inverse_orient(separation, q_a, q_b),
            Self::HalfTurn => half_turn_coords(
                separation.norm(),
                q_a.inverse_transform_vector(separation),
                q_b.inverse_transform_vector(&-separation),
                q_a,
                q_b,
            ),
        }
    }
}

/// A pair as (r, Q_a⁻¹Q_b, a, b), the bodies in a canonical order: the
/// lexicographically smaller body-frame direction to the partner first, then
/// the smaller quaternion. Negating the separation is exact, so both orders
/// of a query give the same bits, and on a symmetric table the same energy.
pub(crate) fn canonical_half_turn(
    separation: &Vector3,
    q_a: &UnitQuaternion,
    q_b: &UnitQuaternion,
) -> (f64, UnitQuaternion, Vector3, Vector3) {
    let d_a = q_a.inverse_transform_vector(separation);
    let d_b = q_b.inverse_transform_vector(&-separation);
    let key = |d: &Vector3, q: &UnitQuaternion| {
        let c = q.coords;
        [d.x, d.y, d.z, c.x, c.y, c.z, c.w]
    };
    let swap = key(&d_a, q_a)
        .iter()
        .zip(&key(&d_b, q_b))
        .map(|(x, y)| x.total_cmp(y))
        .find(|o| o.is_ne())
        .is_some_and(|o| o.is_gt());
    let ((d1, q1), (d2, q2)) = if swap {
        ((d_b, q_b), (d_a, q_a))
    } else {
        ((d_a, q_a), (d_b, q_b))
    };
    // The relative orientation itself, not ω: a transported lookup needs no
    // frame at the query directions.
    let r = separation.norm();
    if r < 1e-15 {
        // As half_turn_coords: any directions, rather than NaN.
        return (0.0, UnitQuaternion::identity(), Z, Z);
    }
    (r, q1.inverse() * q2, d1 / r, d2 / r)
}

/// (r, ω, a, b) from the bodies' unnormalized directions to each other.
fn half_turn_coords(
    r: f64,
    d_a: Vector3,
    d_b: Vector3,
    q_a: &UnitQuaternion,
    q_b: &UnitQuaternion,
) -> (f64, f64, Vector3, Vector3) {
    if r < 1e-15 {
        return (0.0, 0.0, Z, Z);
    }
    let (a, b) = (d_a / r, d_b / r);
    // Two independent products, then one: a shorter dependent chain.
    let s = (frame(&a).inverse() * q_a.inverse()) * (q_b * frame(&b));
    // S x̂ = R_z(ω) x̂ = (cos ω, sin ω, 0).
    let x = s.transform_vector(&Vector3::x());
    let omega = x.y.atan2(x.x).rem_euclid(std::f64::consts::TAU);
    (r, omega, a, b)
}

/// `R_z(ω) R_x(π)` as a quaternion.
fn half_turn(omega: f64) -> UnitQuaternion {
    let (s, c) = (0.5 * omega).sin_cos();
    UnitQuaternion::new_unchecked(Quaternion::new(0.0, c, s, 0.0))
}

/// Where F(d) takes +z. Its antipode is F's pole, where any frame field on a
/// sphere must jump; near it F twists like 1/|d + p|. Lookups carry the pose
/// to each stencil vertex ([`half_turn_transported_omegas`]), so only the
/// vertices' frames matter, and a generic direction keeps the pole off every
/// vertex (the lattice has ±z as vertices). Unit length.
pub(crate) const FRAME_AXIS: [f64; 3] = [
    0.325_440_263_453_168_5,
    -0.597_942_632_187_536,
    0.732_497_947_803_387,
];

/// [`frame`]'s constants for gpu.wgsl, in f32: the axis p, the rotation
/// from +z to it (i, j, k, w), and the half-turn axis used at exactly −p.
pub(crate) fn frame_wgsl_constants() -> String {
    let p = Vector3::from(FRAME_AXIS);
    let to_p = robust_rotation_between(&Z, &p);
    let n = pole_axis(&p);
    let v3 = |v: &Vector3| {
        format!(
            "vec3<f32>({:e}, {:e}, {:e})",
            v.x as f32, v.y as f32, v.z as f32
        )
    };
    let q = to_p.quaternion();
    format!(
        "const ICOTABLE_FRAME_AXIS: vec3<f32> = {};\n\
         const ICOTABLE_FRAME_POLE_AXIS: vec3<f32> = {};\n\
         const ICOTABLE_FRAME_TO_AXIS: vec4<f32> = vec4<f32>({:e}, {:e}, {:e}, {:e});\n",
        v3(&p),
        v3(&n),
        q.i as f32,
        q.j as f32,
        q.k as f32,
        q.w as f32
    )
}

/// The half-turn axis at exactly d = −p: any axis normal to p.
fn pole_axis(p: &Vector3) -> Vector3 {
    p.cross(&Vector3::x()).normalize()
}

/// The body frame F(d) taking +z to unit `d`, shared by both bodies so that
/// exchange gives S⁻¹: first +z to [`FRAME_AXIS`] p, then p to d along the
/// shortest arc. The arc's half-angle quaternion is `(1 + c, p × d)`, with
/// `1 + c` from `|p × d|²/(1 − c)` when `c = p·d < 0`, where subtracting
/// would cancel; so F(d) z = d holds right up to the pole −p. gpu.wgsl
/// mirrors this.
fn frame(d: &Vector3) -> UnitQuaternion {
    // Fixed for the process: +z to p, and the half-turn at exactly −p.
    static CONSTANTS: std::sync::LazyLock<(UnitQuaternion, UnitQuaternion)> =
        std::sync::LazyLock::new(|| {
            let p = Vector3::from(FRAME_AXIS);
            let n = pole_axis(&p);
            let pole_turn = UnitQuaternion::new_unchecked(Quaternion::new(0.0, n.x, n.y, n.z));
            (robust_rotation_between(&Z, &p), pole_turn)
        });
    let (to_p, pole_turn) = *CONSTANTS;
    let p = Vector3::from(FRAME_AXIS);
    let c = p.dot(d);
    // Normal to p, as it is exactly; near −p the cross product is roundoff
    // and would otherwise tilt the half-turn off p.
    let axis = p.cross(d);
    let axis = axis - p * p.dot(&axis);
    let w = if c >= 0.0 {
        1.0 + c
    } else {
        axis.norm_squared() / (1.0 - c)
    };
    let arc = if w == 0.0 {
        pole_turn
    } else {
        UnitQuaternion::new_normalize(Quaternion::new(w, axis.x, axis.y, axis.z))
    };
    arc * to_p
}

/// HalfTurn's relative orientation Q = Q_a⁻¹ Q_b of table coordinates.
pub(crate) fn half_turn_relative(omega: f64, a: &Vector3, b: &Vector3) -> UnitQuaternion {
    frame(a) * half_turn(omega) * frame(b).inverse()
}

/// HalfTurn's ω of relative orientation `q` with unit directions (a, b):
/// the inverse of [`half_turn_relative`].
pub(crate) fn half_turn_omega(q: &UnitQuaternion, a: &Vector3, b: &Vector3) -> f64 {
    let x = (frame(a).inverse() * q * frame(b)).transform_vector(&Vector3::x());
    x.y.atan2(x.x).rem_euclid(std::f64::consts::TAU)
}

/// HalfTurn's frame x-axis F(v)x̂ at each mesh vertex, fixed per mesh, for
/// [`half_turn_transported_omegas`].
pub(crate) fn vertex_axes(vertices: &[[f64; 3]]) -> Vec<Vector3> {
    vertices
        .iter()
        .map(|&v| frame(&Vector3::from(v)) * Vector3::x())
        .collect()
}

/// Tangent `e` at unit `s` carried along the shortest arc to unit `d`.
/// Stencil vertices lie within a face of `d`, so the arc is never near π.
fn carry_tangent(s: &Vector3, d: &Vector3, e: &Vector3) -> Vector3 {
    e - (s + d) * (e.dot(d) / (1.0 + s.dot(d)))
}

/// HalfTurn's ω at each stencil vertex pair: the relative orientation `q`
/// carried from (a, b) to the pair along the shortest arcs and read in the
/// vertices' own frames. No frame at a or b enters, so the frame field's jump
/// at −p never reaches the lookup. Angles are measured back at a and b
/// instead, which transport preserves: ωᵢ₀ between vertex i's carried axis
/// and Q's image of B's first, and ωᵢⱼ = ωᵢ₀ − δⱼ, as Q reverses the sense
/// of angles about b (it takes b to −a). `xa`, `xb` are the vertices' axes
/// ([`vertex_axes`]). gpu.wgsl mirrors this.
pub(crate) fn half_turn_transported_omegas(
    q: &UnitQuaternion,
    (a, va, xa): (&Vector3, &[Vector3; 3], &[Vector3; 3]),
    (b, vb, xb): (&Vector3, &[Vector3; 3], &[Vector3; 3]),
) -> [[f64; 3]; 3] {
    let (a, b) = (a.normalize(), b.normalize());
    let y: [Vector3; 3] = std::array::from_fn(|j| carry_tangent(&vb[j], &b, &xb[j]));
    let v = q * y[0];
    let phase = [0, 1, 2].map(|i| {
        let x = carry_tangent(&va[i], &a, &xa[i]);
        a.dot(&x.cross(&v)).atan2(x.dot(&v))
    });
    let delta = [0, 1, 2].map(|j| b.dot(&y[0].cross(&y[j])).atan2(y[0].dot(&y[j])));
    std::array::from_fn(|i| std::array::from_fn(|j| phase[i] - delta[j]))
}

/// Forward: 6D point → (quaternion_a, quaternion_b, separation vector).
///
/// Molecule A sits at origin with identity orientation.
/// Molecule B is placed at distance `r` along the direction `vertex_i`,
/// rotated so that its local axis aligns with `vertex_j` and the
/// dihedral angle between them is `omega`.
pub fn orient(
    r: f64,
    omega: f64,
    vertex_i: &Vector3,
    vertex_j: &Vector3,
) -> (UnitQuaternion, UnitQuaternion, Vector3) {
    let vertex_i = vertex_i.normalize();
    let vertex_j = vertex_j.normalize();
    let r_vec = Vector3::new(0.0, 0.0, r);
    let z_unit = UnitVector3::new_unchecked(Z);

    let q1 = robust_rotation_between(&vertex_j, &NEG_Z);
    let q2 = UnitQuaternion::from_axis_angle(&z_unit, omega);
    let q3 = robust_rotation_between(&Z, &vertex_i);

    let q_b = q3 * q1 * q2;
    let separation = q3.transform_vector(&r_vec);

    (UnitQuaternion::identity(), q_b, separation)
}

/// Inverse: separation vector + quaternions → (R, ω, dir_a, dir_b).
///
/// Given the mass-center separation and orientation quaternions of two
/// rigid molecules, recover the 6D table coordinates for lookup.
pub fn inverse_orient(
    separation: &Vector3,
    q_a: &UnitQuaternion,
    q_b: &UnitQuaternion,
) -> (f64, f64, Vector3, Vector3) {
    let r = separation.norm();
    if r < 1e-15 {
        return (0.0, 0.0, Z, Z);
    }

    let q_a_inv = q_a.inverse();

    // dir_a: separation direction in molecule A's body frame.
    // Quaternion rotation preserves length, so dividing by `r` (already
    // computed) avoids a redundant sqrt inside `.normalize()`.
    let dir_a = q_a_inv.transform_vector(separation) / r;

    // Reconstruct q3 = rotation_between(z, dir_a)
    let q3 = robust_rotation_between(&Z, &dir_a);

    // q_rel = q3⁻¹ * q_a⁻¹ * q_b = q1 * q2
    let q_rel = q3.inverse() * q_a_inv * q_b;

    // Swing-twist decomposition around z-axis extracts the dihedral angle ω
    // as the twist component, and the face direction dir_b as the swing.
    let q = q_rel.quaternion();
    let twist_quat = Quaternion::new(q.w, 0.0, 0.0, q.k);
    let twist_norm = twist_quat.norm();

    let (twist, omega) = if twist_norm > 1e-15 {
        let t = UnitQuaternion::new_normalize(twist_quat);
        let omega = 2.0 * q.k.atan2(q.w);
        (t, omega)
    } else {
        (UnitQuaternion::identity(), 0.0)
    };
    let omega = omega.rem_euclid(std::f64::consts::TAU);

    // q1 = q_rel * twist⁻¹; vertex_j = q1⁻¹(-z)
    let q1 = q_rel * twist.inverse();
    let dir_b = q1.inverse().transform_vector(&NEG_Z).normalize();

    (r, omega, dir_a, dir_b)
}

/// `k` directions on a cone of half-angle `theta` about `centre`: the probe
/// rings the pole tests on CPU and GPU share.
#[cfg(test)]
pub(crate) fn ring_dirs(centre: Vector3, theta: f64, k: usize) -> Vec<Vector3> {
    let t1 = centre.cross(&Vector3::new(0.3, 0.7, 0.1)).normalize();
    let t2 = centre.cross(&t1);
    (0..k)
        .map(|n| {
            let psi = std::f64::consts::TAU * n as f64 / k as f64;
            centre * theta.cos() + (t1 * psi.cos() + t2 * psi.sin()) * theta.sin()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rand::{Rng, SeedableRng};

    #[test]
    fn round_trip_orient_inverse() {
        let mut rng = rand::thread_rng();
        for _ in 0..1000 {
            let r = rng.gen_range(3.0..20.0);
            let omega = rng.gen_range(0.0..std::f64::consts::TAU);
            let vertex_i = Vector3::new(
                rng.gen_range(-1.0..1.0),
                rng.gen_range(-1.0..1.0),
                rng.gen_range(-1.0..1.0),
            )
            .normalize();
            let vertex_j = Vector3::new(
                rng.gen_range(-1.0..1.0),
                rng.gen_range(-1.0..1.0),
                rng.gen_range(-1.0..1.0),
            )
            .normalize();

            let (q_a, q_b, sep) = orient(r, omega, &vertex_i, &vertex_j);
            let (r2, omega2, dir_a2, dir_b2) = inverse_orient(&sep, &q_a, &q_b);

            assert_relative_eq!(r, r2, epsilon = 1e-10);
            assert_relative_eq!(dir_a2.dot(&vertex_i), 1.0, epsilon = 1e-10);
            assert_relative_eq!(dir_b2.dot(&vertex_j), 1.0, epsilon = 1e-10);
            assert_relative_eq!(omega, omega2, epsilon = 1e-10);

            // Verify the reconstructed pose matches the original
            let (_, q_b_recon, sep2) = orient(r2, omega2, &dir_a2, &dir_b2);
            assert_relative_eq!(sep.normalize().dot(&sep2.normalize()), 1.0, epsilon = 1e-10);
            let test_vec = Vector3::new(1.0, 2.0, 3.0);
            let orig = q_b.transform_vector(&test_vec);
            let recon = q_b_recon.transform_vector(&test_vec);
            assert_relative_eq!(orig, recon, epsilon = 1e-10);
        }
    }

    /// Swapping mol A↔B (negate sep, swap quaternions) does NOT produce the
    /// same 6D coordinates — the decomposition is asymmetric by design.
    /// For self-interaction tables, callers must average both perspectives.
    #[test]
    fn swap_is_asymmetric() {
        let q_a = UnitQuaternion::new_normalize(Quaternion::new(0.3, 0.5, -0.7, 0.1));
        let q_b = UnitQuaternion::new_normalize(Quaternion::new(-0.2, 0.8, 0.4, -0.3));
        let sep = Vector3::new(1.0, 2.0, 3.0) * 50.0;

        let (_, omega1, dir_a1, _) = inverse_orient(&sep, &q_a, &q_b);
        let (_, omega2, dir_a2, _) = inverse_orient(&(-sep), &q_b, &q_a);

        let omega_diff = ((omega1 - omega2).rem_euclid(std::f64::consts::TAU))
            .min(std::f64::consts::TAU - (omega1 - omega2).rem_euclid(std::f64::consts::TAU));
        assert!(
            omega_diff > 0.01 || (1.0 - dir_a1.dot(&dir_a2).abs()) > 0.01,
            "Expected asymmetry but got symmetric result"
        );
    }

    fn random_dir(rng: &mut impl Rng) -> Vector3 {
        Vector3::from_fn(|_, _| rng.gen_range(-1.0..1.0)).normalize()
    }

    fn pole() -> Vector3 {
        -Vector3::from(FRAME_AXIS)
    }

    /// The frame pole −p and directions near it, where F(d) is least stable,
    /// plus ±z, which are lattice vertices and must now be ordinary.
    fn pole_dirs() -> Vec<Vector3> {
        let tangent = pole().cross(&Vector3::y()).normalize();
        let mut dirs = vec![pole(), NEG_Z, Z, Vector3::x()];
        for tilt in [1e-12, 1e-9, 1e-6, 1e-3] {
            dirs.push((pole() + tangent * tilt).normalize());
        }
        dirs
    }

    /// Invariant I5: HalfTurn coordinates survive orient → inverse_orient
    /// away from the frame pole −p, and the pose survives everywhere. At the
    /// pole F(d) is discontinuous (any frame field on a sphere has one), so ω
    /// is ill-conditioned there while the pose it describes is not.
    #[test]
    fn half_turn_round_trip() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let mut cases: Vec<(Vector3, Vector3)> = (0..1000)
            .map(|_| (random_dir(&mut rng), random_dir(&mut rng)))
            .collect();
        for p in pole_dirs() {
            cases.push((p, random_dir(&mut rng)));
            cases.push((random_dir(&mut rng), p));
            cases.push((p, p));
        }
        let near_pole = |d: &Vector3| (d - pole()).norm() < 1e-3;
        for (a, b) in cases {
            let r = rng.gen_range(3.0..20.0);
            let phi = rng.gen_range(0.0..std::f64::consts::TAU);
            let (q_a, q_b, sep) = Twist::HalfTurn.orient(r, phi, &a, &b);
            // Body B's direction to A is b: the pose places it.
            let to_a = q_b.inverse_transform_vector(&(-sep)) / r;
            assert_relative_eq!(to_a, b, epsilon = 1e-9);

            let (r2, phi2, a2, b2) = Twist::HalfTurn.inverse_orient(&sep, &q_a, &q_b);
            assert_relative_eq!(r, r2, epsilon = 1e-10);
            assert_relative_eq!(a2, a, epsilon = 1e-9);
            assert_relative_eq!(b2, b, epsilon = 1e-9);
            if !near_pole(&a) && !near_pole(&b) {
                let dphi = (phi2 - phi + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                    - std::f64::consts::PI;
                assert!(dphi.abs() < 1e-8, "φ {phi} → {phi2} at a={a:?} b={b:?}");
            }
            // Within roundoff of the pole a 1-ulp change in d turns F(d) by
            // about ε/|d + p|, so only the directions are exact there.
            let tilted = |d: &Vector3| (d - pole()).norm() < 1e-6;
            if !tilted(&a) && !tilted(&b) {
                let (_, q_b2, sep2) = Twist::HalfTurn.orient(r2, phi2, &a2, &b2);
                assert_relative_eq!(sep2, sep, epsilon = 1e-9);
                assert!(q_b2.angle_to(&q_b) < 1e-8, "pose at a={a:?} b={b:?}");
            }
        }
    }

    #[test]
    fn frame_axis_is_unit() {
        assert_relative_eq!(Vector3::from(FRAME_AXIS).norm(), 1.0, epsilon = 1e-15);
    }

    /// Coincident bodies (a table with rmin 0) get finite coordinates, not NaN.
    #[test]
    fn canonical_half_turn_at_zero_separation_is_finite() {
        let q = UnitQuaternion::from_euler_angles(0.3, -1.1, 2.0);
        let (r, rel, a, b) = canonical_half_turn(&Vector3::zeros(), &q, &q);
        assert_eq!(r, 0.0);
        assert!(rel
            .coords
            .iter()
            .chain(a.iter())
            .chain(b.iter())
            .all(|x| x.is_finite()));
    }

    /// The frame pole misses every mesh vertex and edge, so its jump stays
    /// inside one cell per level rather than on a shared border.
    #[test]
    fn frame_pole_is_inside_a_mesh_cell() {
        for s in [crate::Subdivision::Geodesic, crate::Subdivision::Lattice] {
            for level in 0..=4 {
                let mesh = crate::MeshLevel::with_subdivision(s, level);
                let spacing = s.angular_resolution(level);
                let v = |i: usize| Vector3::from(mesh.vertices[i]).normalize();
                for (i, nbrs) in mesh.neighbors.iter().enumerate() {
                    let to_vertex = v(i).dot(&pole()).clamp(-1.0, 1.0).acos();
                    assert!(to_vertex > 0.05 * spacing, "{s:?} level {level}: pole {to_vertex} rad from vertex {i}");
                    for &j in nbrs {
                        let (a, b) = (v(i), v(j as usize));
                        let n = a.cross(&b).normalize();
                        // Off the edge's great circle, or beyond the arc's ends.
                        let off_circle = n.dot(&pole()).abs().asin();
                        let within = a.cross(&pole()).dot(&n) > 0.0 && pole().cross(&b).dot(&n) > 0.0;
                        assert!(
                            !within || off_circle > 0.01 * spacing,
                            "{s:?} level {level}: pole {off_circle} rad from edge {i}–{j}"
                        );
                    }
                }
            }
        }
    }

    /// Invariant I3: swapping the bodies maps (r, φ, a, b) to (r, φ, b, a).
    #[test]
    fn half_turn_exchange_swaps_directions_and_keeps_phi() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(6);
        let rand_q = |rng: &mut rand::rngs::StdRng| {
            UnitQuaternion::new_normalize(Quaternion::from_vector(nalgebra::Vector4::from_fn(
                |_, _| rng.gen_range(-1.0..1.0),
            )))
        };
        for _ in 0..1000 {
            let (q_a, q_b) = (rand_q(&mut rng), rand_q(&mut rng));
            let sep = random_dir(&mut rng) * rng.gen_range(3.0..20.0);
            let (r, phi, a, b) = Twist::HalfTurn.inverse_orient(&sep, &q_a, &q_b);
            let (r2, phi2, a2, b2) = Twist::HalfTurn.inverse_orient(&-sep, &q_b, &q_a);
            assert_relative_eq!(r, r2, epsilon = 1e-12);
            assert_relative_eq!(a2, b, epsilon = 1e-12);
            assert_relative_eq!(b2, a, epsilon = 1e-12);
            let dphi = (phi2 - phi + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                - std::f64::consts::PI;
            assert!(dphi.abs() < 1e-9, "φ {phi} vs swapped {phi2}");
        }
    }

    /// Legacy is the free functions, unchanged (I2).
    #[test]
    fn legacy_twist_is_the_free_functions() {
        let (a, b) = (Vector3::new(0.3, -0.2, 0.9), Vector3::new(-0.5, 0.1, 0.4));
        let (q_a, q_b, sep) = Twist::Legacy.orient(7.0, 1.3, &a, &b);
        assert_eq!((q_a, q_b, sep), orient(7.0, 1.3, &a, &b));
        assert_eq!(
            Twist::Legacy.inverse_orient(&sep, &q_a, &q_b),
            inverse_orient(&sep, &q_a, &q_b)
        );
    }

    #[test]
    fn anti_parallel_cases() {
        // vertex_i ≈ -z (triggers anti-parallel in q3)
        let (q_a, q_b, sep) = orient(10.0, 1.0, &NEG_Z, &Vector3::x());
        let (r, omega, dir_a, dir_b) = inverse_orient(&sep, &q_a, &q_b);
        assert_relative_eq!(r, 10.0, epsilon = 1e-10);
        assert_relative_eq!(omega, 1.0, epsilon = 1e-10);
        assert_relative_eq!(dir_a.dot(&(-Z).normalize()), 1.0, epsilon = 1e-10);
        assert_relative_eq!(dir_b.dot(&Vector3::x()), 1.0, epsilon = 1e-10);

        // vertex_j ≈ -z (triggers anti-parallel in q1: rotation_between(-z, -z))
        let (q_a, q_b, sep) = orient(10.0, 1.0, &Vector3::x(), &NEG_Z);
        let (r, omega, _, _) = inverse_orient(&sep, &q_a, &q_b);
        assert_relative_eq!(r, 10.0, epsilon = 1e-10);
        assert_relative_eq!(omega, 1.0, epsilon = 1e-10);
    }
}
