//! HalfTurn lookups with the pose carried to each stencil vertex pair.
//!
//! A HalfTurn table stores ω in a frame field F(d), and any frame field on a
//! sphere jumps somewhere (its pole −p). Interpolating neighbouring vertices
//! at one numeric ω mixes physically different twists near that pole, so
//! the energy jumps there however fine the mesh. Instead each vertex pair
//! reads the ω of the query's relative orientation transported to it along
//! the shortest arcs (see [`crate::orient::half_turn_transported_omegas`]), between
//! its two bracketing ω bins, and the 18 samples combine with the
//! barycentric and ω weights. The result is continuous in the pose.

use crate::boltzmann::{combine, Interpolated};
use crate::ico::Face;
use crate::Vector3;

/// The ω bins either side of `omega`, within one turn of zero, and their
/// weights. Bins sit at k·`step`; the last bin's gap to 2π (bin 0) is its
/// own, since `step` needn't divide 2π exactly. Each weight comes from its
/// own distance, never as 1 − the other, and just below the seam from −ω
/// itself rather than 2π + ω, which in f32 rounds a small ω away: a small
/// weight beside a deep bin is amplified by e^{βΔu}. No snap onto a bin: any cutoff would make a
/// jump, and drop real weight beside a deep bin, where the Boltzmann
/// interpolant is steepest. A grid node so reads its entry to ω's rounding
/// (~1e-15 rad) times e^{βΔu}. gpu.wgsl icotable_omega_bracket mirrors this.
pub(crate) fn omega_bracket(
    omega: f64,
    (step, inv_step): (f64, f64),
    n: usize,
) -> (usize, usize, [f64; 2]) {
    let tau = std::f64::consts::TAU;
    debug_assert!(omega.abs() < 2.0 * tau, "ω {omega} beyond one turn");
    let seam_gap = tau - (n - 1) as f64 * step;
    if omega < 0.0 && -omega <= seam_gap {
        let below = -omega / seam_gap;
        return (n - 1, 0, [below, (seam_gap + omega) / seam_gap]);
    }
    let w = if omega < 0.0 {
        omega + tau
    } else if omega >= tau {
        omega - tau
    } else {
        omega
    };
    let lo = ((w * inv_step) as usize).min(n - 1);
    let start = lo as f64 * step;
    let weights = if lo + 1 == n {
        [(tau - w) / seam_gap, (w - start) / seam_gap]
    } else {
        [(start + step - w) * inv_step, (w - start) * inv_step]
    };
    (lo, (lo + 1) % n, weights.map(|x| x.clamp(0.0, 1.0)))
}

/// One located direction: its face, barycentric weights, and the vertices'
/// positions and HalfTurn frame axes.
pub(crate) struct Stencil {
    pub face: Face,
    pub weights: [f64; 3],
    pub vertices: [Vector3; 3],
    pub axes: [Vector3; 3],
}

impl Stencil {
    /// A direction located on a mesh of `vertices`, whose frame axes are
    /// `axes` ([`crate::orient::vertex_axes`]).
    pub fn new((face, weights): (Face, [f64; 3]), vertices: &[[f64; 3]], axes: &[Vector3]) -> Self {
        Self {
            face,
            weights,
            vertices: face.map(|v| Vector3::from(vertices[v])),
            axes: face.map(|v| axes[v]),
        }
    }
}

/// Energy of relative orientation `q` (B in A's frame) with directions
/// (a, b), from `value(oi, vertex_a, vertex_b)`: the table's energy in ω bin
/// `oi` at a vertex pair (+∞ for a wall), on a grid of `n_omega` bins `step`
/// apart. `beta` gives Boltzmann weighting, else linear interpolation, where
/// any weighted wall, even across ω, makes the result a wall.
pub(crate) fn lookup(
    q: &crate::UnitQuaternion,
    (dir_a, a): (&Vector3, &Stencil),
    (dir_b, b): (&Vector3, &Stencil),
    (step, n_omega): (f64, usize),
    value: impl Fn(usize, usize, usize) -> f64,
    beta: Option<f64>,
) -> Interpolated {
    let omegas = crate::orient::half_turn_transported_omegas(
        q,
        (dir_a, &a.vertices, &a.axes),
        (dir_b, &b.vertices, &b.axes),
    );
    let inv_step = step.recip();
    let mut weights = [0.0; 18];
    let mut parts = [Interpolated::exact(0.0); 18];
    for (i, row) in omegas.iter().enumerate() {
        for (j, &omega) in row.iter().enumerate() {
            let w = a.weights[i] * b.weights[j];
            if w == 0.0 {
                continue;
            }
            let (lo, hi, shares) = omega_bracket(omega, (step, inv_step), n_omega);
            let k = 2 * (3 * i + j);
            for (slot, (oi, share)) in [lo, hi].into_iter().zip(shares).enumerate() {
                if share > 0.0 {
                    weights[k + slot] = w * share;
                    parts[k + slot] = Interpolated::exact(value(oi, a.face[i], b.face[j]));
                }
            }
        }
    }
    match beta {
        Some(beta) => combine(&weights, &parts, beta),
        None => Interpolated::exact(
            weights
                .iter()
                .zip(&parts)
                .filter(|(&w, _)| w > 0.0)
                .map(|(w, p)| w * p.energy)
                .sum(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::omega_bracket;
    use std::f64::consts::TAU;

    #[test]
    fn bracket_wraps_with_the_seam_gap() {
        let near = |(lo, hi, w): (usize, usize, [f64; 2]), want: (usize, usize, f64)| {
            assert_eq!((lo, hi), (want.0, want.1));
            assert!(
                (w[1] - want.2).abs() < 1e-12 && (w[0] + w[1] - 1.0).abs() < 1e-12,
                "{w:?}"
            );
        };
        let step = TAU / 8.0;
        let s = (step, step.recip());
        near(omega_bracket(0.0, s, 8), (0, 1, 0.0));
        near(omega_bracket(2.5 * step, s, 8), (2, 3, 0.5));
        near(omega_bracket(-0.25 * step, s, 8), (7, 0, 0.75));
        // A step that doesn't divide 2π: the seam's gap is what's left.
        let s = (1.0, 1.0);
        near(omega_bracket(5.0 + 0.5 * (TAU - 5.0), s, 6), (5, 0, 0.5));
        near(omega_bracket(-0.5 * (TAU - 5.0), s, 6), (5, 0, 0.5));
    }

    /// Just below the seam the last bin keeps its weight however small: 2π + ω
    /// would round it away. The weight is the distance to the seam over the gap.
    #[test]
    fn bracket_keeps_a_tiny_weight_below_the_seam() {
        let step = TAU / 8.0;
        for d in [1e-30, 2e-7, 1e-3] {
            let (lo, hi, w) = omega_bracket(-d, (step, step.recip()), 8);
            assert_eq!((lo, hi), (7, 0));
            assert_eq!(w[0], d / step);
        }
    }
}
