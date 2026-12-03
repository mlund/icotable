//! The **Geodesic** subdivision: a conventional geodesic icosphere (the
//! `hexasphere` crate), distributed near-uniformly on the sphere and located by
//! spatial search.
//!
//! This is the **only** module permitted to use the `hexasphere` crate. All
//! geodesic mesh generation lives here, behind the [`crate::subdivision`] seam.

use std::f64::consts::PI;

use super::{spherical_triangle_area, MeshData};
use crate::vertex::Vertex;
use crate::Vector3;
use anyhow::{Context, Result};
use glam::f32::Vec3A; // SIMD-aligned f32 vector; preferred over nalgebra here for tight loops
use hexasphere::AdjacencyBuilder;
use itertools::Itertools;

/// Subdivided icosphere mesh (the `hexasphere` crate type).
pub(crate) type IcoSphere = hexasphere::Subdivided<(), hexasphere::shapes::IcoSphereBase>;

const UNIT_SPHERE_AREA: f64 = 4.0 * PI;

/// Create an icosphere directly from a subdivision level.
///
/// Vertex count: N = 10 × (n_div + 1)² + 2.
pub fn make_icosphere_by_ndiv(n_div: usize) -> IcoSphere {
    IcoSphere::new(n_div, |_| ())
}

/// Create an icosphere with at least `min_points` surface vertices.
///
/// Vertex count: N = 10 × (n_divisions + 1)² + 2.
pub fn make_icosphere(min_points: usize) -> Result<IcoSphere> {
    let points_per_division = |n_div: usize| 10 * (n_div + 1) * (n_div + 1) + 2;
    let n_points = (0..200).map(points_per_division);

    let n_divisions = n_points
        .enumerate()
        .find(|(_, n)| *n >= min_points)
        .map(|(n_div, _)| n_div)
        .context("too many vertices")?;

    log::debug!(
        "Creating icosphere with {} divisions, {} vertices",
        n_divisions,
        points_per_division(n_divisions)
    );

    Ok(IcoSphere::new(n_divisions, |_| ()))
}

/// Get icosphere vertices as 3D vectors.
pub fn make_icosphere_vertices(min_points: usize) -> Result<Vec<Vector3>> {
    let icosphere = make_icosphere(min_points)?;
    Ok(extract_vertices(&icosphere))
}

/// Get icosphere vertices as nalgebra vectors.
pub fn extract_vertices(icosphere: &IcoSphere) -> Vec<Vector3> {
    icosphere
        .raw_points()
        .iter()
        .map(|p| Vector3::new(p.x as f64, p.y as f64, p.z as f64))
        .collect()
}

/// Extract vertices and neighbour lists from an icosphere.
pub fn make_vertices(icosphere: &IcoSphere) -> Vec<Vertex> {
    let vertex_positions = icosphere
        .raw_points()
        .iter()
        .map(|p| Vector3::new(p.x as f64, p.y as f64, p.z as f64));

    let indices = icosphere.get_all_indices();
    let mut builder = AdjacencyBuilder::new(icosphere.raw_points().len());
    builder.add_indices(indices.as_slice());
    let neighbors = builder.finish().iter().map(|i| i.to_vec()).collect_vec();

    assert_eq!(vertex_positions.len(), neighbors.len());

    vertex_positions
        .zip(neighbors)
        .map(|(pos, neighbors)| Vertex {
            pos,
            neighbors: neighbors
                .into_iter()
                .map(|i| u16::try_from(i).unwrap())
                .collect(),
        })
        .collect()
}

/// Build the geodesic mesh at subdivision level `n_div` — vertices, weights, and
/// neighbors — from a **single** adjacency pass (consolidates what used to be
/// separate `make_vertices` + `make_weights` calls, each building adjacency).
pub(crate) fn build_mesh(n_div: usize) -> MeshData {
    let ico = make_icosphere_by_ndiv(n_div);
    let points = ico.raw_points();
    let mut builder = AdjacencyBuilder::new(points.len());
    builder.add_indices(&ico.get_all_indices());
    let adjacency: Vec<Vec<usize>> = builder.finish().iter().map(|n| n.to_vec()).collect();

    let unit = unit_points(points);
    let mut vertices: Vec<[f64; 3]> = unit.iter().map(|v| [v.x, v.y, v.z]).collect();
    let mut neighbors: Vec<Vec<u16>> = adjacency
        .iter()
        .map(|nbrs| nbrs.iter().map(|&i| i as u16).collect())
        .collect();
    let mut weights = weights_from_adjacency(&unit, &adjacency);

    // BFS reorder for search-locator (FaceGrid) cache locality. Geodesic-specific:
    // schemes with a closed-form locator (lattice) keep their natural order instead.
    let n_vertices = vertices.len();
    let perm = crate::flat::bfs_vertex_permutation(&neighbors);
    // Weights ride along as per-vertex data, so they follow their vertices.
    crate::flat::apply_vertex_permutation(
        &perm,
        &mut vertices,
        &mut neighbors,
        &mut weights,
        n_vertices,
        1,
    );

    MeshData {
        vertices,
        weights,
        neighbors,
    }
}

/// Per-vertex area weights normalized to fluctuate around 1.
pub fn make_weights(icosphere: &IcoSphere) -> Vec<f64> {
    let points = icosphere.raw_points();
    let mut builder = AdjacencyBuilder::new(points.len());
    builder.add_indices(&icosphere.get_all_indices());
    let adjacency: Vec<Vec<usize>> = builder.finish().iter().map(|n| n.to_vec()).collect();
    weights_from_adjacency(&unit_points(points), &adjacency)
}

/// hexasphere's f32 points as f64 unit vectors: the mesh's vertices, and
/// what its weights are measured on.
fn unit_points(points: &[Vec3A]) -> Vec<Vector3> {
    points
        .iter()
        .map(|p| Vector3::new(p.x as f64, p.y as f64, p.z as f64).normalize())
        .collect()
}

/// Voronoi solid-angle weights (normalized so uniform = 1.0) from prebuilt
/// adjacency (each vertex's neighbors in fan order). In f64: f32 spherical
/// excess cancels badly on small triangles, and the sum drifted ~1e-4 off
/// 4π by level 6.
fn weights_from_adjacency(points: &[Vector3], adjacency: &[Vec<usize>]) -> Vec<f64> {
    let mut weights = Vec::with_capacity(points.len());
    for (i, neighbors) in adjacency.iter().enumerate() {
        let area: f64 = neighbors
            .iter()
            .circular_tuple_windows()
            .map(|(&j, &k)| spherical_triangle_area(&points[i], &points[j], &points[k]))
            .sum();
        weights.push(area / 3.0);
    }
    debug_assert_eq!(weights.len(), points.len());

    let total_area = weights.iter().sum::<f64>();
    debug_assert!(
        (total_area - UNIT_SPHERE_AREA).abs() < 1e-10,
        "{total_area}"
    );

    let ideal_vertex_area = UNIT_SPHERE_AREA / points.len() as f64;
    weights.iter_mut().for_each(|w| *w /= ideal_vertex_area);
    weights
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_icosphere_vertex_counts() {
        assert_eq!(make_icosphere_vertices(1).unwrap().len(), 12);
        assert_eq!(make_icosphere_vertices(13).unwrap().len(), 42);
        assert_eq!(make_icosphere_vertices(43).unwrap().len(), 92);
    }

    #[test]
    fn test_weights_sum_to_one() {
        let icosphere = make_icosphere(1).unwrap();
        let weights = make_weights(&icosphere);
        let min = weights.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = weights.iter().cloned().fold(0.0, f64::max);
        assert_relative_eq!(min, 1.0, epsilon = 1e-6);
        assert_relative_eq!(max, 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_spherical_face_area_octant() {
        let area = spherical_triangle_area(&Vector3::x(), &Vector3::y(), &Vector3::z());
        assert_relative_eq!(area, UNIT_SPHERE_AREA / 8.0, epsilon = 1e-14);
    }

    /// The weights tile the sphere: Σ area = 4π at every level, to f64
    /// precision. f32 spherical excess drifted past 1e-4 by level 6.
    #[test]
    fn weights_cover_the_sphere_at_every_level() {
        for level in 0..=10 {
            let mesh = build_mesh(level);
            let n = mesh.weights.len() as f64;
            let total = mesh.weights.iter().sum::<f64>() * UNIT_SPHERE_AREA / n;
            assert!(
                (total - UNIT_SPHERE_AREA).abs() < 1e-10,
                "level {level}: {total}"
            );
        }
    }

    /// The BFS reorder must carry each vertex's weight with it (issue #1).
    #[test]
    fn reordered_mesh_keeps_each_vertex_weight() {
        let mesh = build_mesh(3);
        let points: Vec<Vector3> = mesh.vertices.iter().map(|&v| Vector3::from(v)).collect();
        let adjacency: Vec<Vec<usize>> = mesh
            .neighbors
            .iter()
            .map(|n| n.iter().map(|&i| i as usize).collect())
            .collect();
        let expected = weights_from_adjacency(&points, &adjacency);
        for (w, e) in mesh.weights.iter().zip(&expected) {
            assert_relative_eq!(*w, *e, epsilon = 1e-12);
        }
    }
}
