//! Portable, flat representations of angular tables for file I/O and fast lookup.
//!
//! [`Table6DFlat`] and [`Table3DFlat`] store all data in contiguous vectors
//! (no nested Arc/OnceLock) for efficient serialization with bincode and
//! simple interpolation at runtime. Both are generic over `f32` and
//! [`half::f16`] for half-precision storage. Vertices are BFS-reordered
//! during construction to improve cache locality.

use crate::boltzmann::{combine, Interpolated};
use crate::ico::{Face, IcoTable2D, Table6D};
use crate::orient::Twist;
use crate::table::PaddedTable;
use crate::Vector3;
use anyhow::{ensure, Result};
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use get_size::GetSize;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::OnceLock;

/// The one encoding for files and bytes alike, so they stay interchangeable.
/// Matches the bincode 1 defaults used by tables written before this existed.
fn bincode_options(limit: u64) -> impl bincode::Options {
    use bincode::Options;
    bincode::options()
        .with_fixint_encoding()
        .allow_trailing_bytes()
        .with_limit(limit)
}

fn write_bincode(value: &impl Serialize, writer: impl Write) -> Result<()> {
    use bincode::Options;
    Ok(bincode_options(u64::MAX).serialize_into(writer, value)?)
}

fn read_bincode<T: DeserializeOwned>(reader: impl Read, limit: u64) -> Result<T> {
    use bincode::Options;
    Ok(bincode_options(limit).deserialize_from(reader)?)
}

/// bincode stops once the value is complete, so the decoder is drained after:
/// gzip checks its CRC only at end of stream, and it's the sole check on data.
fn read_gz_bincode<T: DeserializeOwned>(reader: impl Read, limit: u64) -> Result<T> {
    let mut decoder = GzDecoder::new(reader);
    let value = read_bincode(&mut decoder, limit)?;
    std::io::copy(&mut decoder, &mut std::io::sink())?;
    Ok(value)
}

/// Save a bincode-serializable value. A `.gz` suffix enables gzip compression.
pub(crate) fn save_bincode(value: &impl Serialize, path: &Path) -> Result<()> {
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    if path.extension().is_some_and(|ext| ext == "gz") {
        write_bincode(value, GzEncoder::new(file, Compression::default()))
    } else {
        write_bincode(value, file)
    }
}

/// Load a bincode-deserializable value. A `.gz` suffix enables gzip decompression.
/// No size cap: files are trusted (callers' consistency checks target corruption,
/// not hostile input), and a cap could reject large legitimate tables.
pub(crate) fn load_bincode<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let file = std::io::BufReader::new(std::fs::File::open(path)?);
    if path.extension().is_some_and(|ext| ext == "gz") {
        read_gz_bincode(file, u64::MAX)
    } else {
        read_bincode(file, u64::MAX)
    }
}

/// In-memory counterpart of [`save_bincode`] with gzip, for targets without files.
pub(crate) fn to_gz_bincode(value: &impl Serialize) -> Result<Vec<u8>> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    write_bincode(value, &mut encoder)?;
    Ok(encoder.finish()?)
}

/// Caps the decoded size of untrusted in-memory input, which a small gzip
/// stream could otherwise inflate until memory runs out (WASM has ≤ 4 GiB).
/// Memory use can be a few times the decoded size (Vec growth, wider in-memory
/// types), so this is set well below that limit but far above real tables.
const MAX_DECODED_BYTES: u64 = 1 << 30;

/// In-memory counterpart of [`load_bincode`] with gzip.
pub(crate) fn from_gz_bincode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    read_gz_bincode(bytes, MAX_DECODED_BYTES)
}

/// Project a 3D point onto one of 6 cube faces, returning `(face_id, u, w)`.
///
/// The cube face is determined by the dominant axis component. `u` and `w`
/// are the projected coordinates in [-1, 1] on that face.
pub(crate) fn cube_project(v: &[f64; 3]) -> (usize, f64, f64) {
    let (ax, ay, az) = (v[0].abs(), v[1].abs(), v[2].abs());
    let (face_id, u, w, d) = if ax >= ay && ax >= az {
        if v[0] > 0.0 {
            (0, v[1], v[2], v[0])
        } else {
            (1, -v[1], v[2], -v[0])
        }
    } else if ay >= az {
        if v[1] > 0.0 {
            (2, v[0], v[2], v[1])
        } else {
            (3, -v[0], v[2], -v[1])
        }
    } else if v[2] > 0.0 {
        (4, v[0], v[1], v[2])
    } else {
        (5, -v[0], v[1], -v[2])
    };
    (face_id, u / d, w / d)
}

/// Project a 3D point onto a specific cube face, returning `(u, w, d)`.
///
/// `d > 0` means the point is on the front side of the face.
fn cube_face_project(v: [f64; 3], face_id: usize) -> (f64, f64, f64) {
    match face_id {
        0 => (v[1], v[2], v[0]),
        1 => (-v[1], v[2], -v[0]),
        2 => (v[0], v[2], v[1]),
        3 => (-v[0], v[2], -v[1]),
        4 => (v[0], v[1], v[2]),
        5 => (-v[0], v[1], -v[2]),
        _ => unreachable!(),
    }
}

/// Extract all unique triangular faces from a mesh's neighbor adjacency.
///
/// Returns sorted vertex-index triples `[i, j, k]` with `i < j < k`.
pub(crate) fn extract_faces(neighbors: &[Vec<u16>]) -> Vec<[usize; 3]> {
    let n = neighbors.len();
    let mut faces = Vec::new();
    for i in 0..n {
        for &j16 in &neighbors[i] {
            let j = j16 as usize;
            if j <= i {
                continue;
            }
            for &k16 in &neighbors[i] {
                let k = k16 as usize;
                if k <= j {
                    continue;
                }
                if neighbors[j].contains(&k16) {
                    faces.push([i, j, k]);
                }
            }
        }
    }
    faces
}

/// A mesh face with its edge planes, scaled so `dir · n[k]` is the radial
/// barycentric weight of vertex `k` (before normalizing the three to sum 1).
/// One dot product per vertex then gives both containment and weights.
#[derive(Clone, Copy, Debug)]
struct EdgeFace {
    /// Vertex ids, ascending.
    face: [u16; 3],
    /// `n[k] = (v_{k+1} × v_{k+2}) / det[v0 v1 v2]`, so `v_j · n[k] = δ_jk`.
    n: [[f64; 3]; 3],
}

impl EdgeFace {
    fn new(face: [usize; 3], vertices: &[[f64; 3]]) -> Self {
        let v = face.map(|i| Vector3::from(vertices[i]));
        let det = v[0].dot(&v[1].cross(&v[2]));
        let n = [0, 1, 2].map(|k| {
            let c = v[(k + 1) % 3].cross(&v[(k + 2) % 3]) / det;
            [c.x, c.y, c.z]
        });
        Self {
            face: face.map(|i| i as u16),
            n,
        }
    }

    /// Unnormalized radial weights; all ≥ 0 iff `dir` lies in the face's cone.
    #[inline]
    fn weights(&self, dir: &[f64; 3]) -> [f64; 3] {
        self.n
            .map(|n| dir[0].mul_add(n[0], dir[1].mul_add(n[1], dir[2] * n[2])))
    }
}

// pack writes 3 ids, then 9 normal components.
const _: () = assert!(crate::subdivision::GPU_FACE_LEN == 12);

/// Radians. A direction this close to an edge's plane is on it to f64
/// resolution (~1e-16), so the opposite weight becomes exactly 0:
/// `boltzmann::combine` skips only zero weights, and a rounding residue on a
/// deep well would dominate a lookup on a vertex or edge. Judged by angle,
/// not weight size, so a small genuine weight (which a deep well can also
/// make dominant) survives. The GPU's ICOTABLE_EDGE_SNAP is the f32 twin.
const EDGE_SNAP: f64 = 1e-14;

/// Cells are padded by this (in gnomonic units) when binning faces, so
/// rounding in `cell_index`, f32 on the GPU, never sends a direction to a
/// cell missing its face.
const CELL_PAD: f64 = 1e-6;

/// Gnomonic coordinate in `[-1, 1]` to fractional cell index on a `g`-cell
/// axis: shared by binning and lookup so the two can't disagree.
#[inline]
fn cell_coord(x: f64, g: usize) -> f64 {
    x.mul_add(0.5, 0.5) * g as f64
}

/// Whether the 2D triangle `t` overlaps the axis-aligned box `[lo, hi]`
/// (separating-axis test: box axes, then the triangle's edge normals).
fn triangle_overlaps_box(t: &[[f64; 2]; 3], lo: [f64; 2], hi: [f64; 2]) -> bool {
    for axis in 0..2 {
        let min = t[0][axis].min(t[1][axis]).min(t[2][axis]);
        let max = t[0][axis].max(t[1][axis]).max(t[2][axis]);
        if max < lo[axis] || min > hi[axis] {
            return false;
        }
    }
    let corners = [lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]];
    for k in 0..3 {
        let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
        let normal = [b[1] - a[1], a[0] - b[0]];
        let side = |p: [f64; 2]| (p[0] - a[0]) * normal[0] + (p[1] - a[1]) * normal[1];
        // Orient so the triangle's third vertex is on the positive side.
        let sign = if side(c) < 0.0 { -1.0 } else { 1.0 };
        if corners.iter().all(|&p| sign * side(p) < 0.0) {
            return false;
        }
    }
    true
}

/// O(1) face and vertex lookup via cube-face projected grids.
///
/// - `locate(dir)`: each cell lists every mesh face overlapping it, with
///   edge planes inlined; the first face whose three edge-plane dots are
///   non-negative contains `dir`, and those dots are its radial weights.
/// - `find_nearest_vertex(dir)`: candidate-vertex scan in the cell.
///
/// Flat offset-indexed arrays (not Vec-of-Vec) keep each cell contiguous.
#[derive(Clone, Debug)]
pub(crate) struct FaceGrid {
    grid_size: usize,
    /// `vtx_offsets[i]..vtx_offsets[i+1]` indexes into `vertex_ids`.
    vtx_offsets: Vec<u32>,
    vertex_ids: Vec<u16>,
    /// `face_offsets[i]..face_offsets[i+1]` indexes into `cell_faces`.
    face_offsets: Vec<u32>,
    cell_faces: Vec<EdgeFace>,
    /// Vertex positions for nearest-vertex distance computation.
    vertices: Vec<[f64; 3]>,
    /// Lazy HalfTurn frame axes per vertex, for transported lookups.
    axes: OnceLock<Vec<Vector3>>,
}

impl FaceGrid {
    pub(crate) fn new(vertices: &[[f64; 3]], neighbors: &[Vec<u16>]) -> Self {
        let n = vertices.len();
        let grid_size = ((n as f64 / 6.0).sqrt() * 1.2).ceil() as usize;
        let grid_size = grid_size.max(2);
        let g = grid_size;
        let n_cells = 6 * g * g;

        let faces: Vec<EdgeFace> = extract_faces(neighbors)
            .into_iter()
            .map(|f| EdgeFace::new(f, vertices))
            .collect();

        // Bin faces by their gnomonic image, a straight-edged triangle on
        // each cube face they lie in front of.
        let cell_width = 2.0 / g as f64;
        let mut face_cells: Vec<Vec<u32>> = vec![Vec::new(); n_cells];
        for (fi, f) in faces.iter().enumerate() {
            for cube in 0..6 {
                let projected = f
                    .face
                    .map(|vi| cube_face_project(vertices[vi as usize], cube));
                // The cube face sees the pyramid d ≥ |u|, d ≥ |w|. A face's
                // cone is its vertices' span, so if all three lie outside one
                // side plane, so does the whole face.
                const SIDES: [(usize, f64); 4] = [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0)];
                let beyond = |&(axis, sign): &(usize, f64)| {
                    let side = |p: &(f64, f64, f64)| p.2 - sign * [p.0, p.1][axis];
                    projected.iter().all(|p| side(p) < -CELL_PAD)
                };
                if SIDES.iter().any(beyond) {
                    continue;
                }
                let cell_range = |lo: f64, hi: f64| {
                    let first = cell_coord(lo - CELL_PAD, g).floor().max(0.0) as usize;
                    let end = (cell_coord(hi + CELL_PAD, g).floor() + 1.0).clamp(0.0, g as f64);
                    first..end as usize
                };
                let (ci_range, cj_range, tri) = if projected.iter().all(|p| p.2 > 0.0) {
                    let tri = projected.map(|(u, w, d)| [u / d, w / d]);
                    let lo = |a: usize| tri[0][a].min(tri[1][a]).min(tri[2][a]);
                    let hi = |a: usize| tri[0][a].max(tri[1][a]).max(tri[2][a]);
                    (
                        cell_range(lo(0), hi(0)),
                        cell_range(lo(1), hi(1)),
                        Some(tri),
                    )
                } else if projected.iter().any(|p| p.2 > 0.0) {
                    // Straddles the cube face's horizon yet near its pyramid
                    // (only coarse meshes): the image is unbounded, so list
                    // it everywhere.
                    (0..g, 0..g, None)
                } else {
                    continue;
                };
                for ci in ci_range {
                    for cj in cj_range.clone() {
                        let overlaps = tri.as_ref().is_none_or(|t| {
                            let lo = [ci, cj].map(|c| c as f64 * cell_width - 1.0 - CELL_PAD);
                            let hi = [ci, cj].map(|c| (c + 1) as f64 * cell_width - 1.0 + CELL_PAD);
                            triangle_overlaps_box(t, lo, hi)
                        });
                        if overlaps {
                            face_cells[cube * g * g + ci * g + cj].push(fi as u32);
                        }
                    }
                }
            }
        }
        // A closed mesh covers every cell; one that doesn't (a malformed
        // file) gets every face rather than an empty list `locate` can't use.
        for cell in face_cells.iter_mut().filter(|c| c.is_empty()) {
            *cell = (0..faces.len() as u32).collect();
        }
        let mut face_offsets = Vec::with_capacity(n_cells + 1);
        let mut cell_faces = Vec::new();
        for cell in &face_cells {
            face_offsets.push(cell_faces.len() as u32);
            cell_faces.extend(cell.iter().map(|&fi| faces[fi as usize]));
        }
        face_offsets.push(cell_faces.len() as u32);

        // Bin vertices into grid cells with margin-1 overlap
        let mut vtx_cells: Vec<Vec<u16>> = vec![Vec::new(); n_cells];
        for (vi, v) in vertices.iter().enumerate() {
            for face_id in 0..6 {
                let (u, w, d) = cube_face_project(*v, face_id);
                if d <= 0.0 {
                    continue;
                }
                let (u, w) = (u / d, w / d);
                let ci = ((u.mul_add(0.5, 0.5)) * g as f64) as isize;
                let cj = ((w.mul_add(0.5, 0.5)) * g as f64) as isize;
                for di in -1..=1isize {
                    for dj in -1..=1isize {
                        let ci2 = ci + di;
                        let cj2 = cj + dj;
                        if ci2 >= 0 && ci2 < g as isize && cj2 >= 0 && cj2 < g as isize {
                            let idx = face_id * g * g + ci2 as usize * g + cj2 as usize;
                            let cell = &mut vtx_cells[idx];
                            if !cell.contains(&(vi as u16)) {
                                cell.push(vi as u16);
                            }
                        }
                    }
                }
            }
        }

        // Flatten vtx_cells into offset-indexed arrays
        let mut vtx_offsets = Vec::with_capacity(n_cells + 1);
        let mut vertex_ids_flat = Vec::new();
        for cell in &vtx_cells {
            vtx_offsets.push(vertex_ids_flat.len() as u32);
            vertex_ids_flat.extend_from_slice(cell);
        }
        vtx_offsets.push(vertex_ids_flat.len() as u32);

        Self {
            grid_size,
            vtx_offsets,
            vertex_ids: vertex_ids_flat,
            face_offsets,
            cell_faces,
            vertices: vertices.to_vec(),
            axes: OnceLock::new(),
        }
    }

    /// `dir`'s located face with its vertices' positions and HalfTurn axes.
    pub(crate) fn stencil(&self, dir: &Vector3) -> crate::transport::Stencil {
        let axes = self
            .axes
            .get_or_init(|| crate::orient::vertex_axes(&self.vertices));
        crate::transport::Stencil::new(self.locate(dir), &self.vertices, axes)
    }

    /// Resolve a direction (any length) to its grid cell index.
    fn cell_index(&self, dir: &Vector3) -> usize {
        let (face_id, u, w) = cube_project(&[dir.x, dir.y, dir.z]);
        let g = self.grid_size;
        let ci = cell_coord(u, g).clamp(0.0, g as f64 - 1.0) as usize;
        let cj = cell_coord(w, g).clamp(0.0, g as f64 - 1.0) as usize;
        face_id * g * g + ci * g + cj
    }

    /// The faces listed for one cell.
    fn faces_in_cell(&self, cell_idx: usize) -> &[EdgeFace] {
        let start = self.face_offsets[cell_idx] as usize;
        let end = self.face_offsets[cell_idx + 1] as usize;
        &self.cell_faces[start..end]
    }

    /// Find the nearest vertex in a grid cell to a normalized direction.
    fn nearest_in_cell(&self, dir: &Vector3, cell_idx: usize) -> usize {
        let start = self.vtx_offsets[cell_idx] as usize;
        let end = self.vtx_offsets[cell_idx + 1] as usize;
        self.vertex_ids[start..end]
            .iter()
            .map(|&vi| {
                let vi = vi as usize;
                let v = &self.vertices[vi];
                let d = (dir.x - v[0]).powi(2) + (dir.y - v[1]).powi(2) + (dir.z - v[2]).powi(2);
                (vi, d)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("grid cell must not be empty")
            .0
    }

    /// Containing face (ids ascending) and radial barycentric weights.
    ///
    /// Weights are the ray–plane ones, as the lattice's: continuous across
    /// edges, and independent of `dir`'s length. If rounding puts `dir`
    /// outside every listed face, the face it is least outside wins.
    pub(crate) fn locate(&self, dir: &Vector3) -> (Face, [f64; 3]) {
        let p = [dir.x, dir.y, dir.z];
        let faces = self.faces_in_cell(self.cell_index(dir));
        let (mut best, mut best_d, mut best_m) = (0, [0.0; 3], f64::NEG_INFINITY);
        for (i, f) in faces.iter().enumerate() {
            let d = f.weights(&p);
            let m = d[0].min(d[1]).min(d[2]);
            if m > best_m {
                (best, best_d, best_m) = (i, d, m);
                if m >= 0.0 {
                    break;
                }
            }
        }
        let face = &faces[best];
        let d: [f64; 3] = std::array::from_fn(|k| {
            let n = face.n[k];
            let n2 = n[0].mul_add(n[0], n[1].mul_add(n[1], n[2] * n[2]));
            let x = best_d[k];
            // x / |n| is the sine of dir's angle to the opposite edge's plane.
            if x > 0.0 && x * x > EDGE_SNAP * EDGE_SNAP * n2 * dir.norm_squared() {
                x
            } else {
                0.0
            }
        });
        let inv = 1.0 / (d[0] + d[1] + d[2]);
        (face.face.map(usize::from), d.map(|x| x * inv))
    }

    /// Appends this grid to the GPU buffers (see [`crate::gpu`] for the
    /// layout) and returns the level record: vertex count, grid size, then
    /// the word offsets of cell vertex starts, cell vertex ids, cell face
    /// starts and face records, and the float offset of the vertex
    /// positions. A face record is 3 vertex ids then its 3 edge normals as
    /// f32 bits (12 words).
    pub(crate) fn pack(&self, words: &mut Vec<u32>) -> [u32; crate::subdivision::GPU_LEVEL_FIELDS] {
        let mut append = |values: &mut dyn Iterator<Item = u32>| {
            let offset = words.len() as u32;
            words.extend(values);
            offset
        };
        let cells = append(&mut self.vtx_offsets.iter().copied());
        let cell_vertices = append(&mut self.vertex_ids.iter().map(|&v| v as u32));
        let cell_faces = append(&mut self.face_offsets.iter().copied());
        // Normals as f32 bits: the locator needs full precision whatever the energies'.
        let faces = append(&mut self.cell_faces.iter().flat_map(|f| {
            let ids = f.face.map(u32::from);
            let normals = f.n.as_flattened().iter().map(|&x| (x as f32).to_bits());
            ids.into_iter().chain(normals)
        }));
        let positions = append(
            &mut self
                .vertices
                .iter()
                .flatten()
                .map(|&x| (x as f32).to_bits()),
        );
        let n_vertices = self.vertices.len() as u32;
        let grid = self.grid_size as u32;
        [
            n_vertices,
            grid,
            cells,
            cell_vertices,
            cell_faces,
            faces,
            positions,
        ]
    }

    /// Find the nearest vertex to a direction.
    ///
    /// O(1) grid lookup + small candidate scan.
    pub(crate) fn find_nearest_vertex(&self, dir: &Vector3) -> usize {
        let dir = dir.normalize();
        self.nearest_in_cell(&dir, self.cell_index(&dir))
    }
}

/// Every face with the inverse of its vertex matrix, for the reference.
#[cfg(test)]
fn reference_faces(
    vertices: &[[f64; 3]],
    neighbors: &[Vec<u16>],
) -> Vec<(Face, nalgebra::Matrix3<f64>)> {
    extract_faces(neighbors)
        .into_iter()
        .map(|f| (f, reference_inverse(f, vertices)))
        .collect()
}

/// Inverse of face `f`'s vertex matrix (vertices as columns).
#[cfg(test)]
fn reference_inverse(f: Face, vertices: &[[f64; 3]]) -> nalgebra::Matrix3<f64> {
    let m = nalgebra::Matrix3::from_columns(&f.map(|i| Vector3::from(vertices[i])));
    m.try_inverse().expect("face is not degenerate")
}

/// `b` with `Σ b_k v_k = dir`: all ≥ 0 iff the face contains `dir`.
/// Unnormalized, since a face behind `dir` has all three negative.
#[cfg(test)]
fn reference_solve(inverse: &nalgebra::Matrix3<f64>, dir: &Vector3) -> [f64; 3] {
    let b = inverse * dir;
    [b.x, b.y, b.z]
}

/// [`reference_solve`] for one face of the mesh.
#[cfg(test)]
fn reference_weights(dir: &Vector3, f: Face, vertices: &[[f64; 3]]) -> [f64; 3] {
    reference_solve(&reference_inverse(f, vertices), dir)
}

/// Containing face and radial weights by brute force over every face, with
/// weights from solving `Σ b_k v_k ∥ dir` directly: an independent check of
/// [`FaceGrid::locate`]. Ties on an edge go to the face least outside.
#[cfg(test)]
fn reference_locate(dir: &Vector3, faces: &[(Face, nalgebra::Matrix3<f64>)]) -> (Face, [f64; 3]) {
    let min = |w: &[f64; 3]| w[0].min(w[1]).min(w[2]);
    let (f, b) = faces
        .iter()
        .map(|(f, inv)| (*f, reference_solve(inv, dir)))
        .max_by(|a, b| min(&a.1).total_cmp(&min(&b.1)))
        .expect("mesh has faces");
    let sum = b[0] + b[1] + b[2];
    (f, b.map(|x| x / sum))
}

/// Extract normalized vertex positions and neighbor lists from an `IcoTable2D`.
fn extract_mesh<T: Clone + GetSize>(ico: &IcoTable2D<T>) -> (Vec<[f64; 3]>, Vec<Vec<u16>>) {
    let vertices = ico
        .iter_positions()
        .map(|p| <[f64; 3]>::from(p.normalize()))
        .collect();
    let neighbors = ico.iter_vertices().map(|v| v.neighbors.clone()).collect();
    (vertices, neighbors)
}

/// Single term in a tail correction: `coefficient * exp(-kappa * r) / r^power`.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TailCorrectionTerm {
    /// Pre-exponential coefficient.
    pub coefficient: f64,
    /// Screening parameter (inverse length).
    pub kappa: f64,
    /// Power of r in the denominator.
    pub power: u32,
}

/// Point group symmetry of the molecule pair used to generate a table.
#[derive(Default, Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum PointGroup {
    /// No exploitable symmetry (hetero-dimer or unknown).
    #[default]
    Asymmetric,
    /// Homo-dimer exchange symmetry: E(A,B) = E(B,A). Off the grid the two
    /// lookup orders still differ; [`crate::lookup::Lookup6D::pair_energy`]
    /// combines them.
    Exchange,
    /// Homo-dimer in [`Twist::HalfTurn`] coordinates, where exchange only
    /// swaps the directions, with symmetric slabs. One lookup suffices.
    /// Appended so that existing bincode tables keep their variant indices.
    ///
    /// `pair_energy` trusts the slabs to be symmetric. Loading, saving and
    /// GPU packing check it; a table built in memory should call
    /// `validate_metadata` once before use.
    ExchangeHalfTurn,
}

impl PointGroup {
    /// A homo-dimer table, in either twist convention. Test this rather than
    /// `== Exchange`, which misses [`Self::ExchangeHalfTurn`].
    pub fn is_exchange(&self) -> bool {
        matches!(self, Self::Exchange | Self::ExchangeHalfTurn)
    }

    /// Whether lookups assume symmetric slabs, E(ω, a, b) = E(ω, b, a), so
    /// loading and saving must check them.
    pub(crate) fn needs_symmetric_slabs(&self) -> bool {
        self.is_exchange() && self.twist() == Twist::HalfTurn
    }

    /// The twist convention the table's coordinates were generated in.
    pub fn twist(&self) -> Twist {
        match self {
            Self::Asymmetric | Self::Exchange => Twist::Legacy,
            Self::ExchangeHalfTurn => Twist::HalfTurn,
        }
    }
}

/// Optional metadata attached to a 6D table for tail corrections beyond the table cutoff.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct TableMetadata {
    /// Tail correction terms evaluated as sum of `C * exp(-κr) / r^p`.
    pub tail_terms: Vec<TailCorrectionTerm>,
    /// Net charges of the two molecules `[q_a, q_b]` in elementary charges.
    pub charges: Option<[f64; 2]>,
    /// Dipole moment magnitudes `[μ_a, μ_b]` in e·Å.
    pub dipole_moments: Option<[f64; 2]>,
    /// Temperature in Kelvin used during table generation.
    pub temperature: Option<f64>,
    /// Coulomb prefactor e²/(4πε₀εᵣ) in kJ·Å/mol/e², multiplied into all tail terms.
    pub electric_prefactor: Option<f64>,
    /// Point group symmetry of the molecule pair.
    /// Defaults to `Asymmetric` so tables generated before this field was added
    /// deserialize correctly without breaking the bincode format.
    #[serde(default)]
    pub point_group: PointGroup,
}

impl TableMetadata {
    /// Evaluate tail correction energy at distance `r`.
    pub fn tail_energy(&self, r: f64) -> f64 {
        if self.tail_terms.is_empty() {
            return 0.0;
        }
        let prefactor = self.electric_prefactor.unwrap_or(0.0);
        prefactor
            * self
                .tail_terms
                .iter()
                .map(|t| t.coefficient * (-t.kappa * r).exp() / r.powi(t.power as i32))
                .sum::<f64>()
    }

    /// Validate that tail correction metadata is self-consistent.
    pub fn validate(&self) -> Result<()> {
        if !self.tail_terms.is_empty() && self.electric_prefactor.is_none() {
            anyhow::bail!("tail correction terms present but electric_prefactor is missing");
        }
        // Tails decay (κ ≥ 0); anything else is corrupt data.
        for t in &self.tail_terms {
            let decays = t.kappa.is_finite() && t.kappa >= 0.0;
            anyhow::ensure!(
                decays && t.coefficient.is_finite(),
                "tail term {}·exp(−{}·r)/r^{} is not a decaying tail",
                t.coefficient,
                t.kappa,
                t.power
            );
        }
        Ok(())
    }
}

/// Flat, serializable 6D lookup table.
///
/// Layout: `data[r_idx * (n_omega * n_v * n_v) + omega_idx * (n_v * n_v) + vi * n_v + vj]`
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Table6DFlat<T: num_traits::Float> {
    /// Minimum radial distance.
    pub rmin: f64,
    /// Maximum radial distance.
    pub rmax: f64,
    /// Radial bin width.
    pub dr: f64,
    /// Number of radial bins.
    pub n_r: usize,
    /// Dihedral angle bin width (radians). Internal to the lookup machinery.
    omega_step: f64,
    /// Number of dihedral angle bins.
    pub n_omega: usize,
    /// Number of icosphere vertices.
    pub n_vertices: usize,
    /// Normalized unit-sphere vertex positions `[x, y, z]`. Lookup-internal mesh.
    vertices: Vec<[f64; 3]>,
    /// Neighbor indices per vertex. Lookup-internal mesh.
    neighbors: Vec<Vec<u16>>,
    /// Flat data array.
    pub data: Vec<T>,
    /// Optional metadata for tail corrections beyond the table cutoff.
    pub metadata: Option<TableMetadata>,
    /// Cached O(1) face/vertex locator, lazy-initialized on first lookup.
    #[serde(skip, default)]
    locator: OnceLock<FaceGrid>,
}

/// Leads every HalfTurn flat file. Readers before HalfTurn fail on its
/// variant, then try the metadata-free layout, which ignores trailing bytes
/// and would return the energies with the twist convention dropped. Read as
/// either layout, these words put u64::MAX where the vertex count goes, so
/// both decodes run out of file and fail. Other tables are written unmarked,
/// as older readers expect.
const HALF_TURN_MARK: [u64; 8] = [
    u64::from_le_bytes(*b"icotable"),
    u64::from_le_bytes(*b"halfturn"),
    1, // mark version
    0,
    0,
    0,
    0,
    u64::MAX,
];

/// Legacy layout without metadata — bincode is not self-describing, so adding
/// `metadata` changed the wire format and old files need a separate struct.
#[derive(Serialize, Deserialize)]
struct Table6DFlatLegacy<T: num_traits::Float> {
    rmin: f64,
    rmax: f64,
    dr: f64,
    n_r: usize,
    omega_step: f64,
    n_omega: usize,
    n_vertices: usize,
    vertices: Vec<[f64; 3]>,
    neighbors: Vec<Vec<u16>>,
    data: Vec<T>,
}

impl<T: num_traits::Float> From<Table6DFlatLegacy<T>> for Table6DFlat<T> {
    fn from(legacy: Table6DFlatLegacy<T>) -> Self {
        Self {
            rmin: legacy.rmin,
            rmax: legacy.rmax,
            dr: legacy.dr,
            n_r: legacy.n_r,
            omega_step: legacy.omega_step,
            n_omega: legacy.n_omega,
            n_vertices: legacy.n_vertices,
            vertices: legacy.vertices,
            neighbors: legacy.neighbors,
            data: legacy.data,
            metadata: None,
            locator: OnceLock::new(),
        }
    }
}

impl<T: num_traits::Float + Serialize + DeserializeOwned> Table6DFlat<T> {
    /// Save to a bincode file (gzip-compressed if path ends in `.gz`).
    /// Refuses a table its own `load` would reject.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate_metadata()?;
        if self.needs_symmetric_slabs() {
            save_bincode(&(HALF_TURN_MARK, self), path.as_ref())
        } else {
            save_bincode(self, path.as_ref())
        }
    }

    /// Load from a bincode file, falling back to legacy format without metadata.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let table = match load_bincode::<([u64; 8], Self)>(path) {
            Ok((mark, table)) if mark == HALF_TURN_MARK => {
                ensure!(table.needs_symmetric_slabs(), "marked file without a HalfTurn table");
                table
            }
            _ => {
                let table = match load_bincode::<Self>(path) {
                    Ok(table) => table,
                    Err(primary_err) => {
                        log::debug!("New format failed ({}), trying legacy format", primary_err);
                        load_bincode::<Table6DFlatLegacy<T>>(path)?.into()
                    }
                };
                // Only marked files are HalfTurn: see HALF_TURN_MARK.
                ensure!(!table.needs_symmetric_slabs(), "HalfTurn table without its file mark");
                table
            }
        };
        table.validate_metadata()?;
        Ok(table)
    }

    /// Validate that the metadata is self-consistent and that the data meets
    /// it: an [`PointGroup::ExchangeHalfTurn`] table needs symmetric slabs,
    /// which `pair_energy` trusts.
    pub fn validate_metadata(&self) -> Result<()> {
        if let Some(m) = &self.metadata {
            m.validate()?;
        }
        self.check_data_length()?;
        self.check_exchange_symmetry()
    }

    fn needs_symmetric_slabs(&self) -> bool {
        self.metadata
            .as_ref()
            .is_some_and(|m| m.point_group.needs_symmetric_slabs())
    }

    /// Lookup indexes n_r × n_omega slabs of n_vertices² values, and takes
    /// the dihedral bin `% n_omega`, so no dimension may be empty.
    fn check_data_length(&self) -> Result<()> {
        ensure!(
            self.n_r > 0 && self.n_omega > 0 && self.n_vertices > 0,
            "empty table grid: n_r {}, n_omega {}, n_vertices {}",
            self.n_r,
            self.n_omega,
            self.n_vertices
        );
        let expected = self
            .n_vertices
            .checked_mul(self.n_vertices)
            .and_then(|slab| slab.checked_mul(self.n_omega))
            .and_then(|r| r.checked_mul(self.n_r));
        ensure!(
            expected == Some(self.data.len()),
            "table holds {} values, its grid needs {:?}",
            self.data.len(),
            expected
        );
        Ok(())
    }

    fn check_exchange_symmetry(&self) -> Result<()> {
        if !self.needs_symmetric_slabs() {
            return Ok(());
        }
        let n = self.n_vertices;
        anyhow::ensure!(
            self.data.chunks(n * n).all(|slab| slab_is_symmetric(slab, n)),
            "exchange table has an asymmetric slab"
        );
        Ok(())
    }
}

/// Whether an n×n slab has E(a, b) = E(b, a) for every pair, comparing as
/// values (NaN as NaN), so either lookup order reads the same.
pub(crate) fn slab_is_symmetric<T: num_traits::Float>(slab: &[T], n: usize) -> bool {
    let same = |x: T, y: T| x == y || (x.is_nan() && y.is_nan());
    (0..n).all(|i| (i + 1..n).all(|j| same(slab[i * n + j], slab[j * n + i])))
}

/// Build a flat 6D table with element type `T`, converting each f64 value via `convert`.
fn build_flat_6d<T: num_traits::Float + Copy>(
    table: &Table6D,
    convert: impl Fn(f64) -> T,
) -> Result<Table6DFlat<T>> {
    let r_min = table.min_key();
    let r_max = table.max_key();
    let dr = table.key_step();
    let n_r = table.len() - 2;

    let first_omega_table = table.get(r_min)?;
    let omega_step = first_omega_table.key_step();
    let omega_min = first_omega_table.min_key();
    let n_omega = first_omega_table.len() - 2;

    let first_ico = first_omega_table.get(omega_min)?;
    let n_vertices = first_ico.len();
    let (mut vertices, mut neighbors) = extract_mesh(first_ico);

    let stride = n_omega * n_vertices * n_vertices;
    let zero = convert(0.0);
    let mut data = vec![zero; n_r * stride];

    for ri in 0..n_r {
        let r = (ri as f64).mul_add(dr, r_min);
        for oi in 0..n_omega {
            let omega = (oi as f64).mul_add(omega_step, omega_min);
            let ico4d = table.get_icospheres(r, omega)?;
            let base = ri * stride + oi * (n_vertices * n_vertices);
            for vi in 0..n_vertices {
                let inner = ico4d.get_data(vi).expect("missing 4D table entry");
                for vj in 0..n_vertices {
                    if let Some(val) = inner.get_data(vj) {
                        data[base + vi * n_vertices + vj] = convert(*val);
                    }
                }
            }
        }
    }

    let perm = bfs_vertex_permutation(&neighbors);
    apply_vertex_permutation(
        &perm,
        &mut vertices,
        &mut neighbors,
        &mut data,
        n_vertices,
        n_vertices,
    );

    Ok(Table6DFlat {
        rmin: r_min,
        rmax: r_max,
        dr,
        n_r,
        omega_step,
        n_omega,
        n_vertices,
        vertices,
        neighbors,
        data,
        metadata: None,
        locator: OnceLock::new(),
    })
}

impl TryFrom<&Table6D> for Table6DFlat<f32> {
    type Error = anyhow::Error;
    fn try_from(table: &Table6D) -> Result<Self> {
        build_flat_6d(table, |v| v as f32)
    }
}

impl TryFrom<&Table6D> for Table6DFlat<half::f16> {
    type Error = anyhow::Error;
    fn try_from(table: &Table6D) -> Result<Self> {
        build_flat_6d(table, half::f16::from_f64)
    }
}

impl<T: num_traits::Float + Into<f64>> Table6DFlat<T> {
    /// Resolve R/ω bins and icosphere faces for a given query point.
    #[allow(clippy::type_complexity)]
    fn resolve_bins(
        &self,
        r: f64,
        omega: f64,
        dir_a: &Vector3,
        dir_b: &Vector3,
    ) -> Option<(usize, Face, [f64; 3], Face, [f64; 3])> {
        if r < self.rmin || r > self.rmax {
            return None;
        }
        let ri = ((r - self.rmin) / self.dr + 0.5) as usize;
        let ri = ri.min(self.n_r.saturating_sub(1));
        let omega = omega.rem_euclid(std::f64::consts::TAU);
        let oi = (omega / self.omega_step + 0.5) as usize % self.n_omega;
        let base = ri * self.n_omega * self.n_vertices * self.n_vertices
            + oi * self.n_vertices * self.n_vertices;
        let grid = self
            .locator
            .get_or_init(|| FaceGrid::new(&self.vertices, &self.neighbors));
        let (face_a, bary_a) = grid.locate(dir_a);
        let (face_b, bary_b) = grid.locate(dir_b);
        Some((base, face_a, bary_a, face_b, bary_b))
    }

    fn is_half_turn(&self) -> bool {
        self.metadata
            .as_ref()
            .is_some_and(|m| m.point_group.twist() == Twist::HalfTurn)
    }

    /// HalfTurn lookup: the pose transported to each vertex pair, interpolated
    /// between ω bins (see [`crate::transport`]).
    fn transported(
        &self,
        r: f64,
        q: &crate::UnitQuaternion,
        dir_a: &Vector3,
        dir_b: &Vector3,
        beta: Option<f64>,
    ) -> Interpolated {
        if r < self.rmin || r > self.rmax {
            return Interpolated::exact(0.0);
        }
        let ri = (((r - self.rmin) / self.dr + 0.5) as usize).min(self.n_r.saturating_sub(1));
        let n = self.n_vertices;
        let grid = self
            .locator
            .get_or_init(|| FaceGrid::new(&self.vertices, &self.neighbors));
        let value = |oi: usize, va: usize, vb: usize| {
            self.data[((ri * self.n_omega + oi) * n + va) * n + vb].into()
        };
        crate::transport::lookup(
            q,
            (dir_a, &grid.stencil(dir_a)),
            (dir_b, &grid.stencil(dir_b)),
            (self.omega_step, self.n_omega),
            value,
            beta,
        )
    }

    /// Lookup value by nearest R/ω bin and barycentric interpolation on icospheres.
    pub(crate) fn lookup(&self, r: f64, omega: f64, dir_a: &Vector3, dir_b: &Vector3) -> f64 {
        if self.is_half_turn() {
            return self
                .transported(
                    r,
                    &crate::orient::half_turn_relative(
                        omega,
                        &dir_a.normalize(),
                        &dir_b.normalize(),
                    ),
                    dir_a,
                    dir_b,
                    None,
                )
                .energy;
        }
        let (base, face_a, bary_a, face_b, bary_b) = match self.resolve_bins(r, omega, dir_a, dir_b)
        {
            Some(v) => v,
            None => return 0.0,
        };
        let mut result = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                let idx = base + face_a[i] * self.n_vertices + face_b[j];
                let val: f64 = self.data[idx].into();
                result += bary_a[i] * val * bary_b[j];
            }
        }
        result
    }

    /// Boltzmann-weighted interpolation: interpolate exp(-beta*u) then invert.
    ///
    /// Linear interpolation of a convex energy surface overestimates (Jensen's
    /// inequality). By interpolating the Boltzmann factor instead, we avoid
    /// this systematic bias at repulsive contacts. `beta` must be positive.
    pub(crate) fn lookup_boltzmann(
        &self,
        r: f64,
        omega: f64,
        dir_a: &Vector3,
        dir_b: &Vector3,
        beta: f64,
    ) -> Interpolated {
        debug_assert!(beta > 0.0, "beta must be positive, got {beta}");
        if self.is_half_turn() {
            return self.transported(
                r,
                &crate::orient::half_turn_relative(omega, &dir_a.normalize(), &dir_b.normalize()),
                dir_a,
                dir_b,
                Some(beta),
            );
        }
        let (base, face_a, bary_a, face_b, bary_b) = match self.resolve_bins(r, omega, dir_a, dir_b)
        {
            Some(v) => v,
            None => return Interpolated::exact(0.0),
        };

        let mut weights = [0.0f64; 9];
        let mut parts = [Interpolated::exact(0.0); 9];
        for i in 0..3 {
            for j in 0..3 {
                weights[i * 3 + j] = bary_a[i] * bary_b[j];
                parts[i * 3 + j] = Interpolated::exact(
                    self.data[base + face_a[i] * self.n_vertices + face_b[j]].into(),
                );
            }
        }
        combine(&weights, &parts, beta)
    }
}

impl<T: num_traits::Float> crate::lookup::TabulatedInteraction for Table6DFlat<T> {
    fn r_range(&self) -> (f64, f64) {
        (self.rmin, self.rmax)
    }
    fn metadata(&self) -> Option<&TableMetadata> {
        self.metadata.as_ref()
    }
}

impl<T: num_traits::Float + Into<f64>> crate::lookup::Lookup6D for Table6DFlat<T> {
    fn interpolate_relative(
        &self,
        r: f64,
        q: &crate::UnitQuaternion,
        dir_a: &Vector3,
        dir_b: &Vector3,
        beta: Option<f64>,
    ) -> Interpolated {
        debug_assert!(self.is_half_turn(), "a HalfTurn table's lookup");
        self.transported(r, q, dir_a, dir_b, beta)
    }

    fn interpolate(
        &self,
        r: f64,
        omega: f64,
        dir_a: &Vector3,
        dir_b: &Vector3,
        beta: Option<f64>,
    ) -> Interpolated {
        match beta {
            Some(beta) => self.lookup_boltzmann(r, omega, dir_a, dir_b, beta),
            None => Interpolated::exact(self.lookup(r, omega, dir_a, dir_b)),
        }
    }
}

/// BFS traversal from vertex 0, returning a permutation `old_index → new_index`.
pub(crate) fn bfs_vertex_permutation(neighbors: &[Vec<u16>]) -> Vec<usize> {
    let n = neighbors.len();
    let mut new_of_old = vec![usize::MAX; n];
    let mut queue = VecDeque::with_capacity(n);
    let mut next_id = 0;

    new_of_old[0] = 0;
    next_id += 1;
    queue.push_back(0usize);

    while let Some(old) = queue.pop_front() {
        for &nb in &neighbors[old] {
            let nb = nb as usize;
            if new_of_old[nb] == usize::MAX {
                new_of_old[nb] = next_id;
                next_id += 1;
                queue.push_back(nb);
            }
        }
    }
    debug_assert!(
        new_of_old.iter().all(|&p| p != usize::MAX),
        "disconnected vertex graph: not all vertices reachable from vertex 0"
    );
    new_of_old
}

/// Reorder vertices, neighbors, and data in-place according to a vertex permutation.
///
/// `entries_per_vertex` is 1 for 3D tables or `n_v` for 6D tables (where each
/// slab has `n_v * n_v` entries indexed by two vertex indices).
pub(crate) fn apply_vertex_permutation<T: Copy>(
    perm: &[usize],
    vertices: &mut [[f64; 3]],
    neighbors: &mut [Vec<u16>],
    data: &mut [T],
    n_v: usize,
    entries_per_vertex: usize,
) {
    debug_assert_eq!(perm.len(), n_v);

    // Inverse permutation: old_of_new[new] = old
    let mut old_of_new = vec![0usize; n_v];
    for (old, &new) in perm.iter().enumerate() {
        old_of_new[new] = old;
    }

    // In-place cycle-following for vertices
    let mut done = vec![false; n_v];
    for start in 0..n_v {
        if done[start] || old_of_new[start] == start {
            done[start] = true;
            continue;
        }
        let mut cur = start;
        let tmp_v = vertices[start];
        let tmp_n = std::mem::take(&mut neighbors[start]);
        loop {
            let src = old_of_new[cur];
            if src == start {
                vertices[cur] = tmp_v;
                neighbors[cur] = tmp_n;
                done[cur] = true;
                break;
            }
            vertices[cur] = vertices[src];
            neighbors[cur] = std::mem::take(&mut neighbors[src]);
            done[cur] = true;
            cur = src;
        }
    }

    // Remap neighbor indices to new IDs
    for nbrs in neighbors.iter_mut() {
        for nb in nbrs.iter_mut() {
            *nb = perm[*nb as usize] as u16;
        }
    }

    // Reorder data slabs — requires a clone since 6D rows are interleaved
    let slab_size = entries_per_vertex * n_v;
    let n_slabs = data.len() / slab_size;
    let old_data = data.to_vec();
    if entries_per_vertex == n_v {
        for s in 0..n_slabs {
            let base = s * slab_size;
            for ni in 0..n_v {
                let oi = old_of_new[ni];
                for nj in 0..n_v {
                    data[base + ni * n_v + nj] = old_data[base + oi * n_v + old_of_new[nj]];
                }
            }
        }
    } else {
        for s in 0..n_slabs {
            let base = s * n_v;
            for ni in 0..n_v {
                data[base + ni] = old_data[base + old_of_new[ni]];
            }
        }
    }
}

/// Projected barycentric coordinates (Ericson, "Real-Time Collision Detection", p141-142).
///
/// Used by `IcoTable2D::barycentric`; flat tables use radial weights
/// (see `FaceGrid::locate`).
pub(crate) fn projected_barycentric(
    p: &Vector3,
    a: &Vector3,
    b: &Vector3,
    c: &Vector3,
) -> [f64; 3] {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(&ap);
    let d2 = ac.dot(&ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let bp = p - b;
    let d3 = ab.dot(&bp);
    let d4 = ac.dot(&bp);
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    let vc = d1.mul_add(d4, -(d3 * d2));
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [1.0 - v, v, 0.0];
    }
    let cp = p - c;
    let d5 = ab.dot(&cp);
    let d6 = ac.dot(&cp);
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }
    let vb = d5.mul_add(d2, -(d1 * d6));
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [1.0 - w, 0.0, w];
    }
    let va = d3.mul_add(d6, -(d5 * d4));
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [0.0, 1.0 - w, w];
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    [1.0 - v - w, v, w]
}

/// Flat, serializable 3D lookup table for rigid body + single atom interactions.
///
/// Layout: `data[r_idx * n_vertices + vi]`
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Table3DFlat<T: num_traits::Float> {
    /// Minimum radial distance.
    pub rmin: f64,
    /// Maximum radial distance.
    pub rmax: f64,
    /// Radial bin width.
    pub dr: f64,
    /// Number of radial bins.
    pub n_r: usize,
    /// Number of icosphere vertices.
    pub n_vertices: usize,
    /// Normalized unit-sphere vertex positions `[x, y, z]`. Lookup-internal mesh.
    vertices: Vec<[f64; 3]>,
    /// Neighbor indices per vertex. Lookup-internal mesh.
    neighbors: Vec<Vec<u16>>,
    /// Flat data array.
    pub data: Vec<T>,
    /// Cached O(1) face/vertex locator, lazy-initialized on first lookup.
    #[serde(skip, default)]
    locator: OnceLock<FaceGrid>,
}

impl<T: num_traits::Float + Serialize + DeserializeOwned> Table3DFlat<T> {
    /// Save to a bincode file (gzip-compressed if path ends in `.gz`).
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        save_bincode(self, path.as_ref())
    }
    /// Load from a bincode file (gzip-decompressed if path ends in `.gz`).
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        load_bincode(path.as_ref())
    }
}

/// Build a flat 3D table with element type `T`, converting each f64 value via `convert`.
fn build_flat_3d<T: num_traits::Float + Copy>(
    table: &PaddedTable<IcoTable2D<f64>>,
    convert: impl Fn(f64) -> T,
) -> Result<Table3DFlat<T>> {
    let r_min = table.min_key();
    let r_max = table.max_key();
    let dr = table.key_step();
    let n_r = table.len() - 2;

    let first_ico = table.get(r_min)?;
    let n_vertices = first_ico.len();
    let (mut vertices, mut neighbors) = extract_mesh(first_ico);

    let zero = convert(0.0);
    let mut data = vec![zero; n_r * n_vertices];

    for ri in 0..n_r {
        let r = (ri as f64).mul_add(dr, r_min);
        let ico = table.get(r)?;
        for (vi, val) in ico.vertex_data().enumerate() {
            data[ri * n_vertices + vi] = convert(*val);
        }
    }

    let perm = bfs_vertex_permutation(&neighbors);
    apply_vertex_permutation(
        &perm,
        &mut vertices,
        &mut neighbors,
        &mut data,
        n_vertices,
        1,
    );

    Ok(Table3DFlat {
        rmin: r_min,
        rmax: r_max,
        dr,
        n_r,
        n_vertices,
        vertices,
        neighbors,
        data,
        locator: OnceLock::new(),
    })
}

impl TryFrom<&PaddedTable<IcoTable2D<f64>>> for Table3DFlat<f32> {
    type Error = anyhow::Error;
    fn try_from(table: &PaddedTable<IcoTable2D<f64>>) -> Result<Self> {
        build_flat_3d(table, |v| v as f32)
    }
}

impl TryFrom<&PaddedTable<IcoTable2D<f64>>> for Table3DFlat<half::f16> {
    type Error = anyhow::Error;
    fn try_from(table: &PaddedTable<IcoTable2D<f64>>) -> Result<Self> {
        build_flat_3d(table, half::f16::from_f64)
    }
}

impl<T: num_traits::Float + Into<f64>> Table3DFlat<T> {
    /// Lookup value by nearest R bin and barycentric interpolation on icosphere.
    pub(crate) fn lookup(&self, r: f64, direction: &Vector3) -> f64 {
        if r < self.rmin || r > self.rmax {
            return 0.0;
        }
        let ri = ((r - self.rmin) / self.dr + 0.5) as usize;
        let ri = ri.min(self.n_r.saturating_sub(1));

        let grid = self
            .locator
            .get_or_init(|| FaceGrid::new(&self.vertices, &self.neighbors));
        let (face, bary) = grid.locate(direction);
        let base = ri * self.n_vertices;

        let mut result = 0.0;
        for i in 0..3 {
            let val: f64 = self.data[base + face[i]].into();
            result += bary[i] * val;
        }
        result
    }

    /// Boltzmann-weighted interpolation over the three stencil vertices.
    ///
    /// Interpolating `exp(-beta*u)` and inverting avoids the Jensen-inequality
    /// bias of linear interpolation on a convex energy surface (mirrors
    /// [`Table6DFlat::lookup_boltzmann`]). `beta` must be positive.
    pub(crate) fn lookup_boltzmann(&self, r: f64, direction: &Vector3, beta: f64) -> Interpolated {
        debug_assert!(beta > 0.0, "beta must be positive, got {beta}");
        if r < self.rmin || r > self.rmax {
            return Interpolated::exact(0.0);
        }
        let ri = ((r - self.rmin) / self.dr + 0.5) as usize;
        let ri = ri.min(self.n_r.saturating_sub(1));

        let grid = self
            .locator
            .get_or_init(|| FaceGrid::new(&self.vertices, &self.neighbors));
        let (face, bary) = grid.locate(direction);
        let base = ri * self.n_vertices;

        let parts = face.map(|vi| Interpolated::exact(self.data[base + vi].into()));
        combine(&bary, &parts, beta)
    }
}

impl<T: num_traits::Float> crate::lookup::TabulatedInteraction for Table3DFlat<T> {
    fn r_range(&self) -> (f64, f64) {
        (self.rmin, self.rmax)
    }
}

impl<T: num_traits::Float + Into<f64>> crate::lookup::Lookup3D for Table3DFlat<T> {
    fn interpolate(&self, r: f64, dir: &Vector3, beta: Option<f64>) -> Interpolated {
        match beta {
            Some(beta) => self.lookup_boltzmann(r, dir, beta),
            None => Interpolated::exact(self.lookup(r, dir)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lookup::TabulatedInteraction;

    fn make_test_mesh(min_points: usize) -> (usize, Vec<[f64; 3]>, Vec<Vec<u16>>) {
        let ico = IcoTable2D::<f64>::from_min_points(min_points).unwrap();
        let (vertices, neighbors) = extract_mesh(&ico);
        (ico.len(), vertices, neighbors)
    }

    /// Build a small table from a real icosphere for lookup testing.
    fn make_test_table(min_points: usize, n_r: usize, n_omega: usize) -> Table6DFlat<f32> {
        let (n_v, vertices, neighbors) = make_test_mesh(min_points);
        let rmin = 5.0;
        let dr = 1.0;
        let rmax = rmin + (n_r as f64) * dr;
        let omega_step = std::f64::consts::TAU / n_omega as f64;

        // Fill with constant 42.0 so lookup should return ~42 for any query
        let data = vec![42.0f32; n_r * n_omega * n_v * n_v];
        Table6DFlat {
            rmin,
            rmax,
            dr,
            n_r,
            omega_step,
            n_omega,
            n_vertices: n_v,
            vertices,
            neighbors,
            data,
            metadata: None,
            locator: OnceLock::new(),
        }
    }

    #[test]
    fn lookup6d_trait_dispatch_matches_inherent() {
        use crate::lookup::Lookup6D;
        let table = make_test_table(42, 3, 4);
        let dir = Vector3::new(1.0, 0.0, 0.0);
        let r = table.rmin + 1.0;

        // Trait `lookup(..., None)` equals the inherent linear lookup; generic
        // and `dyn` dispatch agree — the abstraction adds no behavior.
        let inherent = table.lookup(r, 0.0, &dir, &dir);
        assert_eq!(inherent, Lookup6D::lookup(&table, r, 0.0, &dir, &dir, None));

        fn via_generic<L: Lookup6D>(t: &L, r: f64, d: &Vector3) -> f64 {
            t.lookup(r, 0.0, d, d, None)
        }
        let dyn_ref: &dyn Lookup6D = &table;
        assert_eq!(
            via_generic(&table, r, &dir),
            dyn_ref.lookup(r, 0.0, &dir, &dir, None)
        );

        // Boltzmann path reachable via `Some(beta)`; accessor matches the fields.
        assert_eq!(
            Lookup6D::lookup(&table, r, 0.0, &dir, &dir, Some(1.0)),
            table.lookup_boltzmann(r, 0.0, &dir, &dir, 1.0).energy
        );
        assert_eq!(table.r_range(), (table.rmin, table.rmax));
    }

    #[test]
    fn lookup_constant_table() {
        let table = make_test_table(1, 5, 8);
        // Any direction inside the R range should return ~42
        let dir_a = Vector3::new(1.0, 0.0, 0.0);
        let dir_b = Vector3::new(0.0, 1.0, 0.0);
        let e = table.lookup(7.0, 1.0, &dir_a, &dir_b);
        assert!((e - 42.0).abs() < 1e-4, "Expected ~42, got {}", e);
        // Different directions should also give 42
        let dir_c = Vector3::new(1.0, 1.0, 1.0).normalize();
        let e2 = table.lookup(6.5, 3.0, &dir_c, &dir_a);
        assert!((e2 - 42.0).abs() < 1e-4, "Expected ~42, got {}", e2);
    }

    #[test]
    fn boltzmann_lookup_constant_table() {
        let table = make_test_table(1, 5, 8);
        let dir_a = Vector3::new(1.0, 0.0, 0.0);
        let dir_b = Vector3::new(0.0, 1.0, 0.0);
        // Constant table: Boltzmann lookup should also return ~42 for any beta
        let e = table.lookup_boltzmann(7.0, 1.0, &dir_a, &dir_b, 1.0).energy;
        assert!((e - 42.0).abs() < 1e-4, "Expected ~42, got {}", e);
        let e2 = table.lookup_boltzmann(7.0, 1.0, &dir_a, &dir_b, 0.5).energy;
        assert!((e2 - 42.0).abs() < 1e-4, "Expected ~42, got {}", e2);
    }

    #[test]
    fn boltzmann_vs_linear_convex() {
        // For a convex function, Boltzmann interpolation should give
        // lower (less biased) values than linear interpolation.
        let table = make_table_with_fn(1, |va, vb| 10.0 * (va - vb).norm());

        // Off-vertex direction: Boltzmann should be <= linear for convex data
        let dir_a = Vector3::new(1.0, 1.0, 1.0).normalize();
        let dir_b = Vector3::new(-1.0, 0.5, 0.3).normalize();
        let linear = table.lookup(6.0, 0.0, &dir_a, &dir_b);
        let boltz = table.lookup_boltzmann(6.0, 0.0, &dir_a, &dir_b, 1.0).energy;
        assert!(
            boltz <= linear + 1e-10,
            "Boltzmann ({boltz:.4}) should be <= linear ({linear:.4}) for convex function"
        );
    }

    #[test]
    fn lookup_out_of_range_returns_zero() {
        let table = make_test_table(1, 5, 8);
        let dir = Vector3::new(1.0, 0.0, 0.0);
        assert_eq!(table.lookup(3.0, 0.0, &dir, &dir), 0.0); // below rmin
        assert_eq!(table.lookup(20.0, 0.0, &dir, &dir), 0.0); // above rmax
    }

    #[test]
    fn lookup_at_vertex_exact() {
        let (n_v, vertices, neighbors) = make_test_mesh(1);
        let n_r = 3;
        let n_omega = 4;

        // Set data[vi, vj] = (vi + vj) as f32 for r_idx=1, omega_idx=0
        let mut data = vec![0.0f32; n_r * n_omega * n_v * n_v];
        let stride = n_omega * n_v * n_v;
        let ri = 1; // r = rmin + 1*dr = 6.0
        for vi in 0..n_v {
            for vj in 0..n_v {
                let oi = 0;
                data[ri * stride + oi * n_v * n_v + vi * n_v + vj] = (vi + vj) as f32;
            }
        }

        let table = Table6DFlat {
            rmin: 5.0,
            rmax: 8.0,
            dr: 1.0,
            n_r,
            omega_step: std::f64::consts::TAU / n_omega as f64,
            n_omega,
            n_vertices: n_v,
            vertices,
            neighbors,
            data,
            metadata: None,
            locator: OnceLock::new(),
        };

        // Query exactly at vertex 0 direction for both → should get 0+0=0
        let dir0 = Vector3::from(table.vertices[0]);
        let e = table.lookup(6.0, 0.0, &dir0, &dir0);
        assert!(e.abs() < 1.0, "Expected ~0 at vertex (0,0), got {}", e);
    }

    /// Analytic test function: f(dir_a, dir_b) = dot(dir_a, ref)^2 + dot(dir_b, ref)^2
    /// Smooth on S², well-suited for barycentric interpolation accuracy checks.
    fn analytic_fn(dir_a: &Vector3, dir_b: &Vector3) -> f64 {
        let reference = Vector3::new(1.0, 1.0, 1.0).normalize();
        let da = dir_a.normalize().dot(&reference);
        let db = dir_b.normalize().dot(&reference);
        da * da + db * db
    }

    /// Build a table where each vertex pair is filled by `f(dir_a, dir_b)`.
    fn make_table_with_fn(
        min_points: usize,
        f: impl Fn(&Vector3, &Vector3) -> f64,
    ) -> Table6DFlat<f32> {
        let (n_v, vertices, neighbors) = make_test_mesh(min_points);
        let n_r = 3;
        let n_omega = 4;
        let rmin = 5.0;
        let dr = 1.0;
        let rmax = rmin + n_r as f64 * dr;
        let omega_step = std::f64::consts::TAU / n_omega as f64;
        let stride = n_omega * n_v * n_v;

        let mut data = vec![0.0f32; n_r * stride];
        for ri in 0..n_r {
            for oi in 0..n_omega {
                for vi in 0..n_v {
                    let va = Vector3::from(vertices[vi]);
                    for (vj, &vb_raw) in vertices.iter().enumerate().take(n_v) {
                        let vb = Vector3::from(vb_raw);
                        let idx = ri * stride + oi * n_v * n_v + vi * n_v + vj;
                        data[idx] = f(&va, &vb) as f32;
                    }
                }
            }
        }

        Table6DFlat {
            rmin,
            rmax,
            dr,
            n_r,
            omega_step,
            n_omega,
            n_vertices: n_v,
            vertices,
            neighbors,
            data,
            metadata: None,
            locator: OnceLock::new(),
        }
    }

    fn make_analytic_table(min_points: usize) -> Table6DFlat<f32> {
        make_table_with_fn(min_points, analytic_fn)
    }

    /// Test that orient → inverse_orient → lookup recovers the correct table value
    /// for exact vertex orientations with arbitrary initial quaternions.
    #[test]
    fn lookup_via_orient_inverse_roundtrip() {
        use crate::orient::{inverse_orient, orient};
        use rand::Rng;

        let table = make_analytic_table(42); // match resolution used in production
        let mut rng = rand::thread_rng();
        let r = 6.0; // within table range

        for vi in 0..table.n_vertices.min(10) {
            for vj in 0..table.n_vertices.min(10) {
                let va = Vector3::from(table.vertices[vi]);
                let vb = Vector3::from(table.vertices[vj]);

                for _ in 0..5 {
                    let omega = rng.gen_range(0.0..std::f64::consts::TAU);

                    // Forward: get quaternions and separation for this pose
                    let (q_a, q_b, sep) = orient(r, omega, &va, &vb);

                    // Now simulate what Faunus does: apply an arbitrary rotation
                    // to both molecules (as if they were rotated during placement)
                    let random_q = nalgebra::UnitQuaternion::from_euler_angles(
                        rng.gen_range(0.0..std::f64::consts::TAU),
                        rng.gen_range(0.0..std::f64::consts::PI),
                        rng.gen_range(0.0..std::f64::consts::TAU),
                    );
                    let q_a_rot = random_q * q_a;
                    let q_b_rot = random_q * q_b;
                    let sep_rot = random_q.transform_vector(&sep);

                    // Inverse: recover 6D coordinates
                    let (r2, omega2, dir_a2, dir_b2) = inverse_orient(&sep_rot, &q_a_rot, &q_b_rot);

                    // Lookup should give the same value as the exact vertex value
                    let looked_up = table.lookup(r2, omega2, &dir_a2, &dir_b2);
                    let exact = analytic_fn(&va, &vb);

                    // On-vertex queries should be near-exact (only f32 rounding)
                    assert!(
                        (looked_up - exact).abs() < 0.05,
                        "vi={vi}, vj={vj}: looked_up={looked_up:.4}, exact={exact:.4}, \
                         dir_a={dir_a2:?}, dir_b={dir_b2:?}, omega={omega2:.4}"
                    );
                }
            }
        }
    }

    #[test]
    fn lookup_off_vertex_interpolation() {
        use rand::Rng;

        // 162 vertices (subdivision 2) for reasonable angular resolution
        let table = make_analytic_table(162);

        let mut rng = rand::thread_rng();
        let mut max_err = 0.0f64;

        for _ in 0..500 {
            let random_dir = |rng: &mut rand::rngs::ThreadRng| loop {
                let x: f64 = rng.gen_range(-1.0..1.0);
                let y: f64 = rng.gen_range(-1.0..1.0);
                let z: f64 = rng.gen_range(-1.0..1.0);
                let r2 = x * x + y * y + z * z;
                if r2 > 0.01 && r2 < 1.0 {
                    return Vector3::new(x, y, z).normalize();
                }
            };

            let dir_a = random_dir(&mut rng);
            let dir_b = random_dir(&mut rng);

            let interpolated = table.lookup(6.0, 0.0, &dir_a, &dir_b);
            let exact = analytic_fn(&dir_a, &dir_b);
            max_err = max_err.max((interpolated - exact).abs());
        }

        assert!(
            max_err < 0.3,
            "Max interpolation error {:.4} exceeds tolerance for smooth quadratic",
            max_err
        );
    }

    #[test]
    fn round_trip_save_load() {
        let table = Table6DFlat::<f32> {
            rmin: 5.0,
            rmax: 10.0,
            dr: 1.0,
            n_r: 5,
            omega_step: 0.5,
            n_omega: 4,
            n_vertices: 3,
            vertices: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            neighbors: vec![vec![1, 2], vec![0, 2], vec![0, 1]],
            data: vec![1.0; 5 * 4 * 3 * 3],
            metadata: None,
            locator: OnceLock::new(),
        };
        let dir = tempfile::tempdir().unwrap();

        // Uncompressed round-trip
        let path = dir.path().join("test.bin");
        table.save(&path).unwrap();
        let loaded = Table6DFlat::<f32>::load(&path).unwrap();
        assert_eq!(loaded.n_vertices, 3);
        assert_eq!(loaded.data.len(), table.data.len());

        // Compressed round-trip
        let gz_path = dir.path().join("test.bin.gz");
        table.save(&gz_path).unwrap();
        let loaded_gz = Table6DFlat::<f32>::load(&gz_path).unwrap();
        assert_eq!(loaded_gz.n_vertices, 3);
        assert_eq!(loaded_gz.data, table.data);

        // Compressed file should be smaller
        let raw_size = std::fs::metadata(&path).unwrap().len();
        let gz_size = std::fs::metadata(&gz_path).unwrap().len();
        assert!(gz_size < raw_size);
    }

    fn make_test_table_3d(min_points: usize, n_r: usize) -> Table3DFlat<f32> {
        let (n_v, vertices, neighbors) = make_test_mesh(min_points);
        let rmin = 5.0;
        let dr = 1.0;
        let rmax = rmin + (n_r as f64) * dr;
        let data = vec![42.0f32; n_r * n_v];
        Table3DFlat {
            rmin,
            rmax,
            dr,
            n_r,
            n_vertices: n_v,
            vertices,
            neighbors,
            data,
            locator: OnceLock::new(),
        }
    }

    #[test]
    fn table3d_lookup_constant() {
        let table = make_test_table_3d(1, 5);
        let dir = Vector3::new(1.0, 0.0, 0.0);
        let e = table.lookup(7.0, &dir);
        assert!((e - 42.0).abs() < 1e-4, "Expected ~42, got {}", e);
        let dir2 = Vector3::new(1.0, 1.0, 1.0).normalize();
        let e2 = table.lookup(6.5, &dir2);
        assert!((e2 - 42.0).abs() < 1e-4, "Expected ~42, got {}", e2);
    }

    #[test]
    fn table3d_out_of_range_returns_zero() {
        let table = make_test_table_3d(1, 5);
        let dir = Vector3::new(1.0, 0.0, 0.0);
        assert_eq!(table.lookup(3.0, &dir), 0.0);
        assert_eq!(table.lookup(20.0, &dir), 0.0);
    }

    #[test]
    fn table3d_round_trip_save_load() {
        let table = make_test_table_3d(1, 5);
        let dir = tempfile::tempdir().unwrap();

        let gz_path = dir.path().join("test3d.bin.gz");
        table.save(&gz_path).unwrap();
        let loaded = Table3DFlat::<f32>::load(&gz_path).unwrap();
        assert_eq!(loaded.n_vertices, table.n_vertices);
        assert_eq!(loaded.data, table.data);
    }

    #[test]
    fn f16_round_trip_save_load() {
        use half::f16;
        let table = Table6DFlat::<f16> {
            rmin: 5.0,
            rmax: 10.0,
            dr: 1.0,
            n_r: 5,
            omega_step: 0.5,
            n_omega: 4,
            n_vertices: 3,
            vertices: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            neighbors: vec![vec![1, 2], vec![0, 2], vec![0, 1]],
            data: vec![f16::from_f64(1.0); 5 * 4 * 3 * 3],
            metadata: None,
            locator: OnceLock::new(),
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test_f16.bin.gz");
        table.save(&path).unwrap();
        let loaded = Table6DFlat::<f16>::load(&path).unwrap();
        assert_eq!(loaded.n_vertices, 3);
        assert_eq!(loaded.data, table.data);
    }

    #[test]
    fn f16_lookup_constant_table() {
        use half::f16;
        let (n_v, vertices, neighbors) = make_test_mesh(1);
        let n_r = 5;
        let n_omega = 8;
        let rmin = 5.0;
        let dr = 1.0;
        let rmax = rmin + (n_r as f64) * dr;
        let omega_step = std::f64::consts::TAU / n_omega as f64;
        let data = vec![f16::from_f64(42.0); n_r * n_omega * n_v * n_v];
        let table = Table6DFlat {
            rmin,
            rmax,
            dr,
            n_r,
            omega_step,
            n_omega,
            n_vertices: n_v,
            vertices,
            neighbors,
            data,
            metadata: None,
            locator: OnceLock::new(),
        };
        let dir_a = Vector3::new(1.0, 0.0, 0.0);
        let dir_b = Vector3::new(0.0, 1.0, 0.0);
        let e = table.lookup(7.0, 1.0, &dir_a, &dir_b);
        assert!((e - 42.0).abs() < 0.1, "Expected ~42, got {e}");
    }

    #[test]
    fn bfs_permutation_is_bijection() {
        let (_, _, neighbors) = make_test_mesh(42);
        let perm = bfs_vertex_permutation(&neighbors);
        let n = neighbors.len();
        assert_eq!(perm.len(), n);
        let mut seen = vec![false; n];
        for &new_id in &perm {
            assert!(new_id < n, "out of range: {new_id}");
            assert!(!seen[new_id], "duplicate: {new_id}");
            seen[new_id] = true;
        }
    }

    #[test]
    fn reordered_lookup_matches_original() {
        // Build a table with spatially-smooth data, then reorder and compare lookups.
        // Smooth data ensures tie-breaking at grid boundaries has minimal impact.
        let (n_v, vertices, neighbors) = make_test_mesh(162);
        let n_r = 3;
        let n_omega = 4;
        let rmin = 5.0;
        let dr = 1.0;
        let rmax = rmin + n_r as f64 * dr;
        let omega_step = std::f64::consts::TAU / n_omega as f64;
        let stride = n_omega * n_v * n_v;

        // Fill with smooth angular function so nearby vertices have similar values
        let ref_a = Vector3::new(1.0, 0.3, -0.5).normalize();
        let ref_b = Vector3::new(-0.2, 1.0, 0.4).normalize();
        let mut data = vec![0.0f32; n_r * stride];
        for s in 0..n_r * n_omega {
            for vi in 0..n_v {
                let va = Vector3::from(vertices[vi]);
                for vj in 0..n_v {
                    let vb = Vector3::from(vertices[vj]);
                    data[s * n_v * n_v + vi * n_v + vj] =
                        (50.0 * va.dot(&ref_a) + 30.0 * vb.dot(&ref_b)) as f32;
                }
            }
        }

        let orig = Table6DFlat {
            rmin,
            rmax,
            dr,
            n_r,
            omega_step,
            n_omega,
            n_vertices: n_v,
            vertices: vertices.clone(),
            neighbors: neighbors.clone(),
            data: data.clone(),
            metadata: None,
            locator: OnceLock::new(),
        };

        // Apply BFS reordering
        let perm = bfs_vertex_permutation(&neighbors);
        let mut rv = vertices.clone();
        let mut rn = neighbors.clone();
        let mut rd = data.clone();
        apply_vertex_permutation(&perm, &mut rv, &mut rn, &mut rd, n_v, n_v);

        let reordered = Table6DFlat {
            rmin,
            rmax,
            dr,
            n_r,
            omega_step,
            n_omega,
            n_vertices: n_v,
            vertices: rv,
            neighbors: rn,
            data: rd,
            metadata: None,
            locator: OnceLock::new(),
        };

        // Lookups at random directions should match
        use rand::Rng;
        let mut rng = rand::thread_rng();
        for _ in 0..200 {
            let random_dir = |rng: &mut rand::rngs::ThreadRng| loop {
                let x: f64 = rng.gen_range(-1.0..1.0);
                let y: f64 = rng.gen_range(-1.0..1.0);
                let z: f64 = rng.gen_range(-1.0..1.0);
                let r2 = x * x + y * y + z * z;
                if r2 > 0.01 && r2 < 1.0 {
                    return Vector3::new(x, y, z).normalize();
                }
            };
            let da = random_dir(&mut rng);
            let db = random_dir(&mut rng);
            let r = rng.gen_range(rmin..rmax);
            let omega = rng.gen_range(0.0..std::f64::consts::TAU);
            let e_orig = orig.lookup(r, omega, &da, &db);
            let e_reord = reordered.lookup(r, omega, &da, &db);
            // Grid tie-breaking can differ across vertex orderings at cube
            // face boundaries; smooth data limits the impact to ~1 face width.
            assert!(
                (e_orig - e_reord).abs() < 5.0,
                "Mismatch: orig={e_orig}, reordered={e_reord}"
            );
        }
    }

    /// Builder level, vertices, neighbors and grid of a geodesic mesh.
    type GeodesicGrid = (usize, Vec<[f64; 3]>, Vec<Vec<u16>>, FaceGrid);

    /// Geodesic meshes at builder levels 0..=5, with their grids.
    fn geodesic_grids() -> Vec<GeodesicGrid> {
        // Level 6 trips build_mesh's f32 area debug_assert (a separate issue).
        (0..=5)
            .map(|level| {
                let mesh = crate::subdivision::Subdivision::Geodesic.build_mesh(level);
                let grid = FaceGrid::new(&mesh.vertices, &mesh.neighbors);
                (level, mesh.vertices, mesh.neighbors, grid)
            })
            .collect()
    }

    /// Direction with gnomonic coordinates `(u, w)` on cube face `cube`:
    /// the inverse of `cube_face_project` at `d = 1`.
    fn cube_face_point(cube: usize, u: f64, w: f64) -> Vector3 {
        let v = match cube {
            0 => Vector3::new(1.0, u, w),
            1 => Vector3::new(-1.0, -u, w),
            2 => Vector3::new(u, 1.0, w),
            3 => Vector3::new(-u, -1.0, w),
            4 => Vector3::new(u, w, 1.0),
            _ => Vector3::new(-u, w, -1.0),
        };
        assert_eq!(cube_face_project([v.x, v.y, v.z], cube), (u, w, 1.0));
        v
    }

    /// Directions where locating is hardest: vertices, edge midpoints, face
    /// centroids, cell corners (which include cube seams and corners), and
    /// random ones.
    fn hard_directions(vertices: &[[f64; 3]], neighbors: &[Vec<u16>], g: usize) -> Vec<Vector3> {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let v = |i: usize| Vector3::from(vertices[i]);
        let mut dirs: Vec<Vector3> = (0..vertices.len()).map(v).collect();
        for f in extract_faces(neighbors) {
            dirs.push(v(f[0]) + v(f[1]) + v(f[2]));
            for k in 0..3 {
                dirs.push(v(f[k]) + v(f[(k + 1) % 3]));
            }
        }
        for cube in 0..6 {
            for i in 0..=g {
                for j in 0..=g {
                    let at = |c: usize| -1.0 + 2.0 * c as f64 / g as f64;
                    dirs.push(cube_face_point(cube, at(i), at(j)));
                }
            }
        }
        let mut rng = StdRng::seed_from_u64(0xFACE6D);
        dirs.extend((0..10_000).map(|_| Vector3::from_fn(|_, _| rng.gen_range(-1.0..1.0))));
        dirs.into_iter().map(|d| d.normalize()).collect()
    }

    /// Invariants: the located face contains `dir` (L1); weights are ≥ 0,
    /// sum to 1 and match a brute-force solve (L2); where the reference
    /// picks the same face, the weights agree.
    #[test]
    fn face_grid_matches_linear_scan() {
        for (level, vertices, neighbors, grid) in geodesic_grids() {
            let faces = reference_faces(&vertices, &neighbors);
            for dir in hard_directions(&vertices, &neighbors, grid.grid_size) {
                let (face, bary) = grid.locate(&dir);
                let ctx = format!("level {level}, dir {dir:?}");
                assert!(bary.iter().all(|&b| b >= 0.0), "{ctx}: {bary:?}");
                assert!((bary.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{ctx}");
                let b = reference_weights(&dir, face, &vertices);
                let sum = b[0] + b[1] + b[2];
                assert!(
                    b.iter().all(|&x| x / sum >= -1e-12),
                    "{ctx}: outside {face:?}, {b:?}"
                );
                for k in 0..3 {
                    assert!(
                        (b[k] / sum - bary[k]).abs() < 1e-12,
                        "{ctx}: {b:?} vs {bary:?}"
                    );
                }
                // Brute force is O(F) per direction; the containment check
                // above already covers every level.
                if level > 3 {
                    continue;
                }
                let (ref_face, ref_bary) = reference_locate(&dir, &faces);
                if ref_face == face {
                    for k in 0..3 {
                        assert!((ref_bary[k] - bary[k]).abs() < 1e-12, "{ctx}");
                    }
                }
            }
        }
    }

    /// Invariant (L2): on a vertex, that vertex takes all the weight.
    #[test]
    fn locate_on_vertex_weights_that_vertex() {
        for (level, vertices, _, grid) in geodesic_grids() {
            for (i, v) in vertices.iter().enumerate() {
                let (face, bary) = grid.locate(&Vector3::from(*v));
                let k = face.iter().position(|&f| f == i);
                let k = k.unwrap_or_else(|| panic!("level {level}: {i} not in {face:?}"));
                assert!(
                    (bary[k] - 1.0).abs() < 1e-12,
                    "level {level}, vertex {i}: {bary:?}"
                );
            }
        }
    }

    /// On a vertex the other two weights must be exactly 0, not ~1e-17, and
    /// on an edge the opposite vertex's: `boltzmann::combine` drops only
    /// `w > 0`, so a tiny positive weight on a deep well dominates the
    /// Boltzmann average.
    #[test]
    fn locate_on_vertex_gives_exact_zero_elsewhere() {
        let mut bad = Vec::new();
        for (level, vertices, neighbors, grid) in geodesic_grids() {
            let v = |i: usize| Vector3::from(vertices[i]);
            for (i, nbrs) in neighbors.iter().enumerate() {
                let (face, bary) = grid.locate(&v(i));
                for k in 0..3 {
                    if face[k] != i && bary[k] != 0.0 {
                        bad.push((level, i, bary[k]));
                    }
                }
                for &j in nbrs {
                    let (face, bary) = grid.locate(&(v(i) + v(j as usize)));
                    for k in 0..3 {
                        if face[k] != i && face[k] != j as usize && bary[k] != 0.0 {
                            bad.push((level, i, bary[k]));
                        }
                    }
                }
            }
        }
        assert!(
            bad.is_empty(),
            "{} nonzero, e.g. {:?}",
            bad.len(),
            &bad[..bad.len().min(3)]
        );
    }

    /// L1/L2/L4 at level 6, which the debug-built suite skips.
    #[cfg(not(debug_assertions))]
    #[test]
    fn geodesic_level6_locate_invariants() {
        let mesh = crate::subdivision::Subdivision::Geodesic.build_mesh(6);
        let (vertices, neighbors) = (mesh.vertices, mesh.neighbors);
        let grid = FaceGrid::new(&vertices, &neighbors);
        let n_cells = grid.face_offsets.len() - 1;
        let longest = (0..n_cells).map(|c| grid.faces_in_cell(c).len()).max();
        assert!(longest <= Some(16), "{longest:?}");
        for dir in hard_directions(&vertices, &neighbors, grid.grid_size) {
            let (face, bary) = grid.locate(&dir);
            assert!(face[0] < face[1] && face[1] < face[2]);
            assert!(bary.iter().all(|&b| b >= 0.0));
            assert!((bary.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            let b = reference_weights(&dir, face, &vertices);
            let sum = b[0] + b[1] + b[2];
            assert!(
                b.iter().all(|&x| x / sum >= -1e-12),
                "{dir:?} outside {face:?}: {b:?}"
            );
        }
    }

    /// Invariant (L3): face ids ascend and each weight stays with its vertex,
    /// so `Σ b_k v_k` points along `dir`.
    #[test]
    fn faces_sorted_and_weights_follow() {
        for (level, vertices, neighbors, grid) in geodesic_grids() {
            for dir in hard_directions(&vertices, &neighbors, grid.grid_size) {
                let (face, bary) = grid.locate(&dir);
                assert!(
                    face[0] < face[1] && face[1] < face[2],
                    "level {level}: {face:?}"
                );
                let p: Vector3 = (0..3)
                    .map(|k| Vector3::from(vertices[face[k]]) * bary[k])
                    .sum();
                assert!(
                    p.normalize().cross(&dir).norm() < 1e-12,
                    "level {level}, {dir:?}"
                );
                assert!(p.dot(&dir) > 0.0);
            }
        }
    }

    /// Invariant (L4): a cell lists every face containing any point of the
    /// cell, its border included. Sampled densely across every cell, up to
    /// level 3 (O(cells × F)); `face_grid_matches_linear_scan`'s containment
    /// check catches a missing face at every level.
    #[test]
    fn every_cell_lists_all_overlapping_faces() {
        const SAMPLES: usize = 6;
        for (level, vertices, neighbors, grid) in geodesic_grids().into_iter().take(4) {
            let faces = reference_faces(&vertices, &neighbors);
            let g = grid.grid_size;
            for cube in 0..6 {
                for ci in 0..g {
                    for cj in 0..g {
                        let cell = cube * g * g + ci * g + cj;
                        let listed: Vec<Face> = grid
                            .faces_in_cell(cell)
                            .iter()
                            .map(|f| f.face.map(usize::from))
                            .collect();
                        for si in 0..=SAMPLES {
                            for sj in 0..=SAMPLES {
                                let at = |c: usize, s: usize| {
                                    -1.0 + 2.0 * (c as f64 + s as f64 / SAMPLES as f64) / g as f64
                                };
                                let dir = cube_face_point(cube, at(ci, si), at(cj, sj));
                                for (f, inv) in &faces {
                                    let b = reference_solve(inv, &dir);
                                    if b.iter().all(|&x| x >= -1e-12) {
                                        assert!(
                                            listed.contains(f),
                                            "level {level}, cell {cell}: {f:?} missing at {dir:?}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Cell lists stay short at every level: `locate`'s cost is their
    /// length, so a face listed far from its cells is a slowdown no
    /// correctness test sees.
    #[test]
    fn cells_list_few_faces() {
        for (level, _, _, grid) in geodesic_grids() {
            let n_cells = grid.face_offsets.len() - 1;
            let longest = (0..n_cells).map(|c| grid.faces_in_cell(c).len()).max();
            assert!(longest <= Some(16), "level {level}: {longest:?}");
        }
    }

    /// Radial weights are why geodesic matches lattice: an interpolated value
    /// is continuous across every edge, whichever face each side picks.
    #[test]
    fn weights_continuous_across_edges() {
        let f = |v: &Vector3| 3.0 * v.x - 2.0 * v.y * v.z + v.z * v.z;
        for (level, vertices, neighbors, grid) in geodesic_grids() {
            let v = |i: usize| Vector3::from(vertices[i]);
            let value = |dir: &Vector3| {
                let (face, bary) = grid.locate(dir);
                (0..3).map(|k| bary[k] * f(&v(face[k]))).sum::<f64>()
            };
            for (i, nbrs) in neighbors.iter().enumerate() {
                for &j in nbrs {
                    let (a, b) = (v(i), v(j as usize));
                    let across = a.cross(&b).normalize();
                    for t in [0.1, 0.37, 0.5, 0.81] {
                        let on = a.lerp(&b, t).normalize();
                        let lo = value(&(on - across * 1e-12));
                        let hi = value(&(on + across * 1e-12));
                        assert!(
                            (lo - hi).abs() < 1e-9,
                            "level {level}, edge {i}-{j}: {lo} vs {hi}"
                        );
                    }
                }
            }
        }
    }

    /// Verify that `FaceGrid::find_nearest_vertex` finds a vertex very close
    /// to the true nearest (exact match most of the time, near-tie otherwise).
    #[test]
    fn face_grid_nearest_vertex() {
        use rand::{Rng, SeedableRng};

        let (_, vertices, neighbors) = make_test_mesh(162);
        let grid = FaceGrid::new(&vertices, &neighbors);
        // Seeded for reproducibility: the 2.5× tolerance can be tripped by a
        // direction landing right on a cube-face boundary, so fix the sequence.
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xC0FFEE);

        for _ in 0..1000 {
            let dir = loop {
                let x: f64 = rng.gen_range(-1.0..1.0);
                let y: f64 = rng.gen_range(-1.0..1.0);
                let z: f64 = rng.gen_range(-1.0..1.0);
                let r2 = x * x + y * y + z * z;
                if r2 > 0.01 && r2 < 1.0 {
                    break Vector3::new(x, y, z);
                }
            };
            let grid_nearest = grid.find_nearest_vertex(&dir);
            let dir_n = dir.normalize();
            let grid_dist = (dir_n - Vector3::from(vertices[grid_nearest])).norm_squared();
            // True nearest via O(V) scan
            let true_dist = vertices
                .iter()
                .map(|v| (dir_n - Vector3::from(*v)).norm_squared())
                .fold(f64::INFINITY, f64::min);
            // Grid result should be close to the true nearest. At cube face
            // corners the margin-1 grid can miss the exact nearest, but the
            // result should be a neighboring vertex (within ~2x distance).
            assert!(
                grid_dist < true_dist * 2.5 + 1e-10,
                "Grid vertex too far: grid_dist={grid_dist}, true_dist={true_dist}, dir={dir:?}"
            );
        }
    }

    /// Saving refuses an asymmetric HalfTurn table, as adaptive tables do,
    /// rather than write a file `load` rejects.
    #[test]
    fn flat_save_refuses_asymmetric_half_turn() {
        let n = 3;
        let mut table = Table6DFlat::<f32> {
            rmin: 5.0,
            rmax: 6.0,
            dr: 1.0,
            n_r: 1,
            omega_step: std::f64::consts::PI,
            n_omega: 2,
            n_vertices: n,
            vertices: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            neighbors: vec![vec![1, 2], vec![0, 2], vec![0, 1]],
            data: vec![1.0; 2 * n * n],
            metadata: Some(TableMetadata {
                point_group: PointGroup::ExchangeHalfTurn,
                ..Default::default()
            }),
            locator: OnceLock::new(),
        };
        table.data[1] = 2.0;
        let file = tempfile::NamedTempFile::new().unwrap();
        // I5: saving must refuse, as the adaptive table's save does.
        assert!(table.save(file.path()).is_err(), "Table6DFlat::save wrote an asymmetric HalfTurn table");
    }

    #[test]
    fn flat_half_turn_table_needs_symmetric_slabs() {
        let n = 3;
        let mut table = Table6DFlat::<f32> {
            rmin: 5.0,
            rmax: 6.0,
            dr: 1.0,
            n_r: 1,
            omega_step: std::f64::consts::PI,
            n_omega: 2,
            n_vertices: n,
            vertices: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            neighbors: vec![vec![1, 2], vec![0, 2], vec![0, 1]],
            data: vec![1.0; 2 * n * n],
            metadata: Some(TableMetadata {
                point_group: PointGroup::ExchangeHalfTurn,
                ..Default::default()
            }),
            locator: OnceLock::new(),
        };
        assert!(table.validate_metadata().is_ok());
        table.data[n * n + 1] = 2.0; // second slab, (a=0, b=1) only
        assert!(table.validate_metadata().is_err());
        let file = tempfile::NamedTempFile::new().unwrap();
        save_bincode(&table, file.path()).unwrap();
        assert!(Table6DFlat::<f32>::load(file.path()).is_err());
    }

    /// Invariant: a flat HalfTurn lookup is continuous through the frame pole
    /// −p, as the adaptive one is (see lookup.rs). The data vary with ω, so a
    /// lookup that ignored the frame's turn there would jump.
    #[test]
    fn half_turn_is_continuous_through_the_frame_pole() {
        use crate::orient::{ring_dirs, FRAME_AXIS};
        let mut table = make_analytic_table(42);
        let n = table.n_vertices;
        let vertices = table.vertices.clone();
        for (k, u) in table.data.iter_mut().enumerate() {
            let (oi, vi, vj) = (k / (n * n) % table.n_omega, k / n % n, k % n);
            let (a, b) = (Vector3::from(vertices[vi]), Vector3::from(vertices[vj]));
            *u = (oi as f64 + a.x + b.x + a.y * b.y) as f32;
        }
        table.metadata = Some(TableMetadata {
            point_group: PointGroup::ExchangeHalfTurn,
            ..Default::default()
        });
        let q_b = nalgebra::UnitQuaternion::from_euler_angles(1.7, 0.2, -2.9);
        let energies: Vec<f64> = ring_dirs(-Vector3::from(FRAME_AXIS), 1e-9, 24)
            .into_iter()
            .map(|a| {
                let (r, omega, dir_a, dir_b) = Twist::HalfTurn.inverse_orient(
                    &(a * 6.0),
                    &nalgebra::UnitQuaternion::identity(),
                    &q_b,
                );
                table.lookup_boltzmann(r, omega, &dir_a, &dir_b, 1.0).energy
            })
            .collect();
        let (lo, hi) = energies
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &e| {
                (lo.min(e), hi.max(e))
            });
        assert!(hi - lo < 1e-6, "{lo}..{hi}");
    }

    fn small_flat(point_group: PointGroup) -> Table6DFlat<f32> {
        let n = 3;
        Table6DFlat {
            rmin: 5.0,
            rmax: 6.0,
            dr: 1.0,
            n_r: 1,
            omega_step: std::f64::consts::PI,
            n_omega: 2,
            n_vertices: n,
            vertices: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            neighbors: vec![vec![1, 2], vec![0, 2], vec![0, 1]],
            // Symmetric in (a, b), and different per slab.
            data: (0..2 * n * n).map(|k| ((k / n % n) * (k % n) + k / (n * n)) as f32).collect(),
            metadata: Some(TableMetadata {
                point_group,
                ..Default::default()
            }),
            locator: OnceLock::new(),
        }
    }

    /// Older readers fail on HalfTurn's variant and fall back to the
    /// metadata-free layout, which tolerates trailing bytes: they would read
    /// the energies and drop the tag. HalfTurn files must fail both decoders,
    /// and still load here.
    #[test]
    fn flat_half_turn_file_is_unreadable_to_older_readers() {
        let table = small_flat(PointGroup::ExchangeHalfTurn);
        let dir = tempfile::tempdir().unwrap();
        for name in ["t.bin", "t.bin.gz"] {
            let path = dir.path().join(name);
            table.save(&path).unwrap();
            assert!(load_bincode::<Table6DFlatLegacy<f32>>(&path).is_err(), "{name}: legacy decode");
            assert!(load_bincode::<Table6DFlat<f32>>(&path).is_err(), "{name}: unmarked decode");
            let loaded = Table6DFlat::<f32>::load(&path).unwrap();
            assert_eq!(loaded.data, table.data);
            assert_eq!(loaded.metadata.unwrap().point_group, PointGroup::ExchangeHalfTurn);
        }
        // Other tables keep the layout older readers know.
        let path = dir.path().join("x.bin");
        small_flat(PointGroup::Exchange).save(&path).unwrap();
        assert!(load_bincode::<Table6DFlat<f32>>(&path).is_ok());
    }

    /// Lookup indexes n_r × n_omega slabs of n_vertices², so a table holding
    /// any other amount loads only to panic later.
    #[test]
    fn flat_table_needs_the_exact_data_length() {
        for pg in [PointGroup::Asymmetric, PointGroup::ExchangeHalfTurn] {
            assert!(small_flat(pg).validate_metadata().is_ok());
            let slab = 9;
            for len in [0, slab, 3 * slab, 2 * slab + 1] {
                let mut t = small_flat(pg);
                t.data.resize(len, 0.0);
                assert!(t.validate_metadata().is_err(), "{pg:?} with {len} values");
                let file = tempfile::NamedTempFile::new().unwrap();
                save_bincode(&t, file.path()).unwrap();
                assert!(Table6DFlat::<f32>::load(file.path()).is_err(), "{pg:?} loads {len} values");
            }
            // An empty grid with no data: lookup takes `% n_omega`.
            for empty in [|t: &mut Table6DFlat<f32>| t.n_r = 0, |t: &mut Table6DFlat<f32>| t.n_omega = 0] {
                let mut t = small_flat(pg);
                empty(&mut t);
                t.data.clear();
                assert!(t.validate_metadata().is_err(), "{pg:?}: empty grid");
            }
            let mut t = small_flat(pg);
            t.n_omega = usize::MAX;
            assert!(t.validate_metadata().is_err(), "{pg:?}: overflowing slab count");
        }
    }

    /// Invariant I1: files store a point group by variant index. Existing
    /// tables hold 0 or 1, so new variants only append.
    #[test]
    fn point_group_variant_indices_are_stable() {
        let index = |g: &PointGroup| {
            let mut bytes = Vec::new();
            write_bincode(g, &mut bytes).unwrap();
            u32::from_le_bytes(bytes[..4].try_into().unwrap())
        };
        assert_eq!(index(&PointGroup::Asymmetric), 0);
        assert_eq!(index(&PointGroup::Exchange), 1);
        assert_eq!(index(&PointGroup::ExchangeHalfTurn), 2);
    }

    #[test]
    fn round_trip_with_metadata() {
        let table = Table6DFlat::<f32> {
            rmin: 5.0,
            rmax: 10.0,
            dr: 1.0,
            n_r: 5,
            omega_step: 0.5,
            n_omega: 4,
            n_vertices: 3,
            vertices: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            neighbors: vec![vec![1, 2], vec![0, 2], vec![0, 1]],
            data: vec![1.0; 5 * 4 * 3 * 3],
            metadata: Some(TableMetadata {
                tail_terms: vec![
                    TailCorrectionTerm {
                        coefficient: 100.0,
                        kappa: 0.3,
                        power: 1,
                    },
                    TailCorrectionTerm {
                        coefficient: -5.0,
                        kappa: 0.1,
                        power: 4,
                    },
                ],
                charges: Some([1.0, -1.0]),
                dipole_moments: Some([2.5, 0.0]),
                temperature: Some(298.15),
                electric_prefactor: Some(17.83),
                point_group: PointGroup::Exchange,
            }),
            locator: OnceLock::new(),
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("meta.bin.gz");
        table.save(&path).unwrap();
        let loaded = Table6DFlat::<f32>::load(&path).unwrap();
        let meta = loaded.metadata.as_ref().expect("metadata missing");
        assert_eq!(meta.tail_terms.len(), 2);
        assert_eq!(meta.charges, Some([1.0, -1.0]));
        assert_eq!(meta.temperature, Some(298.15));
        assert_eq!(meta.point_group, PointGroup::Exchange);
    }

    #[test]
    fn load_legacy_without_metadata() {
        // Serialize a legacy struct (no metadata field), then load via Table6DFlat
        let legacy = Table6DFlatLegacy::<f32> {
            rmin: 5.0,
            rmax: 10.0,
            dr: 1.0,
            n_r: 5,
            omega_step: 0.5,
            n_omega: 4,
            n_vertices: 3,
            vertices: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            neighbors: vec![vec![1, 2], vec![0, 2], vec![0, 1]],
            data: vec![1.0; 5 * 4 * 3 * 3],
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("legacy.bin");
        save_bincode(&legacy, &path).unwrap();
        let loaded = Table6DFlat::<f32>::load(&path).unwrap();
        assert!(loaded.metadata.is_none());
        assert_eq!(loaded.n_vertices, 3);
        assert_eq!(loaded.data.len(), 5 * 4 * 3 * 3);
    }

    #[test]
    fn tail_energy_evaluation() {
        let mut table = make_test_table(1, 3, 4);
        // No metadata → tail_energy returns 0
        assert_eq!(table.tail_energy(20.0), 0.0);

        table.metadata = Some(TableMetadata {
            tail_terms: vec![TailCorrectionTerm {
                coefficient: 100.0,
                kappa: 0.1,
                power: 1,
            }],
            electric_prefactor: Some(2.5),
            ..Default::default()
        });
        // 2.5 * 100 * exp(-0.1 * 20) / 20
        let expected = 2.5 * 100.0 * (-2.0_f64).exp() / 20.0;
        let got = table.tail_energy(20.0);
        assert!(
            (got - expected).abs() < 1e-10,
            "expected {expected}, got {got}"
        );
    }
}
