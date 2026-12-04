#![warn(missing_docs)]
#![allow(clippy::trait_duplication_in_bounds)] // triggered by GetSize derive macro
//! Icosphere lookup tables for rigid molecule–molecule and molecule–atom energies.
//!
//! Use [`AdaptiveBuilder`] and [`Adaptive3DBuilder`] to generate tables.
//! Use [`lookup::Lookup6D`] for [`Table6DAdaptive`] and [`Table6DFlat`], or
//! [`lookup::Lookup3D`] for [`Table3DAdaptive`] and [`Table3DFlat`].
//! The [`gpu`] module supplies packed buffers and WGSL for adaptive 6D tables.

/// Adaptive 3D and 6D tables and their builders.
pub mod adaptive;
mod boltzmann;
pub mod companion;
/// Portable, flat representations of angular tables for file I/O and fast lookup.
pub mod flat;
/// GPU (WGSL) port of the adaptive 6D lookup.
pub mod gpu;
/// Core icosphere tables and barycentric interpolation.
pub mod ico;
/// Scheme-independent lookup traits over the tabulated interaction tables.
pub mod lookup;
/// Scheme-independent view of a subdivided sphere as a weighted point graph.
pub mod mesh;
/// Forward and inverse coordinate transforms.
pub mod orient;
mod spherical;
/// Pluggable icosphere subdivision schemes (geodesic, lattice).
pub mod subdivision;
/// Periodic, equidistant padded tables.
pub mod table;
mod transport;
mod vertex;

// Public API
pub use adaptive::{
    Adaptive3DBuilder, AdaptiveBuilder, MeshLevel, SlabResolution, Table3DAdaptive, Table6DAdaptive,
};
pub use flat::{PointGroup, Table3DFlat, Table6DFlat, TableMetadata, TailCorrectionTerm};
/// Half-precision float for compact table storage.
pub use half::f16;
pub use ico::{Face, IcoTable2D, IcoTable4D, Table6D};
pub use mesh::AngularMesh;
pub use orient::{inverse_orient, orient, Twist};
pub use spherical::SphericalCoord;
pub use subdivision::geodesic::make_icosphere_vertices;
pub use subdivision::Subdivision;
pub use table::PaddedTable;

// Crate-internal re-exports
pub(crate) use subdivision::geodesic::{make_icosphere, make_vertices, make_weights, IcoSphere};
pub(crate) use vertex::Vertex;

/// 3×3 matrix of `f64`.
pub type Matrix3 = nalgebra::Matrix3<f64>;
/// 3D column vector of `f64`.
pub type Vector3 = nalgebra::Vector3<f64>;
/// Unit quaternion for `f64` rotations.
pub type UnitQuaternion = nalgebra::UnitQuaternion<f64>;
