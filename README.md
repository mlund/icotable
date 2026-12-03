# icotable

Icosphere lookup tables for rigid molecule–molecule and molecule–atom energies.

| Interaction | Adaptive table | Uniform table |
|---|---|---|
| Molecule–molecule | `Table6DAdaptive` | `Table6DFlat` |
| Molecule–atom | `Table3DAdaptive` | `Table3DFlat` |

A 6D table uses separation, a dihedral angle, and two angular directions.
A 3D table uses separation and one direction. Adaptive tables support
geodesic and lattice subdivisions, with angular resolution that can vary
with separation. Flat tables use a uniform angular mesh and support
`f32` or `f16` energy storage.

## Query a table

Use `Lookup6D::pair_energy` for lab-frame poses. Supply B's position minus A's
position and an inverse thermal energy `beta` in reciprocal table energy units.

```rust
use icotable::{lookup::Lookup6D, Table6DAdaptive, UnitQuaternion, Vector3};

let table = Table6DAdaptive::<f32>::load("pair.bin.gz")?;
let separation = Vector3::new(0.0, 0.0, 8.0);
let orientation = UnitQuaternion::identity();
let beta = 0.4;
let pair = table.pair_energy(&separation, &orientation, &orientation, beta);
println!("{}", pair.energy);
```

Use `pair.energy` for Monte Carlo acceptance and `pair.mean_energy` for
ensemble energy averages. Pair lookups return a repulsive wall below the
table range and the metadata's tail correction above it, or zero without
a tail. Use `Lookup3D::pair_energy` for a molecule–atom pair.

## Generate a table

Use `AdaptiveBuilder` or `Adaptive3DBuilder` to sample the builder's vertex
directions in order of increasing separation. Call `set_slab` for each slab
and `finish_r_slice` after filling the slice. The builder also exposes
quadrature weights for angular averages. For 6D poses, generate and query
with the same [twist convention](DEGENERACY.md).

The [GPU module](src/gpu.rs) packs adaptive 6D tables and supplies WGSL
lookup functions. [Duello](https://github.com/mlund/duello) generates tables and
[Faunus](https://github.com/mlund/faunus-rs) uses them in simulations.

## License

Apache-2.0
