# Exchange symmetry

An identical pair has the same energy when A and B exchange places. Set
`TableMetadata::point_group` to match the convention used to generate the table.

- **`ExchangeHalfTurn`** uses `Twist::HalfTurn`. Exchanging A and B swaps the
  body-frame directions and preserves the dihedral angle. Sample one triangle
  of each angular slab and mirror the energies into the other. Adaptive mesh
  slabs at the same separation must share a mesh level.
- **`Exchange`** uses `Twist::Legacy`. Pair lookup evaluates both body orders
  and combines their Boltzmann factors with equal weights.
- **`Asymmetric`** uses `Twist::Legacy` and evaluates the supplied order.

Use `Lookup6D::twist` to get the convention for an existing table and
`Lookup6D::pair_energy` to apply its exchange rule. HalfTurn pair lookup
uses a canonical body order. It transports the relative orientation to
each stencil vertex pair and interpolates between the two periodic dihedral
bins there. This keeps interpolation independent of the query frame at its
pole.

Set the metadata after building a table and call `validate_metadata` before
using an in-memory HalfTurn table.
