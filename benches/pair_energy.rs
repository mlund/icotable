//! CPU `pair_energy` per pose: a legacy exchange table's two lookups vs a
//! HalfTurn table's one, whose 18-sample stencil carries the pose to each
//! vertex pair (see src/transport.rs).
//!
//! Run with: `cargo bench --bench pair_energy`

use divan::{black_box, counter::ItemsCount, Bencher};
use icotable::lookup::Lookup6D;
use icotable::{AdaptiveBuilder, PointGroup, Subdivision, Table6DAdaptive, TableMetadata};
use nalgebra::{UnitQuaternion, Vector3};
use rand::{rngs::StdRng, Rng, SeedableRng};

const N_POSES: usize = 1024;

fn main() {
    divan::main();
}

/// Every slab a mesh at the finest level, energies varying with ω and both
/// directions, symmetric in (a, b) as a HalfTurn table must be.
fn table(subdivision: Subdivision, point_group: PointGroup) -> Table6DAdaptive<f32> {
    let step = std::f64::consts::TAU / 32.0;
    let mut builder =
        AdaptiveBuilder::with_subdivision(subdivision, 5.0, 9.0, 1.0, step, 3, 0.0, 1.0);
    for ri in 0..builder.n_r() {
        let n = builder.current_n_vertices();
        for oi in 0..builder.n_omega() {
            let data: Vec<f64> = (0..n * n)
                .map(|k| ((k / n * (k % n)) % 17) as f64 * 0.3 + (oi as f64 * 0.7).sin())
                .collect();
            builder.set_slab(ri, oi, &data);
        }
        builder.finish_r_slice(ri);
    }
    let mut t = builder.build();
    t.metadata = Some(TableMetadata {
        point_group,
        ..Default::default()
    });
    t
}

fn poses() -> Vec<(Vector3<f64>, UnitQuaternion<f64>, UnitQuaternion<f64>)> {
    let mut rng = StdRng::seed_from_u64(0xC0FFEE);
    let mut quat = || {
        UnitQuaternion::from_euler_angles(
            rng.gen_range(-3.0..3.0),
            rng.gen_range(-1.5..1.5),
            rng.gen_range(-3.0..3.0),
        )
    };
    (0..N_POSES)
        .map(|_| {
            let (q_dir, q_a, q_b) = (quat(), quat(), quat());
            (q_dir * Vector3::z() * 6.3, q_a, q_b)
        })
        .collect()
}

fn bench(bencher: Bencher, subdivision: Subdivision, point_group: PointGroup) {
    let t = table(subdivision, point_group);
    let poses = poses();
    let _ = t.pair_energy(&poses[0].0, &poses[0].1, &poses[0].2, 1.0); // warm the locators
    bencher.counter(ItemsCount::new(N_POSES)).bench_local(|| {
        let mut acc = 0.0;
        for (s, q_a, q_b) in &poses {
            acc += t.pair_energy(s, q_a, q_b, 1.0).energy;
        }
        black_box(acc)
    });
}

#[divan::bench(args = [Subdivision::Geodesic, Subdivision::Lattice])]
fn exchange_two_lookups(bencher: Bencher, subdivision: Subdivision) {
    bench(bencher, subdivision, PointGroup::Exchange);
}

#[divan::bench(args = [Subdivision::Geodesic, Subdivision::Lattice])]
fn half_turn_transported(bencher: Bencher, subdivision: Subdivision) {
    bench(bencher, subdivision, PointGroup::ExchangeHalfTurn);
}
