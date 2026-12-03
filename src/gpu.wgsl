// icotable GPU lookup. The including shader defines:
//   fn icotable_word(i: u32) -> u32
//   fn icotable_energy_word(i: u32) -> u32
// over the arrays of `GpuTable`. Mirrors Table6DAdaptive::lookup with β
// (Boltzmann-weighted interpolation) in f32. See gpu.rs for the layout.

// Layout constants (ICOTABLE_H_*, ICOTABLE_KIND_*, ...) are prepended by
// gpu.rs from its own definitions.

const ICOTABLE_TAU: f32 = 6.283185307179586;
/// Radians: below f32 resolution of a unit direction (see icotable_locate).
const ICOTABLE_EDGE_SNAP: f32 = 2e-7;

/// Energy in the table's units, plus a flag: 1 for a repulsive (forbidden)
/// configuration, else 0. Out of the table's R range gives (0, 0), as on the
/// CPU; range rules (contact, tail) are the caller's.
struct IcotableValue {
    energy: f32,
    repulsive: u32,
}

/// A level record. Geodesic levels use every field: per cube-map cell,
/// candidate vertices (`cells`, `cell_vertices`) for the nearest vertex and
/// overlapping faces (`cell_faces`, `faces`) for locating; a face record is
/// ICOTABLE_FACE_LEN words, 3 vertex ids then 3 edge normals (f32 bits).
/// Lattice levels use `grid` for the frequency and `faces` for the
/// per-master-face vertex ids.
struct IcotableLevel {
    scheme: u32,
    n_vertices: u32,
    grid: u32,
    cells: u32,
    cell_vertices: u32,
    cell_faces: u32,
    faces: u32,
    positions: u32,
}

struct IcotableFace {
    vertices: vec3<u32>,
    bary: vec3<f32>,
}

fn icotable_header_f32(i: u32) -> f32 {
    return bitcast<f32>(icotable_word(i));
}

fn icotable_level(level: u32) -> IcotableLevel {
    let at = icotable_word(ICOTABLE_H_LEVELS) + ICOTABLE_LEVEL_LEN * level;
    return IcotableLevel(
        icotable_word(at), icotable_word(at + 1u), icotable_word(at + 2u),
        icotable_word(at + 3u), icotable_word(at + 4u), icotable_word(at + 5u),
        icotable_word(at + 6u), icotable_word(at + 7u),
    );
}

fn icotable_vertex(lv: IcotableLevel, i: u32) -> vec3<f32> {
    let at = lv.positions + 3u * i;
    return bitcast<vec3<f32>>(vec3<u32>(icotable_word(at), icotable_word(at + 1u), icotable_word(at + 2u)));
}

/// Cube face and in-face (u, w) of a direction, as flat.rs cube_project.
fn icotable_cube_cell(lv: IcotableLevel, v: vec3<f32>) -> u32 {
    let a = abs(v);
    var face = 0u;
    var u = 0.0;
    var w = 0.0;
    var d = 1.0;
    if a.x >= a.y && a.x >= a.z {
        if v.x > 0.0 { face = 0u; u = v.y; w = v.z; d = v.x; }
        else { face = 1u; u = -v.y; w = v.z; d = -v.x; }
    } else if a.y >= a.z {
        if v.y > 0.0 { face = 2u; u = v.x; w = v.z; d = v.y; }
        else { face = 3u; u = -v.x; w = v.z; d = -v.y; }
    } else if v.z > 0.0 {
        face = 4u; u = v.x; w = v.y; d = v.z;
    } else {
        face = 5u; u = -v.x; w = v.y; d = -v.z;
    }
    let g = f32(lv.grid);
    let ci = u32(clamp((u / d * 0.5 + 0.5) * g, 0.0, g - 1.0));
    let cj = u32(clamp((w / d * 0.5 + 0.5) * g, 0.0, g - 1.0));
    return face * lv.grid * lv.grid + ci * lv.grid + cj;
}

fn icotable_nearest_vertex(lv: IcotableLevel, dir: vec3<f32>) -> u32 {
    let cell = icotable_cube_cell(lv, dir);
    let start = icotable_word(lv.cells + cell);
    let end = icotable_word(lv.cells + cell + 1u);
    var best = 0u;
    var best_d = 1e30;
    for (var k = start; k < end; k++) {
        let v = icotable_word(lv.cell_vertices + k);
        let diff = dir - icotable_vertex(lv, v);
        let d = dot(diff, diff);
        if d < best_d { best_d = d; best = v; }
    }
    return best;
}

fn icotable_face_normal(at: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(vec3<u32>(icotable_word(at), icotable_word(at + 1u), icotable_word(at + 2u)));
}

/// First face listed for `dir`'s cell that contains it, with radial weights,
/// as FaceGrid::locate; if f32 noise puts `dir` outside all, the face it is
/// least outside.
fn icotable_locate(lv: IcotableLevel, dir: vec3<f32>) -> IcotableFace {
    let cell = icotable_cube_cell(lv, dir);
    let start = icotable_word(lv.cell_faces + cell);
    let end = icotable_word(lv.cell_faces + cell + 1u);
    var best_at = lv.faces + ICOTABLE_FACE_LEN * start;
    var best_d = vec3<f32>(-1e30);
    for (var f = start; f < end; f++) {
        let at = lv.faces + ICOTABLE_FACE_LEN * f;
        let d = vec3<f32>(
            dot(dir, icotable_face_normal(at + 3u)),
            dot(dir, icotable_face_normal(at + 6u)),
            dot(dir, icotable_face_normal(at + 9u)),
        );
        let m = min(d.x, min(d.y, d.z));
        if m > min(best_d.x, min(best_d.y, best_d.z)) { best_at = at; best_d = d; }
        if m >= 0.0 { break; }
    }
    let ids = vec3<u32>(icotable_word(best_at), icotable_word(best_at + 1u), icotable_word(best_at + 2u));
    // Exact zeros on vertices and edges, which the Boltzmann sum skips: a
    // weight is zeroed only when `dir` is within f32 resolution of the
    // opposite edge's plane (angle d_k/|n_k|), so a small genuine weight,
    // which a deep well can make dominant, survives.
    let len = vec3<f32>(
        length(icotable_face_normal(best_at + 3u)),
        length(icotable_face_normal(best_at + 6u)),
        length(icotable_face_normal(best_at + 9u)),
    );
    let d = select(vec3<f32>(0.0), best_d, best_d > ICOTABLE_EDGE_SNAP * len);
    return IcotableFace(ids, d / (d.x + d.y + d.z));
}

/// Vertex id at lattice point (a, b) of the face whose ids start at `ids`, as lattice.rs
/// tri_index; clamped into the triangle so no f32 rounding reads out of range.
fn icotable_lattice_vertex(lv: IcotableLevel, ids: u32, a: i32, b: i32) -> u32 {
    let n = i32(lv.grid);
    let ca = u32(clamp(a, 0, n));
    let cb = u32(clamp(b, 0, n - i32(ca)));
    let tri = ca * (lv.grid + 1u) - ca * (max(ca, 1u) - 1u) / 2u + cb;
    return icotable_word(ids + tri);
}

/// Barycentric weights of `dir` projected onto master face `face`.
fn icotable_lattice_bary(face: u32, dir: vec3<f32>) -> vec3<f32> {
    let plane = ICOTABLE_LATTICE_PLANE[face];
    let pp = dir * (plane.w / dot(dir, plane.xyz));
    let v2 = pp - ICOTABLE_LATTICE_P1[face];
    let d20 = dot(v2, ICOTABLE_LATTICE_V0[face]);
    let d21 = dot(v2, ICOTABLE_LATTICE_V1[face]);
    let g = ICOTABLE_LATTICE_GRAM[face];
    let beta = (g.z * d20 - g.y * d21) * g.w;
    let gamma = (g.x * d21 - g.y * d20) * g.w;
    return vec3<f32>(1.0 - beta - gamma, beta, gamma);
}

/// Closed-form lattice locate, as lattice.rs AnalyticLattice::locate.
fn icotable_lattice_locate(lv: IcotableLevel, dir: vec3<f32>) -> IcotableFace {
    let i = u32(dot(dir, ICOTABLE_LATTICE_SYMMETRY[0]) < 0.0);
    let j = u32(dot(dir, ICOTABLE_LATTICE_SYMMETRY[1]) < 0.0);
    let k = u32(dot(dir, ICOTABLE_LATTICE_SYMMETRY[2]) < 0.0);
    let group = ((i * 2u + j) * 2u + k) * 4u;
    let f0 = ICOTABLE_LATTICE_MAPPING[group];
    // No EPS as on the CPU: 1e-12 is below f32 noise. The fallback below
    // covers what a tolerance would.
    let out0 = u32(dot(dir, ICOTABLE_LATTICE_EDGE0[f0]) < 0.0);
    let out1 = u32(dot(dir, ICOTABLE_LATTICE_EDGE1[f0]) < 0.0);
    let out2 = u32(dot(dir, ICOTABLE_LATTICE_EDGE2[f0]) < 0.0);
    // Exact arithmetic is outside at most one edge. f32 noise at a corner can
    // put it outside two, whose code would name a face missing that corner
    // (or index past the group): take the candidate that best contains it.
    let two_out = out0 + out1 + out2 > 1u;
    var face = ICOTABLE_LATTICE_MAPPING[group + select(out0 + 2u * out1 + 3u * out2, 0u, two_out)];
    var bary = icotable_lattice_bary(face, dir);
    if two_out {
        var best = min(bary.x, min(bary.y, bary.z));
        for (var c = 0u; c < 4u; c++) {
            let f = ICOTABLE_LATTICE_MAPPING[group + c];
            let b = icotable_lattice_bary(f, dir);
            let m = min(b.x, min(b.y, b.z));
            if m > best { best = m; face = f; bary = b; }
        }
    }

    // This master face's run of vertex ids.
    let ids = lv.faces + face * ((lv.grid + 1u) * (lv.grid + 2u) / 2u);
    let n = f32(lv.grid);
    let ni = i32(lv.grid);
    let u = bary * n;
    let c = clamp(vec3<i32>(floor(u)), vec3<i32>(0), vec3<i32>(ni));
    let fr = u - vec3<f32>(c);
    // u+v+w = n, so the fractions sum to ≈1 (up triangle) or ≈2 (down), or
    // 0 on a lattice vertex, whose weight the third up corner then takes.
    if fr.x + fr.y + fr.z < 1.5 {
        return IcotableFace(
            vec3<u32>(
                icotable_lattice_vertex(lv, ids, c.x + 1, c.y),
                icotable_lattice_vertex(lv, ids, c.x, c.y + 1),
                icotable_lattice_vertex(lv, ids, c.x, c.y),
            ),
            vec3<f32>(fr.x, fr.y, 1.0 - fr.x - fr.y),
        );
    }
    return IcotableFace(
        vec3<u32>(
            icotable_lattice_vertex(lv, ids, c.x, c.y + 1),
            icotable_lattice_vertex(lv, ids, c.x + 1, c.y),
            icotable_lattice_vertex(lv, ids, c.x + 1, c.y + 1),
        ),
        vec3<f32>(1.0) - fr,
    );
}

/// Containing face and barycentric weights, for the level's scheme.
fn icotable_face(lv: IcotableLevel, dir: vec3<f32>) -> IcotableFace {
    if lv.scheme == ICOTABLE_SCHEME_LATTICE { return icotable_lattice_locate(lv, dir); }
    return icotable_locate(lv, dir);
}

/// Nearest vertex; on the lattice the locate corner with the largest weight
/// (the last on a tie, as the CPU's max_by).
fn icotable_nearest(lv: IcotableLevel, dir: vec3<f32>) -> u32 {
    if lv.scheme != ICOTABLE_SCHEME_LATTICE { return icotable_nearest_vertex(lv, dir); }
    let f = icotable_lattice_locate(lv, dir);
    var best = 0u;
    for (var i = 1u; i < 3u; i++) {
        if f.bary[i] >= f.bary[best] { best = i; }
    }
    return f.vertices[best];
}

fn icotable_repulsive() -> IcotableValue {
    return IcotableValue(ICOTABLE_REPULSIVE, 1u);
}

fn icotable_value(u: f32) -> IcotableValue {
    if u >= ICOTABLE_REPULSIVE { return icotable_repulsive(); }
    return IcotableValue(u, 0u);
}

/// Nearest R and ω bin, as Table6DAdaptive::resolve_slab_idx; -1 outside R.
fn icotable_slab(r: f32, omega: f32) -> i32 {
    let rmin = icotable_header_f32(ICOTABLE_H_RMIN);
    let rmax = icotable_header_f32(ICOTABLE_H_RMAX);
    // Negated so NaN counts as outside.
    if !(r >= rmin && r <= rmax) { return -1; }
    let n_r = icotable_word(ICOTABLE_H_N_R);
    let n_omega = icotable_word(ICOTABLE_H_N_OMEGA);
    let ri = min(u32((r - rmin) / icotable_header_f32(ICOTABLE_H_DR) + 0.5), n_r - 1u);
    let wrapped = omega - ICOTABLE_TAU * floor(omega / ICOTABLE_TAU);
    let oi = u32(wrapped / icotable_header_f32(ICOTABLE_H_OMEGA_STEP) + 0.5) % n_omega;
    return i32(ri * n_omega + oi);
}

/// Energy i of the store: an f32 per word, or an f16 pair per word, low half
/// first, where the f16 maximum is the wall.
fn icotable_energy(i: u32) -> f32 {
    if icotable_word(ICOTABLE_H_HALF) == 0u { return bitcast<f32>(icotable_energy_word(i)); }
    let u = unpack2x16float(icotable_energy_word(i >> 1u))[i & 1u];
    if u >= ICOTABLE_HALF_MAX { return ICOTABLE_REPULSIVE; }
    return u;
}

fn icotable_mesh_value(base: u32, n_v: u32, a: u32, b: u32) -> f32 {
    return icotable_energy(base + a * n_v + b);
}

/// Boltzmann-weighted interpolation over the 3×3 face-vertex values, shifted
/// by the minimum weighted value so the exponentials stay in range; an
/// unweighted deep well would underflow the rest in f32.
fn icotable_interpolate(lv: IcotableLevel, base: u32, dir_a: vec3<f32>, dir_b: vec3<f32>, beta: f32) -> IcotableValue {
    let fa = icotable_face(lv, dir_a);
    let fb = icotable_face(lv, dir_b);
    var vals: array<f32, 9>;
    var weights: array<f32, 9>;
    var u_min = ICOTABLE_REPULSIVE;
    for (var i = 0u; i < 3u; i++) {
        for (var j = 0u; j < 3u; j++) {
            let k = i * 3u + j;
            vals[k] = icotable_mesh_value(base, lv.n_vertices, fa.vertices[i], fb.vertices[j]);
            weights[k] = fa.bary[i] * fb.bary[j];
            if weights[k] > 0.0 { u_min = min(u_min, vals[k]); }
        }
    }
    if u_min >= ICOTABLE_REPULSIVE { return icotable_repulsive(); }
    var sum = 0.0;
    for (var k = 0u; k < 9u; k++) {
        // Skipped, not multiplied: an unweighted well overflows exp, and 0·∞ is NaN.
        if weights[k] > 0.0 { sum += weights[k] * exp(-beta * (vals[k] - u_min)); }
    }
    if sum <= 0.0 { return icotable_repulsive(); }
    return icotable_value(u_min - log(sum) / beta);
}

/// HalfTurn's relative orientation of table coordinates, as orient.rs
/// half_turn_relative: F(a) R_z(ω) R_x(π) F(b)⁻¹.
fn icotable_half_turn_relative(omega: f32, a: vec3<f32>, b: vec3<f32>) -> vec4<f32> {
    let half_turn = vec4<f32>(cos(0.5 * omega), sin(0.5 * omega), 0.0, 0.0);
    return icotable_qmul(icotable_qmul(icotable_frame(a), half_turn), icotable_qconj(icotable_frame(b)));
}

/// Tangent `e` at unit `s` carried along the shortest arc to unit `d`, as
/// orient.rs carry_tangent.
fn icotable_carry_tangent(s: vec3<f32>, d: vec3<f32>, e: vec3<f32>) -> vec3<f32> {
    return e - (s + d) * (dot(e, d) / (1.0 + dot(s, d)));
}

/// ω at each vertex pair of faces `fa`, `fb`: relative orientation `q`
/// carried from unit (a, b) along the shortest arcs, read in the vertices'
/// frames, as orient.rs half_turn_transported_omegas (ωᵢⱼ = ωᵢ₀ − δⱼ).
fn icotable_transported_omegas(
    lv: IcotableLevel, fa: IcotableFace, fb: IcotableFace, q: vec4<f32>, a: vec3<f32>, b: vec3<f32>,
) -> array<f32, 9> {
    // Frames computed here rather than packed per vertex: no faster on Metal.
    let x_axis = vec3<f32>(1.0, 0.0, 0.0);
    var y: array<vec3<f32>, 3>;
    for (var j = 0u; j < 3u; j++) {
        let w = icotable_vertex(lv, fb.vertices[j]);
        y[j] = icotable_carry_tangent(w, b, icotable_rotate(icotable_frame(w), x_axis));
    }
    let v = icotable_rotate(q, y[0]);
    var delta: vec3<f32>;
    for (var j = 0u; j < 3u; j++) {
        delta[j] = atan2(dot(b, cross(y[0], y[j])), dot(y[0], y[j]));
    }
    var omegas: array<f32, 9>;
    for (var i = 0u; i < 3u; i++) {
        let u = icotable_vertex(lv, fa.vertices[i]);
        let x = icotable_carry_tangent(u, a, icotable_rotate(icotable_frame(u), x_axis));
        let phase = atan2(dot(a, cross(x, v)), dot(x, v));
        for (var j = 0u; j < 3u; j++) { omegas[i * 3u + j] = phase - delta[j]; }
    }
    return omegas;
}

/// Energy of slab `slab` at a vertex pair of the level its R slice uses.
fn icotable_slab_value(slab: u32, n_v: u32, a: u32, b: u32) -> f32 {
    let at = icotable_word(ICOTABLE_H_SLABS) + 2u * slab;
    let kind = icotable_word(at) & ICOTABLE_KIND_MASK;
    if kind == ICOTABLE_KIND_REPULSIVE { return ICOTABLE_REPULSIVE; }
    if kind == ICOTABLE_KIND_SCALAR { return bitcast<f32>(icotable_word(at + 1u)); }
    return icotable_mesh_value(icotable_word(at + 1u), n_v, a, b);
}

struct IcotableBracket { lo: u32, hi: u32, t: f32 }

/// The ω bins either side of `x`, within one turn of zero, and the upper
/// one's weight, as transport.rs
/// omega_bracket: the seam's gap is its own, and no snap onto a bin.
fn icotable_omega_bracket(x: f32, step: f32, inv_step: f32, n_omega: u32) -> IcotableBracket {
    // Within one turn of zero: one add or subtract wraps it.
    let wrapped = select(select(x, x - ICOTABLE_TAU, x >= ICOTABLE_TAU), x + ICOTABLE_TAU, x < 0.0);
    let lo = min(u32(wrapped * inv_step), n_omega - 1u);
    let start = f32(lo) * step;
    let last = lo + 1u == n_omega;
    let t = select((wrapped - start) * inv_step, (wrapped - start) / (ICOTABLE_TAU - start), last);
    return IcotableBracket(lo, (lo + 1u) % n_omega, clamp(t, 0.0, 1.0));
}

/// A running Boltzmann sum: Σ w·e^{−β(u − u_min)} over the samples so far,
/// rescaled as the minimum falls. Streaming keeps the 18 samples out of a
/// private array, which Metal spills to memory.
struct IcotableSum { u_min: f32, sum: f32 }

/// `acc` plus sample `u` at weight `w`. Zero weights are skipped, as an
/// unweighted well overflows exp, and walls add nothing.
fn icotable_add(acc: IcotableSum, w: f32, u: f32, beta: f32) -> IcotableSum {
    if !(w > 0.0) || u >= ICOTABLE_REPULSIVE { return acc; }
    if u < acc.u_min {
        return IcotableSum(u, acc.sum * exp(-beta * (acc.u_min - u)) + w);
    }
    return IcotableSum(acc.u_min, acc.sum + w * exp(-beta * (u - acc.u_min)));
}

fn icotable_finish(acc: IcotableSum, beta: f32) -> IcotableValue {
    if !(acc.sum > 0.0) { return icotable_repulsive(); }
    return icotable_value(acc.u_min - log(acc.sum) / beta);
}

/// HalfTurn lookup of relative orientation `q` with unit directions (a, b),
/// as adaptive.rs transported (see transport.rs): each vertex pair reads its
/// transported ω between the two bracketing bins, and the 18 samples combine
/// with Boltzmann weighting.
fn icotable_lookup_half_turn(r: f32, q: vec4<f32>, dir_a: vec3<f32>, dir_b: vec3<f32>, beta: f32) -> IcotableValue {
    let rmin = icotable_header_f32(ICOTABLE_H_RMIN);
    if !(r >= rmin && r <= icotable_header_f32(ICOTABLE_H_RMAX)) { return IcotableValue(0.0, 0u); }
    let n_omega = icotable_word(ICOTABLE_H_N_OMEGA);
    let step = icotable_header_f32(ICOTABLE_H_OMEGA_STEP);
    let inv_step = 1.0 / step;
    let ri = min(u32((r - rmin) / icotable_header_f32(ICOTABLE_H_DR) + 0.5), icotable_word(ICOTABLE_H_N_R) - 1u);
    let base = ri * n_omega;
    let level = icotable_word(icotable_word(ICOTABLE_H_SLICE_LEVELS) + ri);
    var acc = IcotableSum(ICOTABLE_REPULSIVE, 0.0);
    if level == ICOTABLE_NO_LEVEL {
        // No mesh: slabs don't vary with direction; ω in a's own frame.
        let s = icotable_qmul(icotable_qmul(icotable_qconj(icotable_frame(dir_a)), q), icotable_frame(dir_b));
        let x = icotable_rotate(s, vec3<f32>(1.0, 0.0, 0.0));
        let br = icotable_omega_bracket(atan2(x.y, x.x), step, inv_step, n_omega);
        acc = icotable_add(acc, 1.0 - br.t, icotable_slab_value(base + br.lo, 0u, 0u, 0u), beta);
        acc = icotable_add(acc, br.t, icotable_slab_value(base + br.hi, 0u, 0u, 0u), beta);
        return icotable_finish(acc, beta);
    }
    let lv = icotable_level(level);
    let fa = icotable_face(lv, dir_a);
    let fb = icotable_face(lv, dir_b);
    let omegas = icotable_transported_omegas(lv, fa, fb, q, dir_a, dir_b);
    for (var i = 0u; i < 3u; i++) {
        for (var j = 0u; j < 3u; j++) {
            let w = fa.bary[i] * fb.bary[j];
            if w > 0.0 {
                let br = icotable_omega_bracket(omegas[i * 3u + j], step, inv_step, n_omega);
                let va = fa.vertices[i];
                let vb = fb.vertices[j];
                acc = icotable_add(acc, w * (1.0 - br.t), icotable_slab_value(base + br.lo, lv.n_vertices, va, vb), beta);
                acc = icotable_add(acc, w * br.t, icotable_slab_value(base + br.hi, lv.n_vertices, va, vb), beta);
            }
        }
    }
    return icotable_finish(acc, beta);
}

/// Table energy at (r, ω, dir_a, dir_b) with Boltzmann weighting at `beta`.
fn icotable_lookup(r: f32, omega: f32, dir_a: vec3<f32>, dir_b: vec3<f32>, beta: f32) -> IcotableValue {
    if icotable_word(ICOTABLE_H_EXCHANGE) == ICOTABLE_EXCHANGE_HALF_TURN {
        let a = normalize(dir_a);
        let b = normalize(dir_b);
        return icotable_lookup_half_turn(r, icotable_half_turn_relative(omega, a, b), a, b, beta);
    }
    let slab = icotable_slab(r, omega);
    if slab < 0 { return IcotableValue(0.0, 0u); }
    let at = icotable_word(ICOTABLE_H_SLABS) + 2u * u32(slab);
    let tag = icotable_word(at);
    let kind = tag & ICOTABLE_KIND_MASK;
    if kind == ICOTABLE_KIND_REPULSIVE { return icotable_repulsive(); }
    if kind == ICOTABLE_KIND_SCALAR { return icotable_value(bitcast<f32>(icotable_word(at + 1u))); }
    let lv = icotable_level(tag >> ICOTABLE_LEVEL_SHIFT);
    let base = icotable_word(at + 1u);
    if kind == ICOTABLE_KIND_NEAREST {
        let a = icotable_nearest(lv, normalize(dir_a));
        let b = icotable_nearest(lv, normalize(dir_b));
        return icotable_value(icotable_mesh_value(base, lv.n_vertices, a, b));
    }
    return icotable_interpolate(lv, base, normalize(dir_a), normalize(dir_b), beta);
}

// --- Lab frame to table coordinates (orient.rs inverse_orient) ---
// Quaternions are vec4(x, y, z, w), i.e. (i, j, k, w).

/// Table coordinates of a pair: separation, dihedral ω, and the two
/// body-frame directions.
struct IcotablePose {
    r: f32,
    omega: f32,
    dir_a: vec3<f32>,
    dir_b: vec3<f32>,
}

fn icotable_qmul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

fn icotable_qconj(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.xyz, q.w);
}

fn icotable_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

/// Shortest rotation taking `u` to `v`; a half turn about a
/// perpendicular axis when they are anti-parallel.
fn icotable_rotation_between(u: vec3<f32>, v: vec3<f32>) -> vec4<f32> {
    let d = dot(u, v);
    if d < -1.0 + 1e-6 {
        var perp = vec3<f32>(0.0, 1.0, 0.0);
        if abs(u.x) < 0.9 { perp = vec3<f32>(1.0, 0.0, 0.0); }
        return vec4<f32>(normalize(cross(u, perp)), 0.0);
    }
    return normalize(vec4<f32>(cross(u, v), 1.0 + d));
}

/// Swing-twist decomposition about z gives ω as the twist and dir_b from
/// the swing, as on the CPU.
fn icotable_inverse_orient(separation: vec3<f32>, q_a: vec4<f32>, q_b: vec4<f32>) -> IcotablePose {
    let z = vec3<f32>(0.0, 0.0, 1.0);
    let r = length(separation);
    if r < 1e-12 { return IcotablePose(0.0, 0.0, z, z); }
    let q_a_inv = icotable_qconj(q_a);
    let dir_a = icotable_rotate(q_a_inv, separation) / r;
    let q3 = icotable_rotation_between(z, dir_a);
    let q_rel = icotable_qmul(icotable_qmul(icotable_qconj(q3), q_a_inv), q_b);
    let twist_raw = vec4<f32>(0.0, 0.0, q_rel.z, q_rel.w);
    var twist = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var omega = 0.0;
    if length(twist_raw) > 1e-12 {
        twist = normalize(twist_raw);
        omega = 2.0 * atan2(q_rel.z, q_rel.w);
    }
    omega = omega - ICOTABLE_TAU * floor(omega / ICOTABLE_TAU);
    let q1 = icotable_qmul(q_rel, icotable_qconj(twist));
    let dir_b = normalize(icotable_rotate(icotable_qconj(q1), -z));
    return IcotablePose(r, omega, dir_a, dir_b);
}

/// The body frame F(d), as orient.rs frame: +z to the frame axis p, then p
/// to d along the shortest arc, cancellation-free up to the pole −p.
fn icotable_frame(d: vec3<f32>) -> vec4<f32> {
    let p = ICOTABLE_FRAME_AXIS;
    let c = dot(p, d);
    var axis = cross(p, d);
    axis = axis - p * dot(p, axis);
    var w = 1.0 + c;
    if c < 0.0 { w = dot(axis, axis) / (1.0 - c); }
    var arc = vec4<f32>(ICOTABLE_FRAME_POLE_AXIS, 0.0);
    if w != 0.0 { arc = normalize(vec4<f32>(axis, w)); }
    return icotable_qmul(arc, ICOTABLE_FRAME_TO_AXIS);
}

/// Table coordinates in the HalfTurn convention (orient.rs Twist::HalfTurn).
fn icotable_inverse_orient_half_turn(separation: vec3<f32>, q_a: vec4<f32>, q_b: vec4<f32>) -> IcotablePose {
    return icotable_half_turn_coords(
        length(separation),
        icotable_rotate(icotable_qconj(q_a), separation),
        icotable_rotate(icotable_qconj(q_b), -separation),
        q_a,
        q_b,
    );
}

/// As orient.rs half_turn_coords: from the bodies' unnormalized directions
/// to each other.
fn icotable_half_turn_coords(r: f32, d_a: vec3<f32>, d_b: vec3<f32>, q_a: vec4<f32>, q_b: vec4<f32>) -> IcotablePose {
    let z = vec3<f32>(0.0, 0.0, 1.0);
    if r < 1e-12 { return IcotablePose(0.0, 0.0, z, z); }
    let dir_a = d_a / r;
    let dir_b = d_b / r;
    // Two independent products, then one: a shorter dependent chain.
    let s = icotable_qmul(
        icotable_qmul(icotable_qconj(icotable_frame(dir_a)), icotable_qconj(q_a)),
        icotable_qmul(q_b, icotable_frame(dir_b)),
    );
    // S x̂ = (cos ω, sin ω, 0).
    let x = icotable_rotate(s, vec3<f32>(1.0, 0.0, 0.0));
    var omega = atan2(x.y, x.x);
    omega = omega - ICOTABLE_TAU * floor(omega / ICOTABLE_TAU);
    return IcotablePose(r, omega, dir_a, dir_b);
}

// --- Pair energy (lookup.rs Lookup6D::pair_energy) ---

/// No component is NaN or ±∞: its exponent bits aren't all ones.
fn icotable_finite(v: vec3<f32>) -> bool {
    let exponent = bitcast<vec3<u32>>(v) & vec3<u32>(0x7F800000u);
    return all(exponent != vec3<u32>(0x7F800000u));
}

/// Σ C·exp(−κr)/r^p over the tail records (the prefactor is folded into C).
/// Each term is scaled by 1/r once per power, as the CPU's powi is exact,
/// and so that no intermediate overflows when the term itself is finite.
fn icotable_tail_energy(r: f32) -> f32 {
    let start = icotable_word(ICOTABLE_H_TAIL);
    let n = icotable_word(ICOTABLE_H_N_TAIL);
    let inv_r = 1.0 / r;
    var sum = 0.0;
    for (var t = 0u; t < n; t++) {
        let at = start + ICOTABLE_TAIL_LEN * t;
        let kappa = bitcast<f32>(icotable_word(at + 1u));
        var term = bitcast<f32>(icotable_word(at)) * exp(-kappa * r);
        for (var k = 0u; k < icotable_word(at + 2u); k++) { term *= inv_r; }
        sum += term;
    }
    return sum;
}

/// Energy of a rigid pair from B's lab-frame offset (b − a) and both lab
/// orientations, as the CPU's pair_energy: repulsive below rmin, so bodies
/// can't pass through each other, and the tail beyond rmax. The CPU panics on
/// a NaN separation; here it is a wall. β must be positive, as on the CPU.
fn icotable_pair_energy(separation: vec3<f32>, q_a: vec4<f32>, q_b: vec4<f32>, beta: f32) -> IcotableValue {
    // Checked on the bits, before any arithmetic: WGSL lets a NaN or ∞
    // result be anything, so a comparison after it can't be trusted.
    if !icotable_finite(separation) { return icotable_repulsive(); }
    let r = length(separation);
    if r < icotable_header_f32(ICOTABLE_H_RMIN) { return icotable_repulsive(); }
    if r > icotable_header_f32(ICOTABLE_H_RMAX) { return icotable_value(icotable_tail_energy(r)); }
    let exchange = icotable_word(ICOTABLE_H_EXCHANGE);
    if exchange == ICOTABLE_EXCHANGE_HALF_TURN {
        // As orient.rs canonical_half_turn, but the directions are computed
        // again from selected arguments rather than selected: shader compilers
        // may fold the negation in −sep differently at each use, and a swapped
        // query must run the very same instructions on the very same bits.
        // One call, not one per branch, for the same reason.
        let swap = icotable_swap_first(
            icotable_rotate(icotable_qconj(q_a), separation), q_a,
            icotable_rotate(icotable_qconj(q_b), -separation), q_b,
        );
        let q1 = select(q_a, q_b, swap);
        let q2 = select(q_b, q_a, swap);
        let p = icotable_inverse_orient_half_turn(select(separation, -separation, swap), q1, q2);
        // The relative orientation itself, not ω: no frame at the query
        // directions enters the transported stencil.
        return icotable_lookup_half_turn(p.r, icotable_qmul(icotable_qconj(q1), q2), p.dir_a, p.dir_b, beta);
    }
    let forward = icotable_ordered(separation, q_a, q_b, beta);
    if exchange == ICOTABLE_EXCHANGE_NONE { return forward; }
    return icotable_combine_orders(forward, icotable_ordered(-separation, q_b, q_a, beta), beta);
}

/// Whether B goes first: its body-frame direction to A, then its quaternion
/// (i, j, k, w), is lexicographically smaller than A's. Unrolled: some
/// backends reject a runtime index into a value array.
fn icotable_swap_first(da: vec3<f32>, q_a: vec4<f32>, db: vec3<f32>, q_b: vec4<f32>) -> bool {
    if da.x != db.x { return da.x > db.x; }
    if da.y != db.y { return da.y > db.y; }
    if da.z != db.z { return da.z > db.z; }
    if q_a.x != q_b.x { return q_a.x > q_b.x; }
    if q_a.y != q_b.y { return q_a.y > q_b.y; }
    if q_a.z != q_b.z { return q_a.z > q_b.z; }
    return q_a.w > q_b.w;
}

fn icotable_ordered(separation: vec3<f32>, q_a: vec4<f32>, q_b: vec4<f32>, beta: f32) -> IcotableValue {
    let p = icotable_inverse_orient(separation, q_a, q_b);
    return icotable_lookup(p.r, p.omega, p.dir_a, p.dir_b, beta);
}

/// The two lookup orders of an exchange table as equally likely stencils,
/// as boltzmann.rs combine with weights ½, ½: shifted by the lower energy so
/// deep wells don't overflow. A wall carries no weight; the flags decide
/// that, so the 1e30 sentinel never enters the arithmetic, whatever β is.
fn icotable_combine_orders(a: IcotableValue, b: IcotableValue, beta: f32) -> IcotableValue {
    if a.repulsive == 1u && b.repulsive == 1u { return icotable_repulsive(); }
    if a.repulsive == 1u { return icotable_value(b.energy + log(2.0) / beta); }
    if b.repulsive == 1u { return icotable_value(a.energy + log(2.0) / beta); }
    let low = min(a.energy, b.energy);
    let sum = 0.5 * (1.0 + exp(-beta * abs(a.energy - b.energy)));
    return icotable_value(low - log(sum) / beta);
}
