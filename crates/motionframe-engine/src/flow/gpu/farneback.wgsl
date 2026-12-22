// Farneback dense optical flow on the GPU.
//
// Port of the CPU path in `flow/{pyramid,poly,update,farneback}.rs`, itself
// derived from OpenCV's `optflowgf.cpp`. See THIRD-PARTY-LICENSES.md.
//
// One dispatch sequence handles a segment: P+1 consecutive frames and the 2P
// flow jobs between them. Job j belongs to pair j/2; even jobs run frame
// (j/2) -> (j/2 + 1), odd jobs run the reverse. Frames and jobs ride on the
// z axis of every dispatch.
//
// Every `fma` below sits where the CPU path calls `mul_add`.

struct Params {
    // Full-resolution frame size.
    src_w: u32,
    src_h: u32,
    // Size of the pyramid level being processed.
    dst_w: u32,
    dst_h: u32,
    // Size of the next coarser level; prev_w == 0 at the coarsest level.
    prev_w: u32,
    prev_h: u32,
    // Level blur kernel: tap count and offset into `kern`.
    blur_ksize: u32,
    blur_koff: u32,
    // Poly expansion: half-width n, offset of g | xg | xxg in `kern`.
    poly_n: u32,
    poly_koff: u32,
    // Update window kernel: tap count and offset into `kern`.
    win_ksize: u32,
    win_koff: u32,
    // Element offsets into `flows` for this level and the coarser one.
    flow_cur: u32,
    flow_prev: u32,
    ig11: f32,
    ig03: f32,
    ig33: f32,
    ig55: f32,
    solve_scale: f32,
    up_scale: f32,
    regularization: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> kern: array<f32>;
// Frame f, full resolution: [f][y][x].
@group(0) @binding(2) var<storage, read> gray: array<f32>;
// Frame f at the current level: [f][y][x].
@group(0) @binding(3) var<storage, read_write> level: array<f32>;
// Reused per stage pair: blur rows [f][y][x], poly rows [f][3][y][x],
// update rows [job][5][y][x].
@group(0) @binding(4) var<storage, read_write> scratch: array<f32>;
// Poly coefficients [f][5][y][x], channel order r4, r6, r5, r2, r3.
@group(0) @binding(5) var<storage, read_write> poly: array<f32>;
// Flow per job at the current and coarser level, [job][y][x].
@group(0) @binding(6) var<storage, read_write> flows: array<vec2<f32>>;

// BORDER_REFLECT_101, as `pyramid::reflect_101`.
fn reflect101(idx: i32, len: i32) -> i32 {
    if (idx >= 0 && idx < len) {
        return idx;
    }
    let border = len - 1;
    if (border == 0) {
        return 0;
    }
    var i = abs(idx);
    i = i % (2 * border);
    if (i >= len) {
        i = 2 * border - i;
    }
    return i;
}

// Pyramid, pass 1: horizontal blur of the full-resolution frame.
@compute @workgroup_size(16, 16, 1)
fn blur_h(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.src_w || id.y >= p.src_h) {
        return;
    }
    let row = id.z * p.src_w * p.src_h + id.y * p.src_w;
    let half = i32(p.blur_ksize / 2u);
    let w = i32(p.src_w);
    var sum = 0.0;
    for (var k = 0u; k < p.blur_ksize; k++) {
        let sx = reflect101(i32(id.x) + i32(k) - half, w);
        sum += gray[row + u32(sx)] * kern[p.blur_koff + k];
    }
    scratch[row + id.x] = sum;
}

fn blur_v_at(frame: u32, x: u32, y: u32) -> f32 {
    let plane = frame * p.src_w * p.src_h;
    let half = i32(p.blur_ksize / 2u);
    let h = i32(p.src_h);
    var sum = 0.0;
    for (var k = 0u; k < p.blur_ksize; k++) {
        let sy = reflect101(i32(y) + i32(k) - half, h);
        sum += scratch[plane + u32(sy) * p.src_w + x] * kern[p.blur_koff + k];
    }
    return sum;
}

// Pyramid, pass 2: vertical blur fused with the bilinear resize to the level
// size. Each output pixel blurs only the four source samples it reads.
@compute @workgroup_size(16, 16, 1)
fn blur_resize(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.dst_w || id.y >= p.dst_h) {
        return;
    }
    let out = id.z * p.dst_w * p.dst_h + id.y * p.dst_w + id.x;
    if (p.dst_w == p.src_w && p.dst_h == p.src_h) {
        level[out] = blur_v_at(id.z, id.x, id.y);
        return;
    }
    let sw = f32(p.src_w);
    let sh = f32(p.src_h);
    let sx = clamp((f32(id.x) + 0.5) * sw / f32(p.dst_w) - 0.5, 0.0, sw - 1.0);
    let sy = clamp((f32(id.y) + 0.5) * sh / f32(p.dst_h) - 0.5, 0.0, sh - 1.0);
    let x0 = u32(floor(sx));
    let y0 = u32(floor(sy));
    let x1 = min(x0 + 1u, p.src_w - 1u);
    let y1 = min(y0 + 1u, p.src_h - 1u);
    let fx = sx - f32(x0);
    let fy = sy - f32(y0);
    let v00 = blur_v_at(id.z, x0, y0);
    let v10 = blur_v_at(id.z, x1, y0);
    let v01 = blur_v_at(id.z, x0, y1);
    let v11 = blur_v_at(id.z, x1, y1);
    level[out] = fma(
        v00 * (1.0 - fx),
        1.0 - fy,
        fma(v10 * fx, 1.0 - fy, fma(v01 * (1.0 - fx), fy, v11 * fx * fy)),
    );
}

// Poly expansion, pass 1: row convolutions with g, xg, xxg (BORDER_REPLICATE).
@compute @workgroup_size(16, 16, 1)
fn poly_h(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.dst_w || id.y >= p.dst_h) {
        return;
    }
    let lk = p.dst_w * p.dst_h;
    let row = id.z * lk + id.y * p.dst_w;
    let n = i32(p.poly_n);
    let ks = 2u * p.poly_n + 1u;
    let last = i32(p.dst_w) - 1;
    var sg = 0.0;
    var sxg = 0.0;
    var sxxg = 0.0;
    for (var k = 0u; k < ks; k++) {
        let sx = clamp(i32(id.x) + i32(k) - n, 0, last);
        let v = level[row + u32(sx)];
        sg += v * kern[p.poly_koff + k];
        sxg += v * kern[p.poly_koff + ks + k];
        sxxg += v * kern[p.poly_koff + 2u * ks + k];
    }
    let idx = id.y * p.dst_w + id.x;
    let base = id.z * 3u * lk;
    scratch[base + idx] = sg;
    scratch[base + lk + idx] = sxg;
    scratch[base + 2u * lk + idx] = sxxg;
}

// Poly expansion, pass 2: column convolutions, then the five coefficients.
@compute @workgroup_size(16, 16, 1)
fn poly_v(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.dst_w || id.y >= p.dst_h) {
        return;
    }
    let lk = p.dst_w * p.dst_h;
    let base = id.z * 3u * lk;
    let n = i32(p.poly_n);
    let ks = 2u * p.poly_n + 1u;
    let last = i32(p.dst_h) - 1;
    var b1 = 0.0;
    var b2 = 0.0;
    var b3 = 0.0;
    var b4 = 0.0;
    var b5 = 0.0;
    var b6 = 0.0;
    for (var k = 0u; k < ks; k++) {
        let sy = clamp(i32(id.y) + i32(k) - n, 0, last);
        let i = base + u32(sy) * p.dst_w + id.x;
        let rg = scratch[i];
        let rxg = scratch[i + lk];
        let rxxg = scratch[i + 2u * lk];
        let g = kern[p.poly_koff + k];
        let xg = kern[p.poly_koff + ks + k];
        let xxg = kern[p.poly_koff + 2u * ks + k];
        b1 = fma(g, rg, b1);
        b2 = fma(xg, rg, b2);
        b4 = fma(xxg, rg, b4);
        b3 = fma(g, rxg, b3);
        b5 = fma(g, rxxg, b5);
        b6 = fma(xg, rxg, b6);
    }
    let out = id.z * 5u * lk + id.y * p.dst_w + id.x;
    poly[out] = fma(b5, p.ig33, b1 * p.ig03);
    poly[out + lk] = b6 * p.ig55;
    poly[out + 2u * lk] = fma(b4, p.ig33, b1 * p.ig03);
    poly[out + 3u * lk] = b3 * p.ig11;
    poly[out + 4u * lk] = b2 * p.ig11;
}

// Level entry: zero flow at the coarsest level, else bilinear upsample of the
// coarser level's flow scaled by 1/pyr_scale (`farneback::upsample_flow`).
@compute @workgroup_size(16, 16, 1)
fn flow_init(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.dst_w || id.y >= p.dst_h) {
        return;
    }
    let out = p.flow_cur + id.z * p.dst_w * p.dst_h + id.y * p.dst_w + id.x;
    if (p.prev_w == 0u) {
        flows[out] = vec2<f32>(0.0, 0.0);
        return;
    }
    let pw = f32(p.prev_w);
    let ph = f32(p.prev_h);
    let sx = clamp((f32(id.x) + 0.5) * pw / f32(p.dst_w) - 0.5, 0.0, pw - 1.0);
    let sy = clamp((f32(id.y) + 0.5) * ph / f32(p.dst_h) - 0.5, 0.0, ph - 1.0);
    let x0 = u32(floor(sx));
    let y0 = u32(floor(sy));
    let x1 = min(x0 + 1u, p.prev_w - 1u);
    let y1 = min(y0 + 1u, p.prev_h - 1u);
    let fx = sx - f32(x0);
    let fy = sy - f32(y0);
    let plane = p.flow_prev + id.z * p.prev_w * p.prev_h;
    let v00 = flows[plane + y0 * p.prev_w + x0];
    let v10 = flows[plane + y0 * p.prev_w + x1];
    let v01 = flows[plane + y1 * p.prev_w + x0];
    let v11 = flows[plane + y1 * p.prev_w + x1];
    let gx = 1.0 - fx;
    let gy = 1.0 - fy;
    let v = fma(v00 * gx, vec2(gy), fma(v10 * fx, vec2(gy), fma(v01 * gx, vec2(fy), v11 * fx * fy)));
    flows[out] = v * p.up_scale;
}

// OpenCV's BORDER=5 attenuation, {0.14, 0.14, 0.4472, 0.4472, 0.4472}.
fn border_weight(i: i32, len: i32) -> f32 {
    var e = -1;
    if (i < 5) {
        e = i;
    } else if (i >= len - 5) {
        e = len - i - 1;
    }
    if (e < 0) {
        return 1.0;
    }
    if (e < 2) {
        return 0.14;
    }
    return 0.4472;
}

fn sample4(i00: u32, i10: u32, i01: u32, i11: u32, w00: f32, w10: f32, w01: f32, w11: f32) -> f32 {
    return fma(poly[i00], w00, fma(poly[i10], w10, fma(poly[i01], w01, poly[i11] * w11)));
}

const UPD_WG: u32 = 256u;
// UPD_WG plus a halo for windows up to 64 taps.
const UPD_SPAN: u32 = 320u;
var<workgroup> tile: array<f32, 1600>;

// Per-pixel matrices (`update::build_matrices_parallel`) written to tile slot.
fn load_matrices(slot: u32, job: u32, x: u32, y: u32) {
    let w = p.dst_w;
    let h = p.dst_h;
    let lk = w * h;
    let pair = job / 2u;
    let dir = job % 2u;
    let fa = pair + dir;
    let fb = pair + 1u - dir;
    let idx = y * w + x;

    let pa = fa * 5u * lk + idx;
    let r4a = poly[pa];
    let r6a = poly[pa + lk];
    let r5a = poly[pa + 2u * lk];
    let r2a = poly[pa + 3u * lk];
    let r3a = poly[pa + 4u * lk];

    let d = flows[p.flow_cur + job * lk + idx];
    let sx = clamp(f32(x) + d.x, 0.0, f32(w - 1u));
    let sy = clamp(f32(y) + d.y, 0.0, f32(h - 1u));
    let x0 = u32(floor(sx));
    let y0 = u32(floor(sy));
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let ax = sx - f32(x0);
    let ay = sy - f32(y0);
    let w00 = (1.0 - ax) * (1.0 - ay);
    let w10 = ax * (1.0 - ay);
    let w01 = (1.0 - ax) * ay;
    let w11 = ax * ay;
    let pb = fb * 5u * lk;
    let i00 = pb + y0 * w + x0;
    let i10 = pb + y0 * w + x1;
    let i01 = pb + y1 * w + x0;
    let i11 = pb + y1 * w + x1;
    let r4b = sample4(i00, i10, i01, i11, w00, w10, w01, w11);
    let r6b = sample4(i00 + lk, i10 + lk, i01 + lk, i11 + lk, w00, w10, w01, w11);
    let r5b = sample4(i00 + 2u * lk, i10 + 2u * lk, i01 + 2u * lk, i11 + 2u * lk, w00, w10, w01, w11);
    let r2b = sample4(i00 + 3u * lk, i10 + 3u * lk, i01 + 3u * lk, i11 + 3u * lk, w00, w10, w01, w11);
    let r3b = sample4(i00 + 4u * lk, i10 + 4u * lk, i01 + 4u * lk, i11 + 4u * lk, w00, w10, w01, w11);

    let a = (r4a + r4b) * 0.5;
    let b = (r6a + r6b) * 0.25;
    let c = (r5a + r5b) * 0.5;
    let dd = fma(r2b - r2a, 0.5, fma(a, d.x, b * d.y));
    let e = fma(r3b - r3a, 0.5, fma(b, d.x, c * d.y));

    let bw = border_weight(i32(x), i32(w)) * border_weight(i32(y), i32(h));
    let bw2 = bw * bw;
    tile[slot] = fma(a, a, b * b) * bw2;
    tile[UPD_SPAN + slot] = fma(b, a, b * c) * bw2;
    tile[2u * UPD_SPAN + slot] = fma(b, b, c * c) * bw2;
    tile[3u * UPD_SPAN + slot] = fma(a, dd, b * e) * bw2;
    tile[4u * UPD_SPAN + slot] = fma(b, dd, c * e) * bw2;
}

// Update, pass 1: matrices for a 256-pixel row segment plus halo, then the
// horizontal window sum (BORDER_REPLICATE via clamped matrix positions).
@compute @workgroup_size(256, 1, 1)
fn update_h(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let w = p.dst_w;
    let y = wg.y;
    let job = wg.z;
    let half = p.win_ksize / 2u;
    let span = UPD_WG + 2u * half;
    let x_start = i32(wg.x * UPD_WG) - i32(half);
    for (var r = 0u; r < 2u; r++) {
        let i = lid.x + r * UPD_WG;
        if (i < span) {
            let sx = u32(clamp(x_start + i32(i), 0, i32(w) - 1));
            load_matrices(i, job, sx, y);
        }
    }
    workgroupBarrier();

    let x = wg.x * UPD_WG + lid.x;
    if (x >= w) {
        return;
    }
    // Tap-outer with one accumulator per channel: five independent chains
    // instead of five serial ones. Per-channel summation order is unchanged.
    var s0 = 0.0;
    var s1 = 0.0;
    var s2 = 0.0;
    var s3 = 0.0;
    var s4 = 0.0;
    for (var k = 0u; k < p.win_ksize; k++) {
        let i = lid.x + k;
        let kv = kern[p.win_koff + k];
        s0 += tile[i] * kv;
        s1 += tile[UPD_SPAN + i] * kv;
        s2 += tile[2u * UPD_SPAN + i] * kv;
        s3 += tile[3u * UPD_SPAN + i] * kv;
        s4 += tile[4u * UPD_SPAN + i] * kv;
    }
    let lk = w * p.dst_h;
    let out = job * 5u * lk + y * w + x;
    scratch[out] = s0;
    scratch[out + lk] = s1;
    scratch[out + 2u * lk] = s2;
    scratch[out + 3u * lk] = s3;
    scratch[out + 4u * lk] = s4;
}

// Update, pass 2: vertical window sum, then the 2x2 solve that overwrites the
// flow (`update::solve_flow_parallel`).
@compute @workgroup_size(16, 16, 1)
fn update_v(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = p.dst_w;
    let h = p.dst_h;
    if (id.x >= w || id.y >= h) {
        return;
    }
    let lk = w * h;
    let base = id.z * 5u * lk + id.x;
    let half = i32(p.win_ksize / 2u);
    let last = i32(h) - 1;
    var s0 = 0.0;
    var s1 = 0.0;
    var s2 = 0.0;
    var s3 = 0.0;
    var s4 = 0.0;
    for (var k = 0u; k < p.win_ksize; k++) {
        let sy = clamp(i32(id.y) + i32(k) - half, 0, last);
        let i = base + u32(sy) * w;
        let kv = kern[p.win_koff + k];
        s0 += scratch[i] * kv;
        s1 += scratch[i + lk] * kv;
        s2 += scratch[i + 2u * lk] * kv;
        s3 += scratch[i + 3u * lk] * kv;
        s4 += scratch[i + 4u * lk] * kv;
    }
    let g11 = s0 * p.solve_scale;
    let g12 = s1 * p.solve_scale;
    let g22 = s2 * p.solve_scale;
    let h1 = s3 * p.solve_scale;
    let h2 = s4 * p.solve_scale;
    let idet = 1.0 / (fma(g11, g22, -(g12 * g12)) + p.regularization);
    let fx = fma(g22, h1, -(g12 * h2)) * idet;
    let fy = fma(g11, h2, -(g12 * h1)) * idet;
    flows[p.flow_cur + id.z * lk + id.y * w + id.x] = vec2<f32>(fx, fy);
}
