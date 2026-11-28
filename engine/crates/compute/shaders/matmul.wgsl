struct Dims { m: u32, k: u32, n: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;

const T: u32 = 16u;
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn main(
  @builtin(global_invocation_id) g: vec3<u32>,
  @builtin(local_invocation_id) l: vec3<u32>,
) {
  let row = g.y; let col = g.x;
  var acc = 0.0;
  let tiles = (d.k + T - 1u) / T;
  for (var t = 0u; t < tiles; t++) {
    let ac = t * T + l.x;
    let br = t * T + l.y;
    ta[l.y * T + l.x] = select(0.0, a[row * d.k + ac], row < d.m && ac < d.k);
    tb[l.y * T + l.x] = select(0.0, b[br * d.n + col], br < d.k && col < d.n);
    workgroupBarrier();
    for (var i = 0u; i < T; i++) { acc += ta[l.y * T + i] * tb[i * T + l.x]; }
    workgroupBarrier();
  }
  if (row < d.m && col < d.n) { c[row * d.n + col] = acc; }
}
