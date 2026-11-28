// Dense layer: C = relu(A * B + bias) if relu != 0, else C = A * B + bias.
// A is M x K, B is K x N, bias is N, C is M x N. All f32, row-major.
// Tiled 16x16, same tiling as matmul.wgsl. One WebGPU kernel, one GpuContext.
struct Params { m: u32, k: u32, n: u32, relu: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

const T: u32 = 16u;
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;

@compute @workgroup_size(16, 16)
fn main(
  @builtin(global_invocation_id) g: vec3<u32>,
  @builtin(local_invocation_id) l: vec3<u32>,
) {
  let row = g.y;
  let col = g.x;
  var acc = 0.0;
  let tiles = (p.k + T - 1u) / T;
  for (var t = 0u; t < tiles; t++) {
    let ac = t * T + l.x;
    let br = t * T + l.y;
    ta[l.y * T + l.x] = select(0.0, a[row * p.k + ac], row < p.m && ac < p.k);
    tb[l.y * T + l.x] = select(0.0, b[br * p.n + col], br < p.k && col < p.n);
    workgroupBarrier();
    for (var i = 0u; i < T; i++) { acc += ta[l.y * T + i] * tb[i * T + l.x]; }
    workgroupBarrier();
  }
  if (row < p.m && col < p.n) {
    var v = acc + bias[col];
    if (p.relu != 0u) { v = max(v, 0.0); }
    c[row * p.n + col] = v;
  }
}
