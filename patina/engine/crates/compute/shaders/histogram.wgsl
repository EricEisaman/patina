@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> hist: array<atomic<u32>>;
struct HParams { n: u32, bins: u32, min: f32, max: f32 };
@group(0) @binding(2) var<uniform> p: HParams;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.n) { return; }
  let v = input[gid.x];
  let t = clamp((v - p.min) / max(p.max - p.min, 1e-6), 0.0, 0.999999);
  let bin = u32(t * f32(p.bins));
  atomicAdd(&hist[bin], 1u);
}
