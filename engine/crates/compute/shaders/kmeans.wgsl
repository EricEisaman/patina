@group(0) @binding(0) var<storage, read> points: array<f32>;
@group(0) @binding(1) var<storage, read> centroids: array<f32>;
@group(0) @binding(2) var<storage, read_write> assignments: array<u32>;
struct KParams { n: u32, d: u32, k: u32, _pad: u32 };
@group(0) @binding(3) var<uniform> p: KParams;

@compute @workgroup_size(256)
fn kmeans_assign(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.n) { return; }
  var best = 0u;
  var best_dist = 3.4028235e38;
  for (var c = 0u; c < p.k; c++) {
    var dist = 0.0;
    for (var j = 0u; j < p.d; j++) {
      let diff = points[gid.x * p.d + j] - centroids[c * p.d + j];
      dist += diff * diff;
    }
    if (dist < best_dist) { best_dist = dist; best = c; }
  }
  assignments[gid.x] = best;
}
