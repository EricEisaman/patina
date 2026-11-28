struct Camera { view_proj: mat4x4<f32>, eye: vec4<f32> };
@group(0) @binding(0) var<uniform> cam: Camera;

struct VsIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) m0: vec4<f32>,
  @location(4) m1: vec4<f32>,
  @location(5) m2: vec4<f32>,
  @location(6) m3: vec4<f32>,
  @location(7) color: vec4<f32>,
};
struct VsOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) n: vec3<f32>,
  @location(1) color: vec4<f32>,
  @location(2) world: vec3<f32>,
};

@vertex fn vs_main(v: VsIn) -> VsOut {
  let model = mat4x4<f32>(v.m0, v.m1, v.m2, v.m3);
  var o: VsOut;
  let wp = model * vec4<f32>(v.pos, 1.0);
  o.clip = cam.view_proj * wp;
  o.n = normalize((model * vec4<f32>(v.normal, 0.0)).xyz);
  o.color = v.color;
  o.world = wp.xyz;
  return o;
}

@fragment fn fs_main(i: VsOut) -> @location(0) vec4<f32> {
  let light = normalize(vec3<f32>(0.4, 1.0, 0.3));
  let diff = max(dot(normalize(i.n), light), 0.0);
  // Blinn-Phong: add a small specular term.
  let view_dir = normalize(cam.eye.xyz - i.world);
  let half_dir = normalize(light + view_dir);
  let spec = pow(max(dot(normalize(i.n), half_dir), 0.0), 32.0);
  let lit = i.color.rgb * (0.15 + 0.85 * diff) + vec3<f32>(0.2) * spec;
  return vec4<f32>(lit, i.color.a);
}
