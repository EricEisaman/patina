use burn::prelude::*;
use burn::nn::{Linear, LinearConfig, Relu};

/// Burn 0.21 style: no generic Backend param. Device is chosen at runtime.
/// On native: Device::wgpu() or Device::cpu(). On web: Device::wgpu() with
/// fallback to Device::cpu() if WebGPU is unavailable.
#[derive(Module, Debug)]
pub struct Mlp {
    l1: Linear,
    l2: Linear,
    act: Relu,
}

impl Mlp {
    pub fn new(device: &Device) -> Self {
        Self {
            l1: LinearConfig::new(784, 128).init(device),
            l2: LinearConfig::new(128, 10).init(device),
            act: Relu::new(),
        }
    }

    pub fn forward(&self, x: Tensor<f32, 2>) -> Tensor<f32, 2> {
        let x = self.l1.forward(x);
        let x = self.act.forward(x);
        self.l2.forward(x)
    }
}

/// Example: run one forward pass on a flat 784-vector.
/// Returns 10 logits on CPU for inspection.
pub fn classify_flat(device: &Device, input_784: &[f32]) -> Vec<f32> {
    let model = Mlp::new(device);
    let x = Tensor::<f32, 2>::from_floats([input_784], device);
    let logits = model.forward(x);
    // to_data is async in Burn 0.21. Block for the example.
    logits.to_data().convert::<f32>().to_vec().unwrap_or_default()
}

/// Staging bridge: patina GpuBuf -> Burn Tensor.
/// Copy via readback in v1. If Burn and patina share one wgpu version and
/// WgpuSetup accepts your device, replace this with zero-copy.
pub async fn from_gpu_buf(ctx: &patina_core::GpuContext, buf: &patina_core::GpuBuf<f32>, rows: usize, cols: usize, device: &Device) -> Tensor<f32, 2> {
    let data = buf.read(ctx).await;
    Tensor::<f32, 2>::from_floats(data.as_slice(), device).reshape([rows, cols])
}
