use burn::nn::{Linear, LinearConfig, Relu};
use burn::prelude::*;
use burn::tensor::{Shape, TensorData};

#[derive(Module, Clone, Debug)]
pub struct Mlp<B: Backend> {
    l1: Linear<B>,
    l2: Linear<B>,
    act: Relu,
}

impl<B: Backend> Mlp<B> {
    pub fn new(device: &B::Device) -> Self {
        Self {
            l1: LinearConfig::new(784, 128).init(device),
            l2: LinearConfig::new(128, 10).init(device),
            act: Relu::new(),
        }
    }

    pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.l1.forward(x);
        let x = self.act.forward(x);
        self.l2.forward(x)
    }
}

/// Example: run one forward pass on a flat 784-vector.
/// Returns 10 logits on CPU for inspection.
pub async fn classify_flat<B: Backend>(device: &B::Device, input_784: &[f32]) -> Vec<f32> {
    let model = Mlp::<B>::new(device);
    let data = TensorData::new(input_784.to_vec(), Shape::new([input_784.len()]));
    let x = Tensor::<B, 1>::from_data(data, device).reshape([1, input_784.len()]);
    let logits = model.forward(x);
    logits.to_data().await.convert::<f32>().to_vec().unwrap_or_default()
}

/// Staging bridge: patina GpuBuf -> Burn Tensor.
/// Copy via readback in v1. If Burn and patina share one wgpu version and
/// WgpuSetup accepts your device, replace this with zero-copy.
pub async fn from_gpu_buf<B: Backend>(
    ctx: &patina_core::GpuContext,
    buf: &patina_core::GpuBuf<f32>,
    rows: usize,
    cols: usize,
    device: &B::Device,
) -> Tensor<B, 2> {
    let data = buf.read(ctx).await;
    let tensor_data = TensorData::new(data, Shape::new([rows * cols]));
    Tensor::<B, 1>::from_data(tensor_data, device).reshape([rows, cols])
}
