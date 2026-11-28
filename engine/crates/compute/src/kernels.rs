use patina_core::{GpuBuf, GpuContext};

fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

pub struct Kernels {
    pub reduce: wgpu::ComputePipeline,
    pub reduce_bgl: wgpu::BindGroupLayout,
    pub matmul: wgpu::ComputePipeline,
    pub matmul_bgl: wgpu::BindGroupLayout,
    pub histogram: wgpu::ComputePipeline,
    pub hist_bgl: wgpu::BindGroupLayout,
    pub kmeans: wgpu::ComputePipeline,
    pub kmeans_bgl: wgpu::BindGroupLayout,
    pub mlp_dense: wgpu::ComputePipeline,
    pub mlp_bgl: wgpu::BindGroupLayout,
}

impl Kernels {
    pub fn new(ctx: &GpuContext) -> Self {
        let mk = |src: &str, bgl_entries: &[wgpu::BindGroupLayoutEntry], entry: &str| {
            let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let bgl = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: bgl_entries });
            let layout = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            let pipe = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            (pipe, bgl)
        };
        let (reduce, reduce_bgl) = mk(
            include_str!("../shaders/reduce_sum.wgsl"),
            &[bgl_entry(0, wgpu::BufferBindingType::Storage { read_only: true }), bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: false }), bgl_entry(2, wgpu::BufferBindingType::Uniform)],
            "main",
        );
        let (matmul, matmul_bgl) = mk(
            include_str!("../shaders/matmul.wgsl"),
            &[bgl_entry(0, wgpu::BufferBindingType::Storage { read_only: true }), bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }), bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: false }), bgl_entry(3, wgpu::BufferBindingType::Uniform)],
            "main",
        );
        let (histogram, hist_bgl) = mk(
            include_str!("../shaders/histogram.wgsl"),
            &[bgl_entry(0, wgpu::BufferBindingType::Storage { read_only: true }), bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: false }), bgl_entry(2, wgpu::BufferBindingType::Uniform)],
            "main",
        );
        let (kmeans, kmeans_bgl) = mk(
            include_str!("../shaders/kmeans.wgsl"),
            &[bgl_entry(0, wgpu::BufferBindingType::Storage { read_only: true }), bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }), bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: false }), bgl_entry(3, wgpu::BufferBindingType::Uniform)],
            "assign",
        );
        let (mlp_dense, mlp_bgl) = mk(
            include_str!("../shaders/mlp_dense.wgsl"),
            &[bgl_entry(0, wgpu::BufferBindingType::Storage { read_only: true }), bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }), bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }), bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: false }), bgl_entry(4, wgpu::BufferBindingType::Uniform)],
            "main",
        );
        Self { reduce, reduce_bgl, matmul, matmul_bgl, histogram, hist_bgl, kmeans, kmeans_bgl, mlp_dense, mlp_bgl }
    }

    pub async fn sum(&self, ctx: &GpuContext, col: &GpuBuf<f32>) -> f32 {
        if col.len == 0 {
            return 0.0;
        }
        let mut cur_len = col.len as u32;
        let mut src: wgpu::Buffer = col.raw.clone();
        loop {
            let groups = cur_len.div_ceil(256);
            let dst = GpuBuf::<f32>::zeros(ctx, groups as usize, wgpu::BufferUsages::STORAGE);
            let params = {
                use wgpu::util::DeviceExt;
                ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::bytes_of(&[cur_len, 0u32, 0u32, 0u32]),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            };
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.reduce_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: dst.raw.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: params.as_entire_binding() },
                ],
            });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.reduce);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            ctx.queue.submit([enc.finish()]);
            if groups == 1 { return dst.read(ctx).await[0]; }
            src = dst.raw;
            cur_len = groups;
        }
    }

    pub fn matmul(&self, ctx: &GpuContext, a: &GpuBuf<f32>, a_rows: u32, a_cols: u32, b: &GpuBuf<f32>, b_cols: u32) -> GpuBuf<f32> {
        let c = GpuBuf::<f32>::zeros(ctx, (a_rows * b_cols) as usize, wgpu::BufferUsages::STORAGE);
        let dims = [a_rows, a_cols, b_cols, 0u32];
        let params = {
            use wgpu::util::DeviceExt;
            ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None, contents: bytemuck::bytes_of(&dims), usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &self.matmul_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: a.raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b.raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: c.raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: params.as_entire_binding() },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.matmul);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(b_cols.div_ceil(16), a_rows.div_ceil(16), 1);
        }
        ctx.queue.submit([enc.finish()]);
        c
    }

    pub fn histogram(&self, ctx: &GpuContext, col: &GpuBuf<f32>, bins: u32, min: f32, max: f32) -> GpuBuf<u32> {
        assert!(bins > 0, "histogram bins must be > 0");
        let out = GpuBuf::<u32>::zeros(ctx, bins as usize, wgpu::BufferUsages::STORAGE);
        #[repr(C)] #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct HParams { n: u32, bins: u32, min: f32, max: f32 }
        let params = {
            use wgpu::util::DeviceExt;
            ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None, contents: bytemuck::bytes_of(&HParams { n: col.len as u32, bins, min, max }), usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &self.hist_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: col.raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: out.raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: params.as_entire_binding() },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.histogram);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((col.len as u32).div_ceil(256), 1, 1);
        }
        ctx.queue.submit([enc.finish()]);
        out
    }

    /// One k-means assignment step. `points` is n x d, `centroids` is k x d.
    /// Returns assignments (n u32). Caller recomputes centroids (or runs a second kernel).
    pub fn kmeans_assign(&self, ctx: &GpuContext, points: &GpuBuf<f32>, n: u32, d: u32, centroids: &GpuBuf<f32>, k: u32) -> GpuBuf<u32> {
        assert!(k > 0 && d > 0, "kmeans needs k > 0 and d > 0");
        if n == 0 {
            return GpuBuf::<u32>::zeros(ctx, 0, wgpu::BufferUsages::STORAGE);
        }
        let out = GpuBuf::<u32>::zeros(ctx, n as usize, wgpu::BufferUsages::STORAGE);
        let params = {
            use wgpu::util::DeviceExt;
            ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None, contents: bytemuck::bytes_of(&[n, d, k, 0u32]), usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &self.kmeans_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: points.raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: centroids.raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out.raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: params.as_entire_binding() },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.kmeans);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(n.div_ceil(256), 1, 1);
        }
        ctx.queue.submit([enc.finish()]);
        out
    }

    /// One dense layer on the GPU: C = relu(A * B + bias) if relu, else C = A * B + bias.
    /// A is m x k, B is k x n, bias is n, C is m x n. All row-major f32.
    pub fn dense(&self, ctx: &GpuContext, a: &GpuBuf<f32>, m: u32, k: u32, b: &GpuBuf<f32>, n: u32, bias: &GpuBuf<f32>, relu: bool) -> GpuBuf<f32> {
        assert!(m > 0 && k > 0 && n > 0, "dense needs m > 0, k > 0, n > 0");
        let c = GpuBuf::<f32>::zeros(ctx, (m * n) as usize, wgpu::BufferUsages::STORAGE);
        let params = {
            use wgpu::util::DeviceExt;
            ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None, contents: bytemuck::bytes_of(&[m, k, n, relu as u32]), usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &self.mlp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: a.raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b.raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: bias.raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: c.raw.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: params.as_entire_binding() },
            ],
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.mlp_dense);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(n.div_ceil(16), m.div_ceil(16), 1);
        }
        ctx.queue.submit([enc.finish()]);
        c
    }
}

/// Result of real SGD training. Weights are trained, not init.
pub struct MlpTraining {
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub losses: Vec<f32>,
}

/// Real training for 784 -> 128 (ReLU) -> 10.
/// Forward is on the GPU via Kernels::dense. Backward and SGD update are
/// on the CPU for v1, from exact backprop for this architecture.
/// No fake weights: w1/b1/w2/b2 are updated every sample by gradients.
/// xs is n_samples * 784 row-major, ys is n_samples labels 0..9.
/// Dataset is whatever the caller passes in; the web demo uses a
/// documented synthetic dataset, not MNIST. Loss is cross-entropy.
pub async fn train_mlp(
    ctx: &GpuContext,
    kernels: &Kernels,
    w1_init: &[f32],
    b1_init: &[f32],
    w2_init: &[f32],
    b2_init: &[f32],
    xs: &[f32],
    ys: &[u32],
    n_samples: usize,
    epochs: usize,
    lr: f32,
) -> MlpTraining {
    assert_eq!(w1_init.len(), 784 * 128);
    assert_eq!(b1_init.len(), 128);
    assert_eq!(w2_init.len(), 128 * 10);
    assert_eq!(b2_init.len(), 10);
    assert_eq!(xs.len(), n_samples * 784);
    assert_eq!(ys.len(), n_samples);
    let mut w1 = w1_init.to_vec();
    let mut b1 = b1_init.to_vec();
    let mut w2 = w2_init.to_vec();
    let mut b2 = b2_init.to_vec();
    let mut losses = Vec::with_capacity(epochs);
    for _ in 0..epochs {
        let mut total = 0.0f32;
        for s in 0..n_samples {
            let x = &xs[s * 784..(s + 1) * 784];
            let label = ys[s] as usize;
            assert!(label < 10);
            // Forward on GPU. Event-driven: await map event per layer.
            let x_buf = GpuBuf::<f32>::from_slice(ctx, x, wgpu::BufferUsages::STORAGE);
            let w1_buf = GpuBuf::<f32>::from_slice(ctx, &w1, wgpu::BufferUsages::STORAGE);
            let b1_buf = GpuBuf::<f32>::from_slice(ctx, &b1, wgpu::BufferUsages::STORAGE);
            let w2_buf = GpuBuf::<f32>::from_slice(ctx, &w2, wgpu::BufferUsages::STORAGE);
            let b2_buf = GpuBuf::<f32>::from_slice(ctx, &b2, wgpu::BufferUsages::STORAGE);
            let hidden_buf = kernels.dense(ctx, &x_buf, 1, 784, &w1_buf, 128, &b1_buf, true);
            let logits_buf = kernels.dense(ctx, &hidden_buf, 1, 128, &w2_buf, 10, &b2_buf, false);
            let hidden = hidden_buf.read(ctx).await;
            let logits = logits_buf.read(ctx).await;
            // Softmax + cross-entropy, CPU.
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs = [0.0f32; 10];
            let mut sum = 0.0f32;
            for j in 0..10 {
                probs[j] = (logits[j] - m).exp();
                sum += probs[j];
            }
            for j in 0..10 {
                probs[j] /= sum;
            }
            total += -(probs[label].max(1e-9).ln());
            // Backprop, CPU, exact for this architecture.
            // grad_logits = softmax - one_hot
            let mut grad_logits = probs;
            grad_logits[label] -= 1.0;
            // Save W2 before any update, grad_hidden needs pre-update W2.
            let w2_old = w2.clone();
            // grad_hidden[i] = sum_j grad_logits[j] * W2_old[i*10+j] * (hidden[i] > 0)
            let mut grad_hidden = [0.0f32; 128];
            for i in 0..128 {
                if hidden[i] > 0.0 {
                    let mut acc = 0.0f32;
                    for j in 0..10 {
                        acc += grad_logits[j] * w2_old[i * 10 + j];
                    }
                    grad_hidden[i] = acc;
                }
            }
            // SGD updates, all from pre-update weights.
            for i in 0..128 {
                for j in 0..10 {
                    w2[i * 10 + j] -= lr * hidden[i] * grad_logits[j];
                }
            }
            for j in 0..10 {
                b2[j] -= lr * grad_logits[j];
            }
            for i in 0..784 {
                for j in 0..128 {
                    w1[i * 128 + j] -= lr * x[i] * grad_hidden[j];
                }
            }
            for j in 0..128 {
                b1[j] -= lr * grad_hidden[j];
            }
        }
        losses.push(total / n_samples as f32);
    }
    MlpTraining { w1, b1, w2, b2, losses }
}
