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
            "kmeans_assign",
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
