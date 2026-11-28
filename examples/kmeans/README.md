# k-means example

Data flow:
1. Points: `GpuBuf<f32>` n x d, from `patina-compute::Column` or CSV on CPU.
2. Centroids: `GpuBuf<f32>` k x d.
3. `Kernels::kmeans_assign()` dispatches `kmeans.wgsl` assign, returns `GpuBuf<u32>` assignments.
4. Recompute centroids on GPU (second kernel) or read assignments and update on CPU for v1.
5. Render: same points buffer as instance positions in `patina-gfx3d`, colored by assignment. No CPU copy.
