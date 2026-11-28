use patina_compute::{Column, Kernels};
use patina_core::GpuContext;

fn main() {
    pollster::block_on(async {
        let ctx = GpuContext::new(None).await;
        let kernels = Kernels::new(&ctx);
        let col = Column::from_vec(&ctx, &[1.0, 2.0, 3.0, 4.0]);
        let s = col.sum(&ctx, &kernels).await;
        println!("gpu sum = {s} (expect 10)");
        // Native winit loop goes here: create Surface, Renderer, drive render().
        // Keep native as the debug harness. Web is the same crates via patina-web.
    });
}
