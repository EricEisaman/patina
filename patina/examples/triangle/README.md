# triangle example

Start here. Order in gfx3d:
1. Triangle, one render pass, depth buffer.
2. Camera UBO + view_proj.
3. Indexed mesh.
4. Texture + Blinn-Phong, then PBR.
5. glTF, instancing, frustum culling in compute, shadow maps.

Renderer API: `Renderer::new()`, `set_camera()`, `render(target, draws)`.
Draws are `(&Mesh, &instance_buffer, count)`. Instance buffer can be written by a compute kernel.
