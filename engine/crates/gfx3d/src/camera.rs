use glam::{Mat4, Vec3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

impl Camera {
    pub fn new(eye: Vec3, target: Vec3, up: Vec3, fov_y: f32, aspect: f32, near: f32, far: f32) -> Self {
        Self { eye, target, up, fov_y, aspect, near, far }
    }
    /// Look-at camera: eye at `eye`, looking at `target`, up `up`.
    /// FOV 45 degrees, aspect from the caller, near 0.1, far 100.
    pub fn look_at(eye: Vec3, target: Vec3, aspect: f32) -> Self {
        Self { eye, target, up: Vec3::Y, fov_y: 0.785, aspect, near: 0.1, far: 100.0 }
    }
    /// Perspective camera at origin looking down -Z, for quick demos.
    pub fn perspective(fov_y: f32, aspect: f32, near: f32, far: f32) -> Self {
        Self { eye: Vec3::new(0.0, 0.0, 3.0), target: Vec3::ZERO, up: Vec3::Y, fov_y, aspect, near, far }
    }
    /// Orbit camera: `azimuth` and `elevation` in radians, `distance` from `target`.
    /// Elevation is clamped to (-89deg, 89deg) so up never flips.
    pub fn orbit(target: Vec3, azimuth: f32, elevation: f32, distance: f32, aspect: f32) -> Self {
        let elev = elevation.clamp(-1.553, 1.553);
        let eye = target + Vec3::new(
            distance * elev.cos() * azimuth.sin(),
            distance * elev.sin(),
            distance * elev.cos() * azimuth.cos(),
        );
        Self { eye, target, up: Vec3::Y, fov_y: 0.785, aspect, near: 0.1, far: 100.0 }
    }
    pub fn view(&self) -> [[f32; 4]; 4] {
        Mat4::look_at_rh(self.eye, self.target, self.up).to_cols_array_2d()
    }
    pub fn projection(&self) -> [[f32; 4]; 4] {
        Mat4::perspective_rh(self.fov_y, self.aspect, self.near, self.far).to_cols_array_2d()
    }
    pub fn view_proj(&self) -> [[f32; 4]; 4] {
        let view = Mat4::look_at_rh(self.eye, self.target, self.up);
        let proj = Mat4::perspective_rh(self.fov_y, self.aspect, self.near, self.far);
        (proj * view).to_cols_array_2d()
    }
    pub fn with_aspect(mut self, aspect: f32) -> Self { self.aspect = aspect; self }
}
