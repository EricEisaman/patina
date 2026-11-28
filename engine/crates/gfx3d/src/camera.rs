use glam::{Mat4, Vec3};

#[derive(Clone, Copy)]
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

    /// Orbit camera around `target`.
    /// `azimuth` is rotation around Y from +Z, `elevation` is angle above
    /// the XZ plane. Elevation is clamped to +/-85 degrees so the camera
    /// never passes through the pole and flips. FOV is 45 degrees,
    /// near 0.1, far 100.0, up is +Y. These are the defined orbit
    /// camera parameters.
    pub fn orbit(target: Vec3, azimuth: f32, elevation: f32, distance: f32, aspect: f32) -> Self {
        let el = elevation.clamp(-1.483_529_8, 1.483_529_8);
        let eye = target
            + Vec3::new(el.cos() * azimuth.sin(), el.sin(), el.cos() * azimuth.cos()) * distance;
        Self {
            eye,
            target,
            up: Vec3::Y,
            fov_y: std::f32::consts::FRAC_PI_4,
            aspect,
            near: 0.1,
            far: 100.0,
        }
    }

    pub fn view_proj(&self) -> [[f32; 4]; 4] {
        let view = Mat4::look_at_rh(self.eye, self.target, self.up);
        let proj = Mat4::perspective_rh(self.fov_y, self.aspect, self.near, self.far);
        (proj * view).to_cols_array_2d()
    }
}
