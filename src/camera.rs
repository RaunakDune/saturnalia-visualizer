use glam::{DVec3, Mat4, Vec3};

use crate::physics::{kepler_omega, SATURN_RADIUS_KM, SATURN_RADIUS_M};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CameraPreset {
    BRingSkimDip,
    CassiniEdge,
    InnerBRingGiantSaturn,
    ARingEnckeGap,
    InsideRingPlane,
}

impl CameraPreset {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_lowercase().as_str() {
            "b-ring" | "bring" | "default" | "1" => Some(Self::BRingSkimDip),
            "cassini" | "2" => Some(Self::CassiniEdge),
            "inner" | "giant" | "3" => Some(Self::InnerBRingGiantSaturn),
            "encke" | "a-ring" | "aring" | "4" => Some(Self::ARingEnckeGap),
            "inside" | "immersed" | "dip" | "5" => Some(Self::InsideRingPlane),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            Self::BRingSkimDip => "B Ring Skim & Dip",
            Self::CassiniEdge => "Cassini Division Edge",
            Self::InnerBRingGiantSaturn => "Inner B Ring (Looming Saturn)",
            Self::ARingEnckeGap => "A Ring & Encke Gap",
            Self::InsideRingPlane => "Immersed Inside Ring Plane",
        }
    }
}

pub struct CameraState {
    /// Global Saturn-centric orbital radius in km.
    pub radius_km: f64,
    /// Global orbital azimuth around Saturn in radians (0 = +Z axis).
    pub azimuth_rad: f64,
    /// Height above the ring midplane in meters (+Y = Saturn North).
    pub altitude_m: f64,
    /// Accumulated horizontal drift in meters along local prograde (+X) and outward (+Z)
    /// used for smooth continuous toroidal particle scrolling.
    pub local_scroll_x_m: f64,
    pub local_scroll_z_m: f64,

    /// Orientation in the co-orbiting tangent frame:
    /// yaw = 0 looks straight toward Saturn (-Z_local); positive yaw turns right (+X_local).
    pub yaw_rad: f32,
    /// pitch = 0 looks along the ring plane; positive looks up (+Y), negative looks down (-Y).
    pub pitch_rad: f32,
    /// Subtle roll for cinematic immersion.
    pub roll_rad: f32,
    pub fov_y_rad: f32,

    /// Automated cinematic dip-in-and-out mode.
    pub auto_dip: bool,
    pub dip_phase: f64,
    pub paused: bool,
    pub preset: CameraPreset,

    /// Base values for smooth auto-dip oscillation.
    base_altitude_m: f64,
    base_radius_km: f64,
    base_yaw_rad: f32,
    base_pitch_rad: f32,

    /// Input state for interactive free flight.
    pub move_forward: bool,
    pub move_backward: bool,
    pub move_left: bool,
    pub move_right: bool,
    pub move_up: bool,
    pub move_down: bool,
    pub boost: bool,
}

impl CameraState {
    pub fn new(preset: CameraPreset) -> Self {
        let mut cam = Self {
            radius_km: 105_500.0,
            azimuth_rad: 0.0,
            altitude_m: 34.0,
            local_scroll_x_m: 0.0,
            local_scroll_z_m: 0.0,
            yaw_rad: -0.22,
            pitch_rad: -0.06,
            roll_rad: 0.0,
            fov_y_rad: 54.0_f32.to_radians(),
            auto_dip: true,
            dip_phase: 0.0,
            paused: false,
            preset,
            base_altitude_m: 34.0,
            base_radius_km: 105_500.0,
            base_yaw_rad: -0.22,
            base_pitch_rad: -0.06,
            move_forward: false,
            move_backward: false,
            move_left: false,
            move_right: false,
            move_up: false,
            move_down: false,
            boost: false,
        };
        cam.apply_preset(preset);
        cam
    }

    pub fn apply_preset(&mut self, preset: CameraPreset) {
        self.preset = preset;
        self.dip_phase = 0.0;
        self.roll_rad = 0.0;
        match preset {
            CameraPreset::BRingSkimDip => {
                // Middle-outer B ring: Saturn looms ~69 deg across the sky!
                self.radius_km = 105_500.0;
                self.azimuth_rad = 0.0;
                self.altitude_m = 34.0;
                self.yaw_rad = -0.18;
                self.pitch_rad = -0.055;
                self.fov_y_rad = 54.0_f32.to_radians();
            }
            CameraPreset::CassiniEdge => {
                // Perched right on the razor outer cliff of the B Ring overlooking the dark Cassini Division!
                self.radius_km = 117_520.0;
                self.azimuth_rad = -0.05;
                self.altitude_m = 44.0;
                self.yaw_rad = -1.08; // tangential along the cliff: B ring right, Cassini Division left, Saturn looming right!
                self.pitch_rad = -0.06;
                self.fov_y_rad = 56.0_f32.to_radians();
            }
            CameraPreset::InnerBRingGiantSaturn => {
                // Inner B ring: colossal Saturn fills ~80 deg of the sky!
                self.radius_km = 94_800.0;
                self.azimuth_rad = 0.03;
                self.altitude_m = 26.0;
                self.yaw_rad = -0.10;
                self.pitch_rad = -0.03;
                self.fov_y_rad = 58.0_f32.to_radians();
            }
            CameraPreset::ARingEnckeGap => {
                // Skimming beside the Encke Gap in the outer A Ring
                self.radius_km = 133_220.0;
                self.azimuth_rad = -0.04;
                self.altitude_m = 42.0;
                self.yaw_rad = -0.26;
                self.pitch_rad = -0.07;
                self.fov_y_rad = 52.0_f32.to_radians();
            }
            CameraPreset::InsideRingPlane => {
                // Immersed right inside the dense tumbling ice-boulder cloud of the B ring
                self.radius_km = 106_800.0;
                self.azimuth_rad = 0.0;
                self.altitude_m = 3.5;
                self.yaw_rad = -0.14;
                self.pitch_rad = 0.015;
                self.fov_y_rad = 56.0_f32.to_radians();
            }
        }
        self.base_altitude_m = self.altitude_m;
        self.base_radius_km = self.radius_km;
        self.base_yaw_rad = self.yaw_rad;
        self.base_pitch_rad = self.pitch_rad;
    }

    pub fn update(&mut self, dt_s: f64) {
        if self.paused {
            return;
        }

        // Advance gentle orbital motion along Saturn's rings (accelerated slightly so
        // Keplerian drift & parallax feel alive while remaining majestic).
        let omega = kepler_omega(self.radius_km * 1000.0);
        let orbital_time_mult = 2.0;
        self.azimuth_rad += omega * dt_s * orbital_time_mult;

        // Forward skim drift along the prograde direction so the camera smoothly glides
        // over and through the 3D particle sea even while co-orbiting!
        let cruise_speed_m_s = 24.0;
        self.local_scroll_x_m += cruise_speed_m_s * dt_s;

        if self.auto_dip {
            // Smooth 16-second cinematic cycle:
            // Starts skimming just above the ring plane (+34 m),
            // gracefully dips down THROUGH the dense particle midplane (0 m -> -16 m),
            // peeks under the Saturn-lit icy ceiling, then rises cleanly back up (+46 m)!
            self.dip_phase += dt_s * (std::f64::consts::TAU / 16.0);
            let s = self.dip_phase.sin();
            let c = self.dip_phase.cos();

            // Asymmetric dip curve: spends slightly more scenic time skimming above & plunging through
            self.altitude_m = 16.0 + 30.0 * c - 4.0 * (2.0 * self.dip_phase).sin();
            // Gentle radial sway (~0.4 km) and subtle panoramic breathing
            let dr_m = 220.0 * s;
            let prev_r = self.radius_km;
            self.radius_km = self.base_radius_km + dr_m * 0.001;
            self.local_scroll_z_m += (self.radius_km - prev_r) * 1000.0;

            self.yaw_rad = self.base_yaw_rad + (0.14 * s) as f32;
            // Slightly tilt pitch upward when dipping under the rings, slightly downward when above
            let alt_pitch = (-self.altitude_m as f32 * 0.0014).clamp(-0.09, 0.07);
            self.pitch_rad = self.base_pitch_rad + alt_pitch;
            self.roll_rad = (-0.025 * s) as f32;
        } else {
            // Interactive free flight in local tangent coordinates
            let speed_m_s = if self.boost { 2400.0 } else { 42.0 };
            let fwd = self.local_forward();
            let right = self.local_right();
            let horiz_fwd = Vec3::new(fwd.x, 0.0, fwd.z).normalize_or_zero();
            let horiz_right = Vec3::new(right.x, 0.0, right.z).normalize_or_zero();

            let mut move_vec = Vec3::ZERO;
            if self.move_forward {
                move_vec += horiz_fwd;
            }
            if self.move_backward {
                move_vec -= horiz_fwd;
            }
            if self.move_right {
                move_vec += horiz_right;
            }
            if self.move_left {
                move_vec -= horiz_right;
            }
            if move_vec.length_squared() > 0.0 {
                move_vec = move_vec.normalize();
                let dx_m = (move_vec.x as f64) * speed_m_s * dt_s;
                let dz_m = (move_vec.z as f64) * speed_m_s * dt_s;
                self.local_scroll_x_m += dx_m;
                self.local_scroll_z_m += dz_m;
                self.radius_km = (self.radius_km + dz_m * 0.001).clamp(67_500.0, 141_500.0);
                self.azimuth_rad += dx_m / (self.radius_km * 1000.0);
            }

            let vert_speed = if self.boost { 180.0 } else { 22.0 };
            if self.move_up {
                self.altitude_m += vert_speed * dt_s;
            }
            if self.move_down {
                self.altitude_m -= vert_speed * dt_s;
            }
            self.altitude_m = self.altitude_m.clamp(-800.0, 2500.0);
            self.roll_rad *= (1.0 - (dt_s * 5.0) as f32).clamp(0.0, 1.0);
        }
    }

    pub fn apply_mouse_look(&mut self, dx: f32, dy: f32) {
        self.auto_dip = false;
        let sens = 0.0032;
        self.yaw_rad += dx * sens;
        self.pitch_rad = (self.pitch_rad - dy * sens).clamp(-1.45, 1.45);
    }

    pub fn apply_scroll_altitude(&mut self, delta_lines: f32) {
        self.auto_dip = false;
        self.altitude_m = (self.altitude_m + (delta_lines as f64) * 6.0).clamp(-800.0, 2500.0);
    }

    /// Forward direction in the local co-orbiting tangent frame (+X=prograde, +Y=north, +Z=outward).
    /// yaw = 0 looks straight toward Saturn (-Z).
    pub fn local_forward(&self) -> Vec3 {
        let cp = self.pitch_rad.cos();
        let sp = self.pitch_rad.sin();
        let sy = self.yaw_rad.sin();
        let cy = self.yaw_rad.cos();
        Vec3::new(sy * cp, sp, -cy * cp).normalize()
    }

    pub fn local_right(&self) -> Vec3 {
        let fwd = self.local_forward();
        let world_up = Vec3::Y;
        let base_right = fwd.cross(world_up).normalize();
        let base_up = base_right.cross(fwd).normalize();
        let cr = self.roll_rad.cos();
        let sr = self.roll_rad.sin();
        (base_right * cr + base_up * sr).normalize()
    }

    pub fn local_up(&self) -> Vec3 {
        let fwd = self.local_forward();
        let right = self.local_right();
        right.cross(fwd).normalize()
    }

    /// Global Saturn-centric basis vectors (in R_S frame) for the local tangent axes.
    pub fn tangent_basis_global(&self) -> (Vec3, Vec3, Vec3) {
        let s = self.azimuth_rad.sin() as f32;
        let c = self.azimuth_rad.cos() as f32;
        let e_prograde = Vec3::new(c, 0.0, -s); // +X_local
        let e_north = Vec3::Y; // +Y_local
        let e_outward = Vec3::new(s, 0.0, c); // +Z_local
        (e_prograde, e_north, e_outward)
    }

    /// Convert a direction vector from local tangent frame into Global Saturn coordinates.
    pub fn local_dir_to_global(&self, v: Vec3) -> Vec3 {
        let (ex, ey, ez) = self.tangent_basis_global();
        (ex * v.x + ey * v.y + ez * v.z).normalize()
    }

    /// Camera position in Global Saturn coordinates, in units of Saturn equatorial radii (R_S).
    pub fn global_pos_rs(&self) -> Vec3 {
        let r_rs = self.radius_km / SATURN_RADIUS_KM;
        let y_rs = self.altitude_m / SATURN_RADIUS_M;
        let p = DVec3::new(
            r_rs * self.azimuth_rad.sin(),
            y_rs,
            r_rs * self.azimuth_rad.cos(),
        );
        Vec3::new(p.x as f32, p.y as f32, p.z as f32)
    }

    /// Local meter-space View-Projection matrix for the 3D discrete particle pass.
    /// Camera sits at `(0, altitude_m, 0)` in local meter space!
    pub fn local_view_proj(&self, aspect: f32) -> (Mat4, Mat4, Mat4) {
        let eye = Vec3::new(0.0, self.altitude_m as f32, 0.0);
        let fwd = self.local_forward();
        let up = self.local_up();
        let view = Mat4::look_to_rh(eye, fwd, up);
        let proj = Mat4::perspective_rh(self.fov_y_rad, aspect, 0.08, 4500.0);
        (view, proj, proj * view)
    }
}
