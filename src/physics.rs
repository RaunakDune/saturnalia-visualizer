use glam::{DVec3, Vec3};

/// Saturn equatorial radius in kilometers (IAU).
pub const SATURN_RADIUS_KM: f64 = 60_268.0;
/// Saturn equatorial radius in meters.
pub const SATURN_RADIUS_M: f64 = SATURN_RADIUS_KM * 1_000.0;
/// Saturn polar flattening: R_pol / R_eq = 54,364 / 60,268 ≈ 0.9020376.
pub const SATURN_POLAR_RATIO: f32 = 0.9020376;
/// Saturn standard gravitational parameter GM (m^3 / s^2).
pub const SATURN_GM: f64 = 3.7931187e16;

/// Ring radial bounds in Saturn equatorial radii (R_S).
/// Covers D Ring (1.11 R_S) through F Ring (2.335 R_S).
pub const RING_INNER_RS: f32 = 1.105;
pub const RING_OUTER_RS: f32 = 2.345;

/// Keplerian angular velocity Omega(r) in rad/s at radius r (in meters).
pub fn kepler_omega(radius_m: f64) -> f64 {
    (SATURN_GM / (radius_m * radius_m * radius_m)).sqrt()
}

/// Keplerian orbital speed v(r) in m/s at radius r (in meters).
#[allow(dead_code)]
pub fn kepler_speed(radius_m: f64) -> f64 {
    (SATURN_GM / radius_m).sqrt()
}

/// Direction to the Sun in Saturn-equatorial coordinates (+Y = Saturn North).
/// Low grazing southern solar elevation (~12.7 deg South, like early Cassini 2005-2007)
/// and ~63 deg right-front azimuth:
///   - Saturn presents a sculpted ~72% gibbous sunlit face looming over the rings,
///   - Saturn's own rings cast razor-sharp concentric shadows (including the bright
///     sunlit Cassini Division ribbon!) right across Saturn's towering northern clouds,
///   - Saturn's massive sunlit hemisphere floods the rings with warm primary Saturnshine,
///   - Grazing sunlight provides crisp secondary icy rim highlights and crystal glints!
pub fn default_sun_direction() -> Vec3 {
    Vec3::new(0.872, -0.220, 0.437).normalize()
}

/// GPU-ready moon descriptor (rendered purely as textured discs in the sky pass,
/// with zero 3D mesh geometry).
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MoonGpu {
    /// Position relative to Saturn center in R_S (xyz), radius in R_S (w).
    pub pos_radius: [f32; 4],
    /// Base albedo tint (rgb), moon texture index / kind (w: 0..7).
    pub color_kind: [f32; 4],
    /// Atmosphere/plume glow color (rgb), glow strength (w).
    pub glow_params: [f32; 4],
}

/// Real orbital data for major Saturnian moons.
#[allow(dead_code)]
pub struct MoonDef {
    pub name: &'static str,
    pub semi_major_km: f64,
    pub radius_km: f64,
    pub inclination_deg: f64,
    pub initial_phase_rad: f64,
    pub color: [f32; 3],
    pub kind: f32,
    pub glow_rgb: [f32; 3],
    pub glow_strength: f32,
}

/// Major moons positioned in physically accurate orbits around Saturn,
/// carefully phased so several iconic moons appear naturally across the sky
/// from the B/A ring vantage point (Titan's orange haze, icy Enceladus,
/// Mimas, Tethys, Dione, Rhea, two-toned Iapetus, inner shepherd Prometheus/Janus).
pub const MOONS: &[MoonDef] = &[
    // 0: Titan - iconic hazy golden-orange moon, framed clearly in the dark upper-left sky beside Saturn!
    MoonDef {
        name: "Titan",
        semi_major_km: 1_221_870.0,
        radius_km: 2_574.7,
        inclination_deg: 11.5,
        initial_phase_rad: 0.72, // ~41° left of Saturn (clear of Saturn's 35° limb!)
        color: [0.96, 0.72, 0.35],
        kind: 0.0,
        glow_rgb: [1.0, 0.72, 0.28],
        glow_strength: 0.16,
    },
    // 1: Enceladus - dazzling bright pure-ice moon with subtle south-polar plume
    MoonDef {
        name: "Enceladus",
        semi_major_km: 238_040.0,
        radius_km: 252.1,
        inclination_deg: 4.5,
        initial_phase_rad: 0.88, // crisp white icy disc left of Saturn, above ring horizon
        color: [0.98, 0.99, 1.00],
        kind: 1.0,
        glow_rgb: [0.76, 0.90, 1.0],
        glow_strength: 0.14,
    },
    // 2: Mimas - close-in cratered icy moon (Herschel crater!)
    MoonDef {
        name: "Mimas",
        semi_major_km: 185_540.0,
        radius_km: 198.2,
        inclination_deg: 4.2,
        initial_phase_rad: -0.92, // visible on the right side when panning right or at Cassini edge
        color: [0.86, 0.86, 0.88],
        kind: 2.0,
        glow_rgb: [0.85, 0.87, 0.90],
        glow_strength: 0.04,
    },
    // 3: Tethys - bright icy moon
    MoonDef {
        name: "Tethys",
        semi_major_km: 294_670.0,
        radius_km: 531.1,
        inclination_deg: 5.5,
        initial_phase_rad: -0.78, // bright pearl to the upper-right of Saturn's sunlit limb
        color: [0.94, 0.93, 0.91],
        kind: 3.0,
        glow_rgb: [0.92, 0.92, 0.90],
        glow_strength: 0.05,
    },
    // 4: Dione - wispy-terrain icy moon
    MoonDef {
        name: "Dione",
        semi_major_km: 377_420.0,
        radius_km: 561.4,
        inclination_deg: 6.0,
        initial_phase_rad: 0.96, // further left in dark space
        color: [0.90, 0.89, 0.87],
        kind: 4.0,
        glow_rgb: [0.86, 0.88, 0.90],
        glow_strength: 0.04,
    },
    // 5: Rhea - second largest moon, crisp bright cratered ice
    MoonDef {
        name: "Rhea",
        semi_major_km: 527_070.0,
        radius_km: 763.8,
        inclination_deg: 7.4,
        initial_phase_rad: 0.77, // cleanly framed between Titan and Enceladus!
        color: [0.92, 0.91, 0.89],
        kind: 5.0,
        glow_rgb: [0.92, 0.92, 0.90],
        glow_strength: 0.05,
    },
    // 6: Iapetus - iconic two-toned moon on its real 15.5 deg inclined orbit
    MoonDef {
        name: "Iapetus",
        semi_major_km: 3_560_820.0,
        radius_km: 734.5,
        inclination_deg: 15.47,
        initial_phase_rad: 0.82, // elevated high in the upper-left dark sky
        color: [0.80, 0.75, 0.68],
        kind: 6.0,
        glow_rgb: [0.75, 0.70, 0.62],
        glow_strength: 0.03,
    },
    // 7: Janus - close-in co-orbital ring shepherd moon just outside the F ring
    MoonDef {
        name: "Janus",
        semi_major_km: 151_460.0,
        radius_km: 89.5,
        inclination_deg: 2.6,
        initial_phase_rad: -1.04,
        color: [0.82, 0.80, 0.76],
        kind: 7.0,
        glow_rgb: [0.82, 0.80, 0.76],
        glow_strength: 0.03,
    },
];

/// Computes live GPU descriptors for all 8 moons at simulation time `sim_time_s`.
/// Azimuth = 0 places a moon on the -Z side (far side past Saturn from camera at +Z);
/// wait: let's define angle `phi` such that `phi = 0` is directly toward `-Z`
/// (behind Saturn) and `phi = +-pi/2` is to the left/right of Saturn so the
/// moons are naturally framed around Saturn's horizon!
pub fn build_moon_gpu_array(sim_time_s: f64, time_scale: f64) -> [MoonGpu; 8] {
    let mut out = [MoonGpu {
        pos_radius: [0.0; 4],
        color_kind: [0.0; 4],
        glow_params: [0.0; 4],
    }; 8];

    for (i, m) in MOONS.iter().enumerate() {
        let r_m = m.semi_major_km * 1000.0;
        let omega = kepler_omega(r_m);
        let theta = m.initial_phase_rad + omega * sim_time_s * time_scale;
        let inc = m.inclination_deg.to_radians();

        let r_rs = m.semi_major_km / SATURN_RADIUS_KM;
        // Orbit in equatorial plane with slight inclination:
        // theta = 0 lies on -Z (beyond Saturn), positive theta sweeps toward -X (left),
        // negative theta sweeps toward +X (right). Ensure northern elevation for clear framing.
        let x = -r_rs * theta.sin();
        let z = -r_rs * theta.cos() * inc.cos();
        let y = r_rs * inc.sin() * (0.65 + 0.35 * (theta + 0.5).cos());

        let pos = DVec3::new(x, y, z);
        // Subtle angular presentation (~3.6x) so Saturn's moons remain delicate shaded
        // worlds (with legible surface texture and phase shadow) dwarfed by Saturn.
        let rad_rs = ((m.radius_km / SATURN_RADIUS_KM) * 3.6) as f32;

        out[i] = MoonGpu {
            pos_radius: [pos.x as f32, pos.y as f32, pos.z as f32, rad_rs],
            color_kind: [m.color[0], m.color[1], m.color[2], m.kind],
            glow_params: [
                m.glow_rgb[0],
                m.glow_rgb[1],
                m.glow_rgb[2],
                m.glow_strength,
            ],
        };
    }

    out
}
