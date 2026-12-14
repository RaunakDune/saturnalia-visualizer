use std::path::Path;

pub struct ImageRgba8 {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Fast deterministic 3D gradient/value noise for seamless spherical texture synthesis.
#[inline]
fn hash3(ix: i32, iy: i32, iz: i32) -> f32 {
    let mut n = ix
        .wrapping_mul(374_761_393)
        .wrapping_add(iy.wrapping_mul(668_265_263))
        .wrapping_add(iz.wrapping_mul(2_147_483_647));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    let u = (n ^ (n >> 16)) as u32;
    (u as f32) * (1.0 / 4_294_967_295.0)
}

#[inline]
fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn noise3(x: f32, y: f32, z: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let iz = z.floor() as i32;
    let fx = smooth(x - ix as f32);
    let fy = smooth(y - iy as f32);
    let fz = smooth(z - iz as f32);

    let c000 = hash3(ix, iy, iz);
    let c100 = hash3(ix + 1, iy, iz);
    let c010 = hash3(ix, iy + 1, iz);
    let c110 = hash3(ix + 1, iy + 1, iz);
    let c001 = hash3(ix, iy, iz + 1);
    let c101 = hash3(ix + 1, iy, iz + 1);
    let c011 = hash3(ix, iy + 1, iz + 1);
    let c111 = hash3(ix + 1, iy + 1, iz + 1);

    let x00 = lerp(c000, c100, fx);
    let x10 = lerp(c010, c110, fx);
    let x01 = lerp(c001, c101, fx);
    let x11 = lerp(c011, c111, fx);
    let y0 = lerp(x00, x10, fy);
    let y1 = lerp(x01, x11, fy);
    lerp(y0, y1, fz)
}

fn fbm3(mut x: f32, mut y: f32, mut z: f32, octaves: usize) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    for _ in 0..octaves {
        sum += amp * noise3(x, y, z);
        norm += amp;
        x = x * 2.03 + 11.7;
        y = y * 2.05 - 5.3;
        z = z * 2.01 + 7.9;
        amp *= 0.5;
    }
    sum / norm
}

/// Piecewise linear interpolation of Saturn's true Cassini ISS natural-color latitude profile.
/// `lat_deg` in [-90, +90]. Returns sRGB-like reflectance [r, g, b].
fn saturn_latitude_color(lat_deg: f32) -> [f32; 3] {
    // Carefully calibrated from Cassini ISS natural-color mosaics:
    // Smooth warm cream/butterscotch equator, ochre-gold tropical belts,
    // delicate champagne/sand mid-latitudes, muted olive-slate sub-polar hood,
    // cool teal-slate north polar hexagon & dark vortex.
    const STOPS: &[(f32, [f32; 3])] = &[
        (-90.0, [0.30, 0.34, 0.37]), // South polar vortex
        (-82.0, [0.43, 0.45, 0.45]), // South polar collar
        (-72.0, [0.55, 0.54, 0.48]), // Southern sub-polar olive-taupe
        (-60.0, [0.69, 0.65, 0.54]), // Southern temperate belt
        (-48.0, [0.78, 0.72, 0.58]), // Southern temperate zone
        (-38.0, [0.74, 0.66, 0.50]), // South-mid tawny band
        (-28.0, [0.83, 0.76, 0.61]), // South tropical cream zone
        (-18.0, [0.77, 0.65, 0.47]), // South equatorial ochre belt
        (-11.0, [0.86, 0.77, 0.60]), // Equatorial fringe
        (0.0, [0.91, 0.84, 0.67]),   // Bright pale-butterscotch equatorial zone
        (10.0, [0.87, 0.78, 0.60]),  // North equatorial fringe
        (17.5, [0.76, 0.64, 0.46]),  // North equatorial warm ochre belt
        (26.0, [0.84, 0.77, 0.61]),  // North tropical cream zone
        (35.0, [0.75, 0.67, 0.51]),  // North mid-latitude warm belt
        (45.0, [0.82, 0.75, 0.60]),  // North temperate pale champagne zone
        (56.0, [0.70, 0.65, 0.53]),  // High temperate golden-khaki belt
        (67.0, [0.54, 0.55, 0.49]),  // Sub-polar sage-olive transition
        (76.5, [0.40, 0.46, 0.47]),  // Outer boundary of North Polar Hexagon
        (82.0, [0.32, 0.41, 0.45]),  // Deep teal-slate inside hexagon
        (87.5, [0.27, 0.34, 0.39]),  // Polar collar
        (90.0, [0.20, 0.25, 0.30]),  // Central polar cyclone eye
    ];

    let lat = lat_deg.clamp(-90.0, 90.0);
    for w in STOPS.windows(2) {
        let (l0, c0) = w[0];
        let (l1, c1) = w[1];
        if lat >= l0 && lat <= l1 {
            let t = smooth((lat - l0) / (l1 - l0));
            return [
                lerp(c0[0], c1[0], t),
                lerp(c0[1], c1[1], t),
                lerp(c0[2], c1[2], t),
            ];
        }
    }
    STOPS[0].1
}

/// Load a custom Saturn equirectangular texture if supplied, otherwise synthesize
/// a seamless, Cassini-calibrated 2048x1024 Saturn atmospheric cloud map.
pub fn load_or_generate_saturn_texture(custom_path: Option<&Path>) -> ImageRgba8 {
    if let Some(p) = custom_path {
        if let Ok(img) = image::open(p) {
            let rgba = img.to_rgba8();
            let (w, h) = rgba.dimensions();
            println!("Loaded custom Saturn texture: {} ({}x{})", p.display(), w, h);
            return ImageRgba8 {
                width: w,
                height: h,
                data: rgba.into_raw(),
            };
        } else {
            eprintln!(
                "Warning: Could not open custom Saturn texture '{}'; generating Cassini procedural map.",
                p.display()
            );
        }
    }

    let width: u32 = 2048;
    let height: u32 = 1024;
    let mut data = vec![0u8; (width * height * 4) as usize];

    // Predefined subtle Cassini-like ammonia storms / ovals (lat_deg, lon_rad, rx, ry, intensity)
    let storms: &[(f32, f32, f32, f32, f32)] = &[
        (33.0, 1.25, 0.055, 0.022, 0.13),
        (-24.0, 4.10, 0.065, 0.024, 0.11),
        (19.0, 2.75, 0.045, 0.018, 0.09),
        (-41.0, 0.85, 0.050, 0.020, 0.10),
        (49.0, 5.20, 0.048, 0.018, 0.08),
    ];

    for py in 0..height {
        let v = (py as f32 + 0.5) / height as f32;
        // v = 0 -> North Pole (+90 deg), v = 1 -> South Pole (-90 deg)
        let lat_rad = (0.5 - v) * std::f32::consts::PI;
        let lat_deg = lat_rad.to_degrees();
        let cos_lat = lat_rad.cos().max(0.001);
        let sin_lat = lat_rad.sin();

        // Fine quasi-periodic Cassini zonal banding modulation (crisp delicate Saturn bands)
        let fine_band = (lat_deg * 0.68).sin() * 0.042
            + (lat_deg * 1.55 + 0.8).sin() * 0.024
            + (lat_deg * 3.40 - 0.4).sin() * 0.013;

        for px in 0..width {
            let u = (px as f32 + 0.5) / width as f32;
            let lon = u * std::f32::consts::TAU;
            let cx = lon.cos() * cos_lat;
            let cz = lon.sin() * cos_lat;

            // North Polar Hexagon perturbation around ~77.5° N
            let hex_wave = (6.0 * lon + 0.35).cos() * 1.35 + (12.0 * lon + 0.7).cos() * 0.22;
            let hex_mask = smooth(((lat_deg - 66.0) / 10.0).clamp(0.0, 1.0))
                * (1.0 - smooth(((lat_deg - 84.0) / 5.0).clamp(0.0, 1.0)));

            // Zonal wind shear domain warping: strongly stretched horizontally along longitude
            // (Saturn's clouds are smoothly sheared into delicate zonal streaks, with subtle eddies)
            let warp_coarse = fbm3(cx * 2.2, sin_lat * 10.5, cz * 2.2, 4) - 0.5;
            let warp_fine = fbm3(cx * 6.5 + 3.1, sin_lat * 26.0, cz * 6.5 - 1.7, 3) - 0.5;

            // Equatorial super-rotation stretches features even more smoothly near equator
            let eq_smooth = 1.0 - 0.45 * (-lat_deg * lat_deg / 320.0).exp();
            let lat_warped = lat_deg
                + hex_wave * hex_mask
                + warp_coarse * 3.6 * eq_smooth
                + warp_fine * 1.15 * eq_smooth;

            let mut col = saturn_latitude_color(lat_warped);

            // Add subtle wispy high-altitude ammonia cloud streaks & Kelvin-Helmholtz eddies
            let streak = fbm3(
                cx * 3.8 + warp_coarse * 1.8,
                sin_lat * 44.0 + warp_fine * 2.2,
                cz * 3.8 - warp_coarse * 1.8,
                4,
            );
            let eddy = fbm3(
                cx * 11.0 + warp_fine * 2.6,
                sin_lat * 32.0,
                cz * 11.0 + warp_fine * 2.6,
                3,
            );

            let band_delta = fine_band + (streak - 0.5) * 0.085 + (eddy - 0.5) * 0.045;
            col[0] = (col[0] + band_delta * 1.05).clamp(0.0, 1.0);
            col[1] = (col[1] + band_delta * 0.96).clamp(0.0, 1.0);
            col[2] = (col[2] + band_delta * 0.78).clamp(0.0, 1.0);

            // Subtle dark boundary inside the North Polar Hexagon jet
            let hex_lat = lat_deg + hex_wave * hex_mask;
            let hex_rim = (-((hex_lat - 77.6) / 1.15).powi(2)).exp();
            col[0] *= 1.0 - 0.14 * hex_rim;
            col[1] *= 1.0 - 0.10 * hex_rim;
            col[2] *= 1.0 - 0.05 * hex_rim;

            // Delicate white/cream ammonia storm ovals with soft sheared tails
            for &(s_lat, s_lon, rx, ry, inten) in storms {
                let mut dlon = lon - s_lon;
                if dlon > std::f32::consts::PI {
                    dlon -= std::f32::consts::TAU;
                }
                if dlon < -std::f32::consts::PI {
                    dlon += std::f32::consts::TAU;
                }
                let dlat = (lat_deg - s_lat).to_radians();
                let dist2 = (dlon / rx).powi(2) + (dlat / ry).powi(2);
                if dist2 < 9.0 {
                    let core = (-dist2 * 1.15).exp() * inten;
                    col[0] = (col[0] + core * 0.96).min(0.98);
                    col[1] = (col[1] + core * 0.93).min(0.96);
                    col[2] = (col[2] + core * 0.85).min(0.92);
                }
            }

            // Encode subtle cloud height / roughness in alpha channel for normal perturbation
            let cloud_height = (0.5 + (streak - 0.5) * 0.65 + (eddy - 0.5) * 0.35).clamp(0.0, 1.0);

            let idx = ((py * width + px) * 4) as usize;
            data[idx] = (col[0] * 255.0).round() as u8;
            data[idx + 1] = (col[1] * 255.0).round() as u8;
            data[idx + 2] = (col[2] * 255.0).round() as u8;
            data[idx + 3] = (cloud_height * 255.0).round() as u8;
        }
    }

    ImageRgba8 {
        width,
        height,
        data,
    }
}

/// Generate a 2048x256 texture atlas containing 8 distinct 256x256 procedural
/// surface textures for Saturn's major moons (rendered purely as textured discs
/// in the sky shader — zero 3D moon geometry):
///   0: Titan (golden-orange atmospheric haze + polar hood)
///   1: Enceladus (brilliant pure white ice + faint blue south-polar tiger stripes)
///   2: Mimas (cratered grey-white ice + Herschel Crater)
///   3: Tethys (bright icy cratered + Odysseus basin)
///   4: Dione (icy cratered + bright wispy chasmata)
///   5: Rhea (crisp bright cratered ice + bright rays)
///   6: Iapetus (stark two-toned dark Cassini Regio + bright icy hemisphere)
///   7: Janus (dusty grey-tan irregular shepherd moon)
pub fn generate_moon_atlas() -> ImageRgba8 {
    let tile: u32 = 256;
    let count: u32 = 8;
    let width = tile * count;
    let height = tile;
    let mut data = vec![0u8; (width * height * 4) as usize];

    for m in 0..count {
        let seed = (m as f32) * 19.37 + 3.1;
        for py in 0..tile {
            let ny = 1.0 - 2.0 * ((py as f32 + 0.5) / tile as f32); // +1 top, -1 bottom
            for px in 0..tile {
                let nx = 2.0 * ((px as f32 + 0.5) / tile as f32) - 1.0; // -1 left, +1 right
                let r2 = nx * nx + ny * ny;
                // Map disc point to unit sphere hemisphere for seamless surface detail
                let nz = (1.0 - r2.min(0.999)).sqrt();

                let n1 = fbm3(nx * 3.5 + seed, ny * 3.5, nz * 3.5, 4);
                let n2 = fbm3(nx * 10.0 - seed, ny * 10.0 + 4.1, nz * 10.0, 3);
                let craters = (fbm3(nx * 16.0 + seed * 2.0, ny * 16.0, nz * 16.0, 3) - 0.5) * 0.25;

                let col: [f32; 3] = match m {
                    // 0: Titan — thick hazy amber-orange with subtle north polar hood
                    0 => {
                        let hood = smooth(((ny - 0.45) / 0.45).clamp(0.0, 1.0));
                        let band = (ny * 5.0 + n1 * 1.4).sin() * 0.03;
                        [
                            (0.92 + band - 0.16 * hood + (n1 - 0.5) * 0.05).clamp(0.0, 1.0),
                            (0.70 + band * 0.8 - 0.14 * hood + (n1 - 0.5) * 0.04).clamp(0.0, 1.0),
                            (0.36 + band * 0.5 - 0.04 * hood + (n1 - 0.5) * 0.03).clamp(0.0, 1.0),
                        ]
                    }
                    // 1: Enceladus — dazzling white ice + faint cyan-blue south-polar tiger stripes
                    1 => {
                        let south = smooth(((-ny - 0.35) / 0.55).clamp(0.0, 1.0));
                        let stripes = ((nx * 18.0 + ny * 6.0 + n1 * 3.5).sin().abs()).powf(8.0) * south;
                        let base = 0.94 + (n2 - 0.5) * 0.07;
                        [
                            (base - 0.18 * stripes).clamp(0.0, 1.0),
                            (base - 0.06 * stripes).clamp(0.0, 1.0),
                            (base + 0.04 * stripes).clamp(0.0, 1.0),
                        ]
                    }
                    // 2: Mimas — grey-white cratered ice + iconic Herschel Crater
                    2 => {
                        let dx = nx - 0.22;
                        let dy = ny - 0.08;
                        let hd = (dx * dx + dy * dy).sqrt();
                        let bowl = (-((hd / 0.26).powi(2))).exp() * 0.22;
                        let rim = (-(((hd - 0.27) / 0.055).powi(2))).exp() * 0.16;
                        let peak = (-((hd / 0.065).powi(2))).exp() * 0.15;
                        let v = (0.78 + craters + (n1 - 0.5) * 0.14 - bowl + rim + peak).clamp(0.25, 0.98);
                        [v * 0.99, v * 0.99, v]
                    }
                    // 3: Tethys — bright snowy ice + subtle cratering & chasma
                    3 => {
                        let chasma = (-(((nx + 0.15 + 0.12 * ny) / 0.045).powi(2))).exp() * 0.14;
                        let v = (0.89 + craters * 0.8 + (n1 - 0.5) * 0.10 - chasma).clamp(0.35, 0.99);
                        [v, v * 0.99, v * 0.97]
                    }
                    // 4: Dione — icy with bright wispy ice-cliff fractures
                    4 => {
                        let wisp = (1.0 - (fbm3(nx * 6.0, ny * 6.0, nz * 6.0, 3) - 0.5).abs() * 6.0)
                            .clamp(0.0, 1.0)
                            * 0.18;
                        let v = (0.80 + craters + (n1 - 0.5) * 0.16 + wisp).clamp(0.3, 0.98);
                        [v, v * 0.99, v * 0.98]
                    }
                    // 5: Rhea — bright crisp cratered ice with bright ejecta rays
                    5 => {
                        let ray = (n2 > 0.68) as u8 as f32 * (n2 - 0.68) * 0.45;
                        let v = (0.84 + craters * 1.1 + (n1 - 0.5) * 0.14 + ray).clamp(0.3, 0.99);
                        [v, v * 0.99, v * 0.97]
                    }
                    // 6: Iapetus — dramatic yin-yang dichotomy (dark Cassini Regio vs bright snow)
                    6 => {
                        let boundary = nx + (n1 - 0.5) * 0.35 + ny * ny * 0.25;
                        let dark_mask = smooth(((-boundary + 0.08) / 0.32).clamp(0.0, 1.0));
                        let bright = 0.88 + craters * 0.7;
                        let dark_r = 0.22 + (n2 - 0.5) * 0.08;
                        let dark_g = 0.17 + (n2 - 0.5) * 0.06;
                        let dark_b = 0.14 + (n2 - 0.5) * 0.05;
                        [
                            lerp(bright, dark_r, dark_mask).clamp(0.05, 0.98),
                            lerp(bright * 0.98, dark_g, dark_mask).clamp(0.05, 0.98),
                            lerp(bright * 0.95, dark_b, dark_mask).clamp(0.05, 0.98),
                        ]
                    }
                    // 7: Janus — dusty grey-tan icy rubble shepherd moon
                    _ => {
                        let v = (0.72 + craters * 1.2 + (n1 - 0.5) * 0.18).clamp(0.25, 0.95);
                        [v * 1.02, v * 0.99, v * 0.94]
                    }
                };

                let gx = m * tile + px;
                let idx = ((py * width + gx) * 4) as usize;
                data[idx] = (col[0] * 255.0).round() as u8;
                data[idx + 1] = (col[1] * 255.0).round() as u8;
                data[idx + 2] = (col[2] * 255.0).round() as u8;
                data[idx + 3] = 255;
            }
        }
    }

    ImageRgba8 {
        width,
        height,
        data,
    }
}
