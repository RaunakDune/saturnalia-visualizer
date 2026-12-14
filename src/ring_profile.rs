use crate::physics::{RING_INNER_RS, RING_OUTER_RS, SATURN_RADIUS_KM};

pub const RING_LUT_SIZE: usize = 4096;

/// Precomputed high-resolution radial LUT for Saturn's rings, calibrated closely
/// to NASA Cassini ISS natural-color visible-light mosaics & RSS optical depth:
///
/// Texture 0 (RGBA8):
///   R = normal optical depth tau (normalized into [0..1] via tau / 3.0)
///   G = ring half-thickness H/2 in meters (normalized via H_half / 60.0)
///   B = particle water-ice purity (0 = dark silicate/tholin-rich, 1 = pure crystalline H2O ice)
///   A = dark-band / compositional contrast weight
///
/// Texture 1 (RGBA8):
///   RGB = physically calibrated Cassini ISS natural-color reflectance
///         (spanning dark smoky charcoal-grey C ring & Cassini Division, high-contrast
///         alternating dark-taupe / warm-ochre / bright-ivory B ring ringlets,
///         and cooler muted dusty-grey-beige A ring)
///   A   = effective macroscopic coverage alpha
pub struct RingProfileData {
    pub phys_rgba8: Vec<u8>,
    pub albedo_rgba8: Vec<u8>,
}

fn hash1(n: f64) -> f64 {
    let x = (n * 127.1).sin() * 43758.5453123;
    x - x.floor()
}

fn value_noise_1d(x: f64) -> f64 {
    let i = x.floor();
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    hash1(i) * (1.0 - u) + hash1(i + 1.0) * u
}

fn fbm_1d(mut x: f64, octaves: usize) -> f64 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    for _ in 0..octaves {
        sum += amp * value_noise_1d(x);
        norm += amp;
        x *= 2.07;
        amp *= 0.52;
    }
    sum / norm
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn gap_factor(r_km: f64, center_km: f64, width_km: f64, edge_km: f64, min_factor: f64) -> f64 {
    let d = (r_km - center_km).abs();
    let half = width_km * 0.5;
    let s = smoothstep(half - edge_km, half + edge_km, d);
    min_factor + (1.0 - min_factor) * s
}

fn ringlet_bump(r_km: f64, center_km: f64, width_km: f64) -> f64 {
    let d = (r_km - center_km) / (width_km * 0.5);
    (-d * d * 2.2).exp()
}

pub fn generate_ring_profile() -> RingProfileData {
    let mut phys_rgba8 = vec![0u8; RING_LUT_SIZE * 4];
    let mut albedo_rgba8 = vec![0u8; RING_LUT_SIZE * 4];

    for i in 0..RING_LUT_SIZE {
        let u = i as f64 / (RING_LUT_SIZE - 1) as f64;
        let r_rs = RING_INNER_RS as f64 + u * (RING_OUTER_RS - RING_INNER_RS) as f64;
        let r_km = r_rs * SATURN_RADIUS_KM;

        // Multi-scale Cassini radial banding (from broad 2,000 km bands down to 50 km ringlets)
        let macro_bands = fbm_1d(r_km * 0.0012, 4);
        let medium_ringlets = fbm_1d(r_km * 0.0085 + 17.3, 4);
        let fine_ringlets = fbm_1d(r_km * 0.048 + 41.7, 3);
        let ultra_fine = fbm_1d(r_km * 0.22 + 91.2, 2);
        let wave_ripple = 0.5 + 0.5 * (r_km * 0.14 + 3.0 * macro_bands).sin();

        // Sharpened dark/bright radial ringlet contrast factor matching Cassini ISS stripes
        let dark_band_mask = smoothstep(0.28, 0.72, 0.55 * medium_ringlets + 0.45 * fine_ringlets);

        let mut tau: f64 = 0.0;
        let mut thickness_half_m: f64 = 16.0;
        let mut ice_purity: f64 = 0.75;
        let mut albedo = [0.55_f64, 0.50, 0.44];

        // ------------------------------------------------------------------
        // 1. D RING: 66,900 – 74,658 km (very faint dusky dusty inner ring)
        // ------------------------------------------------------------------
        if r_km >= 66_900.0 && r_km < 74_658.0 {
            let env = smoothstep(66_900.0, 68_800.0, r_km)
                * (1.0 - smoothstep(73_800.0, 74_658.0, r_km));
            let d72 = ringlet_bump(r_km, 71_710.0, 260.0) * 0.025;
            let d73 = ringlet_bump(r_km, 73_170.0, 220.0) * 0.032;
            tau = (0.008 * env + d72 + d73) * (0.7 + 0.6 * medium_ringlets);
            thickness_half_m = 28.0;
            ice_purity = 0.30;
            albedo = [0.22, 0.21, 0.20];
        }
        // ------------------------------------------------------------------
        // 2. C RING (Crepe Ring): 74,658 – 92,000 km
        //    Dark smoky charcoal-grey / cool dusky taupe-slate with thin brighter ringlets
        //    (matches left side of Cassini ISS visible-light image!)
        // ------------------------------------------------------------------
        else if r_km >= 74_658.0 && r_km < 92_000.0 {
            let inner = smoothstep(74_658.0, 75_500.0, r_km);
            let ramp = smoothstep(75_000.0, 91_800.0, r_km);
            let base_tau = (0.06 + 0.11 * ramp) * inner;

            let plateau1 = smoothstep(84_600.0, 84_850.0, r_km)
                * (1.0 - smoothstep(86_350.0, 86_600.0, r_km))
                * 0.15;
            let plateau2 = smoothstep(88_500.0, 88_800.0, r_km)
                * (1.0 - smoothstep(90_200.0, 90_500.0, r_km))
                * 0.13;

            tau = (base_tau + plateau1 + plateau2) * (0.72 + 0.50 * medium_ringlets);

            tau *= gap_factor(r_km, 77_871.0, 150.0, 25.0, 0.03);
            let titan_ringlet = ringlet_bump(r_km, 77_879.0, 32.0);
            tau += titan_ringlet * 0.45;
            tau *= gap_factor(r_km, 87_491.0, 270.0, 30.0, 0.02);
            let maxwell_ringlet = ringlet_bump(r_km, 87_500.0, 68.0);
            tau += maxwell_ringlet * 0.65;
            tau *= gap_factor(r_km, 88_705.0, 30.0, 10.0, 0.08);
            tau *= gap_factor(r_km, 90_210.0, 20.0, 8.0, 0.10);

            thickness_half_m = 10.0;
            let bright_ringlet = (titan_ringlet + maxwell_ringlet).min(1.0);
            ice_purity = 0.28 + 0.16 * ramp + 0.42 * bright_ringlet;

            // Dark charcoal-slate / cool dusky taupe-grey like Cassini ISS C ring
            let v = 0.14 + 0.13 * ramp + 0.08 * dark_band_mask + 0.34 * bright_ringlet;
            albedo = [
                (v * 1.04).clamp(0.10, 0.72),
                (v * 1.00).clamp(0.10, 0.70),
                (v * 0.96).clamp(0.10, 0.68),
            ];
        }
        // ------------------------------------------------------------------
        // 3. B RING: 92,000 – 117,580 km
        //    High-contrast Cassini ISS banding: alternating bright pale ivory-cream,
        //    warm ochre-tan, and distinctly DARKER smoky taupe-brown / olive-umber ringlets!
        // ------------------------------------------------------------------
        else if r_km >= 92_000.0 && r_km < 117_580.0 {
            let inner_edge = smoothstep(91_850.0, 92_550.0, r_km);
            let outer_edge = 1.0 - smoothstep(117_150.0, 117_580.0, r_km);

            let zone_tau = if r_km < 99_000.0 {
                let t = (r_km - 92_000.0) / 7_000.0;
                0.75 + 0.70 * t + 0.42 * (medium_ringlets - 0.5)
            } else if r_km < 104_500.0 {
                1.55 + 0.62 * macro_bands + 0.48 * (medium_ringlets - 0.5)
            } else if r_km < 110_200.0 {
                2.05 + 0.65 * macro_bands + 0.55 * (fine_ringlets - 0.5)
            } else {
                // B4 famous high-contrast alternating dark/bright ringlets
                let b4_osc = 0.5 + 0.5 * ((r_km - 110_200.0) * 0.019).sin();
                1.25 + 0.85 * b4_osc + 0.50 * (fine_ringlets - 0.5)
            };

            let ringlet_mod =
                0.76 + 0.28 * medium_ringlets + 0.18 * fine_ringlets + 0.07 * wave_ripple;
            tau = (zone_tau * ringlet_mod * inner_edge * outer_edge).clamp(0.0, 3.0);

            let outer_bump = smoothstep(115_200.0, 117_500.0, r_km);
            thickness_half_m = 16.0 + 8.0 * macro_bands + 14.0 * outer_bump;

            // Strong authentic Cassini ISS tonal variation across B-ring sub-bands:
            // Inner B1 is darker warm taupe-grey; mid B2/B3 has bright cream peaks
            // cut by distinct darker smoky-tan/umber ringlets; outer B4 has crisp dark/light stripes!
            let b1_grad = smoothstep(92_000.0, 99_500.0, r_km);
            let b4_stripes = 0.5 + 0.5 * ((r_km - 103_000.0) * 0.011 + macro_bands * 2.4).sin();
            let fine_stripes = 0.5 + 0.5 * (r_km * 0.065 + fine_ringlets * 3.1).sin();

            // Multi-scale brightness factor spanning ~0.26 (dark dusky ringlets) to ~0.92 (pure ice peaks)
            let brightness = (0.30 + 0.34 * b1_grad)
                * (0.58 + 0.52 * dark_band_mask)
                + 0.24 * b4_stripes * b1_grad
                + 0.11 * fine_stripes
                + 0.06 * (ultra_fine - 0.5);
            let br = brightness.clamp(0.24, 0.93);

            // Subtle warm ochre/cream vs cooler smoky taupe-umber color shift like Cassini ISS!
            let warmth = (0.35 + 0.45 * b1_grad + 0.20 * macro_bands).clamp(0.0, 1.0);
            ice_purity = (0.35 + 0.62 * smoothstep(0.28, 0.85, br)).clamp(0.25, 0.98);

            // Dark bands are slightly cooler/smokier grey-brown; bright bands are warm champagne-ivory
            let r_c = br * (1.03 + 0.05 * warmth);
            let g_c = br * (0.98 + 0.01 * warmth);
            let b_c = br * (0.86 - 0.06 * warmth + 0.05 * (1.0 - br));
            albedo = [
                r_c.clamp(0.18, 0.94),
                g_c.clamp(0.17, 0.90),
                b_c.clamp(0.15, 0.83),
            ];
        }
        // ------------------------------------------------------------------
        // 4. CASSINI DIVISION: 117,580 – 122,170 km
        //    Deep dark charcoal-slate with faint dusky ringlets and bright Huygens Ringlet
        // ------------------------------------------------------------------
        else if r_km >= 117_580.0 && r_km < 122_170.0 {
            let inner = smoothstep(117_580.0, 118_150.0, r_km);
            let outer = 1.0 - smoothstep(121_800.0, 122_170.0, r_km);
            tau = (0.085 + 0.065 * medium_ringlets) * inner * outer;

            tau *= gap_factor(r_km, 117_780.0, 380.0, 26.0, 0.01);
            let huygens_ringlet = ringlet_bump(r_km, 117_848.0, 36.0) * 0.72;
            tau *= gap_factor(r_km, 118_234.0, 102.0, 16.0, 0.02);
            tau *= gap_factor(r_km, 118_614.0, 33.0, 10.0, 0.03);
            tau *= gap_factor(r_km, 118_950.0, 38.0, 10.0, 0.03);
            tau *= gap_factor(r_km, 119_405.0, 8.0, 4.0, 0.10);
            tau *= gap_factor(r_km, 119_967.0, 238.0, 20.0, 0.015);
            let charming_ringlet = ringlet_bump(r_km, 119_937.0, 24.0) * 0.25;
            tau *= gap_factor(r_km, 120_241.0, 18.0, 7.0, 0.05);
            tau *= gap_factor(r_km, 120_312.0, 20.0, 7.0, 0.05);

            tau += huygens_ringlet + charming_ringlet;

            thickness_half_m = 10.0;
            let ringlet_bright = (huygens_ringlet * 1.15).min(1.0);
            ice_purity = 0.26 + 0.58 * ringlet_bright;

            // Very dark charcoal-taupe inside Cassini Division, bright cream on Huygens ringlet
            let base = 0.15 + 0.08 * medium_ringlets;
            albedo = [
                base * 1.03 + 0.62 * ringlet_bright,
                base * 1.00 + 0.58 * ringlet_bright,
                base * 0.98 + 0.50 * ringlet_bright,
            ];
        }
        // ------------------------------------------------------------------
        // 5. A RING: 122,170 – 136,775 km
        //    Distinctly cooler & more muted neutral dusty grey-beige / slate-taupe
        //    than the warm B ring (matches right side of Cassini ISS image!),
        //    with darker sub-bands, spiral density waves, Encke Gap & Keeler Gap!
        // ------------------------------------------------------------------
        else if r_km >= 122_170.0 && r_km < 136_775.0 {
            let inner_edge = smoothstep(122_170.0, 122_520.0, r_km);
            let outer_edge = 1.0 - smoothstep(136_640.0, 136_775.0, r_km);
            let t = (r_km - 122_170.0) / (136_775.0 - 122_170.0);

            let base_tau = 0.68 - 0.22 * t + 0.15 * (1.0 - t) * (1.0 - t);
            let density_waves = 0.08 * (r_km * 0.045).sin() * smoothstep(0.22, 0.9, t)
                + 0.05 * (r_km * 0.13).cos();
            tau = (base_tau + density_waves)
                * (0.82 + 0.26 * medium_ringlets + 0.10 * fine_ringlets)
                * inner_edge
                * outer_edge;

            // Encke Gap (133,589 km, width 325 km) + kinky Pan ringlets
            tau *= gap_factor(r_km, 133_589.0, 325.0, 20.0, 0.005);
            tau += ringlet_bump(r_km, 133_584.0, 16.0) * 0.11;
            tau += ringlet_bump(r_km, 133_495.0, 14.0) * 0.06;

            // Keeler Gap (136,505 km, width 42 km)
            tau *= gap_factor(r_km, 136_505.0, 42.0, 10.0, 0.005);

            thickness_half_m = 14.0 + 4.0 * t;
            ice_purity = 0.62 - 0.10 * t + 0.16 * dark_band_mask;

            // Cooler muted dusty-grey / pale slate-beige like Cassini ISS A Ring,
            // with darker smoky bands and slightly brighter pale cool-grey outer fringe!
            let outer_pale = smoothstep(0.78, 0.98, t);
            let a_val = (0.38 + 0.24 * dark_band_mask - 0.06 * t + 0.12 * outer_pale)
                .clamp(0.26, 0.72);
            albedo = [
                a_val * (1.02 - 0.03 * outer_pale),
                a_val * 0.99,
                a_val * (0.94 + 0.06 * outer_pale),
            ];
        }
        // ------------------------------------------------------------------
        // 6. ROCHE DIVISION (136,775 – 139,380 km) & F RING (140,180 km)
        // ------------------------------------------------------------------
        else if r_km >= 136_775.0 && r_km <= 141_100.0 {
            let roche = smoothstep(136_775.0, 137_250.0, r_km)
                * (1.0 - smoothstep(139_100.0, 139_600.0, r_km))
                * 0.015;
            let f_core = ringlet_bump(r_km, 140_180.0, 110.0) * 0.55;
            let f_inner_strand = ringlet_bump(r_km, 139_960.0, 65.0) * 0.14;
            let f_outer_strand = ringlet_bump(r_km, 140_420.0, 70.0) * 0.12;
            tau = roche + f_core + f_inner_strand + f_outer_strand;
            thickness_half_m = 26.0;
            ice_purity = 0.80;
            albedo = [0.68, 0.67, 0.66];
        }

        let tau_norm = (tau / 3.0).clamp(0.0, 1.0);
        let thick_norm = (thickness_half_m / 60.0).clamp(0.0, 1.0);
        let contrast_w = (0.30 + 0.50 * dark_band_mask + 0.20 * wave_ripple).clamp(0.0, 1.0);
        let alpha_cov = (1.0 - (-tau * 1.35).exp()).clamp(0.0, 1.0);

        let idx = i * 4;
        phys_rgba8[idx] = (tau_norm * 255.0).round() as u8;
        phys_rgba8[idx + 1] = (thick_norm * 255.0).round() as u8;
        phys_rgba8[idx + 2] = (ice_purity.clamp(0.0, 1.0) * 255.0).round() as u8;
        phys_rgba8[idx + 3] = (contrast_w * 255.0).round() as u8;

        albedo_rgba8[idx] = (albedo[0].clamp(0.0, 1.0) * 255.0).round() as u8;
        albedo_rgba8[idx + 1] = (albedo[1].clamp(0.0, 1.0) * 255.0).round() as u8;
        albedo_rgba8[idx + 2] = (albedo[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        albedo_rgba8[idx + 3] = (alpha_cov * 255.0).round() as u8;
    }

    RingProfileData {
        phys_rgba8,
        albedo_rgba8,
    }
}
