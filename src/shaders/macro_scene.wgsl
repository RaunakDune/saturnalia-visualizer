// ============================================================================
// Saturnalia — Pass 1: Analytic Ray-Traced Macro Universe + Volumetric Ring Slab
//   - Deep dark space, blackbody starfield, subtle Milky Way + Great Rift
//   - Mildest hints of Solar System in scale (clean pinpoint Sun at 9.54 AU
//     with NO artificial beam spikes, plus Jupiter, Venus, Earth+Moon, Mars,
//     Uranus, Neptune, faint zodiacal glow)
//   - Saturn's major moons as pure textured discs (zero 3D geometry!)
//   - Oblate Saturn with Cassini clouds, Rayleigh limb glow, and crisp ring shadows
//   - Soft, diffused 3D volumetric Gaussian dust & ice ring slab with authentic
//     Cassini dark-and-light radial color contrast, primary Saturnshine, and
//     secondary low-elevation Sunlight!
// ============================================================================

struct MoonGpu {
    pos_radius: vec4<f32>,
    color_kind: vec4<f32>,
    glow_params: vec4<f32>,
};

struct FrameUniforms {
    cam_pos_rs: vec4<f32>,       // xyz = global camera pos in R_S, w = altitude_m
    cam_fwd_global: vec4<f32>,   // xyz = global forward, w = tan_half_fov_y
    cam_right_global: vec4<f32>, // xyz = global right, w = aspect
    cam_up_global: vec4<f32>,    // xyz = global up, w = sim_time_s
    sun_dir_global: vec4<f32>,   // xyz = global sun direction, w = ring_inner_rs
    ring_params: vec4<f32>,      // x = ring_outer_rs, y = saturn_polar_ratio, z = cam_radius_km, w = saturn_radius_m
    local_scroll: vec4<f32>,     // x = scroll_x_m, y = scroll_z_m, z = cam_azimuth_rad, w = kepler_omega
    cam_fwd_local: vec4<f32>,
    cam_right_local: vec4<f32>,
    cam_up_local: vec4<f32>,
    local_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    moons: array<MoonGpu, 8>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var saturn_tex: texture_2d<f32>;
@group(0) @binding(2) var moon_atlas_tex: texture_2d<f32>;
@group(0) @binding(3) var ring_phys_tex: texture_2d<f32>;
@group(0) @binding(4) var ring_albedo_tex: texture_2d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var clamp_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    var out: VsOut;
    out.ndc = positions[vi];
    out.pos = vec4<f32>(positions[vi], 0.0, 1.0);
    return out;
}

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

fn ign(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yxx) * q.zyx);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let s = f * f * (3.0 - 2.0 * f);

    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, s.x);
    let nx10 = mix(n010, n110, s.x);
    let nx01 = mix(n001, n101, s.x);
    let nx11 = mix(n011, n111, s.x);
    return mix(mix(nx00, nx10, s.y), mix(nx01, nx11, s.y), s.z);
}

fn fbm3(p_in: vec3<f32>) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 4; i++) {
        sum += amp * noise3(p);
        p = p * 2.03 + vec3<f32>(13.7, -7.1, 5.3);
        amp *= 0.5;
    }
    return sum;
}

fn sample_ring_phys(r_rs: f32) -> vec4<f32> {
    let r_in = u.sun_dir_global.w;
    let r_out = u.ring_params.x;
    if (r_rs < r_in || r_rs > r_out) {
        return vec4<f32>(0.0, 14.0, 0.5, 0.0);
    }
    let u_coord = clamp((r_rs - r_in) / (r_out - r_in), 0.0, 1.0);
    let raw = textureSampleLevel(ring_phys_tex, clamp_sampler, vec2<f32>(u_coord, 0.5), 0.0);
    return vec4<f32>(raw.r * 3.0, raw.g * 60.0, raw.b, raw.a);
}

fn sample_ring_albedo(r_rs: f32) -> vec4<f32> {
    let r_in = u.sun_dir_global.w;
    let r_out = u.ring_params.x;
    if (r_rs < r_in || r_rs > r_out) {
        return vec4<f32>(0.0);
    }
    let u_coord = clamp((r_rs - r_in) / (r_out - r_in), 0.0, 1.0);
    return textureSampleLevel(ring_albedo_tex, clamp_sampler, vec2<f32>(u_coord, 0.5), 0.0);
}

fn star_color(t: f32) -> vec3<f32> {
    if (t < 0.25) {
        return mix(vec3<f32>(1.00, 0.66, 0.46), vec3<f32>(1.00, 0.88, 0.72), t / 0.25);
    } else if (t < 0.65) {
        return mix(vec3<f32>(1.00, 0.88, 0.72), vec3<f32>(0.97, 0.98, 1.00), (t - 0.25) / 0.40);
    } else {
        return mix(vec3<f32>(0.97, 0.98, 1.00), vec3<f32>(0.70, 0.84, 1.00), (t - 0.65) / 0.35);
    }
}

fn star_layer(dir: vec3<f32>, scale: f32, threshold: f32, brightness_mul: f32) -> vec3<f32> {
    let p = dir * scale;
    let cell = floor(p);
    let f = fract(p);

    let rnd = hash33(cell);
    if (rnd.x <= threshold) {
        return vec3<f32>(0.0);
    }
    let star_pos = 0.22 + 0.56 * hash33(cell + vec3<f32>(19.1, 7.3, 41.9));
    let d = length(f - star_pos);
    let mag = pow(rnd.y, 3.4);
    let radius = mix(0.095, 0.20, mag);
    let core = exp(-(d * d) / max(radius * radius * 0.28, 1e-5));
    let intensity = (0.08 + 1.45 * mag) * brightness_mul * core;
    return star_color(rnd.z) * intensity;
}

// Distant Solar System planet: crisp, star-like slightly bright point source
// tinged with faint planetary color (no oversized halo or bloom orb!).
fn solar_system_planet(
    rd: vec3<f32>,
    planet_dir: vec3<f32>,
    color: vec3<f32>,
    point_sigma_rad: f32,
    brightness: f32
) -> vec3<f32> {
    let cos_a = dot(rd, planet_dir);
    let ang = acos(clamp(cos_a, -1.0, 1.0));
    // Crisp ~1–1.5 px Gaussian point-spread function (PSF) with white-hot center & faint colored fringe
    let core = exp(-0.5 * pow(ang / point_sigma_rad, 2.0));
    let airy = exp(-ang / (point_sigma_rad * 2.1)) * 0.07;
    let tinted = mix(color, vec3<f32>(1.0), core * 0.35);
    return tinted * brightness * (core + airy);
}

// ----------------------------------------------------------------------------
// Deep Space Background: Dark Space + Vague Milky Way + Solar System in Scale
// ----------------------------------------------------------------------------
fn eval_deep_space(rd: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    var col = vec3<f32>(0.0008, 0.0010, 0.0016);

    // 1. Vague, understated hint of the Milky Way galaxy arching diagonally behind Saturn
    let gal_normal = normalize(vec3<f32>(0.52, 0.58, -0.63));
    let gal_u = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), gal_normal));
    let gal_v = normalize(cross(gal_normal, gal_u));
    let gal_lat = dot(rd, gal_normal);
    let gal_lon = atan2(dot(rd, gal_v), dot(rd, gal_u));

    let band_profile = exp(-(gal_lat * gal_lat) / 0.028);
    let wide_glow = exp(-(gal_lat * gal_lat) / 0.125);

    let mw_warp = fbm3(rd * 3.0 + vec3<f32>(2.1, -1.4, 3.7));
    let mw_clouds = fbm3(rd * 7.2 + vec3<f32>(mw_warp * 1.4));
    let mw_fine = fbm3(rd * 16.5 - vec3<f32>(4.2, 1.7, 8.9));

    let rift_lat = gal_lat + (mw_warp - 0.5) * 0.075;
    let dust_rift = exp(-(rift_lat * rift_lat) / 0.0030) * smoothstep(0.30, 0.72, mw_clouds);

    let core_boost = 0.68 + 0.62 * exp(-pow(gal_lon + 0.95, 2.0) * 0.45);
    let mw_density = (band_profile * (0.45 + 0.85 * mw_clouds) + 0.24 * wide_glow * mw_fine)
        * core_boost
        * (1.0 - 0.80 * dust_rift);

    let mw_tint = mix(vec3<f32>(0.44, 0.50, 0.64), vec3<f32>(0.72, 0.65, 0.56), core_boost * 0.48);
    col += mw_tint * mw_density * 0.068;

    // 2. Crisp multi-scale blackbody starfield
    let mw_star_boost = 1.0 + 1.8 * band_profile * (1.0 - 0.65 * dust_rift);
    col += star_layer(rd, 82.0, 0.962, 0.75) * mw_star_boost;
    col += star_layer(rd, 165.0, 0.945, 0.36) * mw_star_boost;
    col += star_layer(rd, 295.0, 0.930, 0.18) * (0.55 + 1.65 * band_profile);

    // 3. Mildest hints of the rest of the Solar System in scale along the 26.7° tilted ecliptic
    let ecliptic_normal = normalize(vec3<f32>(-0.20, 0.893, 0.402));
    let ecliptic_lat = dot(rd, ecliptic_normal);
    let sun_dot = dot(rd, sun_dir);

    // Ultra-faint zodiacal dust light hugging the ecliptic plane
    let zodiacal = exp(-(ecliptic_lat * ecliptic_lat) / 0.015)
        * (0.12 + 0.88 * pow(max(sun_dot * 0.5 + 0.5, 0.0), 3.5))
        * 0.011;
    col += vec3<f32>(0.78, 0.72, 0.62) * zodiacal;

    let sun_proj = normalize(sun_dir - ecliptic_normal * dot(sun_dir, ecliptic_normal));
    let ecl_perp = normalize(cross(ecliptic_normal, sun_proj));

    // Distant Solar System planets in scale from 9.54 AU:
    // Crisp, slightly bright point sources tinged with faint natural planetary color!
    // - Jupiter: slightly brighter warm pale-yellow/cream point
    let jupiter_dir = normalize(sun_proj * cos(0.42) - ecl_perp * sin(0.42) + ecliptic_normal * 0.012);
    col += solar_system_planet(rd, jupiter_dir, vec3<f32>(1.00, 0.93, 0.76), 0.00105, 0.92);

    // - Venus: slightly bright pale-yellow point near the Sun
    let venus_dir = normalize(sun_proj * cos(0.072) + ecl_perp * sin(0.072) - ecliptic_normal * 0.004);
    col += solar_system_planet(rd, venus_dir, vec3<f32>(1.00, 0.93, 0.64), 0.00095, 0.78);

    // - Earth ("Pale Blue Dot") + ultra-faint Moon companion: faint cool-blue point
    let earth_dir = normalize(sun_proj * cos(0.105) - ecl_perp * sin(0.105) + ecliptic_normal * 0.005);
    col += solar_system_planet(rd, earth_dir, vec3<f32>(0.56, 0.78, 1.00), 0.00088, 0.56);
    let moon_e_dir = normalize(earth_dir + ecl_perp * 0.0028);
    col += solar_system_planet(rd, moon_e_dir, vec3<f32>(0.85, 0.85, 0.83), 0.00065, 0.16);

    // - Mars: faint warm-red point along the ecliptic
    let mars_dir = normalize(sun_proj * cos(0.16) - ecl_perp * sin(0.16) + ecliptic_normal * 0.014);
    col += solar_system_planet(rd, mars_dir, vec3<f32>(1.00, 0.50, 0.36), 0.00085, 0.48);

    // - Uranus: faint pale cyan-blue point in the outer Solar System sky
    let uranus_dir = normalize(vec3<f32>(-0.56, 0.24, -0.79));
    col += solar_system_planet(rd, uranus_dir, vec3<f32>(0.68, 0.90, 0.96), 0.00088, 0.52);

    // - Neptune: faint deep-blue point along the outer ecliptic
    let neptune_dir = normalize(vec3<f32>(-0.74, 0.34, -0.58));
    col += solar_system_planet(rd, neptune_dir, vec3<f32>(0.52, 0.72, 1.00), 0.00082, 0.42);

    // 4. The Sun at 9.54 AU (~3.3 arcmin diameter): clean, crisp, radially symmetric
    //    pinpoint solar disc + tight soft physical corona (NO artificial light-beam spikes!)
    let sun_ang = acos(clamp(sun_dot, -1.0, 1.0));
    let sun_disc = smoothstep(0.0034, 0.0013, sun_ang);
    let sun_inner_corona = exp(-sun_ang / 0.0065) * 1.45;
    let sun_outer_glow = exp(-sun_ang / 0.026) * 0.10;
    let sun_wide_veil = exp(-sun_ang / 0.095) * 0.014;
    col += vec3<f32>(1.0, 0.97, 0.91) * (sun_disc * 15.0 + sun_inner_corona + sun_outer_glow + sun_wide_veil);

    return col;
}

// ----------------------------------------------------------------------------
// Saturn's Other Moons (Pure textured discs in sky pass — zero geometry!)
// ----------------------------------------------------------------------------
fn eval_moons(
    ro: vec3<f32>,
    rd: vec3<f32>,
    sun_dir: vec3<f32>,
    max_t: f32,
    base_sky: vec3<f32>
) -> vec3<f32> {
    var col = base_sky;
    var best_t = max_t;

    for (var i = 0; i < 8; i++) {
        let m = u.moons[i];
        let m_pos = m.pos_radius.xyz;
        let m_rad = max(m.pos_radius.w, 0.008);

        let oc = ro - m_pos;
        let b = dot(oc, rd);
        let c = dot(oc, oc) - m_rad * m_rad;
        let discr = b * b - c;

        let to_m = m_pos - ro;
        let dist_m = length(to_m);
        if (dist_m < best_t && m.glow_params.w > 0.01) {
            let dir_m = to_m / dist_m;
            let ang = acos(clamp(dot(rd, dir_m), -1.0, 1.0));
            let ang_r = m_rad / dist_m;
            if (ang < ang_r * 4.2) {
                let halo = exp(-max(ang - ang_r * 0.95, 0.0) / max(ang_r * 0.65, 0.0005));
                let phase_boost = 0.40 + 0.60 * max(dot(normalize(-m_pos), sun_dir) * 0.5 + 0.5, 0.0);
                var plume = 1.0;
                if (abs(m.color_kind.w - 1.0) < 0.1) {
                    let south_bias = clamp(-(rd.y - dir_m.y) / max(ang_r, 0.0006), 0.0, 1.8);
                    plume = 0.55 + 0.85 * south_bias;
                }
                col += m.glow_params.rgb * m.glow_params.w * halo * phase_boost * plume * 0.26;
            }
        }

        if (discr > 0.0) {
            let t = -b - sqrt(discr);
            if (t > 0.0 && t < best_t) {
                best_t = t;
                let hit = ro + rd * t;
                let n = normalize(hit - m_pos);

                let dir_m = normalize(m_pos - ro);
                let m_right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), dir_m));
                let m_up = normalize(cross(dir_m, m_right));
                let ux = dot(n, m_right) * 0.48 + 0.5;
                let uy = 0.5 - dot(n, m_up) * 0.48;

                let tile_idx = floor(m.color_kind.w + 0.5);
                let atlas_u = (tile_idx + clamp(ux, 0.02, 0.98)) / 8.0;
                let atlas_v = clamp(uy, 0.02, 0.98);
                let tex_albedo = pow(
                    textureSampleLevel(moon_atlas_tex, clamp_sampler, vec2<f32>(atlas_u, atlas_v), 0.0).rgb,
                    vec3<f32>(1.8)
                );

                let ndl = max(dot(n, sun_dir), 0.0);
                let ndv = max(dot(n, -rd), 0.04);
                let lommel = ndl / (ndl + ndv + 0.14);
                let sun_lit = mix(ndl, lommel * 1.48, 0.55);

                let to_sat = normalize(-m_pos);
                let sat_lit_frac = clamp(dot(normalize(m_pos), sun_dir) * 0.5 + 0.5, 0.0, 1.0);
                let sat_solid = clamp(1.2 / max(dot(m_pos, m_pos), 1.5), 0.02, 0.35);
                let saturn_shine = max(dot(n, to_sat) * 0.7 + 0.3, 0.0) * sat_lit_frac * sat_solid * 0.55;

                var atm_rim = vec3<f32>(0.0);
                if (tile_idx < 0.5) {
                    let rim = pow(1.0 - ndv, 2.4) * (0.20 + 0.80 * smoothstep(-0.18, 0.45, dot(n, sun_dir)));
                    atm_rim = vec3<f32>(0.96, 0.66, 0.26) * rim * 0.42;
                }

                let edge_aa = smoothstep(0.0, 0.18, ndv);
                let moon_rgb = tex_albedo * (
                    vec3<f32>(1.0, 0.98, 0.94) * sun_lit * 0.98
                    + vec3<f32>(1.0, 0.86, 0.64) * saturn_shine * 0.75
                ) + atm_rim;

                col = mix(col, moon_rgb, edge_aa);
            }
        }
    }

    return col;
}

fn intersect_oblate_saturn(ro: vec3<f32>, rd: vec3<f32>, radius_scale: f32) -> vec2<f32> {
    let inv_b = 1.0 / (u.ring_params.y * radius_scale);
    let inv_a = 1.0 / radius_scale;
    let sc = vec3<f32>(inv_a, inv_b, inv_a);
    let q_ro = ro * sc;
    let q_rd = rd * sc;
    let a = dot(q_rd, q_rd);
    let b = dot(q_ro, q_rd);
    let c = dot(q_ro, q_ro) - 1.0;
    let d = b * b - a * c;
    if (d < 0.0) {
        return vec2<f32>(-1.0, -1.0);
    }
    let sd = sqrt(d);
    return vec2<f32>((-b - sd) / a, (-b + sd) / a);
}

// Intersect ray with infinite vertical cylinder of radius R around Y axis
fn intersect_cylinder_xz(ro: vec3<f32>, rd: vec3<f32>, radius: f32) -> vec2<f32> {
    let a = dot(rd.xz, rd.xz);
    if (a < 1e-10) {
        if (dot(ro.xz, ro.xz) <= radius * radius) {
            return vec2<f32>(0.0, 1e9);
        }
        return vec2<f32>(-1.0, -1.0);
    }
    let b = dot(ro.xz, rd.xz);
    let c = dot(ro.xz, ro.xz) - radius * radius;
    let d = b * b - a * c;
    if (d < 0.0) {
        return vec2<f32>(-1.0, -1.0);
    }
    let sd = sqrt(d);
    return vec2<f32>((-b - sd) / a, (-b + sd) / a);
}

fn saturn_shadow_on_point(p_rs: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    let proj = dot(p_rs, sun_dir);
    if (proj >= 0.0) {
        return 1.0;
    }
    let inv_b = 1.0 / u.ring_params.y;
    let sc = vec3<f32>(1.0, inv_b, 1.0);
    let q_p = p_rs * sc;
    let q_s = normalize(sun_dir * sc);
    let perp = q_p - q_s * dot(q_p, q_s);
    return smoothstep(0.992, 1.018, length(perp));
}

// ----------------------------------------------------------------------------
// Extended-Disc Saturnshine Irradiance (Primary Light!)
// ----------------------------------------------------------------------------
fn eval_saturnshine_on_ring(p_rs: vec3<f32>, sun_dir: vec3<f32>, view_side_sign: f32) -> vec3<f32> {
    let r = max(length(p_rs.xz), 1.05);
    let radial_out = normalize(vec3<f32>(p_rs.x, 0.0, p_rs.z));
    let inv_r2 = 1.0 / (r * r);

    let phase_cos = dot(radial_out, sun_dir);
    let sunlit_fraction = smoothstep(-0.48, 0.95, phase_cos);
    let saturn_phase = 0.07 + 0.93 * pow(sunlit_fraction, 1.12);

    let hemi_factor = select(0.96, 0.90, view_side_sign >= 0.0);
    let saturn_cloud_tint = vec3<f32>(1.00, 0.89, 0.71);

    return saturn_cloud_tint * (2.25 * inv_r2 * saturn_phase * hemi_factor);
}

// ----------------------------------------------------------------------------
// Shade Oblate Saturn + Crisp Concentric Ring Shadow + Atmospheric Limb Haze
// ----------------------------------------------------------------------------
fn shade_saturn(ro: vec3<f32>, rd: vec3<f32>, t_hit: f32, sun_dir: vec3<f32>) -> vec3<f32> {
    let p = ro + rd * t_hit;
    let inv_b2 = 1.0 / (u.ring_params.y * u.ring_params.y);
    let n = normalize(vec3<f32>(p.x, p.y * inv_b2, p.z));

    let lat = asin(clamp(p.y / u.ring_params.y, -1.0, 1.0));
    let lon = atan2(p.z, p.x) + u.cam_up_global.w * 0.00016;
    let uv = vec2<f32>(fract(lon / TAU + 0.5), clamp(0.5 - lat / PI, 0.001, 0.999));

    let tex_sample = textureSampleLevel(saturn_tex, linear_sampler, uv, 0.0);
    var albedo = pow(tex_sample.rgb, vec3<f32>(2.1));

    let micro1 = fbm3(vec3<f32>(cos(lon) * 14.0, sin(lat) * 95.0, sin(lon) * 14.0));
    let micro2 = noise3(vec3<f32>(cos(lon) * 32.0, sin(lat) * 210.0, sin(lon) * 32.0));
    albedo *= 0.92 + 0.12 * micro1 + 0.04 * micro2;

    // Razor-sharp concentric ring shadow across Saturn's clouds
    var ring_shadow_trans = 1.0;
    if (abs(sun_dir.y) > 0.002) {
        let t_ring_sh = -p.y / sun_dir.y;
        if (t_ring_sh > 0.0) {
            let p_ring_sh = p + sun_dir * t_ring_sh;
            let r_sh = length(p_ring_sh.xz);
            let r_phys = sample_ring_phys(r_sh);
            let slant_tau = r_phys.x / max(abs(sun_dir.y), 0.12);
            ring_shadow_trans = mix(0.065, 1.0, exp(-slant_tau * 0.52));
        }
    }

    let ndl_raw = dot(n, sun_dir);
    let ndl_safe = max(ndl_raw, 1e-4);
    let ndv = max(dot(n, -rd), 0.025);

    let sun_mask = smoothstep(-0.08, 0.10, ndl_raw);
    let minnaert = pow(ndl_safe, 0.72) * pow(ndv, 0.24) * sun_mask;
    let direct_sun = minnaert * ring_shadow_trans * 1.44;

    let twilight_band = exp(-pow((ndl_raw - 0.02) / 0.12, 2.0)) * ring_shadow_trans * 0.075;

    let eq_proximity = exp(-pow(lat / 0.72, 2.0));
    let ringshine = vec3<f32>(0.96, 0.87, 0.72) * (0.011 * eq_proximity * (0.35 + 0.65 * (1.0 - sun_mask)));

    var col = albedo * (vec3<f32>(1.00, 0.97, 0.92) * direct_sun + vec3<f32>(1.0, 0.70, 0.40) * twilight_band)
            + albedo * ringshine;

    let limb = pow(1.0 - ndv, 3.4);
    let rayleigh_tint = mix(vec3<f32>(0.58, 0.75, 0.94), vec3<f32>(0.98, 0.86, 0.64), 0.52);
    let limb_sun = smoothstep(-0.10, 0.25, ndl_raw);
    col += rayleigh_tint * limb * limb_sun * (0.28 + 0.72 * ring_shadow_trans) * 0.42;

    return col;
}

fn shade_saturn_atmosphere_halo(ro: vec3<f32>, rd: vec3<f32>, sun_dir: vec3<f32>, hit_planet: bool) -> vec3<f32> {
    if (hit_planet) {
        return vec3<f32>(0.0);
    }
    let atmo_hit = intersect_oblate_saturn(ro, rd, 1.020);
    if (atmo_hit.y <= 0.0) {
        return vec3<f32>(0.0);
    }
    let t_mid = 0.5 * (max(atmo_hit.x, 0.0) + atmo_hit.y);
    let p_mid = ro + rd * t_mid;
    let sc = vec3<f32>(1.0, 1.0 / u.ring_params.y, 1.0);
    let h = length(p_mid * sc) - 1.0;
    let density = exp(-max(h, 0.0) * 185.0);
    let n = normalize(p_mid * sc * sc);
    let sun_vis = smoothstep(-0.12, 0.35, dot(n, sun_dir));
    let halo_col = mix(vec3<f32>(0.96, 0.78, 0.54), vec3<f32>(0.60, 0.78, 0.96), 0.55);
    return halo_col * density * sun_vis * 0.34;
}

// ----------------------------------------------------------------------------
// Soft, Diffused 3D Volumetric Gaussian Dust & Ice Ring Slab Integration
// Eliminates hard horizontal/radial edges! Integrates a dense Gaussian particle
// core + wispy tenuous frost halo along the ray segment [t_min_bound, t_max_bound].
// Returns vec4(premultiplied_radiance_rgb, opacity_alpha).
// ----------------------------------------------------------------------------
fn trace_volumetric_ring_slab(
    ro: vec3<f32>,
    rd: vec3<f32>,
    t_min_bound: f32,
    t_max_bound: f32,
    sun_dir: vec3<f32>,
    jitter: f32
) -> vec4<f32> {
    let r_out = u.ring_params.x;
    let r_s_m = u.ring_params.w;

    // Physical slab bounding envelope (+-105 m: dense ~22 m particle core + tight ~48 m diffused frost halo)
    // Tight enough to preserve pitch-dark space around Saturn & moons, soft enough to completely diffuse the ring edge!
    let slab_half_m = 105.0;
    let slab_half_rs = slab_half_m / r_s_m;

    // 1. Intersect ray with outer ring cylinder (r <= r_out)
    let cyl = intersect_cylinder_xz(ro, rd, r_out);
    if (cyl.y <= t_min_bound) {
        return vec4<f32>(0.0);
    }
    var t0 = max(t_min_bound, max(cyl.x, 0.0));
    var t1 = min(t_max_bound, cyl.y);
    if (t1 <= t0) {
        return vec4<f32>(0.0);
    }

    // 2. Intersect ray with vertical slab |y| <= slab_half_rs
    if (abs(rd.y) > 1e-7) {
        let ta = (-slab_half_rs - ro.y) / rd.y;
        let tb = ( slab_half_rs - ro.y) / rd.y;
        let ty0 = min(ta, tb);
        let ty1 = max(ta, tb);
        t0 = max(t0, ty0);
        t1 = min(t1, ty1);
    } else if (abs(ro.y) > slab_half_rs) {
        return vec4<f32>(0.0);
    }

    if (t1 <= t0) {
        return vec4<f32>(0.0);
    }

    // Start marching past the immediate near-field particle bubble (75 m) with logarithmic
    // distance stepping so rays at rd.y = +0.0001 and rd.y = -0.0001 sample identical scales
    // with ZERO 1-pixel discontinuity at the horizon!
    let t_start = max(t0, 75.0 / r_s_m);
    if (t1 <= t_start) {
        return vec4<f32>(0.0);
    }

    let view_side = select(-1.0, 1.0, ro.y >= 0.0);
    let cos_phase = dot(-rd, sun_dir);
    let backscatter = 1.0 + 0.34 * exp(-(1.0 - cos_phase) * 4.2);
    let forward_glint = 0.26 * pow(max(dot(rd, sun_dir), 0.0), 4.5);
    let sun_grazing = max(abs(sun_dir.y), 0.06);
    let same_side = (ro.y * sun_dir.y) >= 0.0;

    var accum_rgb = vec3<f32>(0.0);
    var trans = 1.0;

    const STEPS: i32 = 22;
    let inv_steps = 1.0 / f32(STEPS);
    let log_ratio = log(max(t1 / t_start, 1.0001));

    for (var i = 0; i < STEPS; i++) {
        if (trans < 0.012) {
            break;
        }
        let u0 = f32(i) * inv_steps;
        let u1 = f32(i + 1) * inv_steps;
        let um = (f32(i) + jitter) * inv_steps;

        let t_a = t_start * exp(log_ratio * u0);
        let t_b = t_start * exp(log_ratio * u1);
        let t_mid = t_start * exp(log_ratio * um);
        let dt_rs = max(t_b - t_a, 0.0);
        if (dt_rs <= 1e-11) {
            continue;
        }

        let p_rs = ro + rd * t_mid;
        let r_rs = length(p_rs.xz);
        let r_in = u.sun_dir_global.w;
        if (r_rs < r_in || r_rs > r_out) {
            continue;
        }

        let phys = sample_ring_phys(r_rs);
        let tau_base = phys.x;
        if (tau_base < 0.0015) {
            continue;
        }

        let dist_m = t_mid * r_s_m;
        let near_blend = smoothstep(90.0, 720.0, dist_m);
        if (near_blend <= 0.001) {
            continue;
        }

        let half_h_m = max(phys.y, 10.0);
        let ice_purity = phys.z;
        let y_m = p_rs.y * r_s_m;

        // Smooth boundary envelope goes cleanly to 0 at |y_m| == slab_half_m (guarantees C1 continuity!)
        let env_y = 1.0 - smoothstep(slab_half_m * 0.55, slab_half_m, abs(y_m));
        if (env_y <= 0.001) {
            continue;
        }

        let phi = atan2(p_rs.z, p_rs.x);
        let wisp_noise = noise3(vec3<f32>(r_rs * 950.0, phi * 260.0, y_m * 0.028));
        let fine_grain = noise3(vec3<f32>(r_rs * 6200.0, phi * 1950.0, y_m * 0.06));

        // Two-component vertical Gaussian profile:
        //   1. Dense main icy particle layer (sigma ~ 1.05 * half_h_m, ~18–30 m)
        //   2. Soft diffused frost/dust edge (sigma ~ 2.25 * half_h_m, ~38–62 m)
        let core_sigma = half_h_m * 1.05;
        let halo_sigma = half_h_m * (2.05 + 0.55 * wisp_noise);
        let core_rho = exp(-0.5 * pow(y_m / core_sigma, 2.0));
        let halo_rho = 0.095 * (0.55 + 0.90 * wisp_noise) * exp(-0.5 * pow(y_m / halo_sigma, 2.0));

        let ringlet_bands = 0.78 + 0.22 * sin(r_rs * 2400.0 + phi * 2.0)
                          + 0.12 * sin(r_rs * 6800.0 - phi * 3.0);
        let tau = tau_base * clamp(ringlet_bands, 0.45, 1.30);

        let dt_m = dt_rs * r_s_m;
        // Grazing perspective softening keeps the distant ring horizon delicately diffused
        let grazing_soften = 0.22 + 0.78 * smoothstep(0.0, 0.065, abs(rd.y));
        let sigma_t_m = (tau * near_blend * grazing_soften * env_y)
            * (core_rho / (2.5066 * core_sigma) + halo_rho / (2.5066 * halo_sigma));
        let step_tau = min(sigma_t_m * dt_m * 1.08, 2.8);
        let step_alpha = 1.0 - exp(-step_tau);
        if (step_alpha <= 1e-4) {
            continue;
        }

        let alb_lut = sample_ring_albedo(r_rs).rgb;
        let halo_weight = halo_rho / max(core_rho + halo_rho, 1e-4);
        let sparkle = 0.80 + 0.26 * wisp_noise + 0.16 * pow(fine_grain, 4.0) * ice_purity * (1.0 - 0.6 * halo_weight);
        let albedo = mix(alb_lut, alb_lut * 0.86, halo_weight * 0.45);

        let saturnshine = eval_saturnshine_on_ring(p_rs, sun_dir, view_side);
        let sat_shadow = saturn_shadow_on_point(p_rs, sun_dir);
        let side_trans = select(0.32 + 0.58 * exp(-tau * 0.55), 1.0, same_side);
        let solar_light = vec3<f32>(1.00, 0.98, 0.95)
            * (sun_grazing * 1.35 * sat_shadow * side_trans * (backscatter + forward_glint));

        let multi_scatter = 0.84 + 0.20 * (1.0 - exp(-tau * 0.8)) * ice_purity;
        let step_radiance = albedo * multi_scatter * sparkle * (saturnshine + solar_light);

        accum_rgb += trans * step_radiance * step_alpha;
        trans *= (1.0 - step_alpha);
    }

    return vec4<f32>(accum_rgb, clamp(1.0 - trans, 0.0, 0.97));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let tan_half_fov = u.cam_fwd_global.w;
    let aspect = u.cam_right_global.w;

    let rd = normalize(
        u.cam_fwd_global.xyz
        + u.cam_right_global.xyz * (in.ndc.x * aspect * tan_half_fov)
        + u.cam_up_global.xyz * (in.ndc.y * tan_half_fov)
    );
    let ro = u.cam_pos_rs.xyz;
    let sun_dir = normalize(u.sun_dir_global.xyz);
    let jitter = ign(in.pos.xy);

    let sat_hit = intersect_oblate_saturn(ro, rd, 1.0);
    let hit_saturn = sat_hit.x > 0.0;
    let t_saturn = select(1e9, sat_hit.x, hit_saturn);

    // 1. Deep space + Milky Way + Solar System + Textured Saturnian Moons
    var color = eval_deep_space(rd, sun_dir);
    color = eval_moons(ro, rd, sun_dir, t_saturn, color);

    // 2. Volumetric Ring Slab BEHIND Saturn (if Saturn isn't hit, this covers full ray;
    //    if Saturn IS hit, we only trace the foreground segment up to t_saturn below!)
    if (!hit_saturn) {
        color += shade_saturn_atmosphere_halo(ro, rd, sun_dir, false);
        let ring_vol = trace_volumetric_ring_slab(ro, rd, 0.0, 1e9, sun_dir, jitter);
        color = color * (1.0 - ring_vol.a) + ring_vol.rgb;
    } else {
        // Draw Saturn, then composite the soft volumetric ring slab strictly IN FRONT of Saturn!
        color = shade_saturn(ro, rd, t_saturn, sun_dir);
        let ring_front = trace_volumetric_ring_slab(ro, rd, 0.0, t_saturn, sun_dir, jitter);
        color = color * (1.0 - ring_front.a) + ring_front.rgb;
    }

    return vec4<f32>(color, 1.0);
}
