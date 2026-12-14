// ============================================================================
// Saturnalia — Pass 2: Discrete 3D Tumbling Water-Ice Ring Particles
// Physically-inspired porous, snow-dusted crystalline water-ice clumps
// lit PRIMARILY by extended-disc Saturnshine (direct + snowy inter-particle
// multiple scattering) and SECONDARILY by grazing direct Sunlight (sharp rim
// highlights & pinpoint crystalline frost glints).
// ============================================================================

struct MoonGpu {
    pos_radius: vec4<f32>,
    color_kind: vec4<f32>,
    glow_params: vec4<f32>,
};

struct FrameUniforms {
    cam_pos_rs: vec4<f32>,
    cam_fwd_global: vec4<f32>,
    cam_right_global: vec4<f32>,
    cam_up_global: vec4<f32>,
    sun_dir_global: vec4<f32>,
    ring_params: vec4<f32>,
    local_scroll: vec4<f32>,
    cam_fwd_local: vec4<f32>,
    cam_right_local: vec4<f32>,
    cam_up_local: vec4<f32>,
    local_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    moons: array<MoonGpu, 8>,
};

struct VisibleParticle {
    pos_radius: vec4<f32>,    // xyz = local meter pos, w = radius_m
    rot_params: vec4<f32>,    // xyz = spin axis, w = angle
    albedo_phys: vec4<f32>,   // rgb = linear ring albedo, w = ice_purity
    shape_meta: vec4<f32>,    // x = shape_seed, y = aspect_a, z = aspect_b, w = midplane_ao
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> instances: array<VisibleParticle>;

struct VsIn {
    @location(0) unit_pos: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos_local: vec3<f32>,
    @location(1) world_normal_local: vec3<f32>,
    @location(2) albedo_purity: vec4<f32>,
    @location(3) crevice_ao_seed: vec3<f32>, // x = crevice_ao, y = midplane_ao, z = shape_seed
    @location(4) obj_pos: vec3<f32>,
};

fn rotate_axis(v: vec3<f32>, k: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
}

// Irregular, craggy rubble-pile / frosted snowball displacement field
fn craggy_displacement(dir: vec3<f32>, seed: f32) -> f32 {
    let s1 = seed * 17.3;
    let s2 = seed * 31.7 + 2.4;
    let s3 = seed * 53.1 - 1.9;

    let w1 = sin(dir.x * 2.6 + s1) * cos(dir.y * 2.4 - s2) * sin(dir.z * 2.8 + s3);
    let w2 = sin((dir.x + dir.y) * 5.0 + s2) * cos((dir.y - dir.z) * 4.6 + s1);
    let w3 = abs(sin(dir.x * 7.2 - s3) * sin(dir.z * 6.8 + s2));
    return 1.0 + 0.26 * w1 + 0.13 * w2 - 0.10 * w3;
}

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) inst_idx: u32) -> VsOut {
    let inst = instances[inst_idx];
    let dir = normalize(in.unit_pos);
    let seed = inst.shape_meta.x;

    let disp0 = craggy_displacement(dir, seed);
    let eps = 0.08;
    let t1 = normalize(select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.y) > 0.85));
    let b1 = normalize(cross(dir, t1));
    let b2 = cross(dir, b1);

    let p0 = dir * disp0;
    let p1 = normalize(dir + b1 * eps) * craggy_displacement(normalize(dir + b1 * eps), seed);
    let p2 = normalize(dir + b2 * eps) * craggy_displacement(normalize(dir + b2 * eps), seed);
    var n_obj = normalize(cross(p1 - p0, p2 - p0));
    if (dot(n_obj, dir) < 0.0) {
        n_obj = -n_obj;
    }

    let aspect_scale = vec3<f32>(inst.shape_meta.y, inst.shape_meta.z, 1.0);
    let local_p = p0 * aspect_scale * inst.pos_radius.w;
    let local_n = normalize(n_obj / aspect_scale);

    let axis = inst.rot_params.xyz;
    let angle = inst.rot_params.w;
    let rot_p = rotate_axis(local_p, axis, angle);
    let rot_n = normalize(rotate_axis(local_n, axis, angle));

    let world_local = inst.pos_radius.xyz + rot_p;

    var out: VsOut;
    out.clip_pos = u.local_view_proj * vec4<f32>(world_local, 1.0);
    out.world_pos_local = world_local;
    out.world_normal_local = rot_n;
    out.albedo_purity = inst.albedo_phys;
    // Gentle snowy crevice darkening (snowy ice fills crevices with soft bounce light!)
    let crevice = clamp((disp0 - 0.62) / 0.62, 0.62, 1.0);
    out.crevice_ao_seed = vec3<f32>(crevice, inst.shape_meta.w, seed);
    out.obj_pos = dir * 4.5 + vec3<f32>(seed * 7.1, seed * 3.7, -seed * 5.3);
    return out;
}

fn global_dir_to_local(v_global: vec3<f32>) -> vec3<f32> {
    let az = u.local_scroll.z;
    let s = sin(az);
    let c = cos(az);
    return vec3<f32>(
        v_global.x * c - v_global.z * s,
        v_global.y,
        v_global.x * s + v_global.z * c
    );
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

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

// Smooth continuous 3D value noise for powdery frost & snow micro-texture (zero blocky cells!)
fn smooth_noise3(p: vec3<f32>) -> f32 {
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

fn frost_fbm(p: vec3<f32>) -> f32 {
    return smooth_noise3(p) * 0.55
         + smooth_noise3(p * 2.13 + vec3<f32>(5.2, -3.1, 7.4)) * 0.30
         + smooth_noise3(p * 4.61 - vec3<f32>(2.7, 8.3, 1.9)) * 0.15;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let cam_local = vec3<f32>(0.0, u.cam_pos_rs.w, 0.0);
    let view_dir = normalize(cam_local - in.world_pos_local);
    let dist_m = length(cam_local - in.world_pos_local);

    // Smooth powdery snow/frost surface texture + subtle procedural normal micro-roughness
    let snow_tex = frost_fbm(in.obj_pos * 1.35);
    let micro_bump = vec3<f32>(
        smooth_noise3(in.obj_pos * 3.8 + vec3<f32>(1.7, 0.0, 0.0)) - 0.5,
        smooth_noise3(in.obj_pos * 3.8 + vec3<f32>(0.0, 1.7, 0.0)) - 0.5,
        smooth_noise3(in.obj_pos * 3.8 + vec3<f32>(0.0, 0.0, 1.7)) - 0.5
    );
    let n = normalize(in.world_normal_local + micro_bump * 0.24);

    let sun_dir_global = normalize(u.sun_dir_global.xyz);
    let sun_dir_local = normalize(global_dir_to_local(sun_dir_global));

    // Exact global position of this particle in R_S
    let az = u.local_scroll.z;
    let s = sin(az);
    let c = cos(az);
    let off_global_rs = vec3<f32>(
        in.world_pos_local.x * c + in.world_pos_local.z * s,
        in.world_pos_local.y,
        -in.world_pos_local.x * s + in.world_pos_local.z * c
    ) / u.ring_params.w;
    let p_global_rs = vec3<f32>(u.cam_pos_rs.x, 0.0, u.cam_pos_rs.z) + off_global_rs;
    let r_rs = max(length(p_global_rs.xz), 1.05);

    // ------------------------------------------------------------------------
    // 1. PRIMARY LIGHT (~70%): EXTENDED-DISC SATURNSHINE + SNOWY BOUNCE
    //    Saturn subtends ~70 deg right ahead (-Z_local), flooding the dense
    //    water-ice ring with warm golden-butterscotch light that both wraps
    //    directly around every snowball AND bounces brightly among neighboring
    //    high-albedo ice particles!
    // ------------------------------------------------------------------------
    let saturn_light_dir = normalize(vec3<f32>(0.26 * sun_dir_local.x, 0.16, -1.0));
    let radial_out = normalize(vec3<f32>(p_global_rs.x, 0.0, p_global_rs.z));
    let phase_cos = dot(radial_out, sun_dir_global);
    let saturn_phase = 0.07 + 0.93 * pow(smoothstep(-0.48, 0.95, phase_cos), 1.12);
    let inv_r2 = 1.0 / (r_rs * r_rs);

    let saturn_tint = vec3<f32>(1.00, 0.89, 0.71);
    let ndl_sat_wrap = clamp((dot(n, saturn_light_dir) + 0.68) / 1.68, 0.0, 1.0);
    // Porous crystalline snow subsurface forward-wrap from Saturn's huge glowing hemisphere!
    let sat_subsurface = pow(clamp(dot(-view_dir, saturn_light_dir) * 0.5 + 0.5, 0.0, 1.0), 1.8) * 0.34;
    let saturn_direct = saturn_tint * (2.35 * inv_r2 * saturn_phase * (ndl_sat_wrap * 0.85 + sat_subsurface));

    // High-albedo water-ice inter-particle Saturnshine multiple scattering (keeps
    // camera-facing icy snow facets luminous & snowy instead of muddy brown!)
    let ice_purity = in.albedo_purity.w;
    let ring_bounce = saturn_tint * ((0.62 + 0.28 * ice_purity) * inv_r2 * saturn_phase * (0.78 + 0.22 * n.y));

    // ------------------------------------------------------------------------
    // 2. SECONDARY LIGHT (~30%): GRAZING DIRECT SUNLIGHT
    //    Crisp cool-white directional sculpting on sun-facing snow facets,
    //    frosted icy Fresnel rim glow, and pinpoint micro-crystal sparkles
    //    (matte powdery snow — NO broad plastic clay specular!).
    // ------------------------------------------------------------------------
    let sat_shadow = saturn_shadow_on_point(p_global_rs, sun_dir_global);
    let ndl_sun = max(dot(n, sun_dir_local), 0.0);
    // Soft powdery snow/frost diffuse (Hapke / Oren-Nayar rough ice response)
    let sun_diffuse_term = pow(max(ndl_sun, 1e-4), 0.75) * step(0.0001, ndl_sun);
    let sun_tint = vec3<f32>(1.00, 0.98, 0.95);

    let sun_diffuse = sun_tint * (0.58 * sun_diffuse_term * sat_shadow);

    // Frosted icy rim backlight/sidelight on irregular snowball edges
    let ndv = max(dot(n, view_dir), 0.0);
    let fresnel = pow(1.0 - ndv, 3.0);
    let sun_rim = sun_tint * fresnel * (0.28 * smoothstep(-0.25, 0.55, dot(n, sun_dir_local)) * sat_shadow);

    // Pinpoint crystalline ice micro-facet sparkles (sharp high-frequency glints!)
    let h_sun = normalize(sun_dir_local + view_dir);
    let ndh = max(dot(n, h_sun), 0.0);
    let crystal_noise = smooth_noise3(in.obj_pos * 18.0 + view_dir * 3.5);
    let crystal_sparkle = pow(ndh, 48.0) * smoothstep(0.62, 0.92, crystal_noise) * (1.25 * ice_purity) * sat_shadow;

    // ------------------------------------------------------------------------
    // Combine true Cassini compositional albedo (dark dusty ice -> bright snowy ice) + frost texture + AO
    // ------------------------------------------------------------------------
    let crevice_ao = in.crevice_ao_seed.x;
    let midplane_ao = mix(0.74, 1.0, in.crevice_ao_seed.y);
    let frost_albedo = clamp(in.albedo_purity.rgb * (0.86 + 0.28 * snow_tex), vec3<f32>(0.07), vec3<f32>(0.98));
    // Scale specular glint & rim by particle brightness so dark dusty chunks stay matte & dusty!
    let luma_alb = dot(frost_albedo, vec3<f32>(0.299, 0.587, 0.114));
    let ice_spec_weight = smoothstep(0.16, 0.72, luma_alb);

    var radiance = frost_albedo * crevice_ao * midplane_ao * (saturn_direct + ring_bounce + sun_diffuse)
                 + (sun_rim * (0.30 + 0.70 * ice_spec_weight) + sun_tint * crystal_sparkle * ice_spec_weight)
                   * (0.7 + 0.3 * crevice_ao);

    // Harmonize far-tier boulders seamlessly with the volumetric macro ring sheet beyond ~480 m
    let far_soften = smoothstep(480.0, 2200.0, dist_m);
    let macro_match = frost_albedo * (saturn_tint * (1.85 * inv_r2 * saturn_phase) + sun_tint * (0.24 * sat_shadow));
    radiance = mix(radiance, macro_match, far_soften * 0.55);

    return vec4<f32>(radiance, 1.0);
}
