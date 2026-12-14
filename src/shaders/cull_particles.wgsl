// ============================================================================
// Saturnalia — GPU Compute Particle Kinematics, Ring-LUT Gating & Frustum Cull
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
    ring_params: vec4<f32>,      // x = ring_outer_rs, y = saturn_polar_ratio, z = cam_radius_km, w = saturn_radius_m
    local_scroll: vec4<f32>,     // x = scroll_x_m, y = scroll_z_m, z = cam_azimuth_rad, w = kepler_omega
    cam_fwd_local: vec4<f32>,
    cam_right_local: vec4<f32>,
    cam_up_local: vec4<f32>,
    local_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    moons: array<MoonGpu, 8>,
};

// Static seeded particle definition (48 bytes)
struct BaseParticle {
    base_pos_tier: vec4<f32>, // xyz = base (x_tile, y_norm, z_tile), w = tier (0.0, 1.0, 2.0)
    size_rot: vec4<f32>,      // x = base_radius_m, y = epicycle_phase, z = tumble_speed, w = density_thresh
    shape_tint: vec4<f32>,    // x = shape_seed, y = aspect_a, z = aspect_b, w = color_jitter
};

// Compact GPU-culled visible particle instance (64 bytes)
struct VisibleParticle {
    pos_radius: vec4<f32>,    // xyz = local meter pos (cam at (0, alt_m, 0)), w = effective radius_m
    rot_params: vec4<f32>,    // xyz = spin axis, w = current angle rad
    albedo_phys: vec4<f32>,   // rgb = linear ring albedo, w = ice_purity
    shape_meta: vec4<f32>,    // x = shape_seed, y = aspect_a, z = aspect_b, w = local_tau_ao
};

struct DrawIndexedIndirect {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var ring_phys_tex: texture_2d<f32>;
@group(0) @binding(2) var ring_albedo_tex: texture_2d<f32>;
@group(0) @binding(3) var clamp_sampler: sampler;
@group(0) @binding(4) var<storage, read> base_particles: array<BaseParticle>;
@group(0) @binding(5) var<storage, read_write> lod0_out: array<VisibleParticle>;
@group(0) @binding(6) var<storage, read_write> lod1_out: array<VisibleParticle>;
@group(0) @binding(7) var<storage, read_write> lod2_out: array<VisibleParticle>;
@group(0) @binding(8) var<storage, read_write> indirect_args: array<DrawIndexedIndirect, 3>;

fn wrap_centered(v: f32, half_span: f32) -> f32 {
    let span = half_span * 2.0;
    return v - span * floor((v + half_span) / span);
}

fn sample_ring_phys(r_rs: f32) -> vec4<f32> {
    let r_in = u.sun_dir_global.w;
    let r_out = u.ring_params.x;
    if (r_rs < r_in || r_rs > r_out) {
        return vec4<f32>(0.0, 10.0, 0.5, 0.0);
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

@compute @workgroup_size(256)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = arrayLength(&base_particles);
    if (idx >= total) {
        return;
    }

    let bp = base_particles[idx];
    let tier = u32(bp.base_pos_tier.w + 0.5);

    // Non-overlapping size-stratified toroidal tiers:
    // Every tier remains at 100% constant physical radius all the way down to the camera
    // (ZERO inner fade-in shrinking/popping!). Outer fade-out occurs only at distances
    // where that tier's particles are already sub-pixel / ~2 px inside the volumetric mist.
    var half_span = 135.0;
    var fade_out_start = 102.0;
    var max_dist = 133.0;

    if (tier == 1u) {
        half_span = 520.0;
        fade_out_start = 410.0;
        max_dist = 515.0;
    } else if (tier == 2u) {
        half_span = 2400.0;
        fade_out_start = 1850.0;
        max_dist = 2380.0;
    }

    let sim_t = u.cam_up_global.w;
    let scroll_x = u.local_scroll.x;
    let scroll_z = u.local_scroll.y;
    let omega = u.local_scroll.w;

    // Wrap radial coordinate z around camera first so shear depends on true local radial offset
    let z_local = wrap_centered(bp.base_pos_tier.z - scroll_z, half_span);

    // Real Keplerian differential shear in the co-orbiting Hill frame:
    // Particles closer to Saturn (z_local < 0) overtake (+X); farther particles (z_local > 0) lag (-X).
    // Accelerated gently (x18) so differential orbital shear is visibly alive in real time!
    let shear_dx = -1.5 * omega * z_local * sim_t * 18.0;
    let x_local = wrap_centered(bp.base_pos_tier.x + shear_dx - scroll_x, half_span);

    // Exact Saturn-centric radius of this particle in R_S
    let r_p_rs = (u.ring_params.z * 1000.0 + z_local) / u.ring_params.w;
    let phys = sample_ring_phys(r_p_rs);
    let tau = phys.x;
    if (tau < 0.004) {
        return;
    }

    // Physically accurate density gating: gaps (Cassini Division, Encke, Keeler) truly empty out!
    let fill_prob = clamp(1.0 - exp(-tau * 0.92), 0.0, 1.0);
    if (bp.size_rot.w > fill_prob) {
        return;
    }

    // Physical vertical thickness H_half(r) + gentle harmonic epicyclic vertical oscillation
    let half_h_m = max(phys.y, 4.0);
    let epicycle_osc = cos(sim_t * 0.16 + bp.size_rot.y);
    let y_local = bp.base_pos_tier.y * half_h_m * (0.72 + 0.28 * epicycle_osc);

    // Distance from camera (camera sits at (0, alt_m, 0) in local meter space)
    let cam_alt = u.cam_pos_rs.w;
    let rel_cam = vec3<f32>(x_local, y_local - cam_alt, z_local);
    let dist = length(rel_cam);

    // Reject only beyond the outer sub-pixel horizon or if overlapping the camera lens
    if (dist < 0.14 || dist > max_dist) {
        return;
    }

    // Constant physical radius everywhere in view; dissolve invisibly only at the far sub-pixel edge
    let fade_out = 1.0 - smoothstep(fade_out_start, max_dist, dist);
    if (fade_out <= 0.02) {
        return;
    }

    let eff_radius = bp.size_rot.x * fade_out;

    // 6-plane camera frustum culling in local meter space
    let p_world = vec3<f32>(x_local, y_local, z_local);
    let cull_r = eff_radius * 2.1;
    for (var f = 0; f < 6; f++) {
        let pl = u.frustum_planes[f];
        if (dot(pl.xyz, p_world) + pl.w < -cull_r) {
            return;
        }
    }

    // Sample true Cassini ISS radial compositional albedo + authentic dark/light particle diversity!
    // Real Saturn ring particles span pure snowy water ice (~0.9), warm tholin-dusted tan ice (~0.55),
    // and dark silicate/carbonaceous-contaminated dirty ice & rubble (~0.22-0.42), PLUS local
    // sub-kilometer dark/bright radial lanes observed by Cassini ISS!
    let alb_raw = sample_ring_albedo(r_p_rs).rgb;

    // Fine local sub-kilometer radial ringlet banding (~200 m - 1.2 km scale) right across the field!
    let r_m = u.ring_params.z * 1000.0 + z_local;
    let local_lane = 0.5 + 0.5 * sin(r_m * 0.0085 + sin(r_m * 0.0019) * 2.2);
    let lane_contrast = mix(0.62, 1.14, smoothstep(0.18, 0.82, local_lane));

    // Per-particle compositional diversity (bright pure ice vs dusky ochre vs dark carbonaceous/silicate ice)
    // Dark fraction increases in low-purity regions (C ring, Cassini Division, A ring, dark B ringlets)
    let comp_u = fract(bp.shape_tint.x * 0.75487766 + bp.size_rot.y * 0.56984029);
    let purity = phys.z;
    let dark_cutoff = mix(0.46, 0.22, purity);
    let mid_cutoff = mix(0.80, 0.58, purity);

    var comp_mul = vec3<f32>(1.0);
    if (comp_u < dark_cutoff) {
        // Dark dusty silicate/organic-rich ice chunks (charcoal-taupe / smoky dark umber)
        let d = mix(0.24, 0.46, comp_u / max(dark_cutoff, 0.01));
        comp_mul = vec3<f32>(d * 0.98, d * 0.96, d * 0.94);
    } else if (comp_u < mid_cutoff) {
        // Medium warm tholin-tinted tan/ochre-beige ice
        let m = mix(0.54, 0.80, (comp_u - dark_cutoff) / max(mid_cutoff - dark_cutoff, 0.01));
        comp_mul = vec3<f32>(m * 1.04, m * 0.99, m * 0.90);
    } else {
        // Bright frost-coated pure crystalline water-ice snowballs
        let b = mix(0.88, 1.16, (comp_u - mid_cutoff) / max(1.0 - mid_cutoff, 0.01));
        comp_mul = vec3<f32>(b * 1.02, b * 1.01, b * 0.99);
    }

    let jitter = bp.shape_tint.w;
    let micro_tint = vec3<f32>(1.0 + jitter * 0.05, 1.0 + jitter * 0.04, 1.0 - jitter * 0.04);
    let final_albedo = clamp(alb_raw * lane_contrast * comp_mul * micro_tint, vec3<f32>(0.08), vec3<f32>(0.98));

    // Vertical midplane optical self-occlusion factor (0 = deeply embedded in dense core, 1 = exposed edge)
    let y_frac = clamp(abs(y_local) / max(half_h_m, 1.0), 0.0, 1.0);
    let midplane_ao = mix(clamp(1.0 - tau * 0.24, 0.38, 1.0), 1.0, smoothstep(0.15, 0.95, y_frac));

    // Deterministic 3D tumbling spin axis
    let s1 = bp.shape_tint.x * 12.9898;
    let s2 = bp.size_rot.y * 7.13;
    let spin_axis = normalize(vec3<f32>(sin(s1), cos(s2), sin(s1 + s2) + 0.15));
    let spin_angle = bp.size_rot.y + sim_t * bp.size_rot.z;

    var vp: VisibleParticle;
    vp.pos_radius = vec4<f32>(p_world, eff_radius);
    vp.rot_params = vec4<f32>(spin_axis, spin_angle);
    vp.albedo_phys = vec4<f32>(final_albedo, phys.z);
    vp.shape_meta = vec4<f32>(bp.shape_tint.x, bp.shape_tint.y, bp.shape_tint.z, midplane_ao);

    // Compact into the appropriate LOD indirect draw buffer
    if (dist < 62.0) {
        let dst = atomicAdd(&indirect_args[0].instance_count, 1u);
        if (dst < arrayLength(&lod0_out)) {
            lod0_out[dst] = vp;
        }
    } else if (dist < 320.0) {
        let dst = atomicAdd(&indirect_args[1].instance_count, 1u);
        if (dst < arrayLength(&lod1_out)) {
            lod1_out[dst] = vp;
        }
    } else {
        let dst = atomicAdd(&indirect_args[2].instance_count, 1u);
        if (dst < arrayLength(&lod2_out)) {
            lod2_out[dst] = vp;
        }
    }
}
