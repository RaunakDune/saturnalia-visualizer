// ============================================================================
// Saturnalia — Pass 3A: Restrained Separable HDR Bloom (Extract + Blur)
// ============================================================================

struct BloomParams {
    dir_threshold: vec4<f32>, // xy = texel blur step direction, z = threshold, w = knee
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var<uniform> params: BloomParams;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    var out: VsOut;
    let p = positions[vi];
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_extract(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSampleLevel(src_tex, linear_sampler, in.uv, 0.0).rgb;
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let thresh = params.dir_threshold.z;
    let knee = params.dir_threshold.w;
    let soft = clamp(luma - thresh + knee, 0.0, 2.0 * knee);
    let contrib = max(luma - thresh, (soft * soft) / max(4.0 * knee, 1e-4));
    let factor = contrib / max(luma, 1e-4);
    // Clamp fireflies slightly so extreme sun core produces a tasteful optical bloom
    let extracted = min(c * factor, vec3<f32>(8.0));
    return vec4<f32>(extracted, 1.0);
}

@fragment
fn fs_blur(in: VsOut) -> @location(0) vec4<f32> {
    let step_uv = params.dir_threshold.xy;
    // 9-tap separable Gaussian blur
    var sum = textureSampleLevel(src_tex, linear_sampler, in.uv, 0.0).rgb * 0.227027;
    sum += textureSampleLevel(src_tex, linear_sampler, in.uv + step_uv * 1.384615, 0.0).rgb * 0.316216;
    sum += textureSampleLevel(src_tex, linear_sampler, in.uv - step_uv * 1.384615, 0.0).rgb * 0.316216;
    sum += textureSampleLevel(src_tex, linear_sampler, in.uv + step_uv * 3.230769, 0.0).rgb * 0.070270;
    sum += textureSampleLevel(src_tex, linear_sampler, in.uv - step_uv * 3.230769, 0.0).rgb * 0.070270;
    return vec4<f32>(sum, 1.0);
}
