// ============================================================================
// Saturnalia — Pass 3B: AgX / ACES Filmic Tone Mapping + Dithered sRGB Output
// ============================================================================

@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var bloom_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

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

// ACES Narkowicz fitted filmic curve — preserves warm golden Saturn hues & clean deep blacks
fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Interleaved gradient noise for invisible 8-bit dark-sky anti-banding dithering
fn ign(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let hdr = textureSampleLevel(hdr_tex, linear_sampler, in.uv, 0.0).rgb;
    let bloom = textureSampleLevel(bloom_tex, linear_sampler, in.uv, 0.0).rgb;

    // Combine HDR scene with restrained optical bloom
    let combined = (hdr + bloom * 0.16) * 0.98;

    // Filmic tone mapping
    var mapped = aces_tonemap(max(combined, vec3<f32>(0.0)));

    // Subtle photographic vignette (very gentle — preserves crisp deep space corners)
    let centered = in.uv * 2.0 - 1.0;
    let vig = 1.0 - dot(centered, centered) * 0.06;
    mapped *= vig;

    // Linear to sRGB
    let srgb = pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));

    // Subtle 1-LSB dithering prevents banding across dark Milky Way & Saturn's twilight
    let dither = (ign(in.pos.xy) - 0.5) / 255.0;
    return vec4<f32>(clamp(srgb + dither, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
