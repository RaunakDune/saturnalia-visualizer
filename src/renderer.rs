use std::path::Path;

use glam::{Mat4, Vec3};
use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use wgpu::util::DeviceExt;

use crate::camera::CameraState;
use crate::mesh::{build_particle_lod_meshes, ParticleVertex};
use crate::physics::{
    build_moon_gpu_array, default_sun_direction, kepler_omega, MoonGpu, RING_INNER_RS,
    RING_OUTER_RS, SATURN_POLAR_RATIO, SATURN_RADIUS_M,
};
use crate::ring_profile::{generate_ring_profile, RING_LUT_SIZE};
use crate::textures::{generate_moon_atlas, load_or_generate_saturn_texture};

pub const NUM_TIER0_PARTICLES: usize = 180_000;
pub const NUM_TIER1_PARTICLES: usize = 200_000;
pub const NUM_TIER2_PARTICLES: usize = 180_000;
pub const TOTAL_PARTICLES: usize =
    NUM_TIER0_PARTICLES + NUM_TIER1_PARTICLES + NUM_TIER2_PARTICLES;

pub const MAX_LOD0_VISIBLE: usize = 220_000;
pub const MAX_LOD1_VISIBLE: usize = 240_000;
pub const MAX_LOD2_VISIBLE: usize = 240_000;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniforms {
    cam_pos_rs: [f32; 4],
    cam_fwd_global: [f32; 4],
    cam_right_global: [f32; 4],
    cam_up_global: [f32; 4],
    sun_dir_global: [f32; 4],
    ring_params: [f32; 4],
    local_scroll: [f32; 4],
    cam_fwd_local: [f32; 4],
    cam_right_local: [f32; 4],
    cam_up_local: [f32; 4],
    local_view_proj: [[f32; 4]; 4],
    frustum_planes: [[f32; 4]; 6],
    moons: [MoonGpu; 8],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BaseParticleGpu {
    base_pos_tier: [f32; 4],
    size_rot: [f32; 4],
    shape_tint: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BloomParamsGpu {
    dir_threshold: [f32; 4],
}

fn extract_frustum_planes(vp: Mat4) -> [[f32; 4]; 6] {
    let r0 = vp.row(0);
    let r1 = vp.row(1);
    let r2 = vp.row(2);
    let r3 = vp.row(3);

    let raw = [
        r3 + r0, // Left
        r3 - r0, // Right
        r3 + r1, // Bottom
        r3 - r1, // Top
        r2,      // Near (WGPU 0..1 depth!)
        r3 - r2, // Far
    ];

    let mut out = [[0.0f32; 4]; 6];
    for (i, p) in raw.iter().enumerate() {
        let n = Vec3::new(p.x, p.y, p.z);
        let len = n.length().max(1e-6);
        let norm = *p / len;
        out[i] = norm.to_array();
    }
    out
}

/// Generate 480,000 physically-inspired water-ice ring particles following
/// Saturn's real power-law size distribution n(r) ~ r^-2.8 across 3 nested tiers.
fn generate_base_particles() -> Vec<BaseParticleGpu> {
    let mut rng = StdRng::seed_from_u64(0x5A70_2A11_A001);
    let mut out = Vec::with_capacity(TOTAL_PARTICLES);

    // Helper for power-law sampling in [r_min, r_max] with exponent q ≈ 2.8
    let sample_power_law = |rng: &mut StdRng, r_min: f32, r_max: f32, q: f32| -> f32 {
        let u: f32 = rng.random();
        let a = r_min.powf(1.0 - q);
        let b = r_max.powf(1.0 - q);
        (a + u * (b - a)).powf(1.0 / (1.0 - q))
    };

    // Soft two-component vertical distribution: concentrated in the core midplane,
    // with a gentle diffused tail (~14% of finer particles) feathering above & below
    // so the 3D particle layer itself has soft, natural edges!
    let sample_vert_norm = |rng: &mut StdRng| -> f32 {
        let s = rng.random::<f32>() + rng.random::<f32>() + rng.random::<f32>();
        let core = (s - 1.5) * 0.72;
        if rng.random::<f32>() < 0.14 {
            core * 2.15
        } else {
            core
        }
    };

    // Non-overlapping size-stratified tiers (ALL tiers persist all the way to the
    // camera with ZERO inner fade-in shrinking, and only fade out beyond the distance
    // where their particles are already ~1-3 pixels wide in the volumetric ring haze!).
    let tiers: [(usize, f32, f32, f32, f32); 3] = [
        // (count, half_span_m, r_min_m, r_max_m, power_q)
        (NUM_TIER0_PARTICLES, 135.0, 0.035, 0.26, 2.75),  // Fine pebbles & frost clumps
        (NUM_TIER1_PARTICLES, 520.0, 0.26, 1.15, 2.85),   // Medium snowballs & cobbles
        (NUM_TIER2_PARTICLES, 2400.0, 1.15, 3.90, 2.90),  // Large multi-meter boulders
    ];

    for (tier_idx, &(count, half_span, r_min, r_max, q)) in tiers.iter().enumerate() {
        for _ in 0..count {
            let x = rng.random_range(-half_span..half_span);
            let z = rng.random_range(-half_span..half_span);
            let y_norm = sample_vert_norm(&mut rng);
            let radius = sample_power_law(&mut rng, r_min, r_max, q);

            // Smaller particles tumble slightly faster than massive 5-meter boulders
            let tumble = rng.random_range(-0.55_f32..0.55) / (0.45 + radius.sqrt());
            let phase = rng.random_range(0.0..std::f32::consts::TAU);
            let density_thresh = rng.random::<f32>();

            let shape_seed = rng.random_range(0.0..1000.0);
            // Irregular porous snowball / rubble-pile triaxial aspect ratios
            let aspect_a = rng.random_range(0.68..1.38);
            let aspect_b = rng.random_range(0.58..1.25);
            let color_jitter = rng.random_range(-1.0..1.0);

            out.push(BaseParticleGpu {
                base_pos_tier: [x, y_norm, z, tier_idx as f32],
                size_rot: [radius, phase, tumble, density_thresh],
                shape_tint: [shape_seed, aspect_a, aspect_b, color_jitter],
            });
        }
    }

    out
}

fn create_rgba8_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    data: &[u8],
) -> (wgpu::Texture, wgpu::TextureView) {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        size,
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

struct RenderTargets {
    width: u32,
    height: u32,
    _hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    _bloom_a_tex: wgpu::Texture,
    bloom_a_view: wgpu::TextureView,
    _bloom_b_tex: wgpu::Texture,
    bloom_b_view: wgpu::TextureView,
    bloom_width: u32,
    bloom_height: u32,
}

impl RenderTargets {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let bw = (w / 2).max(1);
        let bh = (h / 2).max(1);

        let mk_hdr = |label: &str, tw: u32, th: u32| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: tw,
                    height: th,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };

        let (hdr_tex, hdr_view) = mk_hdr("hdr_scene", w, h);
        let (bloom_a_tex, bloom_a_view) = mk_hdr("bloom_a", bw, bh);
        let (bloom_b_tex, bloom_b_view) = mk_hdr("bloom_b", bw, bh);

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("particle_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        Self {
            width: w,
            height: h,
            _hdr_tex: hdr_tex,
            hdr_view,
            _depth_tex: depth_tex,
            depth_view,
            _bloom_a_tex: bloom_a_tex,
            bloom_a_view,
            _bloom_b_tex: bloom_b_tex,
            bloom_b_view,
            bloom_width: bw,
            bloom_height: bh,
        }
    }
}

pub struct SaturnRenderer {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub target_format: wgpu::TextureFormat,
    targets: RenderTargets,

    uniform_buf: wgpu::Buffer,
    _saturn_tex: wgpu::Texture,
    _moon_atlas_tex: wgpu::Texture,
    _ring_phys_tex: wgpu::Texture,
    _ring_albedo_tex: wgpu::Texture,
    linear_sampler: wgpu::Sampler,

    // Pipelines
    macro_pipeline: wgpu::RenderPipeline,
    macro_bg: wgpu::BindGroup,

    cull_pipeline: wgpu::ComputePipeline,
    cull_bg: wgpu::BindGroup,

    particle_pipeline: wgpu::RenderPipeline,
    particle_lod_bgs: [wgpu::BindGroup; 3],
    particle_vb: wgpu::Buffer,
    particle_ib: wgpu::Buffer,
    indirect_buf: wgpu::Buffer,
    indirect_reset_buf: wgpu::Buffer,

    // Bloom & Tonemap
    bloom_extract_pipeline: wgpu::RenderPipeline,
    bloom_blur_pipeline: wgpu::RenderPipeline,
    bloom_bgl: wgpu::BindGroupLayout,
    bloom_extract_params: wgpu::Buffer,
    bloom_blur_h_params: wgpu::Buffer,
    bloom_blur_v_params: wgpu::Buffer,
    bloom_extract_bg: wgpu::BindGroup,
    bloom_blur_h_bg: wgpu::BindGroup,
    bloom_blur_v_bg: wgpu::BindGroup,

    tonemap_pipeline: wgpu::RenderPipeline,
    tonemap_bgl: wgpu::BindGroupLayout,
    tonemap_bg: wgpu::BindGroup,
}

impl SaturnRenderer {
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        custom_saturn_texture: Option<&Path>,
    ) -> Self {
        println!("Synthesizing Cassini Saturn atmosphere map, moon atlas, and 4096-texel ring profile...");
        let saturn_img = load_or_generate_saturn_texture(custom_saturn_texture);
        let moon_img = generate_moon_atlas();
        let ring_prof = generate_ring_profile();

        let (saturn_tex, saturn_view) = create_rgba8_texture(
            &device,
            &queue,
            "saturn_tex",
            saturn_img.width,
            saturn_img.height,
            &saturn_img.data,
        );
        let (moon_atlas_tex, moon_atlas_view) = create_rgba8_texture(
            &device,
            &queue,
            "moon_atlas_tex",
            moon_img.width,
            moon_img.height,
            &moon_img.data,
        );
        let (ring_phys_tex, ring_phys_view) = create_rgba8_texture(
            &device,
            &queue,
            "ring_phys_tex",
            RING_LUT_SIZE as u32,
            1,
            &ring_prof.phys_rgba8,
        );
        let (ring_albedo_tex, ring_albedo_view) = create_rgba8_texture(
            &device,
            &queue,
            "ring_albedo_tex",
            RING_LUT_SIZE as u32,
            1,
            &ring_prof.albedo_rgba8,
        );

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_repeat_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let clamp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_clamp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Uniform buffer
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame_uniforms"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Particle LOD meshes + 480,000 base particles
        println!("Seeding {} discrete 3D water-ice ring particles...", TOTAL_PARTICLES);
        let lod_meshes = build_particle_lod_meshes();
        let particle_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particle_vb"),
            contents: bytemuck::cast_slice(&lod_meshes.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let particle_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particle_ib"),
            contents: bytemuck::cast_slice(&lod_meshes.indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let base_particles = generate_base_particles();
        let base_particles_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("base_particles_buf"),
            contents: bytemuck::cast_slice(&base_particles),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let vis_stride = 64u64; // 4 * vec4<f32>
        let lod0_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lod0_instances"),
            size: MAX_LOD0_VISIBLE as u64 * vis_stride,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let lod1_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lod1_instances"),
            size: MAX_LOD1_VISIBLE as u64 * vis_stride,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let lod2_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lod2_instances"),
            size: MAX_LOD2_VISIBLE as u64 * vis_stride,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let reset_args = [
            DrawIndexedIndirectArgs {
                index_count: lod_meshes.lods[0].index_count,
                instance_count: 0,
                first_index: lod_meshes.lods[0].first_index,
                base_vertex: lod_meshes.lods[0].base_vertex,
                first_instance: 0,
            },
            DrawIndexedIndirectArgs {
                index_count: lod_meshes.lods[1].index_count,
                instance_count: 0,
                first_index: lod_meshes.lods[1].first_index,
                base_vertex: lod_meshes.lods[1].base_vertex,
                first_instance: 0,
            },
            DrawIndexedIndirectArgs {
                index_count: lod_meshes.lods[2].index_count,
                instance_count: 0,
                first_index: lod_meshes.lods[2].first_index,
                base_vertex: lod_meshes.lods[2].base_vertex,
                first_instance: 0,
            },
        ];

        let indirect_reset_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("indirect_reset_buf"),
            contents: bytemuck::cast_slice(&reset_args),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let indirect_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("indirect_args_buf"),
            contents: bytemuck::cast_slice(&reset_args),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
        });

        // --------------------------------------------------------------------
        // Pass 1: Macro Universe Pipeline
        // --------------------------------------------------------------------
        let macro_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("macro_scene_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/macro_scene.wgsl").into()),
        });
        let macro_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("macro_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let macro_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("macro_bg"),
            layout: &macro_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&saturn_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&moon_atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&ring_phys_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&ring_albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&clamp_sampler),
                },
            ],
        });
        let macro_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("macro_pl"),
            bind_group_layouts: &[&macro_bgl],
            push_constant_ranges: &[],
        });
        let macro_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("macro_pipeline"),
            layout: Some(&macro_pl),
            vertex: wgpu::VertexState {
                module: &macro_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &macro_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // --------------------------------------------------------------------
        // Compute Pass: Particle Kinematics + Ring LUT Gating + Frustum Culling
        // --------------------------------------------------------------------
        let cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cull_particles_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/cull_particles.wgsl").into()),
        });
        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cull_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cull_bg"),
            layout: &cull_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ring_phys_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&ring_albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&clamp_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: base_particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: lod0_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: lod1_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: lod2_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: indirect_buf.as_entire_binding(),
                },
            ],
        });
        let cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cull_pl"),
            bind_group_layouts: &[&cull_bgl],
            push_constant_ranges: &[],
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cull_pipeline"),
            layout: Some(&cull_pl),
            module: &cull_shader,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // --------------------------------------------------------------------
        // Pass 2: 3D Discrete Ring Particles Pipeline
        // --------------------------------------------------------------------
        let particle_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particles_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/particles.wgsl").into()),
        });
        let particle_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let mk_particle_bg = |label: &str, buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &particle_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buf.as_entire_binding(),
                    },
                ],
            })
        };
        let particle_lod_bgs = [
            mk_particle_bg("particle_lod0_bg", &lod0_buf),
            mk_particle_bg("particle_lod1_bg", &lod1_buf),
            mk_particle_bg("particle_lod2_bg", &lod2_buf),
        ];

        let particle_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particle_pl"),
            bind_group_layouts: &[&particle_bgl],
            push_constant_ranges: &[],
        });
        let particle_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("particle_pipeline"),
            layout: Some(&particle_pl),
            vertex: wgpu::VertexState {
                module: &particle_shader,
                entry_point: Some("vs_main"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<ParticleVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: wgpu::VertexFormat::Float32x3,
                    }],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &particle_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // --------------------------------------------------------------------
        // Pass 3: Bloom & Filmic Tonemap Pipelines
        // --------------------------------------------------------------------
        let targets = RenderTargets::new(&device, width, height);

        let bloom_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bloom_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/bloom.wgsl").into()),
        });
        let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let bloom_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom_pl"),
            bind_group_layouts: &[&bloom_bgl],
            push_constant_ranges: &[],
        });
        let mk_bloom_pipe = |label: &str, entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&bloom_pl),
                vertex: wgpu::VertexState {
                    module: &bloom_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &bloom_shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let bloom_extract_pipeline = mk_bloom_pipe("bloom_extract", "fs_extract");
        let bloom_blur_pipeline = mk_bloom_pipe("bloom_blur", "fs_blur");

        let bloom_extract_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bloom_extract_params"),
            contents: bytemuck::bytes_of(&BloomParamsGpu {
                dir_threshold: [0.0, 0.0, 1.05, 0.35],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bloom_blur_h_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bloom_blur_h_params"),
            contents: bytemuck::bytes_of(&BloomParamsGpu {
                dir_threshold: [1.5 / targets.bloom_width as f32, 0.0, 0.0, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bloom_blur_v_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bloom_blur_v_params"),
            contents: bytemuck::bytes_of(&BloomParamsGpu {
                dir_threshold: [0.0, 1.5 / targets.bloom_height as f32, 0.0, 0.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let tonemap_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tonemap_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/tonemap.wgsl").into()),
        });
        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let tonemap_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tonemap_pl"),
            bind_group_layouts: &[&tonemap_bgl],
            push_constant_ranges: &[],
        });
        let tonemap_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tonemap_pipeline"),
            layout: Some(&tonemap_pl),
            vertex: wgpu::VertexState {
                module: &tonemap_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &tonemap_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let (bloom_extract_bg, bloom_blur_h_bg, bloom_blur_v_bg, tonemap_bg) =
            Self::build_post_bgs(
                &device,
                &targets,
                &linear_sampler,
                &bloom_bgl,
                &tonemap_bgl,
                &bloom_extract_params,
                &bloom_blur_h_params,
                &bloom_blur_v_params,
            );

        Self {
            device,
            queue,
            target_format,
            targets,
            uniform_buf,
            _saturn_tex: saturn_tex,
            _moon_atlas_tex: moon_atlas_tex,
            _ring_phys_tex: ring_phys_tex,
            _ring_albedo_tex: ring_albedo_tex,
            linear_sampler,
            macro_pipeline,
            macro_bg,
            cull_pipeline,
            cull_bg,
            particle_pipeline,
            particle_lod_bgs,
            particle_vb,
            particle_ib,
            indirect_buf,
            indirect_reset_buf,
            bloom_extract_pipeline,
            bloom_blur_pipeline,
            bloom_bgl,
            bloom_extract_params,
            bloom_blur_h_params,
            bloom_blur_v_params,
            bloom_extract_bg,
            bloom_blur_h_bg,
            bloom_blur_v_bg,
            tonemap_pipeline,
            tonemap_bgl,
            tonemap_bg,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_post_bgs(
        device: &wgpu::Device,
        targets: &RenderTargets,
        sampler: &wgpu::Sampler,
        bloom_bgl: &wgpu::BindGroupLayout,
        tonemap_bgl: &wgpu::BindGroupLayout,
        extract_params: &wgpu::Buffer,
        blur_h_params: &wgpu::Buffer,
        blur_v_params: &wgpu::Buffer,
    ) -> (
        wgpu::BindGroup,
        wgpu::BindGroup,
        wgpu::BindGroup,
        wgpu::BindGroup,
    ) {
        let mk_bloom_bg = |label: &str, view: &wgpu::TextureView, params: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: bloom_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params.as_entire_binding(),
                    },
                ],
            })
        };

        let extract_bg = mk_bloom_bg("bloom_extract_bg", &targets.hdr_view, extract_params);
        let blur_h_bg = mk_bloom_bg("bloom_blur_h_bg", &targets.bloom_a_view, blur_h_params);
        let blur_v_bg = mk_bloom_bg("bloom_blur_v_bg", &targets.bloom_b_view, blur_v_params);

        let tonemap_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap_bg"),
            layout: tonemap_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&targets.hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&targets.bloom_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });

        (extract_bg, blur_h_bg, blur_v_bg, tonemap_bg)
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 || (width == self.targets.width && height == self.targets.height)
        {
            return;
        }
        self.targets = RenderTargets::new(&self.device, width, height);
        self.queue.write_buffer(
            &self.bloom_blur_h_params,
            0,
            bytemuck::bytes_of(&BloomParamsGpu {
                dir_threshold: [1.5 / self.targets.bloom_width as f32, 0.0, 0.0, 0.0],
            }),
        );
        self.queue.write_buffer(
            &self.bloom_blur_v_params,
            0,
            bytemuck::bytes_of(&BloomParamsGpu {
                dir_threshold: [0.0, 1.5 / self.targets.bloom_height as f32, 0.0, 0.0],
            }),
        );
        let (ebg, hbg, vbg, tbg) = Self::build_post_bgs(
            &self.device,
            &self.targets,
            &self.linear_sampler,
            &self.bloom_bgl,
            &self.tonemap_bgl,
            &self.bloom_extract_params,
            &self.bloom_blur_h_params,
            &self.bloom_blur_v_params,
        );
        self.bloom_extract_bg = ebg;
        self.bloom_blur_h_bg = hbg;
        self.bloom_blur_v_bg = vbg;
        self.tonemap_bg = tbg;
    }

    pub fn render_to_view(
        &self,
        output_view: &wgpu::TextureView,
        cam: &CameraState,
        sim_time_s: f64,
    ) {
        let aspect = self.targets.width as f32 / self.targets.height as f32;
        let tan_half_fov = (cam.fov_y_rad * 0.5).tan();

        let fwd_local = cam.local_forward();
        let right_local = cam.local_right();
        let up_local = cam.local_up();

        let fwd_global = cam.local_dir_to_global(fwd_local);
        let right_global = cam.local_dir_to_global(right_local);
        let up_global = cam.local_dir_to_global(up_local);

        let cam_pos_rs = cam.global_pos_rs();
        let sun_dir = default_sun_direction();
        let (_, _, local_vp) = cam.local_view_proj(aspect);
        let frustum_planes = extract_frustum_planes(local_vp);
        let omega = kepler_omega(cam.radius_km * 1000.0) as f32;

        let uniforms = FrameUniforms {
            cam_pos_rs: [
                cam_pos_rs.x,
                cam_pos_rs.y,
                cam_pos_rs.z,
                cam.altitude_m as f32,
            ],
            cam_fwd_global: [fwd_global.x, fwd_global.y, fwd_global.z, tan_half_fov],
            cam_right_global: [right_global.x, right_global.y, right_global.z, aspect],
            cam_up_global: [up_global.x, up_global.y, up_global.z, sim_time_s as f32],
            sun_dir_global: [sun_dir.x, sun_dir.y, sun_dir.z, RING_INNER_RS],
            ring_params: [
                RING_OUTER_RS,
                SATURN_POLAR_RATIO,
                cam.radius_km as f32,
                SATURN_RADIUS_M as f32,
            ],
            local_scroll: [
                cam.local_scroll_x_m as f32,
                cam.local_scroll_z_m as f32,
                cam.azimuth_rad as f32,
                omega,
            ],
            cam_fwd_local: [fwd_local.x, fwd_local.y, fwd_local.z, 0.0],
            cam_right_local: [right_local.x, right_local.y, right_local.z, 0.0],
            cam_up_local: [up_local.x, up_local.y, up_local.z, 0.0],
            local_view_proj: local_vp.to_cols_array_2d(),
            frustum_planes,
            moons: build_moon_gpu_array(sim_time_s, 1.0),
        };
        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("saturnalia_frame"),
            });

        // 0. Reset indirect draw instance counts to 0
        encoder.copy_buffer_to_buffer(
            &self.indirect_reset_buf,
            0,
            &self.indirect_buf,
            0,
            (3 * std::mem::size_of::<DrawIndexedIndirectArgs>()) as u64,
        );

        // 1. GPU Compute: Keplerian shear, epicycles, Ring-LUT gating, frustum culling, LOD bucketing
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cull_particles_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.cull_pipeline);
            cpass.set_bind_group(0, &self.cull_bg, &[]);
            let wg = (TOTAL_PARTICLES as u32 + 255) / 256;
            cpass.dispatch_workgroups(wg, 1, 1);
        }

        // 2. Pass 1: Ray-Traced Macro Universe (Sky + Milky Way + Solar System + Moons + Saturn + Macro Ring)
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("macro_scene_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.macro_pipeline);
            rpass.set_bind_group(0, &self.macro_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        // 3. Pass 2: 3D Discrete Tumbling Water-Ice Ring Particles (3 GPU-culled LODs)
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("particles_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.particle_pipeline);
            rpass.set_vertex_buffer(0, self.particle_vb.slice(..));
            rpass.set_index_buffer(self.particle_ib.slice(..), wgpu::IndexFormat::Uint32);
            let stride = std::mem::size_of::<DrawIndexedIndirectArgs>() as u64;
            for lod in 0..3 {
                rpass.set_bind_group(0, &self.particle_lod_bgs[lod], &[]);
                rpass.draw_indexed_indirect(&self.indirect_buf, lod as u64 * stride);
            }
        }

        // 4. Pass 3A: HDR Bloom Extract -> Blur H -> Blur V (2 iterations for silky optical glow)
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom_extract"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.bloom_a_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.bloom_extract_pipeline);
            rpass.set_bind_group(0, &self.bloom_extract_bg, &[]);
            rpass.draw(0..3, 0..1);
        }
        for _ in 0..2 {
            {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom_blur_h"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.bloom_b_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rpass.set_pipeline(&self.bloom_blur_pipeline);
                rpass.set_bind_group(0, &self.bloom_blur_h_bg, &[]);
                rpass.draw(0..3, 0..1);
            }
            {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("bloom_blur_v"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.bloom_a_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rpass.set_pipeline(&self.bloom_blur_pipeline);
                rpass.set_bind_group(0, &self.bloom_blur_v_bg, &[]);
                rpass.draw(0..3, 0..1);
            }
        }

        // 5. Pass 3B: ACES Filmic Tonemap + Dithered sRGB Output
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tonemap_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: output_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.tonemap_pipeline);
            rpass.set_bind_group(0, &self.tonemap_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Render a single frame to an offscreen RGBA8 texture and read back pixels to CPU.
    pub fn render_offscreen_rgba8(&self, cam: &CameraState, sim_time_s: f64) -> Vec<u8> {
        let w = self.targets.width;
        let h = self.targets.height;

        let out_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_out"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        self.render_to_view(&out_view, cam, sim_time_s);

        let unpadded_bpr = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;

        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_buf"),
            size: (padded_bpr * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback_copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();

        let data = slice.get_mapped_range();
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            let src_start = y * padded_bpr as usize;
            let dst_start = y * unpadded_bpr as usize;
            pixels[dst_start..dst_start + unpadded_bpr as usize]
                .copy_from_slice(&data[src_start..src_start + unpadded_bpr as usize]);
        }
        drop(data);
        readback.unmap();
        pixels
    }
}
