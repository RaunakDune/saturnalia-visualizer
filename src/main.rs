mod camera;
mod mesh;
mod physics;
mod ring_profile;
mod renderer;
mod textures;

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use clap::Parser;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};

use camera::{CameraPreset, CameraState};
use physics::SATURN_RADIUS_KM;
use renderer::SaturnRenderer;

#[derive(Parser, Debug)]
#[command(
    name = "saturnalia",
    about = "Real-time GPU simulation of Saturn's rings (Rust + wgpu)"
)]
struct Cli {
    /// Window / render width in pixels
    #[arg(long, default_value_t = 1600)]
    width: u32,

    /// Window / render height in pixels
    #[arg(long, default_value_t = 900)]
    height: u32,

    /// Starting camera preset: b-ring, cassini, inner, encke, inside
    #[arg(long, default_value = "b-ring")]
    preset: String,

    /// Optional custom Saturn equirectangular texture (PNG/JPG)
    #[arg(long)]
    saturn_texture: Option<PathBuf>,

    /// Render a single headless screenshot to the given PNG path and exit
    #[arg(long)]
    screenshot: Option<PathBuf>,

    /// Render a headless cinematic dipping MP4 video via ffmpeg and exit
    #[arg(long)]
    render_video: Option<PathBuf>,

    /// Video duration in seconds (used with --render-video)
    #[arg(long, default_value_t = 16.0)]
    duration: f64,

    /// Video frame rate (used with --render-video)
    #[arg(long, default_value_t = 60)]
    fps: u32,

    /// Override altitude above ring midplane in meters (disables auto-dip for screenshots)
    #[arg(long, allow_hyphen_values = true)]
    altitude: Option<f64>,

    /// Override camera yaw in degrees (0 = toward Saturn)
    #[arg(long, allow_hyphen_values = true)]
    yaw: Option<f32>,

    /// Override camera pitch in degrees
    #[arg(long, allow_hyphen_values = true)]
    pitch: Option<f32>,

    /// Override camera orbital radius in km
    #[arg(long)]
    radius_km: Option<f64>,

    /// Simulation timestamp in seconds (for headless screenshots)
    #[arg(long, default_value_t = 0.0)]
    time: f64,
}

fn ring_zone_name(r_km: f64) -> &'static str {
    if r_km < 74_658.0 {
        "D Ring"
    } else if r_km < 92_000.0 {
        "C Ring"
    } else if r_km < 117_580.0 {
        "B Ring"
    } else if r_km < 122_170.0 {
        "Cassini Division"
    } else if r_km < 136_775.0 {
        if (r_km - 133_589.0).abs() < 220.0 {
            "A Ring (Encke Gap)"
        } else if (r_km - 136_505.0).abs() < 60.0 {
            "A Ring (Keeler Gap)"
        } else {
            "A Ring"
        }
    } else if r_km < 139_500.0 {
        "Roche Division"
    } else {
        "F Ring"
    }
}

fn request_headless_device() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("Failed to find a suitable GPU adapter");
    println!("GPU Adapter: {:?}", adapter.get_info().name);
    pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("saturnalia_headless_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .expect("Failed to create GPU device")
}

fn run_headless_screenshot(cli: &Cli, out_path: &PathBuf) {
    let (device, queue) = request_headless_device();
    let renderer = SaturnRenderer::new(
        device,
        queue,
        wgpu::TextureFormat::Rgba8Unorm,
        cli.width,
        cli.height,
        cli.saturn_texture.as_deref(),
    );

    let preset = CameraPreset::from_name(&cli.preset).unwrap_or(CameraPreset::BRingSkimDip);
    let mut cam = CameraState::new(preset);
    if cli.time > 0.0 && cli.altitude.is_none() {
        let steps = (cli.time * 60.0).round() as usize;
        let dt = cli.time / steps.max(1) as f64;
        for _ in 0..steps {
            cam.update(dt);
        }
    }
    if let Some(alt) = cli.altitude {
        cam.auto_dip = false;
        cam.altitude_m = alt;
    }
    if let Some(r_km) = cli.radius_km {
        cam.radius_km = r_km;
    }
    if let Some(yaw_deg) = cli.yaw {
        cam.yaw_rad = yaw_deg.to_radians();
    }
    if let Some(pitch_deg) = cli.pitch {
        cam.pitch_rad = pitch_deg.to_radians();
    }

    let t0 = Instant::now();
    let pixels = renderer.render_offscreen_rgba8(&cam, cli.time);
    let elapsed = t0.elapsed();

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    image::save_buffer(
        out_path,
        &pixels,
        cli.width,
        cli.height,
        image::ColorType::Rgba8,
    )
    .expect("Failed to save PNG screenshot");

    println!(
        "Saved screenshot {} ({}x{}, alt={:.1}m, r={:.0}km [{}], render={:.1}ms)",
        out_path.display(),
        cli.width,
        cli.height,
        cam.altitude_m,
        cam.radius_km,
        ring_zone_name(cam.radius_km),
        elapsed.as_secs_f64() * 1000.0
    );
}

fn run_headless_video(cli: &Cli, out_path: &PathBuf) {
    let (device, queue) = request_headless_device();
    let renderer = SaturnRenderer::new(
        device,
        queue,
        wgpu::TextureFormat::Rgba8Unorm,
        cli.width,
        cli.height,
        cli.saturn_texture.as_deref(),
    );

    let preset = CameraPreset::from_name(&cli.preset).unwrap_or(CameraPreset::BRingSkimDip);
    let mut cam = CameraState::new(preset);
    cam.auto_dip = true;

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }

    let total_frames = (cli.duration * cli.fps as f64).round() as u32;
    let dt = 1.0 / cli.fps as f64;
    let size_arg = format!("{}x{}", cli.width, cli.height);
    let fps_arg = cli.fps.to_string();

    println!(
        "Rendering {} frames ({:.1}s @ {} fps, {}) -> {}",
        total_frames,
        cli.duration,
        cli.fps,
        size_arg,
        out_path.display()
    );

    let mut ffmpeg = Command::new("ffmpeg")
        .args([
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &size_arg,
            "-r",
            &fps_arg,
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ])
        .arg(out_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("Failed to launch ffmpeg — ensure ffmpeg is on PATH");

    let mut stdin = ffmpeg.stdin.take().expect("Failed to open ffmpeg stdin");
    let t_start = Instant::now();

    for frame in 0..total_frames {
        let sim_t = frame as f64 * dt;
        let pixels = renderer.render_offscreen_rgba8(&cam, sim_t);
        stdin
            .write_all(&pixels)
            .expect("Failed writing frame to ffmpeg");
        cam.update(dt);

        if (frame + 1) % 60 == 0 || frame + 1 == total_frames {
            println!(
                "  Frame {}/{} (t={:.1}s, alt={:+.1}m, elapsed={:.1}s)",
                frame + 1,
                total_frames,
                sim_t,
                cam.altitude_m,
                t_start.elapsed().as_secs_f64()
            );
        }
    }

    drop(stdin);
    let status = ffmpeg.wait().expect("Failed waiting on ffmpeg");
    assert!(status.success(), "ffmpeg exited with status {}", status);
    println!("Video export complete: {}", out_path.display());
}

struct InteractiveApp {
    cli: Cli,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    renderer: Option<SaturnRenderer>,
    cam: CameraState,
    sim_time_s: f64,
    last_frame: Instant,
    fps_accum_time: f64,
    fps_frames: u32,
    current_fps: f32,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
    screenshot_counter: u32,
}

impl InteractiveApp {
    fn new(cli: Cli) -> Self {
        let preset = CameraPreset::from_name(&cli.preset).unwrap_or(CameraPreset::BRingSkimDip);
        let mut cam = CameraState::new(preset);
        if let Some(alt) = cli.altitude {
            cam.auto_dip = false;
            cam.altitude_m = alt;
        }
        if let Some(r_km) = cli.radius_km {
            cam.radius_km = r_km;
        }
        if let Some(yaw_deg) = cli.yaw {
            cam.yaw_rad = yaw_deg.to_radians();
        }
        if let Some(pitch_deg) = cli.pitch {
            cam.pitch_rad = pitch_deg.to_radians();
        }
        Self {
            cli,
            window: None,
            surface: None,
            surface_config: None,
            renderer: None,
            cam,
            sim_time_s: 0.0,
            last_frame: Instant::now(),
            fps_accum_time: 0.0,
            fps_frames: 0,
            current_fps: 0.0,
            dragging: false,
            last_cursor: None,
            screenshot_counter: 0,
        }
    }

    fn update_window_title(&self) {
        if let Some(win) = &self.window {
            let mode = if self.cam.paused {
                "PAUSED"
            } else if self.cam.auto_dip {
                "AUTO-DIP"
            } else {
                "FREE-FLIGHT"
            };
            let title = format!(
                "Saturnalia | {} | r={:.0} km ({:.2} R_S) | alt={:+.1} m | {} | {:.0} FPS",
                ring_zone_name(self.cam.radius_km),
                self.cam.radius_km,
                self.cam.radius_km / SATURN_RADIUS_KM,
                self.cam.altitude_m,
                mode,
                self.current_fps
            );
            win.set_title(&title);
        }
    }
}

impl ApplicationHandler for InteractiveApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let attrs = WindowAttributes::default()
            .with_title("Saturnalia — Saturn's Rings GPU Simulation")
            .with_inner_size(PhysicalSize::new(self.cli.width, self.cli.height));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create window"),
        );

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let surface = instance
            .create_surface(window.clone())
            .expect("Failed to create wgpu surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("Failed to find GPU adapter");

        println!("GPU Adapter: {:?}", adapter.get_info().name);
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("saturnalia_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("Failed to create GPU device");

        let caps = surface.get_capabilities(&adapter);
        // Prefer non-sRGB swapchain format since tonemap.wgsl outputs gamma-encoded sRGB directly
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let renderer = SaturnRenderer::new(
            device,
            queue,
            format,
            config.width,
            config.height,
            self.cli.saturn_texture.as_deref(),
        );

        println!("\n=== Saturnalia Controls ===");
        println!("  Mouse Drag      : Look around (switches to Free Flight)");
        println!("  W / A / S / D   : Fly across Saturn's rings (hold Shift for fast warp)");
        println!("  E / Q or Scroll : Rise above / Dip into and below the ring plane");
        println!("  1 - 5           : Camera presets (B Ring, Cassini Edge, Inner B, Encke Gap, Inside)");
        println!("  C               : Toggle automatic cinematic dip-in-and-out mode");
        println!("  P / Space       : Pause / Resume orbital motion");
        println!("  F12             : Save PNG screenshot");
        println!("  Esc             : Exit\n");

        self.window = Some(window);
        self.surface = Some(surface);
        self.surface_config = Some(config);
        self.renderer = Some(renderer);
        self.last_frame = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    if let (Some(surface), Some(cfg), Some(renderer)) =
                        (&self.surface, &mut self.surface_config, &mut self.renderer)
                    {
                        cfg.width = new_size.width;
                        cfg.height = new_size.height;
                        surface.configure(&renderer.device, cfg);
                        renderer.resize(cfg.width, cfg.height);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if button == MouseButton::Left {
                    self.dragging = state == ElementState::Pressed;
                    if !self.dragging {
                        self.last_cursor = None;
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.dragging {
                    if let Some((lx, ly)) = self.last_cursor {
                        let dx = (position.x - lx) as f32;
                        let dy = (position.y - ly) as f32;
                        self.cam.apply_mouse_look(dx, dy);
                    }
                    self.last_cursor = Some((position.x, position.y));
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y / 30.0) as f32,
                };
                self.cam.apply_scroll_altitude(lines);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::Escape if pressed => event_loop.exit(),
                        KeyCode::KeyW | KeyCode::ArrowUp => {
                            self.cam.move_forward = pressed;
                            if pressed {
                                self.cam.auto_dip = false;
                            }
                        }
                        KeyCode::KeyS | KeyCode::ArrowDown => {
                            self.cam.move_backward = pressed;
                            if pressed {
                                self.cam.auto_dip = false;
                            }
                        }
                        KeyCode::KeyA | KeyCode::ArrowLeft => {
                            self.cam.move_left = pressed;
                            if pressed {
                                self.cam.auto_dip = false;
                            }
                        }
                        KeyCode::KeyD | KeyCode::ArrowRight => {
                            self.cam.move_right = pressed;
                            if pressed {
                                self.cam.auto_dip = false;
                            }
                        }
                        KeyCode::KeyE => {
                            self.cam.move_up = pressed;
                            if pressed {
                                self.cam.auto_dip = false;
                            }
                        }
                        KeyCode::KeyQ => {
                            self.cam.move_down = pressed;
                            if pressed {
                                self.cam.auto_dip = false;
                            }
                        }
                        KeyCode::ShiftLeft | KeyCode::ShiftRight => {
                            self.cam.boost = pressed;
                        }
                        KeyCode::KeyC if pressed => {
                            self.cam.auto_dip = !self.cam.auto_dip;
                        }
                        KeyCode::KeyP | KeyCode::Space if pressed => {
                            self.cam.paused = !self.cam.paused;
                        }
                        KeyCode::Digit1 if pressed => {
                            self.cam.apply_preset(CameraPreset::BRingSkimDip);
                        }
                        KeyCode::Digit2 if pressed => {
                            self.cam.apply_preset(CameraPreset::CassiniEdge);
                        }
                        KeyCode::Digit3 if pressed => {
                            self.cam.apply_preset(CameraPreset::InnerBRingGiantSaturn);
                        }
                        KeyCode::Digit4 if pressed => {
                            self.cam.apply_preset(CameraPreset::ARingEnckeGap);
                        }
                        KeyCode::Digit5 if pressed => {
                            self.cam.apply_preset(CameraPreset::InsideRingPlane);
                        }
                        KeyCode::F12 if pressed => {
                            if let (Some(renderer), Some(cfg)) =
                                (&self.renderer, &self.surface_config)
                            {
                                self.screenshot_counter += 1;
                                let path = format!(
                                    "saturnalia_shot_{:03}.png",
                                    self.screenshot_counter
                                );
                                let pixels =
                                    renderer.render_offscreen_rgba8(&self.cam, self.sim_time_s);
                                if let Err(e) = image::save_buffer(
                                    &path,
                                    &pixels,
                                    cfg.width,
                                    cfg.height,
                                    image::ColorType::Rgba8,
                                ) {
                                    eprintln!("Screenshot failed: {}", e);
                                } else {
                                    println!("Saved {}", path);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f64().min(0.1);
                self.last_frame = now;

                if !self.cam.paused {
                    self.sim_time_s += dt;
                    self.cam.update(dt);
                }

                self.fps_accum_time += dt;
                self.fps_frames += 1;
                if self.fps_accum_time >= 0.4 {
                    self.current_fps = (self.fps_frames as f64 / self.fps_accum_time) as f32;
                    self.fps_accum_time = 0.0;
                    self.fps_frames = 0;
                    self.update_window_title();
                }

                if let (Some(surface), Some(cfg), Some(renderer)) =
                    (&self.surface, &self.surface_config, &self.renderer)
                {
                    match surface.get_current_texture() {
                        Ok(frame) => {
                            let view = frame
                                .texture
                                .create_view(&wgpu::TextureViewDescriptor::default());
                            renderer.render_to_view(&view, &self.cam, self.sim_time_s);
                            frame.present();
                        }
                        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                            surface.configure(&renderer.device, cfg);
                        }
                        Err(e) => {
                            eprintln!("Surface error: {:?}", e);
                        }
                    }
                }

                if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(win) = &self.window {
            win.request_redraw();
        }
    }
}

fn main() {
    let cli = Cli::parse();

    if let Some(path) = cli.screenshot.clone() {
        run_headless_screenshot(&cli, &path);
        return;
    }

    if let Some(path) = cli.render_video.clone() {
        run_headless_video(&cli, &path);
        return;
    }

    let event_loop = EventLoop::new().expect("Failed to create event loop");
    let mut app = InteractiveApp::new(cli);
    event_loop.run_app(&mut app).expect("Event loop failed");
}
