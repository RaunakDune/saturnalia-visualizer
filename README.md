# saturnalia-visualizer

Real-time GPU simulation of Saturn's rings written in Rust with `wgpu`.

The camera orbits just above the ring plane and can dip into and below the particle layer. Ring radial structure (D, C, B, Cassini Division, A, Encke and Keeler gaps, F ring) and color/albedo profiles follow Cassini ISS/RSS observations. Near-field particles (~480k instanced icy bodies with Keplerian shear and vertical epicycles) transition into a volumetric macro ring slab lit primarily by Saturnshine and secondarily by the Sun. Saturn is ray-traced as an oblate spheroid with ring shadows cast across its cloud bands; major moons are rendered as textured discs in the sky pass, with a dark starfield, faint Milky Way band, and distant Solar System planets as point sources.

## Build & Run

Requires a Rust toolchain and a Vulkan/DX12/Metal capable GPU. Video export requires `ffmpeg` on `PATH`.

```sh
cargo run --release
```

### Controls

- **Left drag**: look around
- **W / A / S / D** or **Arrow keys**: move along the rings (hold **Shift** to move faster)
- **E / Q** or **Mouse wheel**: change altitude relative to the ring plane
- **1 - 5**: presets (B Ring, Cassini Division edge, Inner B Ring, A Ring / Encke Gap, inside ring plane)
- **C**: toggle automatic dipping camera
- **P** or **Space**: pause / resume
- **F12**: save PNG screenshot
- **Esc**: quit

### CLI Options

```sh
# Render a single frame headlessly
cargo run --release -- --screenshot out.png --width 1920 --height 1080 --preset b-ring --altitude 34

# Export an MP4 video of the dipping orbit
cargo run --release -- --render-video out.mp4 --width 1920 --height 1080 --duration 16 --fps 60

# Supply a custom equirectangular Saturn texture
cargo run --release -- --saturn-texture path/to/saturn.png
```

## License

MIT. See [LICENSE](LICENSE).
