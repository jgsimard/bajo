# bajo

Pure-Mojo geometry and rendering engine with CPU/GPU BVHs, path tracing,
sorting, and mesh, image, and PBRT scene loading. Work in progress.

## Setup

Requires Linux x86-64, glibc 2.38+, and [Pixi](https://pixi.sh/).
GPU tests and rendering require a supported accelerator.

```bash
pixi install
pixi run download_assets  # meshes for asset-dependent examples and benchmarks
```

Pixi installs Mojo, MAX, Python, and raylib. Dependencies are defined in
[pixi.toml](pixi.toml) and pinned in [pixi.lock](pixi.lock).

## Viewer

```bash
pixi run viewer
pixi run viewer --scene cornell --mode trace --integrator mis
pixi run viewer --pbrt examples/scenes/pbrt_showcase.pbrt
pixi run viewer_gpu --scene cornell --mode trace --backend gpu
pixi run viewer --help
```

The viewer supports raster previews and progressive CPU/GPU tracing.
Raster materials use approximate colors and lighting.
Trace integrators: `path`, `nee`, `mis`, `normals`, and `ao`.
Use `--color-mode spectral` for spectral transport and `--sampler zsobol`
for Z-Sobol sampling.

| Control | Action |
| --- | --- |
| `W/S`, `A/D`, `Q/E` | Move forward/back, sideways, down/up |
| Left mouse drag; Shift | Look around; move faster |
| `R`; `F`; `Esc` | Reset camera; fullscreen; close |
| `Tab`; `G` | Switch raster/trace; CPU/GPU backend |
| `1`–`5`; `P` | Select PATH/NEE/MIS/NORMALS/AO; cycle sampler |
| `C` | Next built-in scene |
| `O` / **Open scene**; drop a PBRT file | Load a scene |
| `Ctrl+S` / **Save** | Save the accumulated linear render as EXR |
| `B`; `[` / `]` | Cycle bounds display; adjust BVH depth |
| `+` / `-`; `,` / `.` | Adjust sample budget; path depth |
| `J` / `K` | Adjust samples per batch |

`--samples-per-batch N` sets batch size (default: 1; `-1`: all remaining samples).
Changing batch size keeps accumulated samples. Camera and render-setting changes
restart accumulation. Bounds display CPU BVHs, including during GPU tracing.

**Denoise** toggles firefly removal and diffuse à-trous filtering while keeping
accumulated samples and unblurred glossy detail. See the
[postprocess API and limitations](bajo/postprocess/README.md).

`viewer_gpu` defaults to `sm_120`. Override the target with:

```bash
BAJO_GPU_ARCH=sm_89 pixi run viewer_gpu --mode trace --backend gpu
```

The viewer needs a working display/OpenGL context. Inspect a scene without a window:

```bash
pixi run viewer_scene --scene cornell --prepare-cpu
```

`Ctrl+S` saves the completed linear accumulation before display encoding and
denoising. It uses the PBRT film's output stem with an `.exr` extension, or
`bajo.exr` for a procedural scene. Set `--output image.exr` to choose a path and
also save when closing the viewer. `--screenshot` continues to capture the display.

```bash
pixi run viewer --scene cornell --mode trace --output cornell.exr
pixi run example_pbrt examples/scenes/pbrt_instancing.pbrt instancing.exr 640 16
pixi run example_pbrt examples/scenes/pbrt_lights.pbrt lights.exr 640 32
```

The PBRT CLI uses the declared film filename unless an explicit output argument
overrides it. EXR stores uncompressed Float32 linear RGB with sRGB chromaticities,
preserving HDR and negative channels; `.ppm` output is display encoded.

PBRT point, spot and distant lights work in CPU/GPU NEE and MIS transport,
including spectral sources. Spotlights retain their cone falloff and transforms;
point and spot shadows stop before the source. Programmatic scenes can append
`DeltaLight.point`, `.spot` or `.distant` to `SceneBuilder.delta_lights`.
Multiple PBRT infinite lights retain their individual images, transforms and
spectra. CPU/GPU RGB and spectral paths sum their radiance and use the combined
sampling density for MIS. `SceneBuilder.add_environment` appends a light;
`set_environment` replaces the environment collection.

## Tests

```bash
pixi run test_host                 # CPU tests
pixi run test_gpu                  # GPU tests
pixi run test                      # all tests; requires an accelerator
pixi run test --cold               # cold compile, then run all tests
pixi run test core                 # one subsystem
pixi run test core/test_aabb.mojo   # one module
pixi run test_host_build           # compile host tests only
BAJO_GPU_ARCH=sm_120 pixi run test_build --cold  # cold compile all tests only
```

Viewer and test executables are cached. `pixi run clean` clears the caches.
Build-only commands report compilation times. Add `--cold` to any test command
to bypass executable reuse and compile with a fresh temporary Mojo cache.
Cold builds cache the new executables for subsequent runs.
Use `BAJO_TEST_JOBS` and `BAJO_TEST_THREADS` to limit compiler parallelism.
`BAJO_GPU_ARCH` selects the GPU target.

Add new test modules to their subsystem's `run_tests.mojo`.
The runner checks registration, compiles selected modules concurrently,
and executes test binaries sequentially.

## Examples

```bash
pixi run example_rtiaw
pixi run example_cornell
pixi run example_mis_showcase
pixi run example_pbrt
pixi run example_lbvh  # downloaded assets; CPU/GPU outputs
```

Most examples write PPM images in the repository root. Sources are in
[examples/](examples/).

## Benchmarks

[CPU BVH benchmark results: Bajo vs Embree and TinyBVH](bench/bvh_cpu/bvh_cpu.md).

```bash
pixi run bench_smoke       # CPU BVH and MIS; no assets or GPU needed
pixi run bench_rt_cpu
pixi run bench_rt_gpu
pixi run bench_rt_cpu_gpu
pixi run bench_bvh_cpu_dragon
pixi run bench_bvh_cpu_compare  # Bajo vs Embree 4 and TinyBVH
pixi run bench_bvh_cpu_report   # comparison plus CSV and Markdown report
pixi run bench_bvh_gpu_sweep
pixi run bench_sort_mojo
```

Custom CPU render and parser runs:

```bash
pixi run mojo -I . bench/rt/bench_cpu_rt.mojo mixed 640 360 4 5
pixi run mojo -I . bench/parser/bench_loaders.mojo png path/to/image.png
```

Parser benchmarks support `obj`, `ply`, `png`, `exr`, and `pbrt`.
Results under `bench/results/` are ignored by Git.

The CPU BVH comparison runs grid, Dragon camera/shuffled-ray, and instance
benchmarks with one CPU and all available CPUs. It requires C++20 compilers
(`g++` and `clang++`), Embree 4 headers and `libembree4`, and a TinyBVH checkout:

```bash
git clone https://github.com/jbikker/tinybvh.git external/tinybvh
pixi run bench_bvh_cpu_compare
```

Set `TINYBVH_DIR` to use another checkout. `bench_bvh_cpu_embree` and
`bench_bvh_cpu_tinybvh` run the competitors separately. The report task uses
Polars from the plotting environment and writes `bench/bvh_cpu/latest.md`,
`latest.csv`, and `latest.txt`. `BVH_BENCH_SINGLE_CPU` and `BVH_BENCH_CPU_LIST`
override CPU affinity.

## Code layout

| Directory | Contents |
| --- | --- |
| [bajo/core](bajo/core/) | Math, geometry, cameras, color, sampling, SIMD utilities |
| [bajo/parser](bajo/parser/) | Mesh, image, and scene loaders |
| [bajo/bvh](bajo/bvh/) | CPU/GPU BVH construction, traversal, spatial queries |
| [bajo/rt](bajo/rt/) | CPU/GPU rendering and shading |
| [bajo/postprocess](bajo/postprocess/) | Denoising |
| [bajo/sort](bajo/sort/) | CPU/GPU sorting |
| [test](test/) | Tests by subsystem |
| [bench](bench/) | Performance benchmarks |

## Development

- Prefer equivalent SIMD operations over per-lane loops. Use wide loads/stores
  and masked gathers/scatters; preserve required update order.
- Specialize layout and algorithm choices. Normalize unused parameters and
  keep labels out of heavy kernels.
- Share host scheduling, test setup, reference calculations, and assertions.
  Keep compile-time loops around calls that require static arguments.
- Measure compilation and rendering before keeping performance changes.

[Roadmap](roadmap.md) · [PBRT/Bistro and spectral support](BISTRO_SUPPORT.md) ·
[References](sources.md)
