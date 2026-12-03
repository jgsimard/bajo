"""PBRT-v4 text scene loading for Bajo.

The full-scene loader rejects unsupported implementations and parameters with
`PbrtErrorKind.unsupported_feature`. Errors carry path, line, directive and,
for unsupported parameters, the declaration. Invalid input and asset failures
use `invalid_input`. All public entrypoints declare `raises PbrtError`.
Error factories require `PbrtSource`; every error is created with its complete
source location and propagates without later context mutation.

Supported inputs include perspective/thin-lens cameras, RGB film response,
static affine transforms, scopes, diffuse/conductor/dielectric/coated/mix
materials, diffuse area, point, spot, distant and multiple environment lights,
spheres and triangle/PLY
meshes with vertex attributes. Constant/image/restricted-scale textures and
homogeneous absorption media are supported. Opt-in spectral rendering retains
authored spectra and dispersion; RGB remains the rendering default.

`ObjectBegin` / `ObjectEnd` define reusable groups, placed by `ObjectInstance`.
Mesh instances share geometry and preserve definition-time materials, vertex
attributes, opacity, emission and medium interfaces. Definitions inherit the
current transform; placements compose their transform with each shape's saved
transform. Forward references and definitions in included files are supported.
Nested object definitions and instances inside definitions are invalid PBRT.
Sphere placements require a uniform scale without shear, as ordinary spheres do.

`CoordinateSystem` saves the current transform globally, and `CoordSysTransform`
restores it. The predefined `world` system is identity at `WorldBegin`; `camera`
is camera-to-world at the last `Camera` declaration. Both readers support named
systems before `WorldBegin`. Unknown names raise `invalid_input`.

Film output filenames are retained as `SceneDescription.output_filename`;
loading a scene does not write the declared output. CIE 1931, Canon EOS 5D Mark IV,
and Canon EOS 100D sensors are supported, with measured response integration in
spectral mode and RGB approximations in RGB mode.
Loop subdivision, anisotropic roughness and other unused settings fail
explicitly. `volpath` declarations are accepted for the
supported surface/absorption subset; scattering media are rejected.
The camera-only reader intentionally ignores unrelated rendering declarations
and stops at WorldBegin without loading scene assets.
"""

from bajo.parser.asset_loader import (
    MemoryAssetLoader,
    PathAssetLoader,
    AssetLoader,
)
from .errors import PbrtError, PbrtErrorKind, PbrtSource
from .parser import _parse_pbrt, _parse_pbrt_camera, _read_pbrt_text
from bajo.core.camera import Camera
from bajo.rt.scene_description import SceneDescription


def read_pbrt(path: String) raises PbrtError -> SceneDescription:
    var loader = PathAssetLoader()
    return _parse_pbrt(_read_pbrt_text(path, loader), path, loader)


def read_pbrt_camera(path: String) raises PbrtError -> Camera:
    """Read the camera without parsing geometry, materials, or image assets."""
    var loader = PathAssetLoader()
    return _parse_pbrt_camera(_read_pbrt_text(path, loader), path, loader)


def read_pbrt_camera[
    Loader: AssetLoader
](path: String, loader: Loader) raises PbrtError -> Camera:
    return _parse_pbrt_camera(_read_pbrt_text(path, loader), path, loader)


def read_pbrt[
    Loader: AssetLoader
](path: String, loader: Loader) raises PbrtError -> SceneDescription:
    return _parse_pbrt(_read_pbrt_text(path, loader), path, loader)


def parse_pbrt(
    text: String, path: String = ""
) raises PbrtError -> SceneDescription:
    var loader = MemoryAssetLoader()
    return _parse_pbrt(text, path, loader)
