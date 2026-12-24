"""Filtered environment radiance and independent base-texel light densities."""

from std.math import pi
from bajo.core import Vec3f32, Affine3f32, Frame
from bajo.core.color import Color
from bajo.core.mappings import equal_area_sphere_to_square
from bajo.rt.common import sky_color
from bajo.rt.environment_footprint import environment_texture_coordinates
from bajo.rt.texture_footprint import TextureRayContext
from bajo.rt.gpu.views import GpuRtSceneView
from bajo.rt.gpu.textures import _GpuImageTextureView
from bajo.rt.material_types import EnvironmentKind
from bajo.rt.gpu.environment_layout import GpuEnvironmentLayout
from bajo.rt.lighting_types import _light_importance


@fieldwise_init
struct _GpuEnvironmentComponent(Copyable):
    var kind: EnvironmentKind
    var texture: UInt32
    var spectrum: UInt32
    var scale: Color
    var weight: Float32
    var alias_first: Int
    var alias_count: Int
    var world_to_light: Affine3f32[.world, .local]
    var light_to_world: Affine3f32[.local, .world]


def _environment_transform[
    From: Frame, To: Frame
](fields: ImmPointer[Float32, _]) -> Affine3f32[From, To]:
    return Affine3f32[From, To](
        fields.unsafe_offset(0)[],
        fields.unsafe_offset(1)[],
        fields.unsafe_offset(2)[],
        fields.unsafe_offset(3)[],
        fields.unsafe_offset(4)[],
        fields.unsafe_offset(5)[],
        fields.unsafe_offset(6)[],
        fields.unsafe_offset(7)[],
        fields.unsafe_offset(8)[],
        fields.unsafe_offset(9)[],
        fields.unsafe_offset(10)[],
        fields.unsafe_offset(11)[],
    )


def _gpu_environment_component(
    scene: GpuRtSceneView, index: Int
) -> _GpuEnvironmentComponent:
    var metadata = scene.environments.metadata.unsafe_offset(
        index * GpuEnvironmentLayout.metadata_stride
    )
    var fields = scene.environments.fields.unsafe_offset(
        index * GpuEnvironmentLayout.fields_stride
    )
    # Preserve the primary environment controls exposed by prepared scenes.
    if index == 0:
        return _GpuEnvironmentComponent(
            scene.environment_kind,
            scene.environment_texture_index,
            metadata.unsafe_offset(GpuEnvironmentLayout.spectrum)[],
            Color(
                scene.environment_scale_x,
                scene.environment_scale_y,
                scene.environment_scale_z,
            ),
            fields.unsafe_offset(GpuEnvironmentLayout.weight)[],
            Int(metadata.unsafe_offset(GpuEnvironmentLayout.alias_first)[]),
            Int(metadata.unsafe_offset(GpuEnvironmentLayout.alias_count)[]),
            scene.environment_world_to_light.copy(),
            scene.environment_light_to_world.copy(),
        )
    return _GpuEnvironmentComponent(
        EnvironmentKind(metadata.unsafe_offset(GpuEnvironmentLayout.kind)[]),
        metadata.unsafe_offset(GpuEnvironmentLayout.texture)[],
        metadata.unsafe_offset(GpuEnvironmentLayout.spectrum)[],
        Color(fields.unsafe_offset(GpuEnvironmentLayout.scale)),
        fields.unsafe_offset(GpuEnvironmentLayout.weight)[],
        Int(metadata.unsafe_offset(GpuEnvironmentLayout.alias_first)[]),
        Int(metadata.unsafe_offset(GpuEnvironmentLayout.alias_count)[]),
        _environment_transform[.world, .local](
            fields.unsafe_offset(GpuEnvironmentLayout.world_to_light)
        ),
        _environment_transform[.local, .world](
            fields.unsafe_offset(GpuEnvironmentLayout.light_to_world)
        ),
    )


def _gpu_environment_texel(
    scene: GpuRtSceneView,
    direction: Vec3f32[.world],
    index: Int = 0,
) -> Color:
    var environment = _gpu_environment_component(scene, index)
    var uv = equal_area_sphere_to_square(
        environment.world_to_light.vector(direction)
    )
    return _GpuImageTextureView.load(
        environment.texture,
        scene.texture_descs,
        scene.texture_pixels,
    ).sample_environment(uv.u, uv.v)


def _gpu_environment_pdf[
    spectral: Bool = False
](scene: GpuRtSceneView, direction: Vec3f32[.world]) -> Float32:
    var result = Float32(0)
    for index in range(scene.environments.count):
        var environment = _gpu_environment_component(scene, index)
        var texel = Color(1)
        if environment.kind == .image:
            texel = _gpu_environment_texel(scene, direction, index)
        comptime if spectral:
            result += scene.spectral.value().lighting.environment_pdf(
                environment.kind, texel, index
            )
        else:
            if environment.weight <= 0 or scene.total_light_weight <= 0:
                continue
            if environment.kind == .image:
                result += (
                    0.5
                    * (
                        _light_importance(texel * environment.scale)
                        + environment.weight / (4 * pi)
                    )
                    / scene.total_light_weight
                )
            else:
                result += environment.weight / (
                    4 * pi * scene.total_light_weight
                )
    return result


def _gpu_environment_component_radiance(
    scene: GpuRtSceneView,
    texture_descs: ImmPointer[UInt32, _],
    texture_pixels: ImmPointer[Float32, _],
    direction: Vec3f32[.world],
    environment: _GpuEnvironmentComponent,
    context: TextureRayContext[1, _],
) -> Color:
    match environment.kind:
        case .black:
            return Color(0)
        case .procedural:
            return sky_color(direction)
        case .uniform:
            return environment.scale
        case .image:
            pass
    var uv, footprint = environment_texture_coordinates(
        environment.world_to_light, direction, context=context
    )
    return environment.scale * _GpuImageTextureView.load(
        environment.texture, texture_descs, texture_pixels
    ).sample_environment_filtered(uv.u, uv.v, footprint)


def _gpu_environment_radiance(
    scene: GpuRtSceneView,
    texture_descs: ImmPointer[UInt32, _],
    texture_pixels: ImmPointer[Float32, _],
    direction: Vec3f32[.world],
    context: TextureRayContext[1, _],
) -> Color:
    var result = Color(0)
    for index in range(scene.environments.count):
        result += _gpu_environment_component_radiance(
            scene,
            texture_descs,
            texture_pixels,
            direction,
            _gpu_environment_component(scene, index),
            context=context,
        )
    return result
