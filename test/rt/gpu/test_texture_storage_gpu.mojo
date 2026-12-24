"""Device decoding preserves exact texels across palette and raw images."""

comptime TEST_FUNCTIONS = __functions_in_module()

from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.memory import bitcast
from std.testing import assert_equal, assert_almost_equal
from bajo.rt.gpu.texture_storage import (
    plan_texture_upload,
    upload_texture_pixels,
)
from bajo.rt.scene_data import SceneBuilder
from bajo.core import Point3f32
from bajo.core.color import Color
from bajo.rt.gpu.textures import _GpuImageTextureView
from bajo.rt.gpu.upload import _upload_nonempty
from test.rt.texture_fixtures import make_textures
from bajo.core.texture_filter import (
    TextureFilter,
    TextureFootprint,
    TextureWrap,
    TextureSampling,
)


def _filter_kernel[
    _device: Bool = True
](
    descriptors: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    words: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float32, MutUnsafeUntrackedOrigin],
):
    var index = global_idx.x
    if index >= 32:
        return
    var image = index // 8
    var sample = index % 8
    var view = _GpuImageTextureView.load(UInt32(image), descriptors, words)
    var u = Float32(sample) / 7 - 0.1
    var v = Float32(sample) / 13 + 0.2
    var footprint = TextureFootprint[1](Float32(sample) / 9, 0.03, -0.01, 0.02)
    for kind in range(5):
        var filter = TextureFilter(UInt32(min(kind, 3)))
        var color = view.sample_filtered(
            u, v, footprint
        ) if kind == 4 else view.sample_filtered(u, v, footprint, filter)
        var environment = view.sample_environment_filtered(
            u, v, footprint
        ) if kind == 4 else view.sample_environment_filtered(
            u, v, footprint, filter
        )
        for channel in range(3):
            output.unsafe_offset(index * 30 + kind * 6 + channel)[] = color[
                channel
            ]
            output.unsafe_offset(
                index * 30 + kind * 6 + 3 + channel
            )[] = environment[channel]


def test_device_mipmap_and_ewa_sampling_match_cpu() raises:
    var surfaces = make_textures()
    for image in range(len(surfaces.image_textures)):
        surfaces.image_textures[image].sampling = TextureSampling(
            TextureFilter(UInt32(image)),
            TextureWrap(UInt32(image % 3)),
            Float32(16 + image),
        )
        surfaces.image_textures[image].prepare_mipmaps()
    var plan = plan_texture_upload(surfaces)
    with DeviceContext() as ctx:
        var descriptors = _upload_nonempty(ctx, plan.descriptors)
        var words = upload_texture_pixels(ctx, surfaces, plan)
        var output = ctx.enqueue_create_buffer[.float32](32 * 30)
        ctx.enqueue_function[_filter_kernel[True]](
            descriptors, words, output, grid_dim=1, block_dim=32
        )
        with output.map_to_host() as values:
            for image in range(4):
                for sample in range(8):
                    var u = Float32(sample) / 7 - 0.1
                    var v = Float32(sample) / 13 + 0.2
                    var footprint = TextureFootprint[1](
                        Float32(sample) / 9, 0.03, -0.01, 0.02
                    )
                    for kind in range(5):
                        var filter = TextureFilter(UInt32(min(kind, 3)))
                        var color = surfaces.image_textures[
                            image
                        ].sample_filtered(
                            u, v, footprint
                        ) if kind == 4 else surfaces.image_textures[
                            image
                        ].sample_filtered(
                            u, v, footprint, filter
                        )
                        var environment = surfaces.image_textures[
                            image
                        ].sample_environment_filtered(
                            u, v, footprint
                        ) if kind == 4 else surfaces.image_textures[
                            image
                        ].sample_environment_filtered(
                            u, v, footprint, filter
                        )
                        for channel in range(3):
                            var offset = (image * 8 + sample) * 30 + kind * 6
                            assert_almost_equal(
                                values[offset + channel],
                                color[channel],
                                atol=5e-5,
                                rtol=2e-5,
                            )
                            assert_almost_equal(
                                values[offset + 3 + channel],
                                environment[channel],
                                atol=5e-5,
                                rtol=2e-5,
                            )


def _decode_kernel[
    _device: Bool = True
](
    descriptors: Pointer[UInt32, ImmUnsafeUntrackedOrigin],
    words: Pointer[Float32, ImmUnsafeUntrackedOrigin],
    output: Pointer[UInt32, MutUnsafeUntrackedOrigin],
):
    var index = global_idx.x
    if index >= 289:
        return
    for image in range(4):
        var view = _GpuImageTextureView.load(UInt32(image), descriptors, words)
        if index >= view.width * view.height:
            continue
        var u = Float32(index) / 31.0 - 2.0
        var v = Float32(index % 53) / 19.0 - 1.0
        var texel = view.texel(index)
        var nearest = view.sample(u, v)
        var bilinear = view.sample_bilinear(u, v)
        var environment = view.sample_environment(u, v)
        var base = (image * 289 + index) * 12
        for channel in range(3):
            output.unsafe_offset(base + channel)[] = bitcast[.uint32](
                texel[channel]
            )
            output.unsafe_offset(base + 3 + channel)[] = bitcast[.uint32](
                nearest[channel]
            )
            output.unsafe_offset(base + 6 + channel)[] = bitcast[.uint32](
                bilinear[channel]
            )
            output.unsafe_offset(base + 9 + channel)[] = bitcast[.uint32](
                environment[channel]
            )


def test_device_palette_and_raw_fallback_recover_texels_and_sample_domains() raises:
    var surfaces = make_textures()
    var builder = SceneBuilder(surfaces=make_textures())
    var matte = builder.add_lambertian(Color(0.5))
    builder.add_sphere(Point3f32[.world](0), 1, matte)
    var world = builder^.finish()
    var plan = plan_texture_upload(world.surfaces())
    with DeviceContext() as ctx:
        var descriptors = _upload_nonempty(ctx, plan.descriptors)
        var words = upload_texture_pixels(ctx, world.surfaces(), plan)
        var output = ctx.enqueue_create_buffer[.uint32](4 * 289 * 12)
        ctx.enqueue_function[_decode_kernel[True]](
            descriptors, words, output, grid_dim=3, block_dim=128
        )
        ctx.synchronize()
        with output.map_to_host() as values:
            for image in range(4):
                ref source = surfaces.image_textures[image]
                for pixel in range(source.width * source.height):
                    var base = (image * 289 + pixel) * 12
                    var u = Float32(pixel) / 31.0 - 2.0
                    var v = Float32(pixel % 53) / 19.0 - 1.0
                    var nearest = source.sample(u, v)
                    var bilinear = source.sample_bilinear(u, v)
                    var environment = source.sample_environment(u, v)
                    for channel in range(3):
                        assert_equal(
                            values[base + channel],
                            bitcast[.uint32](
                                source.pixels[3 * pixel + channel]
                            ),
                        )
                        assert_equal(
                            values[base + 3 + channel],
                            bitcast[.uint32](nearest[channel]),
                        )
                        assert_almost_equal(
                            bitcast[.float32](values[base + 6 + channel]),
                            bilinear[channel],
                            atol=2e-6,
                        )
                        assert_equal(
                            values[base + 9 + channel],
                            bitcast[.uint32](environment[channel]),
                        )


def _scalar_texture_kernel[
    _device: Bool = True
](
    descriptors: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    words: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    output: MutPointer[Float32, MutUnsafeUntrackedOrigin],
):
    var index = global_idx.x
    if index >= 36:
        return
    var image = index // 12
    var sample = index % 12
    var u = Float32(sample) / 7 - 0.3
    var v = Float32(sample % 5) / 3 - 0.2
    var footprint = TextureFootprint[1](Float32(sample) / 17, 0.04, -0.03, 0.07)
    output.unsafe_offset(index)[] = _GpuImageTextureView.load(
        UInt32(image), descriptors, words
    ).sample_scalar_filtered(u, v, footprint)


def test_device_scalar_texture_filter_uses_meaningful_alpha_or_average_rgb() raises:
    from test.rt.texture_fixtures import make_scalar_textures

    var surfaces = make_scalar_textures()
    for index in range(len(surfaces.image_textures)):
        surfaces.image_textures[index].prepare_mipmaps()
    var plan = plan_texture_upload(surfaces)
    with DeviceContext() as ctx:
        var descriptors = _upload_nonempty(ctx, plan.descriptors)
        var words = upload_texture_pixels(ctx, surfaces, plan)
        var output = ctx.enqueue_create_buffer[.float32](36)
        ctx.enqueue_function[_scalar_texture_kernel[True]](
            descriptors, words, output, grid_dim=1, block_dim=64
        )
        with output.map_to_host() as values:
            for image in range(3):
                for sample in range(12):
                    var u = Float32(sample) / 7 - 0.3
                    var v = Float32(sample % 5) / 3 - 0.2
                    var footprint = TextureFootprint[1](
                        Float32(sample) / 17, 0.04, -0.03, 0.07
                    )
                    var expected = surfaces.image_textures[
                        image
                    ].sample_scalar_filtered(u, v, footprint)
                    assert_almost_equal(
                        values[image * 12 + sample],
                        expected,
                        atol=2e-5,
                        rtol=1e-5,
                    )
