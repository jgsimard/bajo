"""Lossless texture storage preserves texel bits and sampling behavior."""

comptime TEST_FUNCTIONS = __functions_in_module()

from test.rt.texture_fixtures import make_textures

from std.memory import bitcast
from std.testing import assert_equal, assert_almost_equal
from bajo.rt.material_types import SurfaceStore, NO_TEXTURE
from bajo.rt.material_storage import TextureDescLayout
from bajo.rt.gpu.texture_storage import pack_texture_tables, plan_texture_upload
from bajo.rt.gpu.textures import _GpuImageTextureView
from bajo.core.texture_filter import (
    TextureFilter,
    TextureFootprint,
    TextureWrap,
    TextureSampling,
)


def test_uploaded_mip_levels_preserve_bits_and_match_cpu_filtered_samples() raises:
    var surfaces = make_textures()
    for image in range(len(surfaces.image_textures)):
        surfaces.image_textures[image].sampling = TextureSampling(
            TextureFilter(UInt32(image)),
            TextureWrap(UInt32(image % 3)),
            Float32(16 + image),
        )
        surfaces.image_textures[image].prepare_mipmaps()
    var packed = pack_texture_tables(surfaces)
    var descriptors = packed.descriptors.unsafe_ptr().unsafe_mut_cast[False]()
    var words = packed.words.unsafe_ptr().unsafe_mut_cast[False]()
    for image in range(len(surfaces.image_textures)):
        ref source = surfaces.image_textures[image]
        var view = _GpuImageTextureView.load(UInt32(image), descriptors, words)
        assert_equal(view.mip_count, source.mipmaps.level_count())
        assert_equal(view.sampling.filter, source.sampling.filter)
        assert_equal(view.sampling.wrap, source.sampling.wrap)
        assert_equal(
            view.sampling.max_anisotropy, source.sampling.max_anisotropy
        )
        for level in range(1, view.mip_count):
            var mip = view.level(level)
            var offset = Int(source.mipmaps.descriptors[3 * (level - 1) + 2])
            for pixel in range(mip.width * mip.height):
                var texel = mip.texel(pixel)
                for channel in range(3):
                    assert_equal(
                        bitcast[.uint32](texel[channel]),
                        bitcast[.uint32](
                            source.mipmaps.pixels[
                                3 * (offset + pixel) + channel
                            ]
                        ),
                    )
        for sample in range(8):
            var u = Float32(sample) / 7 - 0.1
            var v = Float32(sample) / 13 + 0.2
            var footprint = TextureFootprint[1](
                Float32(sample) / 9, 0.03, -0.01, 0.02
            )
            for filter in [
                TextureFilter.point,
                TextureFilter.bilinear,
                TextureFilter.trilinear,
                TextureFilter.ewa,
            ]:
                var actual = view.sample_filtered(u, v, footprint, filter)
                var expected = source.sample_filtered(u, v, footprint, filter)
                var actual_environment = view.sample_environment_filtered(
                    u, v, footprint, filter
                )
                var expected_environment = source.sample_environment_filtered(
                    u, v, footprint, filter
                )
                for channel in range(3):
                    assert_almost_equal(
                        actual[channel], expected[channel], atol=2e-6
                    )
                    assert_almost_equal(
                        actual_environment[channel],
                        expected_environment[channel],
                        atol=2e-6,
                    )


def _check_texture_groups[
    width: SIMDLength, bilinear: Bool
](surfaces: SurfaceStore) raises:
    for pattern in range(6):
        var ids = SIMD[.uint32, width](NO_TEXTURE)
        var u = SIMD[.float32, width](0)
        var v = SIMD[.float32, width](0)
        for lane in range(Int(width)):
            var index = (
                lane // 3 if pattern
                == 0 else lane if pattern
                == 1 else 2 if pattern
                == 2 else lane % 2
            ) % 4
            if pattern != 4 and (pattern != 3 or lane % 3):
                ids[lane] = UInt32(index)
                u[lane] = Float32(lane) / 7 - 1.3
                v[lane] = Float32(lane) / 11 + 0.2
            else:
                u[lane] = bitcast[.float32](UInt32(0x7FC00000))
                v[lane] = u[lane]
        var actual = surfaces.sample_image_textures[width, bilinear](ids, u, v)
        for lane in range(Int(width)):
            if ids[lane] == NO_TEXTURE:
                for channel in range(3):
                    assert_equal(actual[channel][lane], Float32(1))
            else:
                ref image = surfaces.image_textures[Int(ids[lane])]
                var expected = image.sample_bilinear(
                    u[lane], v[lane]
                ) if bilinear else image.sample(u[lane], v[lane])
                for channel in range(3):
                    assert_almost_equal(
                        actual[channel][lane], expected[channel], atol=1e-6
                    )


def test_cpu_texture_packets_preserve_mixed_groups_missing_maps_and_bilinear_samples() raises:
    var surfaces = make_textures()
    comptime for width in [1, 4, 8, 16, 32]:
        _check_texture_groups[width, False](surfaces)
        _check_texture_groups[width, True](surfaces)


def test_upload_plan_leaves_raw_images_in_their_original_storage() raises:
    var surfaces = make_textures()
    var plan = plan_texture_upload(surfaces)
    var packed = pack_texture_tables(surfaces)
    assert_equal(plan.descriptors, packed.descriptors)
    assert_equal(plan.word_count, len(packed.words))
    assert_equal(len(plan.packed_images[0]), 0)
    assert_equal(len(plan.packed_images[2]), 0)
    assert_equal(len(plan.packed_images[1]), 256 + 17 * 17)
    assert_equal(len(plan.packed_images[3]), 256 + 17 * 17)


def test_palette_and_raw_fallback_preserve_every_float32_bit() raises:
    var surfaces = make_textures()
    var packed = pack_texture_tables(surfaces)
    assert_equal(len(packed.descriptors), 4 * TextureDescLayout.STRIDE)
    assert_equal(
        packed.descriptors[TextureDescLayout.FORMAT], TextureDescLayout.RGB_F32
    )
    assert_equal(
        packed.descriptors[TextureDescLayout.STRIDE + TextureDescLayout.FORMAT],
        TextureDescLayout.PALETTE_RGB8,
    )
    assert_equal(
        packed.descriptors[
            2 * TextureDescLayout.STRIDE + TextureDescLayout.FORMAT
        ],
        TextureDescLayout.RGB_F32,
    )
    assert_equal(
        packed.descriptors[
            3 * TextureDescLayout.STRIDE + TextureDescLayout.FORMAT
        ],
        TextureDescLayout.PALETTE_RGB8,
    )
    var expected_words = 3 + 2 * (256 + 17 * 17) + 257 * 3
    assert_equal(len(packed.words), expected_words)
    var descriptors = packed.descriptors.unsafe_ptr().unsafe_mut_cast[False]()
    var words = packed.words.unsafe_ptr().unsafe_mut_cast[False]()
    for image in range(len(surfaces.image_textures)):
        var view = _GpuImageTextureView.load(UInt32(image), descriptors, words)
        ref source = surfaces.image_textures[image]
        for pixel in range(source.width * source.height):
            var actual = view.texel(pixel)
            for channel in range(3):
                assert_equal(
                    bitcast[.uint32](actual[channel]),
                    bitcast[.uint32](source.pixels[3 * pixel + channel]),
                )


def test_paletted_nearest_bilinear_and_environment_addressing_match_source() raises:
    var surfaces = make_textures()
    var packed = pack_texture_tables(surfaces)
    var descriptors = packed.descriptors.unsafe_ptr().unsafe_mut_cast[False]()
    var words = packed.words.unsafe_ptr().unsafe_mut_cast[False]()
    for image in range(len(surfaces.image_textures)):
        var view = _GpuImageTextureView.load(UInt32(image), descriptors, words)
        ref source = surfaces.image_textures[image]
        for index in range(257):
            var u = Float32(index) / 31.0 - 2.0
            var v = Float32(index % 53) / 19.0 - 1.0
            var nearest = view.sample(u, v)
            var expected_nearest = source.sample(u, v)
            var bilinear = view.sample_bilinear(u, v)
            var expected_bilinear = source.sample_bilinear(u, v)
            var environment = view.sample_environment(u, v)
            var expected_environment = source.sample_environment(u, v)
            for channel in range(3):
                assert_equal(
                    bitcast[.uint32](nearest[channel]),
                    bitcast[.uint32](expected_nearest[channel]),
                )
                # Raw and palette readers may contract multiply-adds differently.
                # Exact channel preservation is checked on texels and nearest reads.
                assert_almost_equal(
                    bilinear[channel],
                    expected_bilinear[channel],
                    atol=2e-7,
                    rtol=2e-7,
                )
                assert_equal(
                    bitcast[.uint32](environment[channel]),
                    bitcast[.uint32](expected_environment[channel]),
                )


def test_scalar_texture_upload_preserves_alpha_and_opaque_rgb_semantics() raises:
    from test.rt.texture_fixtures import make_scalar_textures

    var surfaces = make_scalar_textures()
    for index in range(len(surfaces.image_textures)):
        surfaces.image_textures[index].prepare_mipmaps()
    var packed = pack_texture_tables(surfaces)
    var descriptors = packed.descriptors.unsafe_ptr().unsafe_mut_cast[False]()
    var words = packed.words.unsafe_ptr().unsafe_mut_cast[False]()
    for index in range(len(surfaces.image_textures)):
        var texture = _GpuImageTextureView.load(
            UInt32(index), descriptors, words
        )
        assert_equal(texture.scalar_index != NO_TEXTURE, index == 0)
        for sample in range(12):
            var u = Float32(sample) / 7 - 0.3
            var v = Float32(sample % 5) / 3 - 0.2
            var footprint = TextureFootprint[1](
                Float32(sample) / 17, 0.04, -0.03, 0.07
            )
            var expected = surfaces.image_textures[
                index
            ].sample_scalar_filtered(u, v, footprint)
            assert_almost_equal(
                texture.sample_scalar_filtered(u, v, footprint),
                expected,
                atol=3e-6,
            )
