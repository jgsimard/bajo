"""Sampler sequences, SIMD lanes, and independent arithmetic references."""

comptime TEST_FUNCTIONS = __functions_in_module()

from std.testing import assert_equal, assert_raises, assert_true
from std.memory import bitcast
from std.builtin.globals import global_constant
from bajo.core.random import Rng, Sampler, _sobol_bits, _sz_bits
from bajo.core.zsobol import (
    zsobol_log2_samples,
    zsobol_morton_index,
    zsobol_sample_index,
)
from test.core.zsobol_reference import ZSOBOL_REFERENCE


def _sobol_dimension_one_reference(index: UInt32) -> UInt32:
    var result = UInt32(0)
    var direction = UInt32(0x80000000)
    for bit in range(32):
        if (index & (UInt32(1) << UInt32(bit))) != 0:
            result ^= direction
        direction ^= direction >> UInt32(1)
    return result


def _check_parallel_sobol_dimension_one[length: SIMDLength]() raises:
    for sample in range(290):
        var indices = SIMD[.uint32, length](0)
        for lane in range(Int(length)):
            var index = UInt32(0)
            if sample == 1:
                index = UInt32.max
            elif sample < 34 and sample >= 2:
                index = UInt32(1) << UInt32((sample - 2 + lane) % 32)
            elif sample >= 34:
                index = UInt32(sample - 34) * UInt32(0x9E3779B9)
                index ^= UInt32(lane + 1) * UInt32(0x85EBCA6B)
            indices[lane] = index
        var actual = _sobol_bits(indices, 1)
        assert_equal(actual, _sobol_bits(indices, 5))
        for lane in range(Int(length)):
            assert_equal(
                actual[lane], _sobol_dimension_one_reference(indices[lane])
            )


def test_parallel_sobol_dimension_one_matches_scalar_direction_numbers() raises:
    _check_parallel_sobol_dimension_one[1]()
    _check_parallel_sobol_dimension_one[4]()
    _check_parallel_sobol_dimension_one[16]()
    _check_parallel_sobol_dimension_one[32]()


def _sobol_polynomial_reference(index: UInt32, dimension: Int) -> UInt32:
    var previous_3 = UInt32(0x80000000)
    var previous_2 = UInt32(0xC0000000) if dimension == 3 else UInt32(
        0x80000000
    )
    var previous_1 = UInt32(0x20000000) if dimension == 3 else UInt32(
        0xC0000000
    )
    var result = UInt32(0)
    for bit in range(32):
        var direction = previous_3 if dimension == 3 else previous_2
        if bit == 1:
            direction = previous_2 if dimension == 3 else previous_1
        elif bit == 2 and dimension == 3:
            direction = previous_1
        elif bit >= dimension:
            if dimension == 2:
                direction = previous_2 ^ (previous_2 >> UInt32(2)) ^ previous_1
            else:
                direction = previous_3 ^ (previous_3 >> UInt32(3)) ^ previous_2
                previous_3 = previous_2
            previous_2 = previous_1
            previous_1 = direction
        if (index & (UInt32(1) << UInt32(bit))) != 0:
            result ^= direction
    return result


def test_parallel_sobol_columns_match_scalar_polynomial_recurrences() raises:
    for dimension in [2, 3]:
        for bit in range(32):
            var index = UInt32(1) << UInt32(bit)
            assert_equal(
                _sobol_bits(index, dimension),
                _sobol_polynomial_reference(index, dimension),
            )
        for sample in range(4096):
            var index = UInt32(sample) * UInt32(0x9E3779B9)
            var actual = _sobol_bits(index, dimension)
            assert_equal(actual, _sobol_polynomial_reference(index, dimension))
            assert_equal(actual, _sobol_bits(index, dimension + 4))


def test_sobol_packet_columns_match_independent_polynomial_recurrences() raises:
    # Width one is covered above with all direction bits and 4096 indices.
    comptime for width in [2, 4, 8, 16, 32]:
        for sample in range(162):
            var indices = SIMD[.uint32, width](0)
            for lane in range(width):
                if sample == 0:
                    indices[lane] = 0
                elif sample == 1:
                    indices[lane] = UInt32.max
                elif sample < 34:
                    indices[lane] = UInt32(1) << UInt32(
                        (sample - 2 + lane) % 32
                    )
                else:
                    indices[lane] = UInt32(
                        (sample - 34) * width + lane
                    ) * UInt32(0x9E3779B9)
            for dimension in [2, 3]:
                var actual = _sobol_bits(indices, dimension)
                for lane in range(width):
                    assert_equal(
                        actual[lane],
                        _sobol_polynomial_reference(indices[lane], dimension),
                    )


def test_sobol_direction_numbers_match_known_prefix() raises:
    assert_equal(_sobol_bits(UInt32(0), 0), UInt32(0x00000000))
    assert_equal(_sobol_bits(UInt32(1), 0), UInt32(0x80000000))
    assert_equal(_sobol_bits(UInt32(2), 0), UInt32(0x40000000))
    assert_equal(_sobol_bits(UInt32(3), 0), UInt32(0xC0000000))
    assert_equal(_sobol_bits(UInt32(1), 1), UInt32(0x80000000))
    assert_equal(_sobol_bits(UInt32(2), 1), UInt32(0xC0000000))


def test_sz_prefix_is_a_four_dimensional_base4_net() raises:
    # The first 4^4 points contain every combination of the leading base-4
    # digit in the four dimensions exactly once.
    for first in range(256):
        var first_cell = UInt32(0)
        for dimension in range(4):
            first_cell |= (
                _sz_bits(UInt32(first), dimension) >> UInt32(30)
            ) << UInt32(2 * dimension)
        for second in range(first + 1, 256):
            var second_cell = UInt32(0)
            for dimension in range(4):
                second_cell |= (
                    _sz_bits(UInt32(second), dimension) >> UInt32(30)
                ) << UInt32(2 * dimension)
            assert_true(first_cell != second_cell)


def test_sampler_sequence_ids() raises:
    var cases = [
        Sampler.independent,
        Sampler.halton,
        Sampler.r2,
        Sampler.owen_sobol,
        Sampler.sz,
        Sampler.stbn,
        Sampler.z_sobol,
    ]
    for id in range(len(cases)):
        assert_equal(Sampler(id), cases[id])
        assert_equal(Sampler(UInt32(id)), cases[id])
        assert_equal(Int(cases[id]), id)


def test_sampler_rejects_unknown_sequence_ids() raises:
    for id in [Int.min, -1, 7, Int.max]:
        with assert_raises():
            _ = Sampler(id)
    for id in [UInt32(7), UInt32.max]:
        with assert_raises():
            _ = Sampler(id)


def test_zsobol_matches_independent_pbrt_index_and_sample_references() raises:
    ref cases = global_constant[ZSOBOL_REFERENCE]()
    var covered_high_bits = False
    for index in range(len(cases)):
        var reference = cases[index]
        var log2_samples = zsobol_log2_samples(reference.samples)
        var digits = (
            zsobol_log2_samples(max(reference.width, reference.height))
            + (log2_samples + 1) // 2
        )
        var pixel = reference.y * reference.width + reference.x
        var morton = zsobol_morton_index(
            pixel,
            reference.width,
            SIMD[.uint64, 1](reference.sample),
            log2_samples,
        )
        assert_equal(
            zsobol_sample_index(
                morton, log2_samples, digits, reference.dimension
            ),
            reference.index,
        )
        covered_high_bits |= reference.index > UInt64(UInt32.max)
        var rng = Rng[1](
            UInt64(reference.seed),
            0,
            sampler=.z_sobol,
            sample_index=SIMD[.uint64, 1](reference.sample),
            pixel_id=pixel,
            image_width=reference.width,
            image_height=reference.height,
            sequence_length=reference.samples,
        )
        for _ in range(Int(reference.dimension)):
            _ = rng.f32()
        assert_equal(bitcast[.uint32](rng.f32()), reference.u_bits)
        assert_equal(bitcast[.uint32](rng.f32()), reference.v_bits)
    assert_true(covered_high_bits)


def test_zsobol_prefixes_are_stratified_two_dimensional_nets() raises:
    for samples in [4, 16, 256]:
        var occupied_x = List[Bool](length=samples, fill=False)
        var occupied_y = List[Bool](length=samples, fill=False)
        var occupied_cells = List[Bool](length=samples, fill=False)
        var side = 2 if samples == 4 else 4 if samples == 16 else 16
        for sample in range(samples):
            var rng = Rng[1](
                97,
                0,
                sampler=.z_sobol,
                sample_index=UInt64(sample),
                pixel_id=301,
                image_width=32,
                image_height=17,
                sequence_length=UInt32(samples),
            )
            var u = rng.f32()[0]
            var v = rng.f32()[0]
            assert_true(u >= 0 and u < 1 and v >= 0 and v < 1)
            var x = Int(u * Float32(samples))
            var y = Int(v * Float32(samples))
            var cell = Int(u * Float32(side)) + side * Int(v * Float32(side))
            assert_equal(occupied_x[x], False)
            assert_equal(occupied_y[y], False)
            assert_equal(occupied_cells[cell], False)
            occupied_x[x] = True
            occupied_y[y] = True
            occupied_cells[cell] = True
