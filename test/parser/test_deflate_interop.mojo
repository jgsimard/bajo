"""Differential DEFLATE decoding against libz, including hostile inputs."""

from std.testing import TestSuite, assert_equal, assert_true
from bajo.parser.deflate import inflate_zlib
from test.parser.deflate_fixtures import make_deflate_corpus
from test.parser.zlib_reference import ZlibReference, reference_decode


def test_deflate_differential_corpus_matches_zlib_and_preserves_guards() raises:
    var lib = ZlibReference()
    var cases = make_deflate_corpus(lib)
    # Prefix counts vary with compression output across zlib implementations.
    assert_true(len(cases) >= 3000)
    for index in range(len(cases)):
        ref input_case = cases[index]
        var expected = reference_decode(
            lib, input_case.encoded, input_case.capacity
        )
        var output = List[UInt8](length=input_case.capacity + 32, fill=0xA5)
        var rejected = False
        var count = 0
        try:
            count = inflate_zlib(
                input_case.encoded, output[16 : 16 + input_case.capacity]
            )
        except:
            rejected = True
        var label = "DEFLATE differential case " + String(index)
        assert_equal(rejected, expected[0], label)
        if not rejected:
            assert_equal(count, len(expected[1]), label)
            for byte in range(count):
                assert_equal(output[16 + byte], expected[1][byte], label)
        for byte in range(16):
            assert_equal(output[byte], UInt8(0xA5), label)
            assert_equal(
                output[16 + input_case.capacity + byte], UInt8(0xA5), label
            )


def run_tests[_discovery: Bool = True]() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
