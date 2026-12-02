"""Deterministic differential DEFLATE inputs and handcrafted Huffman streams."""

from std.python import Python, PythonObject
from std.testing import assert_equal
from test.parser.zlib_reference import (
    ZlibReference,
    from_python_bytes,
    compress_chunks,
    reference_decode,
    wrap_zlib,
)


struct _CorpusRandom:
    var generator: PythonObject

    def __init__(out self, seed: Int) raises:
        self.generator = Python.import_module("random").Random(seed)

    def bytes(mut self, count: Int) raises -> List[UInt8]:
        return from_python_bytes(self.generator.randbytes(count))

    def below(mut self, bound: Int) raises -> Int:
        return Int(py=self.generator.randrange(bound))


struct _Bits:
    var bytes: List[UInt8]
    var count: Int

    def __init__(out self):
        self.bytes = {}
        self.count = 0

    def put(mut self, value: Int, count: Int):
        for bit in range(count):
            if self.count % 8 == 0:
                self.bytes.append(0)
            self.bytes[self.count // 8] |= UInt8((value >> bit) & 1) << UInt8(
                self.count % 8
            )
            self.count += 1

    def code(mut self, codes: List[Int], lengths: List[Int], symbol: Int):
        self.put(codes[symbol], lengths[symbol])


def _canonical(lengths: List[Int]) -> List[Int]:
    var counts = List[Int](length=16, fill=0)
    for length in lengths:
        counts[length] += 1
    counts[0] = 0
    var next_code = List[Int](length=16, fill=0)
    for length in range(1, 16):
        next_code[length] = (next_code[length - 1] + counts[length - 1]) << 1
    var codes = List[Int](capacity=len(lengths))
    for length in lengths:
        var reversed = 0
        if length:
            var value = next_code[length]
            for _ in range(length):
                reversed = (reversed << 1) | (value & 1)
                value >>= 1
            next_code[length] += 1
        codes.append(reversed)
    return codes^


@fieldwise_init
struct DeflateStream(Copyable):
    var encoded: List[UInt8]
    var expected: List[UInt8]


@fieldwise_init
struct DeflateCase(Copyable):
    var encoded: List[UInt8]
    var capacity: Int


def _append_adversarial(
    mut streams: List[DeflateStream],
    lib: ZlibReference,
    bits: _Bits,
    expected: List[UInt8],
) raises:
    streams.append(
        DeflateStream(wrap_zlib(lib, bits.bytes, expected), expected.copy())
    )


def _adversarial_streams(lib: ZlibReference) raises -> List[DeflateStream]:
    var order: List[Int] = [
        16,
        17,
        18,
        0,
        8,
        7,
        9,
        6,
        10,
        5,
        11,
        4,
        12,
        3,
        13,
        2,
        14,
        1,
        15,
    ]
    var streams = List[DeflateStream]()
    # Complete comb-shaped tables exercise maximum-length (15-bit) codes,
    # subtable literals, and subtable length/distance decoding.
    var lengths = List[Int](length=258, fill=0)
    for symbol in range(14):
        lengths[symbol] = symbol + 1
    lengths[256] = 15
    lengths[257] = 15
    var distances = List[Int]()
    for length in range(1, 15):
        distances.append(length)
    distances.extend([15, 15])
    var precode = List[Int](length=19, fill=4)
    for symbol in range(16, 19):
        precode[symbol] = 0
    var pre_codes = _canonical(precode)
    var bits = _Bits()
    bits.put(5, 3)
    bits.put(1, 5)
    bits.put(15, 5)
    bits.put(15, 4)
    for symbol in order:
        bits.put(precode[symbol], 3)
    var all_lengths = lengths.copy()
    all_lengths.extend(distances[:])
    for length in all_lengths:
        bits.code(pre_codes, precode, length)
    var lit_codes = _canonical(lengths)
    var dist_codes = _canonical(distances)
    for _ in range(200):
        bits.code(lit_codes, lengths, 0)
    for _ in range(400):
        bits.code(lit_codes, lengths, 13)
    bits.code(lit_codes, lengths, 257)
    bits.code(dist_codes, distances, 15)
    bits.put(0, 6)  # Distance 193, three-byte match.
    bits.code(lit_codes, lengths, 256)
    var expected = List[UInt8](length=200, fill=0)
    expected.extend(List[UInt8](length=403, fill=13))
    _append_adversarial(streams, lib, bits, expected)

    # Short codes enable paired literals, with high-bit bytes in either slot.
    lengths = List[Int](length=257, fill=0)
    for symbol in [0, 128, 255, 256]:
        lengths[symbol] = 2
    var codes = _canonical(lengths)
    bits = _Bits()
    bits.put(5, 3)
    bits.put(0, 5)
    bits.put(0, 5)
    bits.put(15, 4)
    for symbol in order:
        bits.put(precode[symbol], 3)
    all_lengths = lengths.copy()
    all_lengths.append(1)
    for length in all_lengths:
        bits.code(pre_codes, precode, length)
    expected = List[UInt8]()
    for _ in range(257):
        expected.extend([UInt8(0), 128, 255, 128, 0, 255, 255, 0])
    for byte in expected:
        bits.code(codes, lengths, Int(byte))
    bits.code(codes, lengths, 256)
    _append_adversarial(streams, lib, bits, expected)

    # A maximum-window match after 32 KiB of history.
    var fixed_lengths = List[Int]()
    for symbol in range(288):
        fixed_lengths.append(
            8 if symbol
            < 144 else 9 if symbol
            < 256 else 7 if symbol
            < 280 else 8
        )
    var fixed = _canonical(fixed_lengths)
    var fixed_dist_lengths = List[Int](length=32, fill=5)
    var fixed_dist = _canonical(fixed_dist_lengths)
    bits = _Bits()
    bits.put(3, 3)
    for _ in range(32768):
        bits.code(fixed, fixed_lengths, 0)
    bits.code(fixed, fixed_lengths, 257)
    bits.code(fixed_dist, fixed_dist_lengths, 29)
    bits.put(8191, 13)
    bits.code(fixed, fixed_lengths, 256)
    _append_adversarial(streams, lib, bits, List[UInt8](length=32771, fill=0))

    # Verify all three valid handcrafted streams independently with libz.
    for stream in streams:
        var result = reference_decode(lib, stream.encoded, len(stream.expected))
        assert_equal(result[0], False)
        assert_equal(result[1], stream.expected)

    # Reserved symbols and a match before any history.
    var invalid_pairs: List[Tuple[Int, Int]] = [(286, 0), (257, 30), (257, 0)]
    for pair in invalid_pairs:
        bits = _Bits()
        bits.put(3, 3)
        bits.code(fixed, fixed_lengths, pair[0])
        if pair[0] == 257:
            bits.code(fixed_dist, fixed_dist_lengths, pair[1])
        _append_adversarial(streams, lib, bits, List[UInt8]())

    # Empty, oversubscribed, incomplete, and illegal-repeat precode tables.
    var precodes: List[List[Int]] = [
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [0, 0, 0, 1],
        [1, 0, 0, 1],
        [0, 0, 1, 1],
    ]
    for index in range(len(precodes)):
        ref pre_lengths = precodes[index]
        var symbol = -1 if index < 3 else 16 if index == 3 else 18
        bits = _Bits()
        bits.put(5, 3)
        bits.put(0, 5)
        bits.put(0, 5)
        bits.put(0, 4)
        for length in pre_lengths:
            bits.put(length, 3)
        if symbol >= 0:
            var full_pre = List[Int](length=19, fill=0)
            for i in range(len(pre_lengths)):
                full_pre[order[i]] = pre_lengths[i]
            codes = _canonical(full_pre)
            bits.code(codes, full_pre, symbol)
            if symbol == 16:
                bits.put(0, 2)
            else:
                bits.put(127, 7)
                bits.code(codes, full_pre, symbol)
                bits.put(127, 7)
        _append_adversarial(streams, lib, bits, List[UInt8]())
    return streams^


def make_deflate_corpus(lib: ZlibReference) raises -> List[DeflateCase]:
    var rng = _CorpusRandom(81753)
    var datasets: List[List[UInt8]] = [
        [],
        [UInt8(120)],
        [],
        List[UInt8](length=2049, fill=255),
        rng.bytes(70001),
        [],
        [],
        [],
    ]
    for byte in range(256):
        datasets[2].append(UInt8(byte))
    for _ in range(300):
        for byte in range(251):
            datasets[5].append(UInt8(byte))
    for _ in range(5000):
        datasets[6].extend(StringSpan("aabacabacaabba").as_bytes())
    var random_block = rng.bytes(32768)
    for _ in range(3):
        datasets[7].extend(random_block[:])
    for size in [2, 7, 31, 32, 33, 257, 5552]:
        datasets.append(rng.bytes(size))
    var streams = List[DeflateStream]()
    for source in datasets:
        for level in [0, 1, 6, 9]:
            # DEFAULT, FILTERED, HUFFMAN_ONLY, RLE, and FIXED strategies.
            for strategy in range(5):
                var chunks: List[List[UInt8]] = [source.copy()]
                streams.append(
                    DeflateStream(
                        compress_chunks(lib, chunks, level, strategy),
                        source.copy(),
                    )
                )

    # Cross-block dictionaries and stored/compressed transitions.
    var chunks: List[List[UInt8]] = [
        rng.bytes(19000),
        [],
        List[UInt8](length=30000, fill=0),
        rng.bytes(2000),
    ]
    for _ in range(5000):
        chunks[1].extend([UInt8(97), 98, 99])
    var expected = List[UInt8]()
    for chunk in chunks:
        expected.extend(chunk[:])
    streams.append(
        DeflateStream(compress_chunks(lib, chunks, sync_flush=True), expected^)
    )
    var adversarial = _adversarial_streams(lib)
    streams.extend(adversarial^)

    var cases = List[DeflateCase]()
    for stream in streams:
        cases.append(
            DeflateCase(stream.encoded.copy(), len(stream.expected) + 17)
        )
    for index in range(0, len(streams), 7):
        ref stream = streams[index]
        if len(stream.expected):
            cases.append(
                DeflateCase(stream.encoded.copy(), len(stream.expected) - 1)
            )
        for _ in range(6):
            var changed = stream.encoded.copy()
            var at = rng.below(len(changed))
            changed[at] ^= UInt8(1) << UInt8(rng.below(8))
            cases.append(DeflateCase(changed^, len(stream.expected) + 17))
        if len(stream.encoded) < 128:
            for size in range(len(stream.encoded)):
                var prefix = List[UInt8]()
                prefix.extend(stream.encoded[:size])
                cases.append(DeflateCase(prefix^, len(stream.expected) + 17))
    # Header combinations include FDICT, invalid CM/CINFO, bad stored lengths,
    # and truncated Huffman descriptions.
    for cmf in [0, 8, 0x78, 0x88, 0xF8]:
        for flg in range(256):
            cases.append(
                DeflateCase([UInt8(cmf), UInt8(flg), 7, 0, 0, 0, 0, 0], 256)
            )
    for _ in range(1000):
        var encoded: List[UInt8] = [0x78, 0x9C]
        var size = 1 + rng.below(69)
        encoded.extend(rng.bytes(size))
        cases.append(DeflateCase(encoded^, 1024))
    return cases^
