"""Python zlib reference operations used by the Mojo DEFLATE tests."""

from std.python import Python, PythonObject


def from_python_bytes(value: PythonObject) raises -> List[UInt8]:
    # Transfer arbitrary byte values in bulk through the public string API.
    var text = String(py=value.hex())
    var hex = StringSpan(text).as_bytes()
    var result = List[UInt8](capacity=len(hex) // 2)
    for i in range(0, len(hex), 2):
        var high = hex[i] - 48 if hex[i] <= 57 else hex[i] - 87
        var low = hex[i + 1] - 48 if hex[i + 1] <= 57 else hex[i + 1] - 87
        result.append((high << 4) | low)
    return result^


struct ZlibReference:
    var module: PythonObject
    var bytes_type: PythonObject

    def __init__(out self) raises:
        self.module = Python.import_module("zlib")
        self.bytes_type = Python.import_module("builtins").bytes

    def python_bytes(self, value: List[UInt8]) raises -> PythonObject:
        var digits = StringSpan("0123456789abcdef").as_bytes()
        var hex = List[UInt8](capacity=len(value) * 2)
        for byte in value:
            hex.append(digits[Int(byte >> 4)])
            hex.append(digits[Int(byte & 15)])
        var text = String(from_utf8=hex[:])
        return self.bytes_type.fromhex(text)


def compress_chunks(
    lib: ZlibReference,
    chunks: List[List[UInt8]],
    level: Int = 6,
    strategy: Int = 0,
    sync_flush: Bool = False,
) raises -> List[UInt8]:
    var compressor = lib.module.compressobj(level, 8, 15, 8, strategy)
    var result = List[UInt8]()
    for chunk in chunks:
        result.extend(
            from_python_bytes(compressor.compress(lib.python_bytes(chunk)))
        )
        if sync_flush:
            result.extend(
                from_python_bytes(compressor.flush(lib.module.Z_SYNC_FLUSH))
            )
    result.extend(from_python_bytes(compressor.flush()))
    return result^


def reference_decode(
    lib: ZlibReference, encoded: List[UInt8], capacity: Int
) raises -> Tuple[Bool, List[UInt8]]:
    var decoder = lib.module.decompressobj()
    var data = lib.python_bytes(encoded)
    var decompress = decoder.decompress
    var decoded: PythonObject
    try:
        decoded = decompress(data, capacity + 1)
    except error:
        # Interop exposes Python exceptions as Mojo errors. Only the zlib
        # invalid-data / dictionary-required failures are input rejections.
        var message = String(error)
        if not message.startswith("Error -3 ") and not message.startswith(
            "Error 2 "
        ):
            raise error
        return (True, List[UInt8]())
    var output = from_python_bytes(decoded)
    var failed = not Bool(decoder.eof) or len(output) > capacity
    if failed:
        output.clear()
    return (failed, output^)


def wrap_zlib(
    lib: ZlibReference, raw: List[UInt8], expected: List[UInt8]
) raises -> List[UInt8]:
    var result: List[UInt8] = [0x78, 0x9C]
    result.extend(raw[:])
    var checksum = UInt32(
        Int(py=lib.module.adler32(lib.python_bytes(expected)))
    )
    for shift in range(24, -1, -8):
        result.append(UInt8((checksum >> UInt32(shift)) & 255))
    return result^
