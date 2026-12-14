from .lines import _ObjLines
from .types import ObjGroup, ObjMaterial, ObjMesh
from .mtl import _read_mtl_file
from .cursor import ObjIndexLimit, ObjLineCursor, _record_kind, _next_corner
from bajo.parser.text_loader import TextAssetLoader


comptime _MAX_OBJ_INDEX = Int(0x7FFFFFFF)


struct _ObjParserState(
    not Deinitable else "call finish() or abort() to consume OBJ parser state"
):
    """Pending object/group metadata that must be finalized or discarded."""

    var current_material: Int
    var current_object: ObjGroup
    var current_group: ObjGroup

    def __init__(out self):
        self.current_material = 0
        self.current_object = ObjGroup("", 0, 0, 0)
        self.current_group = ObjGroup("", 0, 0, 0)

    def _flush_object(mut self, mut mesh: ObjMesh):
        if self.current_object.face_count > 0:
            mesh.objects.append(self.current_object^)
        self.current_object = ObjGroup(
            "", 0, len(mesh.face_vertices), len(mesh.indices)
        )

    def _flush_group(mut self, mut mesh: ObjMesh):
        if self.current_group.face_count > 0:
            mesh.groups.append(self.current_group^)
        self.current_group = ObjGroup(
            "", 0, len(mesh.face_vertices), len(mesh.indices)
        )

    def begin_object(mut self, mut mesh: ObjMesh, name: String):
        self._flush_object(mesh)
        self.current_object.name = name

    def begin_group(mut self, mut mesh: ObjMesh, name: String):
        self._flush_group(mesh)
        self.current_group.name = name

    def finish(deinit self, mut mesh: ObjMesh):
        self._flush_group(mesh)
        self._flush_object(mesh)

    def abort(deinit self):
        """Discard pending metadata when parsing fails."""
        pass

    def ensure_material(
        mut self, mut mesh: ObjMesh, name: String, fallback: Bool = True
    ) raises:
        if case .some(index) = mesh.material_names.get(name):
            self.current_material = index
            return

        var index = len(mesh.materials)
        mesh.materials.append(ObjMaterial(name, fallback=fallback))
        mesh.material_names[name] = index
        self.current_material = index

    def push_element_meta(
        mut self, mut mesh: ObjMesh, count: Int, is_line: Bool = False
    ):
        if count == 0:
            return
        if not is_line and count < 3:
            return
        if is_line and count < 2:
            return

        mesh.face_vertices.append(count)
        mesh.face_materials.append(self.current_material)

        if is_line or len(mesh.face_lines) > 0:
            mesh.face_lines.resize(len(mesh.face_vertices) - 1, fill=UInt8(0))
            mesh.face_lines.append(UInt8(1) if is_line else UInt8(0))

        self.current_group.face_count += 1
        self.current_object.face_count += 1


def _push_color(mut mesh: ObjMesh, r: Float32, g: Float32, b: Float32):
    var target_before_this_color = len(mesh.positions) - 3
    mesh.colors.resize(target_before_this_color, fill=1.0)
    mesh.colors.extend([r, g, b])


def _parse_coordinates[
    count: Int
](
    mut values: List[Float32], mut cur: ObjLineCursor, label: StringSpan
) raises -> Bool:
    var coordinates = Array[Float32, count](fill=0)
    comptime for lane in range(count):
        if not cur.has_next():
            return False
        coordinates[lane] = cur._next_f32_at_pos()
    values.extend(coordinates)
    if len(values) // count - 1 > _MAX_OBJ_INDEX:
        raise Error(
            "OBJ " + String(label) + " count exceeds the supported index range"
        )
    return True


def _parse_v_cursor(mut mesh: ObjMesh, mut cur: ObjLineCursor) raises:
    if (
        _parse_coordinates[3](mesh.positions, cur, "position")
        and cur.has_next()
    ):
        var r = cur._next_f32_at_pos()
        if cur.has_next():
            var g = cur._next_f32_at_pos()
            if cur.has_next():
                var b = cur._next_f32_at_pos()
                _push_color(mesh, r, g, b)


def _parse_vt_cursor(mut mesh: ObjMesh, mut cur: ObjLineCursor) raises:
    _ = _parse_coordinates[2](mesh.texcoords, cur, "texture coordinate")


def _parse_vn_cursor(mut mesh: ObjMesh, mut cur: ObjLineCursor) raises:
    _ = _parse_coordinates[3](mesh.normals, cur, "normal")


def _finish_face_parse(
    mut mesh: ObjMesh,
    mut state: _ObjParserState,
    index_start: Int,
    count: Int,
    is_line: Bool,
):
    if count >= (2 if is_line else 3):
        state.push_element_meta(mesh, count, is_line)
    else:
        mesh.indices.shrink(index_start)


def _parse_face_cursor(
    mut mesh: ObjMesh,
    mut state: _ObjParserState,
    mut cur: ObjLineCursor,
    is_line: Bool = False,
) raises:
    var index_start = len(mesh.indices)
    var count = 0
    var position_limit = ObjIndexLimit(mesh.position_count())
    var texcoord_limit = ObjIndexLimit(mesh.texcoord_count())
    var normal_limit = ObjIndexLimit(mesh.normal_count())

    cur.skip_ws()
    if cur.pos >= len(cur.bytes):
        _finish_face_parse(mesh, state, index_start, count, is_line)
        return

    var first = cur.next_first_face_index_at_token(
        position_limit,
        texcoord_limit,
        normal_limit,
    )
    mesh.indices.append(first.idx)
    count += 1

    def append_corners[shape: Int]() raises {imm, mut mesh, mut cur} -> Int:
        var appended = 0
        while cur.has_next():
            mesh.indices.append(
                _next_corner[shape](
                    cur, position_limit, texcoord_limit, normal_limit
                )
            )
            appended += 1
        return appended

    match first.shape:
        case 1:
            count += append_corners[1]()
        case 2:
            count += append_corners[2]()
        case 3:
            count += append_corners[3]()
        case 4:
            count += append_corners[4]()
        case _:
            return
    _finish_face_parse(mesh, state, index_start, count, is_line)


def _parse_obj_serial[
    Loader: TextAssetLoader
](path: String, text: StringSpan, loader: Loader) raises -> ObjMesh:
    var mesh = ObjMesh()
    var state = _ObjParserState()
    var est_elements = text.byte_length() / 15
    mesh.positions.reserve(est_elements * 3)
    mesh.texcoords.reserve(est_elements * 2)
    mesh.normals.reserve(est_elements * 3)
    mesh.indices.reserve(est_elements * 6)
    mesh.face_vertices.reserve(est_elements)
    mesh.face_materials.reserve(est_elements)

    var text_len = text.byte_length()
    var bytes = text.as_bytes()
    var line_start = 0
    var lines = _ObjLines(bytes, 0, len(bytes))

    try:
        while line_start < text_len:
            var line_end = lines.next_end()

            var cur = ObjLineCursor(bytes[line_start:line_end])
            var kind = _record_kind(cur)
            match kind:
                case 1:
                    _parse_v_cursor(mesh, cur)
                case 2:
                    _parse_vt_cursor(mesh, cur)
                case 3:
                    _parse_vn_cursor(mesh, cur)
                case 4 | 5:
                    _parse_face_cursor(mesh, state, cur, is_line=kind == 5)
                case 6:
                    state.begin_object(mesh, cur.joined_rest_of_line())
                case 7:
                    state.begin_group(mesh, cur.joined_rest_of_line())
                case 8:
                    var name = cur.joined_rest_of_line()
                    if name.byte_length() > 0:
                        state.ensure_material(mesh, name, fallback=True)
                case 9:
                    var name = cur.joined_rest_of_line()
                    if name.byte_length() > 0:
                        _read_mtl_file(mesh, path, name, loader)
                case _:
                    pass
            line_start = line_end + 1
    except error:
        state^.abort()
        raise error

    if len(mesh.colors) > 0:
        mesh.colors.resize(len(mesh.positions), fill=1.0)

    state^.finish(mesh)
    return mesh^
