"""Geometry-owned emission, independent of the surface scattering material."""

from bajo.core.color import Color
from bajo.rt.spectrum_sources import NO_SPECTRUM
from bajo.rt.material_types import (
    Emissive,
    PrimitiveId,
)


@fieldwise_init
struct AreaEmitter(Copyable, Writable):
    var radiance = Color(0.0)
    var two_sided: Bool = False
    var spectrum: UInt32 = NO_SPECTRUM

    def validate(self) raises:
        Emissive(self.radiance).validate()


struct SceneEmission(Defaultable):
    var records: Dict[UInt32, AreaEmitter]

    def validate(self, spheres: Int, triangles: Int, instances: Int) raises:
        for entry in self.records.items():
            var primitive = PrimitiveId(entry.key)
            var count = 0
            match primitive.kind():
                case .sphere:
                    count = spheres
                case .triangle:
                    count = triangles
                case .triangle_instance:
                    count = instances
                case .unknown:
                    pass
            if primitive.index() >= UInt32(count):
                raise Error("emission primitive index is out of range")
            entry.value.validate()
