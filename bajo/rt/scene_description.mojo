"""Backend-neutral authored scene and render inputs."""
from std.memory import MutOpaquePointer

from bajo.core.camera import Camera
from bajo.rt.render_types import RenderSettings
from bajo.rt.material_types import Integrator
from bajo.rt.scene_data import SceneData


struct SceneDescription:
    """Complete frontend output from which either backend can prepare.

    `data` is the acceleration/material input, while `camera`, `settings`, and
    `integrator` remain render inputs. Preparing one backend never constructs
    or imports the other backend's owner.
    """

    var data: SceneData
    var camera: Camera
    var settings: RenderSettings
    var integrator: Integrator
    # Authored output name; interactive frontends need not write an image.
    var output_filename: String

    def __init__(
        out self,
        var data: SceneData,
        camera: Camera,
        settings: RenderSettings,
        integrator: Integrator,
        output_filename: String = "",
    ):
        self.data = data^
        self.camera = camera
        self.settings = settings.copy()
        self.integrator = integrator
        self.output_filename = output_filename

    def take_data(deinit self) -> SceneData:
        """Consume the description and return its neutral authoring data."""
        return self.data^
