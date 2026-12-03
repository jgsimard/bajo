"""Equivalent shared-object and explicitly placed PBRT geometry."""

comptime instance_header = """Film "rgb" "integer xresolution" 8 "integer yresolution" 6
Sampler "independent" "integer pixelsamples" 4
PixelFilter "box"
LookAt 0 0 6 0 0 0 0 1 0
Camera "perspective" "float fov" 45
WorldBegin
"""

comptime instance_triangle = """Shape "trianglemesh"
 "point3 P" [-1 -1 0 1 -1 0 0 1 0]
 "normal N" [.6 0 .8 .6 0 .8 .6 0 .8]
 "point2 uv" [0 0 1 0 .5 1]
"""

comptime object_scene = (
    instance_header
    + 'ObjectBegin "patch"\n'
    + instance_triangle
    + "ObjectEnd\nAttributeBegin\nTranslate -1.5 0 0\nScale 1 2 1\n"
    'ObjectInstance "patch"\nAttributeEnd\nTranslate 1.5 0 0\nScale -1 1 2\n'
    'ObjectInstance "patch"\n'
)

comptime expanded_scene = (
    instance_header
    + "AttributeBegin\nTranslate -1.5 0 0\nScale 1 2 1\n"
    + instance_triangle
    + "AttributeEnd\nTranslate 1.5 0 0\nScale -1 1 2\n"
    + instance_triangle
)
