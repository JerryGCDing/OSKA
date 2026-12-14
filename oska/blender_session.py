"""A Blender scene holding one reconstruction, rendering the six faces of the animal's bounding
box.

**This module runs on the far side of a process boundary.** It imports `bpy`, which exists
only in the environment `SAM3D_PYTHON` names (Python 3.11); the agent runs on Python 3.12 and
never imports this. See `paths.py` for why.

The session holds the mesh, flat lighting, an orthographic camera aimed along one axis of the
animal frame with a fixed up-vector, and makes one render per face. Markers are drawn in 2D by
the agent's side from the camera each render returns (`render_side`), rays through a face's
pixels are cast on that side from the same record, and every look is a crop.

The world frame -- the source camera's, Z-up, object at the origin -- is derived in `frame.py`.
"""

import numpy as np

import bpy
import mathutils

from .frame import Reconstruction

#: The backdrop camera rays see: dark, so a tan animal does not blend into it. Display sRGB.
BACKDROP = (0.37, 0.38, 0.40)

#: Padding around the fitted span of a face render, as a factor on the framed width.
FIT_PAD = 1.12


def _look_at(direction_to_camera, up):
    """Camera orientation (columns right, up, back) for a camera on `direction` facing the origin."""
    back = np.asarray(direction_to_camera, float)
    back = back / np.linalg.norm(back)
    right = np.cross(np.asarray(up, float), back)
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(back, right), back], axis=1)


class BlenderSession:
    """One reconstruction, one scene, held open across many render requests."""

    def __init__(self, npz_path, samples=48):
        r = Reconstruction(npz_path)
        self.world, self.F, self.C = r.world, r.F, r.C
        self.H, self.W = r.H, r.W
        self.extent = r.extent
        #: The animal frame (body.BodyFrame), once the plan has fixed its signs.
        self.body = None
        self._build()
        self.scene.cycles.samples = samples

    # -- scene ---------------------------------------------------------------------------

    def _build(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene = bpy.context.scene
        sc = self.scene

        me = bpy.data.meshes.new("recon")
        me.from_pydata(self.world.tolist(), [], self.F.tolist())
        me.update()
        me.shade_smooth()
        me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT").data.foreach_set(
            "color", self.C.astype(np.float32).ravel()
        )
        mat = bpy.data.materials.new("vcol")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.65
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.layer_name = "Col"
        nt.links.new(vc.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
        me.materials.append(mat)
        self.mesh_obj = bpy.data.objects.new("recon", me)
        bpy.context.collection.objects.link(self.mesh_obj)

        # Lighting is deliberately flat and from every side: the agent is reading detail, so
        # a dark side is lost information. The world lights the object and is the backdrop
        # the camera sees; those want opposite values, so they are split on ray type.
        sc.world = bpy.data.worlds.new("World")
        sc.world.use_nodes = True
        wt = sc.world.node_tree
        env = wt.nodes["Background"]
        env.inputs[0].default_value = (0.60, 0.62, 0.66, 1)
        env.inputs[1].default_value = 1.15
        backdrop = wt.nodes.new("ShaderNodeBackground")
        backdrop.inputs[0].default_value = (*_linear(BACKDROP), 1)
        backdrop.inputs[1].default_value = 1.0
        mix = wt.nodes.new("ShaderNodeMixShader")
        ray = wt.nodes.new("ShaderNodeLightPath")
        wt.links.new(ray.outputs["Is Camera Ray"], mix.inputs[0])
        wt.links.new(env.outputs[0], mix.inputs[1])
        wt.links.new(backdrop.outputs[0], mix.inputs[2])
        wt.links.new(mix.outputs[0], wt.nodes["World Output"].inputs["Surface"])
        for vec, energy in (((1, 1, 1), 2.0), ((-1, -0.6, 0.8), 1.4), ((0.2, -1, -0.7), 1.2)):
            light = bpy.data.lights.new(f"sun{energy}", type="SUN")
            light.energy = energy
            obj = bpy.data.objects.new(light.name, light)
            obj.rotation_euler = mathutils.Vector(vec).to_track_quat("-Z", "Y").to_euler()
            bpy.context.collection.objects.link(obj)

        cam = bpy.data.cameras.new("cam")
        cam.sensor_fit = "HORIZONTAL"
        cam.sensor_width = 36.0
        cam.clip_start = 0.001
        cam.clip_end = 100.0
        cam.type = "ORTHO"
        self.cam_obj = bpy.data.objects.new("cam", cam)
        bpy.context.collection.objects.link(self.cam_obj)
        sc.camera = self.cam_obj
        sc.render.resolution_x, sc.render.resolution_y = self.W, self.H
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGB"
        sc.render.engine = "CYCLES"
        sc.cycles.device = "CPU"
        # `Standard`, not AgX: the render is a readout, not a photograph.
        sc.view_settings.view_transform = "Standard"

    # -- the animal frame ------------------------------------------------------------------

    def set_body(self, anterior, dorsal):
        """Fix the animal frame. Computed by the agent's side
        (`body.from_reconstruction`) and handed over as two vectors."""
        from .body import BodyFrame
        self.body = BodyFrame(anterior, dorsal, source="client")
        return {"anterior": self.body.anterior.tolist(), "dorsal": self.body.dorsal.tolist(),
                "left": self.body.left.tolist()}

    def face_camera(self, side, width, height):
        """The orthographic camera for one face of the animal's bounding box: on `side`,
        up-vector dorsal for the four side-on views and anterior for dorsal and ventral,
        framed to the whole body at `width` x `height`. Pure arithmetic, no render."""
        if self.body is None:
            raise RuntimeError("no animal frame yet; the plan's frame fixes it (set_body)")
        d = self.body.axis(side)
        up = self.body.anterior if side in ("dorsal", "ventral") else self.body.dorsal
        C = _look_at(d, up=up)
        right, up_v, back = C[:, 0], C[:, 1], C[:, 2]
        span_x = float(np.ptp(self.world @ right))
        span_y = float(np.ptp(self.world @ up_v))
        ortho = FIT_PAD * max(span_x, span_y * width / height)
        return {"side": side, "right": right.tolist(), "up": up_v.tolist(), "back": back.tolist(),
                "center": [0.0, 0.0, 0.0], "distance": float(self.extent * 3.0),
                "ortho": float(ortho), "width": int(width), "height": int(height)}

    def render_side(self, side, path, width, height):
        """Render one face: the mesh alone, orthographic, from the camera
        `face_camera` gives. Returns that camera record with the path; the agent's side
        projects markers into the frame and casts rays through its pixels from it."""
        cam = self.face_camera(side, width, height)
        sc = self.scene
        C = np.stack([cam["right"], cam["up"], cam["back"]], axis=1)
        p = np.asarray(cam["center"]) + np.asarray(cam["back"]) * cam["distance"]
        self.cam_obj.matrix_world = mathutils.Matrix(
            [[*C[0], p[0]], [*C[1], p[1]], [*C[2], p[2]], [0, 0, 0, 1]])
        self.cam_obj.data.type = "ORTHO"
        self.cam_obj.data.shift_x = self.cam_obj.data.shift_y = 0.0
        self.cam_obj.data.ortho_scale = cam["ortho"]
        old = (sc.render.resolution_x, sc.render.resolution_y)
        sc.render.resolution_x, sc.render.resolution_y = int(width), int(height)
        sc.render.resolution_percentage = 100
        bpy.context.view_layer.update()
        try:
            sc.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
        finally:
            sc.render.resolution_x, sc.render.resolution_y = old
        return {**cam, "path": str(path)}


def _linear(rgb):
    """Display sRGB (0-1) -> scene-linear, the inverse of the `Standard` view transform."""
    return tuple(((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in rgb)
