"""Isolated Blender integration test. The synthetic rig is never saved."""

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

if not bpy.app.background or "--factory-startup" not in sys.argv or bpy.data.filepath:
    raise RuntimeError("Run this test in background with --factory-startup and no scene file")

sys.path.insert(0, str(Path(__file__).parent))
from export_squat import export, parse_args


ANGLES = [170, 140, 110, 90, 110, 140, 170]


def fixture():
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, len(ANGLES)
    scene.render.fps = 5
    scene.render.fps_base = 1
    scene.render.resolution_x, scene.render.resolution_y = 1280, 720
    scene.render.resolution_percentage = 100
    bpy.ops.object.camera_add(location=(0, -3, 0), rotation=(math.pi / 2, 0, 0))
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2.5

    rig = bpy.data.objects.new("Synthetic", bpy.data.armatures.new("TestLegs"))
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for side, y in (("L", 0.1), ("R", -0.1)):
        thigh = rig.data.edit_bones.new("thigh." + side)
        shin = rig.data.edit_bones.new("shin." + side)
        thigh.head, thigh.tail = (0, y, 0.5), (0, y, 0)
        shin.head, shin.tail = (0, y, 0), (0, y, -0.5)
    bpy.ops.object.mode_set(mode="POSE")
    for side in ("L", "R"):
        thigh = rig.pose.bones["thigh." + side]
        knee = Vector(thigh.bone.tail_local)
        for frame, degrees in enumerate(ANGLES, start=1):
            rotation = Matrix.Rotation(math.radians(degrees - 180), 4, "Y")
            # Rotate each thigh around its knee while the shin stays vertical.
            thigh.matrix = Matrix.Translation(knee) @ rotation @ Matrix.Translation(-knee) @ thigh.bone.matrix_local
            thigh.keyframe_insert(data_path="location", frame=frame)
            thigh.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig, camera


rig, camera = fixture()
args = parse_args([
    "--rig", rig.name, "--camera", camera.name,
    "--subject-id", "fixture", "--motion-id", "bend", "--clip-id", "ortho",
    "--out", sys.argv[sys.argv.index("--") + 1],
])
scene = bpy.context.scene
scene.frame_set(3, subframe=0.5)
export(args)
assert scene.frame_current == 3 and scene.frame_subframe == 0.5
clip = json.loads(args.out.read_text(encoding="utf-8"))
assert [f["timestampMs"] for f in clip["frames"]] == list(range(0, 1201, 200))
for frame, expected in zip(clip["frames"], ANGLES):
    points = frame["joints"]
    for side in ("left", "right"):
        hip, knee, ankle = [points[side + name] for name in ("Hip", "Knee", "Ankle")]
        assert ankle["y"] > knee["y"]
        dx = (hip["x"] - knee["x"]) * clip["width"]
        dy = (hip["y"] - knee["y"]) * clip["height"]
        assert abs(math.degrees(math.atan2(abs(dx), dy)) - expected) < 0.01
try:
    export(args)
except FileExistsError:
    print("Passed projection, timing, frame restoration and overwrite checks")
else:
    raise AssertionError("Refused overwrite expected")
