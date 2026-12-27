"""Export projected rig joints from a Blender scene without rendering or saving it."""

import argparse
import json
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view


DEFAULT_BONES = {
    "leftThigh": "thigh.L",
    "leftShin": "shin.L",
    "rightThigh": "thigh.R",
    "rightShin": "shin.R",
}


def project(scene, camera, position):
    point = world_to_camera_view(scene, camera, position)
    if point.z <= 0 or not (0 <= point.x <= 1 and 0 <= point.y <= 1):
        return None
    return {"x": point.x, "y": 1 - point.y}


def sample_joints(scene, rig, camera, bones):
    graph = bpy.context.evaluated_depsgraph_get()
    rig = rig.evaluated_get(graph)
    camera = camera.evaluated_get(graph)
    result = {}
    for side in ("left", "right"):
        thigh = rig.pose.bones[bones[side + "Thigh"]]
        shin = rig.pose.bones[bones[side + "Shin"]]
        for joint, point in (("Hip", thigh.head), ("Knee", shin.head), ("Ankle", shin.tail)):
            result[side + joint] = project(scene, camera, rig.matrix_world @ point)
    return result


def export(args):
    scene = bpy.context.scene
    rig = scene.objects.get(args.rig)
    camera = scene.objects.get(args.camera)
    if not rig or rig.type != "ARMATURE":
        raise ValueError("Supply the name of an armature object in the active scene")
    if not camera or camera.type != "CAMERA" or camera.data.type not in {"PERSP", "ORTHO"}:
        raise ValueError("Supply a perspective or orthographic camera in the active scene")

    bones = json.loads(args.bones.read_text(encoding="utf-8")) if args.bones else DEFAULT_BONES
    if bones.keys() != DEFAULT_BONES.keys() or len(set(bones.values())) != 4:
        raise ValueError(f"Expected a distinct bone name for each of {list(DEFAULT_BONES)}")
    missing = set(bones.values()) - set(rig.pose.bones.keys())
    if missing:
        raise ValueError(f"Missing pose bones {sorted(missing)}. Check --bones mapping")

    render = scene.render
    if render.pixel_aspect_x != render.pixel_aspect_y or render.use_border:
        raise ValueError("Use a full camera frame with square pixels")
    if args.out.exists():
        raise FileExistsError(args.out)

    frames = []
    original_frame, subframe = scene.frame_current, scene.frame_subframe
    try:
        for frame in range(scene.frame_start, scene.frame_end + 1):
            scene.frame_set(frame)
            frames.append({
                "timestampMs": (frame - scene.frame_start) * 1000 * render.fps_base / render.fps,
                "joints": sample_joints(scene, rig, camera, bones),
            })
    finally:
        scene.frame_set(original_frame, subframe=subframe)

    clip = {
        "schema": "goodform.rig-projection.v1",
        "clipId": args.clip_id,
        "subjectId": args.subject_id,
        "motionId": args.motion_id,
        "width": render.resolution_x * render.resolution_percentage // 100,
        "height": render.resolution_y * render.resolution_percentage // 100,
        "frames": frames,
    }
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(clip, output, allow_nan=False)
    print(f"Exported {len(frames)} rig frames to {args.out}")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rig", required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--bones", type=Path, help="JSON bone-name mapping")
    parser.add_argument("--subject-id", required=True)
    parser.add_argument("--motion-id", required=True)
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    if "--" not in sys.argv:
        raise ValueError("Pass export arguments after Blender's -- separator")
    export(parse_args(sys.argv[sys.argv.index("--") + 1:]))
