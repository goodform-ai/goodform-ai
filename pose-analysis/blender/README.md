# Blender handoff

The first training task is to check **one side-view clip** against the current analyzer. Use a private copy of a rig and a short baked animation that starts standing, bends and returns to standing. Keep the source scene, rendered footage and raw tracking results outside version control. `blender/private/` is ignored.

The original [renderer](../../blender_training_data_utils/main.py) changes the active scene, scales preset body types, creates cameras and renders stills to a machine-specific directory. This separate exporter only samples existing animation and camera transforms. It restores the original frame and subframe and refuses to overwrite existing output. No rig, add-on, model weights or scene file is included.

## Reproduce the isolated check

Run from `pose-analysis` in PowerShell. Adjust the Blender location if needed.

```powershell
$blender = "$env:LOCALAPPDATA\Programs\Blender Foundation\Blender 5.3\blender.exe"
$out = Join-Path $env:TEMP ("goodform-" + [guid]::NewGuid() + ".json")
& $blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python blender/test_export.py -- $out
if ($LASTEXITCODE -ne 0) { throw "Blender fixture failed" }
node --experimental-strip-types scripts/replay_blender.mjs $out
```

The test builds a disposable two-leg armature without loading user files or requiring Human Generator. It checks seven samples on each leg, timestamp conversion, original frame restoration and overwrite protection. In Blender 5.3.1, replay returned one rep with a 90° minimum at 600 ms and a 1,200 ms total duration. This controlled motion tests projection and timing only.

## Check an actual rig

1. Inspect the active scene and verify its armature object, camera and pose bone names. The defaults come from the old renderer. Confirm **deformation** bone endpoints against the mesh, especially when the rig has control, twist or segmented bones. Ensure the thigh head marks the hip, the shin head marks the knee and the shin tail marks the ankle.
2. Set the private scene copy to a full uncropped view, square pixels and a fixed perspective or orthographic camera. Use a short frame range at the intended frame rate. Bake any motion that depends on add-ons or drivers so the isolated session can evaluate it without running scene scripts.
3. If names differ, pass `--bones blender/private/bones.json` after the separator. Provide exactly these four mapping keys and use the actual rig names as values.

```json
{
  "leftThigh": "thigh.L",
  "leftShin": "shin.L",
  "rightThigh": "thigh.R",
  "rightShin": "shin.R"
}
```

4. Substitute the actual private scene path and object names below. Use pseudonymous subject and motion IDs. Give each camera take a distinct clip ID. Choose a fresh output name for every run.

```powershell
& $blender --background --factory-startup --disable-autoexec blender/private/squat.blend --python-exit-code 1 --python blender/export_squat.py -- --rig "HG_Jamie" --camera "Camera1" --subject-id "body01" --motion-id "squat01" --clip-id "body01-squat01-side" --out blender/private/side.json
if ($LASTEXITCODE -ne 0) { throw "Rig export failed" }
node --experimental-strip-types scripts/replay_blender.mjs blender/private/side.json
```

5. Overlay the six projected joints on the first, bottom and last rendered frames. Then process the same rendered clip with the application's pose detector and compare landmark positions, dropouts, rep boundaries and angles with the rig replay. Record systematic offsets before scaling up. Keep projected reference and detector outputs separate.

## Interchange contract

`goodform.rig-projection.v1` contains `schema`, `clipId`, `subjectId`, `motionId`, integer pixel dimensions `width` and `height`, and chronological `frames`. Each frame includes `timestampMs` from zero and a `joints` object. All integer frames from the scene start through end are sampled. The exporter uses the scene FPS and FPS base.

| Rig point | Left key / replay index | Right key / replay index |
| --- | --- | --- |
| Thigh head | leftHip / 23 | rightHip / 24 |
| Shin head | leftKnee / 25 | rightKnee / 26 |
| Shin tail | leftAnkle / 27 | rightAnkle / 28 |

The exporter transforms evaluated pose bones to world space and projects through the camera using [Blender's camera utility](https://docs.blender.org/api/5.2/bpy_extras.object_utils.html). Each point has normalized `x` and `y` measured from the **top left**. A point outside the projected image or behind the camera is null. No occlusion test, detector confidence, mesh landmarks, crop, lens distortion or postprocessing is inferred. The replay script assigns visibility 1 to every available rig point solely to exercise geometry. Keep this substitution out of production inference and training labels.

## Before training

Define motion families before splitting the data. All views, crops, focal lengths, mirrored takes and retimings of a motion should stay together. Reserve separate subjects **and** motion families for evaluation. If the same animation was retargeted to every rig, create new held-out motions and bodies first. Use explicit independent annotations for observations that can coexist and mark unobservable features unknown. Keep a separate consented real-video evaluation set for device and camera variability. Geometry checks alone cannot establish real-world performance.
