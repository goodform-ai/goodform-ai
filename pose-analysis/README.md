# Squat analysis

This experiment measures a projected knee angle and elapsed time from a side view of one person performing squats. The client supplies landmarks. The analyzer has no model weights, third-party runtime dependencies, camera access, storage or network calls.

## Run locally

From this directory with Node 22.12 or newer, run `npm ci`, `npm run typecheck` and `npm test`. The tests use Node’s built-in TypeScript stripping and read the original squat test CSV in the parent repository. Run `python scripts/audit_legacy.py` to inspect the old split with the Python standard library.

The [Blender handoff](blender/README.md) covers the isolated rig test, optional Human Generator bone mapping and a versioned interchange format for synthetic clips.

The package exports a single TypeScript file. A separate client can copy `src/squat.ts` directly and record its upstream commit. Keep algorithm changes and tests here, then copy the tested source again.

## Integrate

```ts
import { createSquatAnalyzer } from './src/squat';

const analyzer = createSquatAnalyzer();

// Once per new frame, including frames with no detected pose.
const frame = analyzer.update(result.landmarks[0] ?? [], video.currentTime * 1000,
  video.videoWidth, video.videoHeight);
if (frame.rep) console.log(frame.rep);
```

- Use an upright image with square pixels. Supply the 33 normalized MediaPipe pose landmarks in **source image** coordinates and the source dimensions before display cropping or CSS transforms. Horizontal mirroring leaves the angle unchanged.
- Start standing, with one full leg visible from hip through ankle. Keep the camera fixed and side-on. The caller controls subject selection and framing. This code cannot identify the exercise or camera view.
- Feed increasing frame timestamps in milliseconds. For prerecorded clips use video time so playback speed does not change the measured durations. Call `reset()` when seeking, changing clips or changing subjects.
- The analyzer uses indices 23/25/27 for the left hip, knee and ankle, and 24/26/28 for the right. The minimum visibility across each triplet must be at least 0.5. Unknown visibility, clipped points, very short projected segments and an ankle above the knee are rejected. The strongest usable side at descent is locked through the cycle.
- A `tracking` phase indicates an unusable frame or a missing standing baseline. A null knee angle means no estimate for that sample. A backwards timestamp or gap over 500 ms between usable frames abandons the cycle. No frame interpolation is performed.

## Measurements

The knee angle is the interior hip–knee–ankle angle in image pixels, rounded to degrees. A straight leg projects near 180°. Smaller values indicate more apparent bend. This value depends on perspective and landmark error. It does not establish squat depth, safety, pain, diagnosis or technique quality.

A standing sample (≥160°) arms the counter. A drop below 150° starts a cycle timed from the previous standing sample. Two consecutive usable samples at or below 120° and at least 500 ms from start to standing return confirm a rep. A rise more than 8° above the running minimum indicates ascent. These are initial engineering heuristics. A partial, fast or poorly tracked rep can be missed and another movement can match this pattern.

`frame.rep` is emitted once at the standing return. It contains the tracked side, minimum observed angle, start, first minimum and end timestamps, plus descent and ascent durations. A hold at the minimum contributes to the second interval. A noisy frame can shift that boundary. Compare the measurements against manually marked footage before making coaching claims.

## Original data

The two TensorFlow.js graph signatures in `python_keras_model/models` differ. The top-level `model.json` accepts 51 values per pose, while `squat_model/tfjs_model/model.json` accepts 24. Both output two scores. The later squat CSV retains eight MoveNet points with two coordinates and a score each. The historical Keras output layer uses the number of classes supplied by the dataset.

The saved squat data has 6,478 training and 1,614 test stills. The two labels collapse five filename variants (`narrow`, `wide`, `back`, `knee`, `back-and-knee`). The audit finds no identical train/test paths, but 1,557 test rows share a class, body preset, camera and variant with training rows at other focal lengths. Preserve the original labels as provenance. Recheck the pose definitions before using variants as independent training targets.

The geometry test adapts only the triplet coordinates and substitutes MoveNet scores for visibility to exercise the input gate. For each accepted projection, it checks the angle against an independent cosine-rule calculation in original pixels. These static renders cannot establish real-world detection accuracy, rep counts or timing. Use person- and motion-disjoint video clips for those tests.
