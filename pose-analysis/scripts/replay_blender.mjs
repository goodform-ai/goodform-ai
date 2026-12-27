import { readFileSync } from 'node:fs';
import { createSquatAnalyzer } from '../src/squat.ts';

const path = process.argv[2];
if (!path) throw new Error('Supply a rig projection JSON file');
const clip = JSON.parse(readFileSync(path, 'utf8'));
if (clip.schema !== 'goodform.rig-projection.v1') throw new Error('Unsupported rig projection schema');

const analyzer = createSquatAnalyzer();
const reps = [];
const joints = ['leftHip', 'rightHip', 'leftKnee', 'rightKnee', 'leftAnkle', 'rightAnkle'];
for (const frame of clip.frames) {
  const points = Array(33);
  for (const [index, name] of joints.entries()) {
    const point = frame.joints[name];
    // Deliberately assume perfect tracking for a geometry-only replay.
    if (point) points[23 + index] = { ...point, visibility: 1 };
  }
  const { rep } = analyzer.update(points, frame.timestampMs, clip.width, clip.height);
  if (rep) reps.push(rep);
}
console.log(JSON.stringify({ source: 'rig-projection', clipId: clip.clipId, reps }, null, 2));
