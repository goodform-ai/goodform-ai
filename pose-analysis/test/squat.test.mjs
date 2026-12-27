import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createSquatAnalyzer } from '../src/squat.ts';

const width = 1280;
const height = 720;

function pose(angle, { w = width, h = height, mirror = false, side = 'left', visibility = 1 } = {}) {
  const points = Array(33);
  const hip = side === 'left' ? 23 : 24;
  const radius = Math.min(w, h) / 4;
  const radians = angle * Math.PI / 180;
  points[hip] = {
    x: 0.5 + (mirror ? -1 : 1) * Math.sin(radians) * radius / w,
    y: 0.5 + Math.cos(radians) * radius / h,
    visibility,
  };
  points[hip + 2] = { x: 0.5, y: 0.5, visibility };
  points[hip + 4] = { x: 0.5, y: 0.5 + radius / h, visibility };
  return points;
}

function simulate(angles, stepMs = 200) {
  const analyzer = createSquatAnalyzer();
  return angles.map((angle, i) => analyzer.update(pose(angle), i * stepMs, width, height));
}

test('reports the two movement intervals once per completed cycle', () => {
  const frames = simulate([170, 155, 140, 119, 82, 85, 110, 150, 170, 170, 130, 100, 115, 170]);
  assert.deepEqual(frames.slice(0, 9).map(f => f.phase), [
    'standing', 'standing', 'descending', 'bottom', 'bottom', 'bottom',
    'ascending', 'ascending', 'standing',
  ]);
  const reps = frames.map(f => f.rep).filter(Boolean);
  assert.equal(reps.length, 2);
  assert.deepEqual(reps[0], {
    startMs: 200, bottomMs: 800, endMs: 1600,
    descentMs: 600, ascentMs: 800, minKneeAngle: 82, side: 'left',
  });
  assert.equal(reps[1].startMs, 1800);
  assert.equal(reps[1].minKneeAngle, 100);
});

test('measures projected angles in pixels regardless of aspect or mirroring', () => {
  for (const [w, h] of [[1920, 1080], [720, 1280], [640, 640]]) {
    for (const mirror of [true, false]) {
      for (const angle of [58, 92, 120, 140, 180]) {
        const frame = createSquatAnalyzer().update(pose(angle, { w, h, mirror }), 0, w, h);
        assert.equal(frame.kneeAngle, angle);
      }
    }
  }
});

test('skips partial cycles, small bends, a single bad sample and implausibly fast motion', () => {
  for (const angles of [
    [90, 100, 130, 170],
    [170, 150, 120, 95],
    [160, 159, 161, 150, 130, 121, 155, 160],
    [175, 141, 65, 146, 168],
    [175, 143, 85, 145, 77, 168],
  ]) {
    assert.ok(simulate(angles).every(f => f.rep === null));
  }
  assert.ok(simulate([170, 120, 105, 170], 50).every(f => f.rep === null));
});

test('a dropped or repeated frame cannot confirm a bend by itself', () => {
  const analyzer = createSquatAnalyzer();
  analyzer.update(pose(170), 0, width, height);
  analyzer.update(pose(94), 200, width, height);
  analyzer.update(pose(94), 200, width, height);
  analyzer.update([], 400, width, height);
  assert.equal(analyzer.update(pose(170), 600, width, height).rep, null);
});

test('selects the most visible leg and keeps it through a brief occlusion', () => {
  const analyzer = createSquatAnalyzer();
  function both(angle, leftScore, rightScore) {
    return Object.assign(pose(170, { visibility: leftScore }), pose(angle, {
      side: 'right', visibility: rightScore,
    }));
  }
  const feed = (ms, ...args) => analyzer.update(both(...args), ms, width, height);
  assert.equal(feed(0, 170, 0.6, 0.8).side, 'right');
  assert.equal(feed(200, 120, 0.6, 0.8).side, 'right');
  assert.equal(feed(400, 95, 1, 0.1).kneeAngle, null);
  assert.equal(feed(600, 100, 1, 0.6).side, 'right');
  const { rep } = feed(800, 167, 1, 0.7);
  assert.equal(rep.side, 'right');
  assert.equal(rep.minKneeAngle, 100);
});

test('does not join motion across missing frames, seeks or reset()', () => {
  for (const interruption of ['gap', 'seek', 'reset']) {
    const analyzer = createSquatAnalyzer();
    const feed = (angle, ms) => analyzer.update(pose(angle), ms, width, height);
    feed(170, 0);
    feed(120, 200);
    feed(90, 400);
    if (interruption === 'gap') analyzer.update([], 850, width, height);
    if (interruption === 'seek') feed(110, 100);
    if (interruption === 'reset') analyzer.reset();
    assert.equal(feed(170, interruption === 'gap' ? 950 : 600).rep, null);
  }
});

test('rejects malformed, hidden, out-of-frame or degenerate landmarks', () => {
  const analyzer = createSquatAnalyzer();
  const empty = { phase: 'tracking', kneeAngle: null, side: null, rep: null };
  for (const hip of [
    undefined, { x: 0.5, y: 0.3 }, { x: 0.5, y: 0.3, visibility: 0.49 },
    { x: NaN, y: 0.5, visibility: 1 }, { x: 0.5, y: -0.1, visibility: 1 },
    { x: 0.5, y: 0.5, visibility: 1 },
  ]) {
    const points = pose(175);
    points[23] = hip;
    assert.deepEqual(analyzer.update(points, 0, width, height), empty);
  }
  assert.deepEqual(analyzer.update([], 10, width, height), empty);
  assert.deepEqual(analyzer.update(pose(170), 20, 0, height), empty);
  assert.deepEqual(analyzer.update(pose(170), NaN, width, height), empty);
});

test('checks measured angles against the cosine rule on legacy MoveNet test stills', t => {
  const file = new URL('../../python_keras_model/data/squat/squat_keypoint_data/test_data.csv', import.meta.url);
  const [header, ...rows] = readFileSync(file, 'utf8').trim().split(/\r?\n/);
  const columns = header.split(',');
  const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  let measured = 0;
  for (const row of rows) {
    const values = row.split(',');
    const read = key => Number(values[columns.indexOf(key)]);
    const pixels = Array(33);
    for (const [i, joint] of ['LEFT_HIP', 'RIGHT_HIP', 'LEFT_KNEE', 'RIGHT_KNEE', 'LEFT_ANKLE', 'RIGHT_ANKLE'].entries()) {
      pixels[23 + i] = { x: read(joint + '_x'), y: read(joint + '_y'), visibility: read(joint + '_score') };
    }
    const normalized = pixels.map(p => ({ ...p, x: p.x / 1920, y: p.y / 1080 }));
    const frame = createSquatAnalyzer().update(normalized, 0, 1920, 1080);
    assert.equal(frame.rep, null);
    if (frame.side === null) continue;
    const hip = frame.side === 'left' ? 23 : 24;
    const a = distance(pixels[hip], pixels[hip + 2]);
    const b = distance(pixels[hip + 2], pixels[hip + 4]);
    const c = distance(pixels[hip], pixels[hip + 4]);
    const cos = (a * a + b * b - c * c) / (2 * a * b);
    const angle = Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI;
    assert.equal(frame.kneeAngle, Math.round(angle));
    measured++;
  }
  assert.ok(measured > 0);
  t.diagnostic(`Verified ${measured} projected angles in ${rows.length} static test images`);
});
