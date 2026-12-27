export interface Landmark {
  x: number;
  y: number;
  visibility?: number;
}

type Side = 'left' | 'right';

export interface SquatRep {
  startMs: number;
  bottomMs: number;
  endMs: number;
  minKneeAngle: number;
  descentMs: number;
  ascentMs: number;
  side: Side;
}

export interface SquatFrame {
  phase: 'tracking' | 'standing' | 'descending' | 'bottom' | 'ascending';
  kneeAngle: number | null;
  side: Side | null;
  rep: SquatRep | null;
}

const STANDING = 160;
const LEAVE_STANDING = 150;
const BENT = 120;
const RISE_FROM_MINIMUM = 8;
const MAX_GAP_MS = 500;
const MIN_REP_MS = 500;

function measureLeg(points: readonly Landmark[], width: number, height: number, side: Side) {
  const index = side === 'left' ? 23 : 24;
  const hip = points[index];
  const knee = points[index + 2];
  const ankle = points[index + 4];
  if (!hip || !knee || !ankle) return null;

  let confidence = 1;
  for (const point of [hip, knee, ankle]) {
    const visibility = point.visibility ?? 0;
    if (!Number.isFinite(visibility) || visibility < 0.5 || visibility > 1) return null;
    confidence = Math.min(confidence, visibility);
    if (!Number.isFinite(point.x) || !Number.isFinite(point.y)) return null;
    if (point.x < 0 || point.x > 1 || point.y < 0 || point.y > 1) return null;
  }

  // Convert both axes to pixels before taking the angle at the knee.
  const hx = (hip.x - knee.x) * width;
  const hy = (hip.y - knee.y) * height;
  const ax = (ankle.x - knee.x) * width;
  const ay = (ankle.y - knee.y) * height;
  const minLength = Math.min(width, height) * 0.04;
  if (ay <= 0 || Math.hypot(hx, hy) < minLength || Math.hypot(ax, ay) < minLength) return null;

  const radians = Math.atan2(Math.abs(hx * ay - hy * ax), hx * ax + hy * ay);
  return { side, confidence, angle: Math.round(radians * 180 / Math.PI) };
}

interface Cycle {
  side: Side;
  startMs: number;
  bottomMs: number;
  minKneeAngle: number;
  bentFrames: number;
}

/** One analyzer per upright, side-on video stream. Pass [] when detection drops out. */
export function createSquatAnalyzer() {
  let lastSeenMs = -Infinity;
  let standingMs: number | null = null;
  let cycle: Cycle | null = null;

  function reset() {
    lastSeenMs = -Infinity;
    standingMs = null;
    cycle = null;
  }

  function update(
    landmarks: readonly Landmark[],
    timestampMs: number,
    width: number,
    height: number,
  ): SquatFrame {
    const frame: SquatFrame = { phase: 'tracking', kneeAngle: null, side: null, rep: null };
    const validSize = Number.isFinite(width) && Number.isFinite(height) && width > 0 && height > 0;
    if (!validSize || !Number.isFinite(timestampMs) || timestampMs < 0) {
      reset();
      return frame;
    }
    if (timestampMs < lastSeenMs || timestampMs - lastSeenMs > MAX_GAP_MS) reset();
    if (timestampMs === lastSeenMs) return frame;

    // Switching legs halfway through a rep can create a false change in angle.
    const left = cycle?.side === 'right' ? null : measureLeg(landmarks, width, height, 'left');
    const right = cycle?.side === 'left' ? null : measureLeg(landmarks, width, height, 'right');
    const leg = right && (!left || right.confidence > left.confidence) ? right : left;
    if (!leg) return frame;

    lastSeenMs = timestampMs;
    const { side, angle } = leg;
    frame.side = side;
    frame.kneeAngle = angle;

    if (angle >= STANDING) {
      if (cycle && cycle.bentFrames >= 2 && timestampMs - cycle.startMs >= MIN_REP_MS) {
        frame.rep = {
          side,
          startMs: cycle.startMs,
          bottomMs: cycle.bottomMs,
          endMs: timestampMs,
          minKneeAngle: cycle.minKneeAngle,
          descentMs: cycle.bottomMs - cycle.startMs,
          ascentMs: timestampMs - cycle.bottomMs,
        };
      }
      cycle = null;
      standingMs = timestampMs;
      frame.phase = 'standing';
      return frame;
    }

    if (standingMs === null) return frame;
    if (!cycle && angle >= LEAVE_STANDING) {
      standingMs = timestampMs;
      frame.phase = 'standing';
      return frame;
    }

    cycle ??= { side, startMs: standingMs, bottomMs: timestampMs, minKneeAngle: angle, bentFrames: 0 };
    // A lone low estimate followed by a rebound is insufficient evidence of a bend.
    if (cycle.bentFrames === 1 && angle > BENT) cycle.bentFrames = 0;
    if (cycle.bentFrames === 0 || angle < cycle.minKneeAngle) {
      cycle.minKneeAngle = angle;
      cycle.bottomMs = timestampMs;
    }
    if (angle <= BENT) cycle.bentFrames++;

    if (cycle.bentFrames === 0) frame.phase = 'descending';
    else if (angle <= cycle.minKneeAngle + RISE_FROM_MINIMUM) frame.phase = 'bottom';
    else frame.phase = 'ascending';
    return frame;
  }

  return { update, reset };
}
