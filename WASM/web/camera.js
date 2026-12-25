// Orbit camera in world units, OpenCV convention (x right, y down, z forward).
// initialPose() ports fdanyone/reconstruction/viewer/camera.py so the player
// opens on the same view as the official viewer.

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const length = (a) => Math.hypot(a[0], a[1], a[2]);
const normalize = (a) => scale(a, 1 / Math.max(length(a), 1e-12));

function solve3(m, v) {
  const det = (a) =>
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
    a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
    a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
  const base = det(m);
  if (Math.abs(base) < 1e-12) return null;
  return [0, 1, 2].map((column) => det(m.map((row, i) => row.map((value, j) => (j === column ? v[i] : value)))) / base);
}

function rotate(vector, axis, angle) {
  const c = Math.cos(angle), s = Math.sin(angle);
  return add(add(scale(vector, c), scale(cross(axis, vector), s)), scale(axis, dot(axis, vector) * (1 - c)));
}

export function initialPose(cameras) {
  // For a rigid w2c = [R | t]: position = -R^T t, optical axis = row 2 of R, image-down = row 1.
  const rigs = cameras.map(({ w2c }) => {
    const r = [w2c[0].slice(0, 3), w2c[1].slice(0, 3), w2c[2].slice(0, 3)];
    const t = [w2c[0][3], w2c[1][3], w2c[2][3]];
    const position = [0, 1, 2].map((i) => -(r[0][i] * t[0] + r[1][i] * t[1] + r[2][i] * t[2]));
    return { position, direction: r[2], down: r[1] };
  });
  // Least-squares intersection of the optical axes.
  const m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const v = [0, 0, 0];
  for (const { position, direction } of rigs)
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) {
        const value = (i === j ? 1 : 0) - direction[i] * direction[j];
        m[i][j] += value;
        v[i] += value * position[j];
      }
  const first = rigs[0];
  let target = solve3(m, v);
  let distance = target ? dot(sub(target, first.position), first.direction) : NaN;
  if (!Number.isFinite(distance) || distance < 1e-5) {
    const distances = target ? rigs.map((rig) => length(sub(rig.position, target))).sort((a, b) => a - b) : [1];
    distance = Math.max(distances[distances.length >> 1], 1);
  }
  target = add(first.position, scale(first.direction, distance));
  let up = scale(rigs.reduce((sum, rig) => add(sum, rig.down), [0, 0, 0]), -1 / rigs.length);
  up = length(up) < 1e-6 ? scale(first.down, -1) : normalize(up);
  if (Math.abs(dot(first.direction, up)) > 0.995) up = normalize(scale(first.down, -1));
  const camera = cameras[0];
  const fov = Math.min(100, Math.max(10, (2 * Math.atan(camera.height / (2 * camera.K[1][1])) * 180) / Math.PI));
  return { position: first.position, target, up, fov };
}

/** Rotation rows (right, down, forward), translation and intrinsics for a width x height image. */
export function viewOf(pose, width, height, spaceScale) {
  const forward = normalize(sub(pose.target, pose.position));
  const right = normalize(cross(forward, pose.up));
  const down = cross(forward, right);
  const position = scale(pose.position, 1 / spaceScale); // model units
  const focal = height / (2 * Math.tan((pose.fov * Math.PI) / 360));
  return {
    rows: [right, down, forward],
    translation: [-dot(right, position), -dot(down, position), -dot(forward, position)],
    position,
    focal: [focal, focal],
    center: [width / 2, height / 2],
  };
}

export function orbit(pose, dx, dy) {
  // Spherical coordinates about the gravity axis: dx turns, dy raises the camera.
  const offset = sub(pose.position, pose.target);
  const distance = length(offset);
  const height = dot(offset, pose.up);
  const flat = sub(offset, scale(pose.up, height));
  const heading = rotate(normalize(flat), pose.up, -dx);
  // Stop short of the poles so the horizon never flips.
  const limit = Math.PI / 2 - 0.02;
  const elevation = Math.max(-limit, Math.min(limit, Math.atan2(height, length(flat)) + dy));
  const next = add(scale(heading, distance * Math.cos(elevation)), scale(pose.up, distance * Math.sin(elevation)));
  return { ...pose, position: add(pose.target, next) };
}

export function zoom(pose, factor) {
  const offset = sub(pose.position, pose.target);
  const distance = Math.max(0.05, Math.min(100, length(offset) * factor));
  return { ...pose, position: add(pose.target, scale(normalize(offset), distance)) };
}

export function pan(pose, dx, dy) {
  const offset = sub(pose.position, pose.target);
  const forward = normalize(scale(offset, -1));
  const right = normalize(cross(forward, pose.up));
  const down = cross(forward, right);
  const reach = length(offset) * 2 * Math.tan((pose.fov * Math.PI) / 360);
  const shift = add(scale(right, -dx * reach), scale(down, -dy * reach));
  return { ...pose, position: add(pose.position, shift), target: add(pose.target, shift) };
}
