// Run: node --test test/pose.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import {FRONT, MAX_NECK_DEG, mat3vec, matmul3, rodrigues, splitHeadPose, bendOffset, torsoAngles, torsoRotation, TorsoSmoother} from '../pose.js';

const rad = (d) => (d * Math.PI) / 180;
const near = (a, b, eps = 1e-9) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < eps, `${a} != ${b}`));
const pose = (yaw, pitch, roll) => matmul3(FRONT, matmul3(rodrigues([0, rad(yaw), 0]), matmul3(rodrigues([rad(pitch), 0, 0]), rodrigues([0, 0, rad(roll)]))));
const joined = (s) => matmul3(s.body, rodrigues(s.head));

test('facing the camera: no bend', () => {
  const s = splitHeadPose(FRONT);
  near(s.body, FRONT); near(s.head, [0, 0, 0]);
});
test('turn, nod and tilt bend the matching axis and leave the body still', () => {
  for (const [args, axis] of [[[40, 0, 0], 1], [[0, 25, 0], 0], [[0, 0, -30], 2]]) {
    const s = splitHeadPose(pose(...args)), want = [0, 0, 0];
    want[axis] = rad(args.find((v) => v));
    near(s.body, FRONT); near(s.head, want);
  }
});
test('body * head always gives back the tracked rotation', () => {
  for (let y = -170; y <= 170; y += 20) for (let p = -60; p <= 60; p += 20) for (let r = -40; r <= 40; r += 20) {
    const R = pose(y, p, r); near(joined(splitHeadPose(R)), R, 1e-7);
  }
});
test('only the part beyond the limit moves the body', () => {
  const s = splitHeadPose(pose(MAX_NECK_DEG + 20, 0, 0));
  near(s.head, [0, rad(MAX_NECK_DEG), 0]); near(s.body, pose(20, 0, 0));
});
test('no jump when crossing the limit', () => {
  near(splitHeadPose(pose(MAX_NECK_DEG - 0.01, 0, 0)).body, splitHeadPose(pose(MAX_NECK_DEG + 0.01, 0, 0)).body, 1e-3);
});
test('mesh on face: with the offset removed, the head stays exactly on the tracked face', () => {
  const P1 = [0, 0.21, 0.018], t = [0.03, -0.1, 0.6], p = [0.02, 0.28, 0.11];
  for (const a of [[35, 10, -5], [-60, 20, 15], [110, 0, 0]]) {
    const R = pose(...a), s = splitHeadPose(R);
    // forward kinematics, as the renderer does it: rotate about the head joint
    const posed = mat3vec(rodrigues(s.head), p.map((x, i) => x - P1[i])).map((x, i) => x + P1[i]);
    const o = mat3vec(s.body, bendOffset(s.head, P1));
    const cam = mat3vec(s.body, posed).map((v, i) => v + t[i] - o[i]);
    near(cam, mat3vec(R, p).map((v, i) => v + t[i]));
  }
});

// Shoulders 0.4 m apart on a body with this turn and lean, as MediaPipe reports them
const shoulders = (turn, lean, vis = 0.99) => {
  const v = mat3vec(matmul3(FRONT, torsoRotation({turn, lean})), [0.2, 0, 0]);
  const w = (s) => ({x: s * v[0], y: s * v[1], z: s * v[2]}), im = (x) => ({x, y: 0.8, z: 0, visibility: vis});
  return {nose: {x: 0.5, y: 0.4}, left: im(0.7), right: im(0.3), worldLeft: w(1), worldRight: w(-1)};
};
test('shoulders give back the turn and lean they were made with', () => {
  for (const turn of [-60, -20, 0, 35]) for (const lean of [-20, 0, 15]) {
    const a = torsoAngles(shoulders(turn, lean)); near([a.turn, a.lean], [turn, lean], 1e-6);
  }
});
test('left shoulder further from the camera = turning the same way as a positive head turn', () => {
  const s = shoulders(0, 0); s.worldLeft.z = 0.1;
  assert.ok(torsoAngles(s).turn > 0);
  near(matmul3(FRONT, torsoRotation({turn: 30, lean: 0})), pose(30, 0, 0));
});
test('hidden, cropped or someone else\'s shoulders are ignored', () => {
  assert.equal(torsoAngles(null), null);
  assert.equal(torsoAngles(shoulders(10, 0, 0.3)), null);
  const s = shoulders(10, 0); s.left.y = 1.1; assert.ok(torsoAngles(s));   // just below the picture is fine
  s.left.y = 1.4; assert.equal(torsoAngles(s), null);
  assert.equal(torsoAngles(shoulders(10, 0), [0.6, 0.2, 0.9, 0.6]), null);
  assert.ok(torsoAngles(shoulders(10, 0), [0.4, 0.2, 0.6, 0.6]));
});
test('whole body turned: no neck bend. Body turned, eyes on the camera: neck bends back', () => {
  const torso = torsoRotation({turn: 30, lean: 0});
  near(splitHeadPose(pose(30, 0, 0), torso).head, [0, 0, 0], 1e-7);
  near(splitHeadPose(FRONT, torso).head, [0, rad(-30), 0], 1e-7);
  for (const a of [[50, 10, 5], [-80, 0, 0]]) { const s = splitHeadPose(pose(...a), torso); near(matmul3(s.body, rodrigues(s.head)), pose(...a), 1e-7); }
});
test('smoother glides to the target and returns to the front when shoulders are lost', () => {
  const s = new TorsoSmoother(); s.measure({turn: 30, lean: 0}, 0);
  const first = s.step(0.1, 100).turn; assert.ok(first > 5 && first < 15);
  for (let i = 0; i < 6; i++) s.step(0.1, 700); assert.ok(s.turn > 25);
  for (let i = 0; i < 30; i++) s.step(0.1, 2000); assert.ok(Math.abs(s.turn) < 0.1);
});
