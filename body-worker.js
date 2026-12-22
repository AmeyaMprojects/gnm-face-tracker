// Finds the shoulders with MediaPipe Pose, off the main thread so the face
// tracking and drawing never wait for it.
import {FilesetResolver, PoseLandmarker} from './lib/mediapipe/vision_bundle.mjs';

const NOSE = 0, LEFT_SHOULDER = 11, RIGHT_SHOULDER = 12;   // the person's own left and right
let pose = null, lastT = 0;

async function init() {
  const files = await FilesetResolver.forVisionTasks(new URL('./lib/mediapipe', import.meta.url).href, true);
  const make = (delegate) => PoseLandmarker.createFromOptions(files, {
    baseOptions: {modelAssetPath: new URL('./models/pose_landmarker_lite.task', import.meta.url).href, delegate},
    runningMode: 'VIDEO', numPoses: 1});
  let backend = 'GPU';
  try { pose = await make('GPU'); } catch (e) { console.warn('Shoulder tracking on the GPU failed, using the CPU:', e.message); pose = await make('CPU'); backend = 'CPU'; }
  postMessage({type: 'ready', backend});
}
init().catch((e) => postMessage({type: 'error', message: String(e.message || e)}));

onmessage = ({data: {bitmap, id}}) => {
  const t0 = performance.now();
  let shoulders = null;
  try {
    lastT = Math.max(lastT + 1, t0);   // timestamps must increase
    const r = pose.detectForVideo(bitmap, lastT);
    if (r.landmarks.length) {
      const pick = (a, i) => ({x: a[i].x, y: a[i].y, z: a[i].z, visibility: a[i].visibility});
      const im = r.landmarks[0], wo = r.worldLandmarks[0];
      shoulders = {nose: pick(im, NOSE), left: pick(im, LEFT_SHOULDER), right: pick(im, RIGHT_SHOULDER),
        worldLeft: pick(wo, LEFT_SHOULDER), worldRight: pick(wo, RIGHT_SHOULDER)};
    }
  } catch (e) { postMessage({type: 'error', message: String(e.message || e)}); }
  bitmap.close();
  postMessage({type: 'result', id, shoulders, ms: performance.now() - t0});
};
