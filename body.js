// Shoulder tracking: sends a few frames a second to body-worker.js and keeps a
// smoothed torso direction. Falls back to "facing the camera" when the
// shoulders can't be seen.
import {torsoAngles, TorsoSmoother, torsoRotation} from './pose.js?v=2';

const INTERVAL_MS = 200, MAX_SIDE = 512;

export const body = {
  worker: null, ready: false, busy: false, lastSent: -Infinity, id: 0, error: '', backend: '', ms: 0,
  smoother: new TorsoSmoother(), seen: false,
  start() {
    if (this.worker) return;
    this.worker = new Worker(new URL('./body-worker.js?v=2', import.meta.url), {type: 'module'});
    this.worker.onerror = (e) => { this.error = e.message || 'could not start'; this.ready = false; };
    this.worker.onmessage = ({data}) => {
      if (data.type === 'ready') { this.ready = true; this.backend = data.backend; }
      else if (data.type === 'error') { this.error = data.message; console.warn('Shoulder tracking:', data.message); }
      else {
        this.busy = false; this.ms = data.ms;
        if (data.id !== this.id) return;   // from before a reset
        const a = torsoAngles(data.shoulders, this.faceBox);
        this.seen = !!a;
        if (a) this.smoother.measure(a, performance.now());
      }
    };
  },
  reset() { this.id++; this.seen = false; this.smoother.reset(); },
  // faceBox: tracked face [x0, y0, x1, y1] in 0..1, to be sure it's the same person
  send(canvas, faceBox) {
    const now = performance.now();
    if (!this.ready || this.busy || now - this.lastSent < INTERVAL_MS) return;
    this.busy = true; this.lastSent = now; this.faceBox = faceBox;
    const k = Math.min(1, MAX_SIDE / Math.max(canvas.width, canvas.height)), id = this.id;
    createImageBitmap(canvas, {resizeWidth: Math.round(canvas.width * k), resizeHeight: Math.round(canvas.height * k)})
      .then((bitmap) => this.worker.postMessage({bitmap, id}, [bitmap]))
      .catch((e) => { this.busy = false; console.warn('Shoulder tracking:', e.message); });
  },
  angles(dt) { return this.smoother.step(dt, performance.now()); },
  rotation(dt) { return torsoRotation(this.angles(dt)); },
};
