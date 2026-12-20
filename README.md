# GNM Face Tracker

Live webcam face tracking in the browser with Google's
[GNM](https://github.com/google/gnm) head model.

**Open it:** https://pdaa.github.io/gnm-face-tracker/

- 729 face landmarks per frame from GNM's `edge_xxs` landmark model (LiteRT.js,
  on the GPU with WebGPU when available, otherwise multi-threaded CPU)
- 3D head pose and live eye/mouth expressions, fitted to the GNM Head model
- The fitted GNM head drawn in 3D next to the video, or on top of your face
- Everything runs locally in your browser; no video is uploaded

Click **Start webcam** and allow camera access, or **Try sample video**.
For the first couple of seconds, look straight at the camera with a neutral
face while it learns your head shape (or press **Recalibrate face**).

The first visit downloads about 60 MB of models; your browser caches them.

## Files

| Path | What |
|---|---|
| `index.html`, `app.js` | The app |
| `coi-sw.js` | Service worker that enables multi-threading on GitHub Pages |
| `models/` | GNM landmark model and the GNM Head converted for the web |
| `lib/` | LiteRT.js runtime |

GNM and LiteRT.js are © Google, Apache 2.0 — see `NOTICE.md` and `LICENSE`.
