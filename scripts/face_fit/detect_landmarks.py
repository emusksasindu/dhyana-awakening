"""Detect 478 MediaPipe 3D face landmarks (Tasks API, MediaPipe >= 1.x) on a portrait and save them as JSON.

Run with:
  uv run --python 3.11 --with mediapipe --with pillow python scripts/face_fit/detect_landmarks.py <image> <out.json>
"""
import json
import os
import sys
import urllib.request

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "face_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")


def main():
    img_path, out_path = sys.argv[1], sys.argv[2]
    if not os.path.exists(MODEL):
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    rgb = np.ascontiguousarray(np.array(Image.open(img_path).convert("RGB")))
    h, w = rgb.shape[:2]
    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL),
        num_faces=1, min_face_detection_confidence=0.2, min_face_presence_confidence=0.2,
    )
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        print("NO_FACE_DETECTED")
        json.dump({"ok": False}, open(out_path, "w"))
        return
    pts = [[p.x, p.y, p.z] for p in res.face_landmarks[0]]
    conn = vision.FaceLandmarksConnections
    tess = [[c.start, c.end] for c in conn.FACE_LANDMARKS_TESSELATION]
    oval = sorted({i for c in conn.FACE_LANDMARKS_FACE_OVAL for i in (c.start, c.end)})
    json.dump({"ok": True, "width": w, "height": h, "points": pts, "oval": oval, "edges": tess}, open(out_path, "w"))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    print(f"OK {len(pts)} landmarks, bbox x=[{min(xs):.3f},{max(xs):.3f}] y=[{min(ys):.3f},{max(ys):.3f}]")
    for name, i in [("nose_tip", 1), ("chin", 152), ("r_eye_out", 33), ("r_eye_in", 133),
                    ("l_eye_in", 362), ("l_eye_out", 263), ("mouth_r", 61), ("mouth_l", 291),
                    ("upper_lip", 13), ("lower_lip", 14), ("forehead", 10), ("jaw_r", 234), ("jaw_l", 454)]:
        p = pts[i]
        print(f"  {name:10s} idx={i:3d} x={p[0]:.4f} y={p[1]:.4f} z={p[2]:+.4f}")


if __name__ == "__main__":
    main()
