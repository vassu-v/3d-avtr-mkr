"""Measure a person's own smile, talking mouth and raised brows from their photos.

    CHARACTER=<name> python pipeline/expressions_from_photos.py <face_landmarker.task>

Needs characters/<name>/photos/face-neutral.jpg and any of face-smile, face-talk, face-brows (.jpg), all straight on.
Prints amounts in "half mouth widths", the unit used by face.expressions in character.json. Nothing is uploaded.
The model file is Google's MediaPipe Face Landmarker (face_landmarker.task).
"""

import glob
import os
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from common import char

model = open(sys.argv[1], "rb").read()
finder = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_buffer=model)))
STILL = [33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 1, 2, 10, 151, 9, 8, 234, 454]  # points that no expression moves


def points(file):
    im = cv2.imread(file)
    h, w = im.shape[:2]
    r = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
    if not r.face_landmarks:
        raise SystemExit(f"No face found in {file}")
    return np.array([[p.x * w, p.y * h, p.z * w] for p in r.face_landmarks[0]])


def lay_over(A, B):
    """Move, turn and scale A so its still points match B: a tilted head is not an expression."""
    a, b = A[STILL], B[STILL]
    ma, mb = a.mean(0), b.mean(0)
    U, s, Vt = np.linalg.svd((b - mb).T @ (a - ma))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    k = (s * np.diag(D)).sum() / ((a - ma) ** 2).sum()
    return (A - ma) @ (k * U @ D @ Vt).T + mb


rest = points(char("photos/face-neutral.jpg"))
half = np.linalg.norm(rest[61] - rest[291]) / 2
right, down = rest[454] - rest[234], rest[152] - rest[10]
right, down = right / np.linalg.norm(right), down / np.linalg.norm(down)
for f in sorted(glob.glob(char("photos/face-*.jpg"))):
    n = os.path.basename(f)[5:-4]
    if n == "neutral":
        continue
    d = (lay_over(points(f), rest) - rest) / half
    out = lambda i: float(d[i] @ right)
    up = lambda i: float(-d[i] @ down)
    print(f"{n:8s} corners out {(out(291) - out(61)) / 2:+.2f} (cx)  up {(up(291) + up(61)) / 2:+.2f} (cy) | upper lip {up(13):+.2f} (uy)  lower lip {-up(14):+.2f}  jaw {-up(152):+.2f} (jaw) | brows {(up(105) + up(334) + up(107) + up(336)) / 4:+.2f} (bu)")
