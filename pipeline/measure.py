"""Measure the generated body and suggest numbers for character.json. Run after the step `solid`:

    CHARACTER=<name> python pipeline/measure.py

These are starting points. Check them against the drawings and by eye.
"""

import math

import numpy as np

from common import CFG, work

H = CFG["height"]
V = np.load(work("tee.npz"))["V"].astype(float)
V[:, 2] -= V[:, 2].min()
r3 = lambda a: [round(float(x), 3) for x in a]

print("Outline of the body, one row every 10 cm:  height | widest x | front y | back y | inner leg x")
for z in np.arange(0.1, 0.8 * H, 0.1):
    s = V[np.abs(V[:, 2] - z) < 0.005]
    s = s[np.abs(s[:, 0]) < (0.30 if z < 0.45 * H else 0.19)]
    left = s[s[:, 0] > 0]
    print(f"  {z:.2f} | {s[:, 0].max():.3f} | {s[:, 1].min():.3f} | {s[:, 1].max():.3f} | {left[:, 0].min():.3f}")

arm = V[(V[:, 0] > 0.14 * H) & (V[:, 2] > 0.44 * H)]  # his left arm, straight out in the A-pose
arm = arm[arm[:, 0] > 0.40 * (0.80 * H - arm[:, 2])]  # drops the hip
hand = 0.098 * H


def middle(x):
    """Centre of the arm where it is x metres to the side."""
    s = arm[np.abs(arm[:, 0] - x) < 0.006]
    return (np.percentile(s, 3, axis=0) + np.percentile(s, 97, axis=0)) / 2


tip = arm[arm[:, 0].argmax()]
upper, lower = middle(0.17 * H), middle(tip[0] - 0.066 * H)
along = (lower - upper) * [1, 0, 1]  # seen from the front; the thumb would bend the line in depth
along /= np.linalg.norm(along)
wrist = tip - along * hand
shoulder = wrist - along * 0.2416 * H
wrist[1], shoulder[1] = lower[1], upper[1]
print("\narm.shoulder about", r3(shoulder), "\narm.wrist    about", r3(wrist), "\narm.hand_length   ", round(hand, 3))
print("  Draw the line shoulder-wrist-fingertip on the drawing. It must be ONE straight line, or the hand looks stuck on.")

foot = V[(V[:, 2] < 0.035 * H) & (V[:, 0] > 0)]
heel, toe = foot[foot[:, 1].argmax()], foot[foot[:, 1] < np.percentile(foot[:, 1], 3)].mean(0)
length = np.linalg.norm((toe - heel)[:2])
print("\nshoes.length about", round(length * 1.10, 3), " width about", round(length * 1.10 * 0.42, 3), " turn about", round(math.atan2((toe - heel)[0], -(toe - heel)[1]), 3))
for name, z in (("ankle", 0.053), ("knee", 0.238), ("hip", 0.42)):
    s = V[(np.abs(V[:, 2] - z * H) < 0.006) & (V[:, 0] > 0) & (V[:, 0] < 0.30)]
    c = (np.percentile(s, 2, axis=0) + np.percentile(s, 98, axis=0)) / 2
    print(f"legs.{name:6s} about", r3([c[0], c[1], z * H]))
print("  Hip, knee and ankle should lie on nearly one line; the knee slightly forward (smaller y).")
