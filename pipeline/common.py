"""Paths and settings shared by every script.

The character being built is the folder characters/<name>; its name comes from the environment variable
CHARACTER (run.py sets it). Everything a script reads or writes is inside that folder.
"""
import json, os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
NAME = os.environ.get("CHARACTER", "")
if not NAME:
    raise SystemExit("Set CHARACTER to a folder name in characters/, or use run.py")
DIR = f"{ROOT}/characters/{NAME}"
CFG = json.load(open(f"{DIR}/character.json", encoding="utf8"))


# Face, hair and cap positions in character.json were read at one head size. If head.scale is changed later, they move along.
HEAD_K = CFG["head"]["scale"] / CFG["head"].get("positions_at_scale", CFG["head"]["scale"])


def on_head(p):
    """A point on the head, as written in character.json -> where it is at the present head size."""
    pivot = CFG["head"]["pivot"]
    return [c + (x - c) * HEAD_K for x, c in zip(p, pivot)]


def is_hair(rgb):
    """True where a colour (0 to 255) is hair. Dark hair needs no settings; other hair needs hair.colours and hair.skin_colours."""
    rgb = np.asarray(rgb, float)
    H = CFG["hair"]
    if not H.get("colours"):
        return rgb.max(-1) < 82
    nearest = lambda samples: np.min([((rgb - np.array(c, float)) ** 2).sum(-1) for c in samples], axis=0)
    return nearest(H["colours"]) < nearest(H["skin_colours"])


def char(p=""):
    """A file the person supplies: photos, drawings, cutouts, shapes."""
    return f"{DIR}/{p}"


def work(p=""):
    """A file made on the way."""
    os.makedirs(f"{DIR}/work", exist_ok=True)
    return f"{DIR}/work/{p}"


def out(p=""):
    """A finished file."""
    os.makedirs(f"{DIR}/finished", exist_ok=True)
    return f"{DIR}/finished/{p}"
