"""Read handwritten inventory numbers using labelled fields and a digit classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

# All reference fields use the same scale and position. CSV coordinates use
# the displayed photograph resized to width 1200, after applying EXIF rotation.
LEFT, TOP, HEIGHT = 195, 95, 48
MAX_SIDE = 1900
MODEL = Path(__file__).with_name("model.npz")
SIFT = cv.SIFT_create(contrastThreshold=0.016)

cv.setNumThreads(3)


def read_photo(path):
    with Image.open(path) as opened:
        # Red gives good contrast for both blue and black ink.
        return np.asarray(
            ImageOps.exif_transpose(opened).convert("RGB").getchannel("R")
        )


def ink(gray):
    a = gray.astype(np.float32)
    background = cv.GaussianBlur(a, (0, 0), 3.5)
    delta = np.maximum(background - a, 0)
    return np.uint8(np.minimum(delta * 8, 255))


def features(gray):
    enhanced = cv.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(gray)
    keys, desc = SIFT.detectAndCompute(enhanced, None)
    points = np.float32([k.pt for k in keys]).reshape(-1, 2)
    return points, desc


def scene(gray):
    scale = min(1.0, MAX_SIDE / max(gray.shape))
    small = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    points, desc = features(small)
    return small, points, desc


@dataclass
class Field:
    label: str
    gray: np.ndarray
    edges: np.ndarray
    points: np.ndarray
    desc: np.ndarray


def make_field(row, gray):
    xs = np.array(row["x_edges"].split(), dtype=np.float32)
    y, z, h = (float(row[k]) for k in ("y_left", "y_right", "height"))
    if len(xs) < 2 or np.any(np.diff(xs) <= 0) or h <= 0:
        raise ValueError(f"Invalid annotation: {row['file']}")
    edges = np.rint((xs - xs[0]) * HEIGHT / h).astype(int) + LEFT
    quad = np.float32([[xs[0], y], [xs[-1], z], [xs[-1], z + h], [xs[0], y + h]])
    quad *= gray.shape[1] / 1200
    src = quad[[0, 1, 3]]
    dst = np.float32([[LEFT, TOP], [edges[-1], TOP], [LEFT, TOP + HEIGHT]])
    patch = cv.warpAffine(
        gray,
        cv.getAffineTransform(src, dst),
        (edges[-1] + 55, 270),
        borderMode=cv.BORDER_REPLICATE,
    )
    label = Path(row["file"]).stem.split()[0]
    if len(label) != len(edges) - 1 or not label.isascii() or not label.isdigit():
        raise ValueError(f"Label and digit boundaries disagree: {row['file']}")
    points, desc = features(patch)
    if desc is None:
        raise ValueError(f"No writing features in annotation: {row['file']}")
    return Field(label, patch, edges, points, desc), quad


def register(field, photo, points, matcher, *, with_quad=False):
    pairs = matcher.knnMatch(field.desc, k=2)
    good = []
    for pair in pairs:
        if len(pair) == 2:
            best, alternative = pair
            if best.distance < 0.77 * alternative.distance:
                good.append(best)
    if len(good) < 9:
        return None
    src = np.float32([field.points[m.queryIdx] for m in good])
    dst = np.float32([points[m.trainIdx] for m in good])
    transform, mask = cv.findHomography(src, dst, cv.RANSAC, 3, maxIters=900)
    if transform is None or mask.sum() < 8:
        return None
    # Reject collapsed or folded projections and matches from one tiny corner.
    end = field.edges[-1]
    rect = np.float32(
        [[[LEFT, TOP], [end, TOP], [end, TOP + HEIGHT], [LEFT, TOP + HEIGHT]]]
    )
    quad = cv.perspectiveTransform(rect, transform)[0]
    if not cv.isContourConvex(quad) or cv.contourArea(quad, oriented=True) < 90:
        return None
    if np.any(quad < 0) or np.any(quad >= [photo.shape[1], photo.shape[0]]):
        return None
    if np.any(np.ptp(src[mask.ravel() > 0], axis=0) < [28, 20]):
        return None
    patch = cv.warpPerspective(
        photo,
        transform,
        field.gray.shape[::-1],
        flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    return (patch, quad) if with_quad else patch


def matcher_for(desc):
    if desc is None or len(desc) < 2:
        return None
    matcher = cv.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    matcher.add([desc])
    matcher.train()
    return matcher


def digit_patches(field, patch):
    return [
        patch[TOP : TOP + HEIGHT, a:b] for a, b in zip(field.edges, field.edges[1:])
    ]


def same_writing(field, patch):
    # Verify every digit, since different labels may share much of their text.
    ref = cv.GaussianBlur(ink(field.gray), (0, 0), 1.5)
    seen = cv.GaussianBlur(ink(patch), (0, 0), 1.5)
    scores = []
    for a, b in zip(field.edges, field.edges[1:]):
        small = ref[TOP + 2 : TOP + HEIGHT - 2, a + 2 : b - 2]
        region = seen[TOP - 3 : TOP + HEIGHT + 3, a - 3 : b + 3]
        scores.append(float(cv.matchTemplate(region, small, cv.TM_CCOEFF_NORMED).max()))
    return min(scores), float(np.mean(scores))


@dataclass
class Reading:
    number: str = ""
    method: str = "review"
    score: float = 0.0


def exact_read(fields, small, pts, matcher):
    candidates = []
    if matcher is not None:
        for field in fields:
            patch = register(field, small, pts, matcher)
            if patch is not None:
                worst, avg = same_writing(field, patch)
                if worst >= 0.59 and avg >= 0.72:
                    candidates.append((avg, field.label))
    candidates.sort(reverse=True)
    if candidates and all(
        n == candidates[0][1] or s < candidates[0][0] - 0.07 for s, n in candidates
    ):
        return Reading(candidates[0][1], "matched_digits", candidates[0][0])
    return Reading()


class Reader:
    def __init__(self, path=MODEL):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != 2:
                raise ValueError("Unsupported model version")
            self.fields = [
                Field(
                    str(label),
                    *(
                        data[f"{i}_{key}"]
                        for key in ("gray", "edges", "points", "desc")
                    ),
                )
                for i, label in enumerate(data["labels"])
            ]
            from neural import NeuralReader

            self.neural = NeuralReader(data)

    def read(self, path):
        gray, pts, desc = scene(read_photo(path))
        if desc is None or len(desc) < 9:
            return Reading()
        found = exact_read(self.fields, gray, pts, matcher_for(desc))
        if found.number:
            return found
        number, score = self.neural.read(gray)
        return Reading(number, "digit_ocr", score) if number else Reading()
