"""Small convolutional field locator and CTC reader for handwritten numbers."""

from __future__ import annotations

import cv2 as cv
import numpy as np
import torch
from torch import nn

torch.set_num_threads(min(4, torch.get_num_threads()))


def conv(a, b, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride, dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(inplace=True),
    )


class Locator(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            conv(2, 12, 2),
            conv(12, 24, 2),
            conv(24, 32, 2),
            conv(32, 40),
            conv(40, 48, dilation=2),
            conv(48, 48, dilation=3),
            conv(48, 40),
        )
        self.head = nn.Conv2d(40, 6, 1)

    def forward(self, x):
        return self.head(self.body(x))


class Sequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            conv(1, 16),
            nn.MaxPool2d(2),
            conv(16, 24),
            nn.MaxPool2d(2),
            conv(24, 40),
            nn.MaxPool2d((2, 1)),
            conv(40, 56),
            nn.Conv2d(56, 64, (4, 1)),
            nn.ReLU(),
            nn.Conv2d(64, 11, 1),
        )

    def forward(self, x):
        return self.body(x).squeeze(2)


def strokes(gray):
    a = gray.astype(np.float32)
    return np.maximum(cv.GaussianBlur(a, (0, 0), 3.2) - a, 0)


def input_locator(gray):
    a = gray.astype(np.float32)
    edge = strokes(a)
    return np.stack((np.minimum(edge / 36, 1), (a - 140) / 100))


def normalize_ink(signal):
    peak = max(5, float(np.percentile(signal, 95)))
    return np.clip(signal / peak, 0, 1.4)


def data_from_model(data, prefix, net):
    net.load_state_dict(
        {k: torch.from_numpy(data[prefix + k]) for k in net.state_dict()}
    )
    return net.eval()


def warp_word(gray, left, right, height, margin=0.12):
    direction = right - left
    width = float(np.linalg.norm(direction))
    if width < 3 or height < 3:
        return None
    normal = np.array([-direction[1], direction[0]], dtype=np.float32) / width
    # Allow some error in the detected top and bottom while excluding adjacent lines.
    h = height * 1.30
    left = left - direction * margin
    right = right + direction * margin
    w = max(10, round((1 + 2 * margin) * width * 32 / h))
    if w > 300:
        return None
    src = np.float32(
        [left - normal * h / 2, right - normal * h / 2, left + normal * h / 2]
    )
    dest = np.float32([[0, 0], [w, 0], [0, 32]])
    m = cv.getAffineTransform(src, dest)
    return cv.warpAffine(gray, m, (w, 32), borderMode=cv.BORDER_REPLICATE)


class NeuralReader:
    def __init__(self, data):
        self.fine_tuned = bool(data.get("fine_tuned", 0))
        self.guard_suffix = bool(data.get("guard_suffix", 0))
        self.min_scales = int(data.get("min_scales", 2))
        self.min_peak = float(data.get("min_peak", .49))
        self.locator = data_from_model(data, "loc.", Locator())
        self.sequence = data_from_model(data, "seq.", Sequence())
        self.second_sequence = None
        if "ensemble" in data:
            self.second_sequence = data_from_model(data, "aux.", Sequence())

        self.peer = None
        self.peer_scales = int(data.get("peer_scales", 1))
        if "peer_enabled" in data:
            peer_data = {k[5:]: data[k] for k in data if k.startswith("peer.")}
            peer_data["fine_tuned"] = 1
            self.peer = NeuralReader(peer_data)

    @torch.inference_mode()
    def decode(self, words):
        signals = [normalize_ink(strokes(w)) for w in words]
        width = (max(v.shape[1] for v in signals) + 11) // 4 * 4
        batch = np.zeros((len(signals), 1, 32, width), np.float32)
        for i, glyphs in enumerate(signals):
            batch[i, 0, :, 4 : 4 + glyphs.shape[1]] = glyphs
        tensor = torch.from_numpy(batch)
        logits = self.sequence(tensor)
        if self.second_sequence is not None:
            logits = (logits + self.second_sequence(tensor)) / 2
        prob = logits.softmax(1).numpy()
        reads = []
        for i, signal in enumerate(signals):
            scores = prob[i, :, : ((signal.shape[1] + 11) // 4)]
            ids = scores.argmax(0)
            ends = np.r_[np.flatnonzero(np.diff(ids)) + 1, len(ids)]
            chars, confidence, pos = [], [], 0
            for end in ends:
                char = ids[pos]
                if char:
                    chars.append(str(char - 1))
                    confidence.append(float(scores[char, pos:end].max()))
                pos = end
            reads.append(("".join(chars), min(confidence, default=0.0)))
        return reads

    @torch.inference_mode()
    def evidence(self, small, alternatives=None):
        results = []
        sizes = (384, 480, 640, 832, 1056, 1344, 1728) if self.fine_tuned else (480, 640, 832, 1056, 1344)
        min_length = 2 if self.fine_tuned else 3
        for size in sizes:
            scale = size / max(small.shape)
            reduced = cv.resize(
                small, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA
            )
            tensor = torch.from_numpy(input_locator(reduced))[None]
            pred = self.locator(tensor)[0]
            heat = pred[0].sigmoid().numpy()
            peaks = np.argwhere(
                (heat == cv.dilate(heat, np.ones((7, 7), np.uint8))) & (heat > 0.42)
            )
            for y, x in sorted(peaks, key=lambda pos: -heat[tuple(pos)])[:4]:
                coords = pred[1:, y, x].numpy() * 24
                center = np.float32([x * 8, y * 8])
                left, right = (
                    (center + coords[:2]) / scale,
                    (center + coords[2:4]) / scale,
                )
                h = float(coords[-1] / scale)
                if h < 4 or not 1.2 < np.linalg.norm(right - left) / h < 8:
                    continue
                # A cropped last digit can look like a confident shorter number.
                # Read beyond the estimated right edge and corroborate the full
                # transcription in both the tight and the extended views.
                direction = (right - left) / np.linalg.norm(right - left)
                crops = (
                    (1.0, 0.10, 0.0),
                    (1.10, 0.14, 0.0),
                    (0.91, 0.16, 0.0),
                    (1.0, 0.10, 0.5),
                    (1.08, 0.10, 0.75),
                    (0.95, 0.12, 0.95),
                )
                words = [
                    warp_word(
                        small,
                        left,
                        right + direction * h * extension,
                        h * factor,
                        margin,
                    )
                    for factor, margin, extension in crops
                ]
                if any(w is None for w in words):
                    continue
                reads = self.decode(words)
                if alternatives is not None:
                    short_reads = {n for n,c in reads if len(n) >= 2 and c >= .90}
                    for longer, confidence in reads[3:]:
                        shorter = longer[:-1]
                        if confidence >= .70 and shorter in short_reads:
                            alternatives.append((shorter, longer, size, (left+right)/2, h))
                for number in {n for n, _ in reads if min_length <= len(n) <= 8}:
                    regular = [c for n, c in reads[:3] if n == number and c >= 0.90]
                    extended = [c for n, c in reads[3:] if n == number and c >= 0.90]
                    if len(extended) >= 2 or (regular and extended):
                        results.append(
                            (
                                number,
                                float(heat[y, x]),
                                float(np.mean(regular + extended)),
                                size,
                                (left + right) / 2,
                                h,
                                bool(regular),
                            )
                        )
        return results

    @staticmethod
    def select(results, min_scales, min_peak):
        # Agree on both the transcription and its position across image scales.
        supported = {}
        for number, prob, confidence, size, pos, h, _ in results:
            near = [
                r
                for r in results
                if r[0] == number and np.linalg.norm(r[4] - pos) < h * 0.7
            ]
            if (
                len({r[3] for r in near}) >= max(min_scales, 3 if len(number) == 2 else 2)
                and any(r[6] for r in near)
                and max(r[1] for r in near) >= min_peak
            ):
                supported[number] = max(
                    supported.get(number, 0), (prob + confidence) / 2
                )
        if len(supported) == 1:
            return next(iter(supported.items()))
        return "", 0.0

    @staticmethod
    def select_joint(first, second, min_scales, min_peak, peer_scales):
        supported = {}
        for number, _, _, _, pos, height, _ in first:
            votes = []
            for readings in (first, second):
                near = [r for r in readings if r[0] == number and np.linalg.norm(r[4]-pos) < .7*height]
                if not near or not any(r[6] for r in near):
                    break
                votes.append((len({r[3] for r in near}), max(r[1] for r in near),
                              max((r[1]+r[2])/2 for r in near)))
            if len(votes) != 2:
                continue
            nscales = [v[0] for v in votes]
            required = max(4 if len(number) == 2 else 2, min_scales)
            if min(nscales) < peer_scales or max(nscales) < required:
                continue
            if min(v[1] for v in votes) >= min_peak:
                score = sum(v[2] for v in votes)/2
                supported[number] = max(score, supported.get(number, 0))
        if len(supported) == 1:
            return next(iter(supported.items()))
        return "", 0.

    def read(self, small):
        alternatives = [] if self.guard_suffix else None
        votes = self.evidence(small, alternatives)
        if self.peer is not None:
            number, score = self.select_joint(votes, self.peer.evidence(small), self.min_scales,
                                              self.min_peak, self.peer_scales)
        else:
            number, score = self.select(votes, self.min_scales, self.min_peak)
        if self.has_suffix_conflict(number, alternatives):
            return "", 0.
        return number, score

    @staticmethod
    def has_suffix_conflict(number, alternatives):
        # A repeated extra digit at one location is evidence for manual review.
        if not number or not alternatives:
            return False
        for short, longer, _, pos, height in alternatives:
            if short != number:
                continue
            sizes = {size for _, text, size, center, _ in alternatives
                     if text == longer and np.linalg.norm(center-pos) < .7*height}
            if len(sizes) >= 2:
                return True
        return False
