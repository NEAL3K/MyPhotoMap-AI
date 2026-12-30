"""DB quadrilaterals in image coordinates and reading order in deskewed space."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import cv2 as cv
import numpy as np
import pyclipper  # type: ignore[import-untyped]
from cv2.typing import MatLike


@dataclass
class Line:
    quad: MatLike
    turns: int  # Counterclockwise quarter turns applied only to the crop.
    box_score: float
    text: str
    text_score: float


def _confidence(prob: MatLike, quad: MatLike) -> float:
    x, y, w, h = cv.boundingRect(quad)
    left, top = max(x, 0), max(y, 0)
    region = prob[top : y + h, left : x + w]
    mask = np.zeros(region.shape, np.uint8)
    # minAreaRect can return 19.999998 for a pixel at 20. Avoid including
    # an extra column of background when computing a small box's score.
    cv.fillPoly(mask, [np.rint(quad - [left, top]).astype(np.int32)], 1)
    return cv.mean(region, mask)[0]


def _expand(quad: MatLike, ratio: float) -> MatLike | None:
    # Subpixel offsets preserve narrow and oblique lines.
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(np.rint(quad * 16).astype(int).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    distance = ratio * cv.contourArea(quad) / cv.arcLength(quad, True)
    paths = offset.Execute(16 * distance)
    if len(paths) != 1:
        return None
    points = cv.boxPoints(cv.minAreaRect(np.asarray(paths[0], dtype=np.float32) / 16))
    left, right = np.split(points[points[:, 0].argsort()], 2)
    tl, bl = left[left[:, 1].argsort()]
    tr, br = right[right[:, 1].argsort()]
    return np.array([tl, tr, br, bl])


def boxes(prob: MatLike, image: MatLike, config: dict[str, Any], min_score: float) -> Iterator[tuple[MatLike, float]]:
    h, w = prob.shape
    height, width = image.shape[:2]
    contours, _ = cv.findContours((prob > config["thresh"]).astype(np.uint8), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    for contour in contours[: config["max_candidates"]]:
        rect = cv.minAreaRect(contour)
        if min(rect[1]) < 3:
            continue
        quad = cv.boxPoints(rect)
        score = _confidence(prob, quad)
        if score < min_score:
            continue
        expanded = _expand(quad, config["unclip_ratio"])
        if expanded is None:
            continue
        corners = np.clip(expanded * [width / w, height / h], 0, [width - 1, height - 1])
        if (
            cv.isContourConvex(corners.astype(np.float32))
            and min(np.linalg.norm(corners[i] - corners[0]) for i in (1, 3)) > 3
        ):
            yield corners, score


def crop(image: MatLike, quad: MatLike) -> tuple[MatLike, int]:
    w, h = (round(float(np.linalg.norm(quad[i] - quad[0]))) for i in (1, 3))
    target = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    transform = cv.getPerspectiveTransform(quad.astype(np.float32), target)
    patch = cv.warpPerspective(image, transform, (w, h), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    return (np.rot90(patch), 1) if h >= 1.5 * w else (patch, 0)


def reading_order(lines: list[Line]) -> list[Line]:
    if len(lines) < 2:
        return lines
    # Use the dominant orientation for mixed signs. Project only for sorting,
    # so flips and deskewing never change the returned vertices.
    votes = Counter(line.turns for line in lines)
    turns = max(range(4), key=votes.__getitem__)
    edges = [line.quad[(turns + 1) % 4] - line.quad[turns] for line in lines if line.turns == turns]
    axis = np.median([edge / np.linalg.norm(edge) for edge in edges], axis=0)
    down = np.array([-axis[1], axis[0]])

    def position(line: Line) -> tuple[float, float, float]:
        center = line.quad.mean(axis=0)
        return center @ down, center @ axis, np.ptp(line.quad @ down)

    entries = sorted(((position(line), line) for line in lines), key=lambda e: e[0])
    result: list[Line] = []
    start = 0
    while start < len(entries):
        anchor_y, _, anchor_height = entries[start][0]
        end = start + 1
        while end < len(entries):
            y, _, height = entries[end][0]
            if y - anchor_y > min(height, anchor_height) / 2:
                break
            end += 1
        row = sorted(entries[start:end], key=lambda entry: entry[0][1])
        result.extend(line for _, line in row)
        start = end
    return result
