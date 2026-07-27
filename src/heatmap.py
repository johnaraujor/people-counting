"""Accumulates where people stood, and renders it as a heatmap over a still frame."""

from __future__ import annotations

import cv2
import numpy as np


class Heatmap:
    """Adds up foot positions on a downscaled grid, then blurs and colourises the result.

    Working at 1/`scale` resolution keeps the per-frame cost negligible; the blur at
    render time is what turns the sparse dots into a smooth density map.
    """

    def __init__(self, width: int, height: int, scale: int = 4, radius: int = 3) -> None:
        self.width = width
        self.height = height
        self.scale = max(1, scale)
        self.radius = max(1, radius)
        self.grid = np.zeros((max(1, height // self.scale), max(1, width // self.scale)),
                             dtype=np.float32)
        self.samples = 0

    def add(self, point: tuple[float, float]) -> None:
        x = int(point[0] / self.scale)
        y = int(point[1] / self.scale)
        if 0 <= x < self.grid.shape[1] and 0 <= y < self.grid.shape[0]:
            cv2.circle(self.grid, (x, y), self.radius, 1.0, -1)
            self.samples += 1

    def render(self, background: np.ndarray, alpha: float = 0.65,
               threshold: float = 0.06) -> np.ndarray:
        """Blend the density map over `background`. Cold, empty areas stay untouched."""
        if self.samples == 0:
            return background.copy()

        blurred = cv2.GaussianBlur(self.grid, (0, 0), sigmaX=self.grid.shape[1] / 90 + 1.5)
        peak = float(blurred.max())
        if peak <= 0:
            return background.copy()
        normalised = np.clip(blurred / peak, 0.0, 1.0)

        full = cv2.resize(normalised, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        coloured = cv2.applyColorMap((full * 255).astype(np.uint8), cv2.COLORMAP_TURBO)

        # Fade in the overlay with intensity, so quiet corners keep the original image.
        weight = np.clip((full - threshold) / max(1e-6, 1.0 - threshold), 0.0, 1.0) * alpha
        weight = weight[:, :, None]
        blended = background.astype(np.float32) * (1 - weight) + coloured.astype(np.float32) * weight
        return blended.astype(np.uint8)


def add_legend(image: np.ndarray, title: str) -> np.ndarray:
    """Draw a title and a low->high colour bar in the bottom-left corner."""
    out = image.copy()
    h, w = out.shape[:2]
    bar_w, bar_h = min(280, w // 4), 12
    x, y = 20, h - 46

    ramp = np.linspace(0, 255, bar_w, dtype=np.uint8)[None, :].repeat(bar_h, axis=0)
    out[y:y + bar_h, x:x + bar_w] = cv2.applyColorMap(ramp, cv2.COLORMAP_TURBO)
    cv2.rectangle(out, (x, y), (x + bar_w, y + bar_h), (255, 255, 255), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(out, title, (x, y - 10), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, "less", (x, y + bar_h + 16), font, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(out, "more", (x + bar_w - 38, y + bar_h + 16), font, 0.45, (235, 235, 235), 1,
                cv2.LINE_AA)
    return out
