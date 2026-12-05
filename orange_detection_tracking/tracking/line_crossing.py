from __future__ import annotations

from typing import Literal


class LineCrossing:
    def __init__(
        self,
        orientation: Literal["horizontal", "vertical"] = "horizontal",
        position_ratio: float = 0.65,
        margin: int = 3,
        crossing_direction: Literal["down", "up", "right", "left"] = "down",
        line_points: list[list[int]] | None = None,
    ):
        if not 0.0 <= position_ratio <= 1.0:
            raise ValueError("position_ratio must be between 0 and 1")
        self.orientation = orientation
        self.position_ratio = position_ratio
        self.margin = margin
        self.crossing_direction = crossing_direction
        self.line_points = line_points

    def position(self, frame_width: int, frame_height: int) -> tuple[tuple[int, int], tuple[int, int]]:
        if self.line_points is not None and len(self.line_points) >= 2:
            p1 = tuple(map(int, self.line_points[0]))
            p2 = tuple(map(int, self.line_points[1]))
            return p1, p2
        if self.orientation == "horizontal":
            y = int(frame_height * self.position_ratio)
            return (0, y), (frame_width - 1, y)
        x = int(frame_width * self.position_ratio)
        return (x, 0), (x, frame_height - 1)

    def crosses(self, previous_center: tuple[float, float] | None, center: tuple[float, float], frame_width: int, frame_height: int) -> bool:
        if previous_center is None:
            return False

        p1, p2 = self.position(frame_width, frame_height)
        if self.orientation == "horizontal":
            line_y = p1[1]
            before = previous_center[1]
            after = center[1]
            if self.crossing_direction in ("down", "up"):
                if self.crossing_direction == "down":
                    return before <= line_y + self.margin and after > line_y + self.margin
                return before >= line_y - self.margin and after < line_y - self.margin
        else:
            line_x = p1[0]
            before = previous_center[0]
            after = center[0]
            if self.crossing_direction == "right":
                return before <= line_x + self.margin and after > line_x + self.margin
            if self.crossing_direction == "left":
                return before >= line_x - self.margin and after < line_x - self.margin
        return False
