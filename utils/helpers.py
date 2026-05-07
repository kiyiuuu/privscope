"""Shared utility functions."""

import time
import functools
from .logger import logger


def timeit(func):
    """Decorator to log function execution time."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        logger.debug(f"{func.__name__} took {elapsed:.2f}s")
        return result
    return wrapper


def safe_json_parse(text: str):
    """Safely parse JSON from LLM output, handling markdown code blocks."""
    import json
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:] if len(lines) > 1 else lines
        if lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    return json.loads(text)


def grid_to_coord(grid_row: int, grid_col: int, grid_size: int,
                  screen_w: int, screen_h: int):
    """Convert grid cell (row, col) to screen pixel coordinates."""
    cell_w = screen_w / grid_size
    cell_h = screen_h / grid_size
    x = int((grid_col + 0.5) * cell_w)
    y = int((grid_row + 0.5) * cell_h)
    return x, y


def coord_to_grid(x: int, y: int, grid_size: int,
                  screen_w: int, screen_h: int):
    """Convert screen pixel coordinates to grid cell (row, col)."""
    cell_w = screen_w / grid_size
    cell_h = screen_h / grid_size
    col = min(int(x / cell_w), grid_size - 1)
    row = min(int(y / cell_h), grid_size - 1)
    return row, col


def bbox_to_grids(bbox, grid_size: int, screen_w: int, screen_h: int):
    """Convert a bounding box (x1,y1,x2,y2) to set of grid cell indices."""
    x1, y1, x2, y2 = bbox
    r1, c1 = coord_to_grid(x1, y1, grid_size, screen_w, screen_h)
    r2, c2 = coord_to_grid(x2, y2, grid_size, screen_w, screen_h)
    cells = set()
    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            cells.add((r, c))
    return cells
