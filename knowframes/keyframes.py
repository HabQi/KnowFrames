from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import av
from av.container import InputContainer
from PIL import Image, ImageChops, ImageFilter, ImageOps

from .slide_loops import compact_slide_loops


SLIDE_SAMPLE_INTERVAL_MS = 250
SLIDE_STABLE_MS = 500

MIN_CHANGED_TILES = 2
SLIDE_PAGE_CHANGE_TILES = 12
TILE_GRID = (16, 9)
PIXEL_DIFFERENCE_MASK = [255 if value >= 24 else 0 for value in range(256)]
EDGE_MASK = [255 if value >= 48 else 0 for value in range(256)]


class Keyframe(TypedDict):
    time_ms: int
    path: str


class FrameSegment(TypedDict):
    start_ms: int
    end_ms: int
    frame_paths: list[str]


class KeyframeIndex(TypedDict):
    frames: list[Keyframe]
    frame_mode: Literal["slides"]
    segments: list[FrameSegment]


@dataclass(frozen=True)
class _Sample:
    time_ms: int
    frame: av.VideoFrame
    preview: Image.Image


type SaveFrame = Callable[[_Sample], str]


def extract_keyframes(
    container: InputContainer,
    frames_dir: Path,
    *,
    ignore_bottom_percent: int = 0,
) -> KeyframeIndex:
    samples = _sample_frames(container, ignore_bottom_percent)
    first = next(samples, None)
    if first is None:
        raise ValueError("视频流未解码出带有效播放时间的画面。")

    frames: list[Keyframe] = []

    def save(sample: _Sample) -> str:
        name = f"{len(frames) + 1:06d}.jpg"
        sample.frame.to_image().save(frames_dir / name, quality=90)
        path = f"frames/{name}"
        frames.append({"time_ms": sample.time_ms, "path": path})
        return path

    duration_ms = round((container.duration or 0) * 1000 / av.time_base)
    segments = _slide_segments(first, samples, save, duration_ms)
    compact_slide_loops(frames, segments, frames_dir)
    return {"frames": frames, "frame_mode": "slides", "segments": segments}


def _sample_frames(
    container: InputContainer,
    ignore_bottom_percent: int,
) -> Iterator[_Sample]:
    start_seconds = (container.start_time or 0) / av.time_base
    width, height = 320, 180
    comparison_height = max(3, height * (100 - ignore_bottom_percent) // 100)
    next_sample_ms = 0
    last_sample_ms = -1
    last_frame: tuple[int, av.VideoFrame] | None = None

    def make_sample(time_ms: int, frame: av.VideoFrame) -> _Sample:
        preview = frame.to_image(width=width, height=height)
        if ignore_bottom_percent:
            preview = preview.crop((0, 0, width, comparison_height))
        return _Sample(time_ms, frame, preview)

    for frame in container.decode(video=0):
        frame_time = frame.time
        if frame_time is None:
            continue
        time_ms = round((frame_time - start_seconds) * 1000)
        last_frame = (time_ms, frame)
        if time_ms < next_sample_ms:
            continue
        next_sample_ms = (time_ms // SLIDE_SAMPLE_INTERVAL_MS + 1) * SLIDE_SAMPLE_INTERVAL_MS
        last_sample_ms = time_ms
        yield make_sample(time_ms, frame)

    if last_frame is not None and last_frame[0] > last_sample_ms:
        time_ms, frame = last_frame
        yield make_sample(time_ms, frame)


def _active_tiles(mask: Image.Image) -> int:
    tiles = mask.resize(TILE_GRID, Image.Resampling.BOX)
    return sum(tiles.histogram()[5:])


def _changed_tiles(before: _Sample, after: _Sample) -> int:
    red, green, blue = ImageChops.difference(before.preview, after.preview).split()
    max_difference = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    return _active_tiles(max_difference.point(PIXEL_DIFFERENCE_MASK))


def _page_edges(sample: _Sample) -> Image.Image:
    edges = sample.preview.convert("L").filter(ImageFilter.FIND_EDGES).point(EDGE_MASK)
    inside = edges.crop((1, 1, edges.width - 1, edges.height - 1))
    return ImageOps.expand(inside, border=1, fill=0)


def _slide_segments(
    first: _Sample, samples: Iterator[_Sample], save: SaveFrame, duration_ms: int
) -> list[FrameSegment]:
    segments: list[FrameSegment] = []
    page_start_ms = first.time_ms
    page_frame = first
    page_paths: list[str] = []
    stable = first
    previous = first
    pending_since_ms: int | None = None
    last_motion_ms = first.time_ms

    def accept_stable_frame(sample: _Sample, change_start_ms: int) -> None:
        nonlocal page_frame, page_paths, page_start_ms

        changed = _changed_tiles(page_frame, sample)
        if changed == 0:
            return

        new_edges = _page_edges(sample)
        if _active_tiles(new_edges) == 0:
            return

        old_edges = _page_edges(page_frame)
        missing_edges = ImageChops.subtract(old_edges, new_edges.filter(ImageFilter.MaxFilter(3)))
        missing_tiles = _active_tiles(missing_edges)
        if (
            changed >= SLIDE_PAGE_CHANGE_TILES
            and missing_tiles >= 4
            and missing_tiles * 2 >= _active_tiles(old_edges)
        ):
            page_paths.append(save(page_frame))
            segments.append({
                "start_ms": page_start_ms,
                "end_ms": change_start_ms,
                "frame_paths": page_paths,
            })
            page_start_ms = change_start_ms
            page_paths = []
        elif missing_tiles >= MIN_CHANGED_TILES:
            page_paths.append(save(page_frame))
        page_frame = sample

    for sample in samples:
        adjacent_changes = _changed_tiles(previous, sample)
        moving = adjacent_changes >= MIN_CHANGED_TILES
        if pending_since_ms is None:
            if moving or _changed_tiles(stable, sample) > 0:
                pending_since_ms = sample.time_ms
                last_motion_ms = sample.time_ms
        elif moving:
            if adjacent_changes >= SLIDE_PAGE_CHANGE_TILES and previous.time_ms > last_motion_ms:
                # A short pause can show the completed page just before a cut.
                accept_stable_frame(previous, pending_since_ms)
                stable = previous
                pending_since_ms = sample.time_ms
            last_motion_ms = sample.time_ms
        elif sample.time_ms - last_motion_ms >= SLIDE_STABLE_MS:
            accept_stable_frame(sample, pending_since_ms)
            stable = sample
            pending_since_ms = None
        previous = sample

    if pending_since_ms is not None and previous.time_ms > last_motion_ms:
        accept_stable_frame(previous, pending_since_ms)

    page_paths.append(save(page_frame))
    segments.append({
        "start_ms": page_start_ms,
        "end_ms": max(duration_ms, previous.time_ms),
        "frame_paths": page_paths,
    })
    return segments
