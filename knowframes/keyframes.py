from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal, TypedDict

import av
from av.container import InputContainer
from PIL import Image, ImageChops, ImageFilter, ImageOps

from .slide_loops import compact_slide_loops, comparison_area, slide_preview


SLIDE_SAMPLE_INTERVAL_MS = 250
SLIDE_STABLE_MS = 500
CLEAR_CONFIRM_MS = 15_000
MIN_STEP_MS = 8_000
WRITING_STEP_MS = 4_000
MIN_PERSISTENT_TILES = 4
MIN_ADDED_TILES = 12
MIN_REMOVED_TILES = 6

MIN_CHANGED_TILES = 2
SLIDE_PAGE_CHANGE_TILES = 12
TILE_GRID = (16, 9)
MIN_TILE_COVERAGE = 5  # About 2% of a tile on a 0–255 mask.
PIXEL_DIFFERENCE_MASK = [255 if value >= 24 else 0 for value in range(256)]
EDGE_MASK = [255 if value >= 48 else 0 for value in range(256)]


class Keyframe(TypedDict):
    time_ms: int
    path: str


class FrameOccurrence(Keyframe):
    group_start_ms: int
    group_end_ms: int


class FrameSegment(TypedDict):
    start_ms: int
    end_ms: int
    frame_paths: list[str]


class KeyframeIndex(TypedDict):
    frames: list[Keyframe]
    occurrences: list[FrameOccurrence]
    ignore_bottom_percent: int
    frame_mode: Literal["slides"]
    segments: list[FrameSegment]


@dataclass(frozen=True)
class _Sample:
    time_ms: int
    frame: av.VideoFrame
    preview: Image.Image

    @cached_property
    def edges(self) -> Image.Image:
        gray = self.preview.convert("L")
        if gray.height < 3:
            gray = gray.resize((gray.width, 3))
        edges = gray.filter(ImageFilter.FIND_EDGES).point(EDGE_MASK)
        inside = edges.crop((1, 1, edges.width - 1, edges.height - 1))
        return ImageOps.expand(inside, border=1, fill=0)

    @cached_property
    def edge_regions(self) -> tuple[int, int]:
        return _edge_regions(self.edges)

    @cached_property
    def expanded_edges(self) -> Image.Image:
        return self.edges.filter(ImageFilter.MaxFilter(3))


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
    previews: list[Image.Image] = []

    def save(sample: _Sample) -> str:
        name = f"{len(frames) + 1:06d}.jpg"
        sample.frame.to_image().save(frames_dir / name, quality=90)
        path = f"frames/{name}"
        frames.append({"time_ms": sample.time_ms, "path": path})
        previews.append(slide_preview(sample.preview))
        return path

    duration_ms = round((container.duration or 0) * 1000 / av.time_base)
    segments = _slide_segments(first, samples, save, duration_ms)
    # Keep the original page boundaries even when a loop merges several pages.
    time_by_path = {frame["path"]: frame["time_ms"] for frame in frames}
    occurrences: list[FrameOccurrence] = [
        {
            "path": path, "time_ms": time_by_path[path],
            "group_start_ms": group["start_ms"], "group_end_ms": group["end_ms"],
        }
        for group in segments for path in group["frame_paths"]
    ]
    aliases = compact_slide_loops(frames, segments, frames_dir, previews)
    for occurrence in occurrences:
        path = occurrence["path"]
        occurrence["path"] = aliases.get(path, path)
    return {
        "frames": frames, "frame_mode": "slides", "segments": segments,
        "occurrences": occurrences, "ignore_bottom_percent": ignore_bottom_percent,
    }


def _sample_frames(
    container: InputContainer,
    ignore_bottom_percent: int,
) -> Iterator[_Sample]:
    start_seconds = (container.start_time or 0) / av.time_base
    next_sample_ms = 0
    last_sample_ms = -1
    last_frame: tuple[int, av.VideoFrame] | None = None

    def make_sample(time_ms: int, frame: av.VideoFrame) -> _Sample:
        preview = frame.to_image(width=320, height=180)
        return _Sample(time_ms, frame, comparison_area(preview, ignore_bottom_percent))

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
    return sum(tiles.histogram()[MIN_TILE_COVERAGE:])


def _changed_tiles(before: _Sample, after: _Sample) -> int:
    red, green, blue = ImageChops.difference(before.preview, after.preview).split()
    max_difference = ImageChops.lighter(ImageChops.lighter(red, green), blue)
    return _active_tiles(max_difference.point(PIXEL_DIFFERENCE_MASK))


def _edge_regions(mask: Image.Image) -> tuple[int, int]:
    # Compare the top third and the body separately so a shared banner
    # doesn't dominate the amount of content replaced on a slide.
    tiles = mask.resize(TILE_GRID, Image.Resampling.BOX).tobytes()
    split = len(tiles) // 3
    return (
        sum(v >= MIN_TILE_COVERAGE for v in tiles[:split]),
        sum(v >= MIN_TILE_COVERAGE for v in tiles[split:]),
    )


def _unique_edges(sample: _Sample, other: _Sample) -> Image.Image:
    return ImageChops.subtract(sample.edges, other.expanded_edges)


def _layout_replaced(before: _Sample, after: _Sample, removed: tuple[int, int], added: tuple[int, int]) -> bool:
    old_title, old_body = removed
    new_title, new_body = added
    if min(old_title, new_title) >= 2 and min(old_body, new_body) >= 6:
        return True
    # Slides can keep the same title across several distinct derivations.
    return (
        min(old_body, new_body) >= 10
        and old_body * 3 >= before.edge_regions[1]
        and new_body * 3 >= after.edge_regions[1]
    )


def _writing_progress(base: _Sample, previous: _Sample, current: _Sample) -> bool:
    if _active_tiles(_unique_edges(base, previous)) >= MIN_CHANGED_TILES:
        return False
    added = _unique_edges(previous, base)
    persistent = ImageChops.darker(added, current.expanded_edges)
    return _active_tiles(persistent) >= MIN_PERSISTENT_TILES


class _PageSteps:
    """Compress one page independently of the decision to start a new one."""

    def __init__(self, first: _Sample, save: SaveFrame) -> None:
        self.save = save
        self.paths: list[str] = []
        self.latest = self.step_start = first

    def advance(self, sample: _Sample, removed_tiles: int) -> None:
        if removed_tiles >= MIN_REMOVED_TILES:
            self.paths.append(self.save(self.latest))
            self.step_start = sample
        elif sum(self.step_start.edge_regions) < MIN_CHANGED_TILES:
            self.step_start = sample
        elif (
            (not self.paths or sample.time_ms - self.step_start.time_ms >= MIN_STEP_MS)
            and _active_tiles(_unique_edges(sample, self.step_start)) >= MIN_ADDED_TILES
        ):
            self.paths.append(self.save(self.step_start))
            self.step_start = sample
        self.latest = sample

    def finish(self) -> list[str]:
        self.paths.append(self.save(self.latest))
        return self.paths


@dataclass(frozen=True)
class _PendingClear:
    start_ms: int
    sample: _Sample
    removed_tiles: int


class _PageTracker:
    def __init__(self, first: _Sample, save: SaveFrame) -> None:
        self.save = save
        self.segments: list[FrameSegment] = []
        self.start_ms = first.time_ms
        self.steps = _PageSteps(first, save)
        self.pending: _PendingClear | None = None

    def _commit_page(self, end_ms: int) -> None:
        self.segments.append({
            "start_ms": self.start_ms,
            "end_ms": end_ms,
            "frame_paths": self.steps.finish(),
        })

    def _keep_erasure(self) -> None:
        # No replacement followed. Preserve the work before the erasure,
        # but never make a blank transition the representative image.
        if self.pending and sum(self.pending.sample.edge_regions):
            self.steps.advance(self.pending.sample, self.pending.removed_tiles)
        self.pending = None

    def finish(self, end_ms: int) -> list[FrameSegment]:
        self._keep_erasure()
        self._commit_page(end_ms)
        return self.segments

    def expire_clear(self, time_ms: int) -> None:
        if self.pending and time_ms - self.pending.sample.time_ms > CLEAR_CONFIRM_MS:
            self._keep_erasure()

    def advance_writing(self, previous: _Sample, current: _Sample) -> bool:
        if self.pending or not _writing_progress(self.steps.latest, previous, current):
            return False
        self.steps.advance(previous, 0)
        return True

    def accept(self, sample: _Sample, change_ms: int) -> None:
        before = self.steps.latest
        changed = _changed_tiles(before, sample)
        if not changed:
            self.pending = None
            return

        removed = _edge_regions(_unique_edges(before, sample))
        lost = sum(removed)
        if changed >= SLIDE_PAGE_CHANGE_TILES and lost >= 4:
            added = _edge_regions(_unique_edges(sample, before))
            cleared = lost * 2 >= sum(before.edge_regions)
            if cleared and sum(added) < 4:
                # Hold the original page while a title or a first formula appears.
                # Compare subsequent reveals against it, not the empty slide.
                if self.pending is None:
                    self.pending = _PendingClear(change_ms, sample, lost)
                return

            if cleared or _layout_replaced(before, sample, removed, added):
                boundary = self.pending.start_ms if self.pending else change_ms
                self._commit_page(boundary)
                self.start_ms = boundary
                self.steps = _PageSteps(sample, self.save)
                self.pending = None
                return

        # The original content returned or only a same-page edit remains.
        self.pending = None
        if sum(sample.edge_regions):
            self.steps.advance(sample, lost)


def _slide_segments(
    first: _Sample, samples: Iterator[_Sample], save: SaveFrame, duration_ms: int
) -> list[FrameSegment]:
    pages = _PageTracker(first, save)
    stable = previous = first
    motion_ms: int | None = None
    structure_ms: int | None = None
    last_motion_ms = first.time_ms
    next_writing_check = 0

    for sample in samples:
        pages.expire_clear(sample.time_ms)
        if motion_ms is None:
            changed = _changed_tiles(stable, sample)
            if changed:
                motion_ms = last_motion_ms = sample.time_ms
                structure_ms = sample.time_ms if changed >= SLIDE_PAGE_CHANGE_TILES else None
                next_writing_check = sample.time_ms + WRITING_STEP_MS
            previous = sample
            continue

        adjacent_changes = _changed_tiles(previous, sample)
        if adjacent_changes >= MIN_CHANGED_TILES:
            if adjacent_changes >= SLIDE_PAGE_CHANGE_TILES:
                next_writing_check = sample.time_ms + WRITING_STEP_MS
                if previous.time_ms > last_motion_ms:
                    # A short pause can show the completed page just before a cut.
                    pages.accept(previous, structure_ms or motion_ms)
                    motion_ms = sample.time_ms
                    structure_ms = None
                # A pointer may have been moving long before the actual cut.
                if structure_ms is None:
                    structure_ms = sample.time_ms
            elif sample.time_ms >= next_writing_check:
                next_writing_check = sample.time_ms + WRITING_STEP_MS
                if pages.advance_writing(previous, sample):
                    motion_ms = sample.time_ms
                    structure_ms = None
            last_motion_ms = sample.time_ms
        elif sample.time_ms - last_motion_ms >= SLIDE_STABLE_MS:
            pages.accept(sample, structure_ms or motion_ms)
            stable = sample
            motion_ms = None
        previous = sample

    if motion_ms is not None and previous.time_ms > last_motion_ms:
        pages.accept(previous, structure_ms or motion_ms)

    return pages.finish(max(duration_ms, previous.time_ms))
