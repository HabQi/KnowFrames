from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageChops, ImageStat

if TYPE_CHECKING:
    from .keyframes import FrameSegment, Keyframe


def compact_slide_loops(
    frames: list[Keyframe], segments: list[FrameSegment], frames_dir: Path
) -> None:
    if len(frames) < 4:
        return

    times = [frame["time_ms"] for frame in frames]
    previews = [load_slide_preview(frames_dir / Path(frame["path"]).name) for frame in frames]
    repeats = _find_repeats(times, previews)
    loops = _find_loops(times, previews, repeats)
    if not loops:
        return

    page_by_path = {
        path: page for page, segment in enumerate(segments) for path in segment["frame_paths"]
    }
    removed = set()
    page_ranges: list[tuple[int, int]] = []
    for first, restart, last in loops:
        start_page = page_by_path[frames[first]["path"]]
        end_page = page_by_path[frames[last]["path"]]
        if page_ranges and start_page <= page_ranges[-1][1]:
            page_ranges[-1] = (page_ranges[-1][0], end_page)
        else:
            page_ranges.append((start_page, end_page))
        removed.update(
            frames[repeated]["path"]
            for earlier in range(first, last)
            for repeated in repeats[earlier]
            if restart <= repeated <= last
        )

    compacted: list[FrameSegment] = []
    previous = 0
    for start_page, end_page in page_ranges:
        compacted.extend(segments[previous:start_page])
        compacted.append({
            "start_ms": segments[start_page]["start_ms"],
            "end_ms": segments[end_page]["end_ms"],
            "frame_paths": [
                path
                for segment in segments[start_page : end_page + 1]
                for path in segment["frame_paths"]
                if path not in removed
            ],
        })
        previous = end_page + 1
    compacted.extend(segments[previous:])

    # Drop duplicate screenshots before the staged result is published.
    for path in removed:
        (frames_dir / Path(path).name).unlink()
    frames[:] = [frame for frame in frames if frame["path"] not in removed]
    segments[:] = compacted


def load_slide_preview(path: Path) -> Image.Image:
    with Image.open(path) as image:
        # Ignore captions near the bottom when comparing slide content.
        return image.convert("L").resize((160, 90)).crop((0, 0, 160, 78))


def _find_repeats(times: list[int], previews: list[Image.Image]) -> list[list[int]]:
    repeats: list[list[int]] = [[] for _ in previews]
    for first, preview in enumerate(previews):
        for second in range(first + 1, len(previews)):
            gap = times[second] - times[first]
            if gap > 20_000:
                break
            if gap < 2_000:
                continue
            difference = ImageChops.difference(preview, previews[second])
            if ImageStat.Stat(difference).mean[0] <= 0.5:
                local = difference.resize((16, 8), Image.Resampling.BOX)
                if local.getextrema()[1] <= 3:
                    repeats[first].append(second)
    return repeats


def _find_loops(
    times: list[int], previews: list[Image.Image], repeats: list[list[int]]
) -> list[tuple[int, int, int]]:
    loops: list[tuple[int, int, int]] = []
    for first, repeated in enumerate(repeats):
        for restart in repeated:
            period = times[restart] - times[first]
            last = restart
            # Require a different visual state to repeat at the same interval.
            for phase in range(first + 1, restart):
                offset = times[phase] - times[first]
                if offset > 4_000:
                    break
                if offset < 500 or not repeats[phase]:
                    continue
                difference = ImageChops.difference(previews[first], previews[phase])
                if ImageStat.Stat(difference).mean[0] < 2:
                    continue
                for candidate in repeats[phase]:
                    if candidate > restart and abs(times[candidate] - times[phase] - period) <= 650:
                        last = max(last, candidate)
            if last == restart:
                continue
            if loops and first <= loops[-1][2]:
                start, previous_restart, previous_end = loops[-1]
                loops[-1] = (start, min(previous_restart, restart), max(previous_end, last))
            else:
                loops.append((first, restart, last))
    return loops
