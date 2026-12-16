import logging
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, CancelledError, ThreadPoolExecutor, wait
from pathlib import Path
from time import monotonic

from .analysis import analyze_planned_chunk
from .llm import ChatModel, RequestControl


def run_batch(
    directory: Path, manifest: dict, entries: list[dict], model: ChatModel,
    control: RequestControl, run: dict, save: Callable[[dict], None],
) -> None:
    """Only the coordinator updates the persisted state. Workers publish separate files."""
    started = monotonic()
    queue = iter(entries)
    pending = {}
    with ThreadPoolExecutor(max_workers=run["concurrency"], thread_name_prefix="knowframes-chunk") as pool:
        while True:
            limit = 1 if control.limited.is_set() else run["concurrency"]
            while len(pending) < limit and not control.stopped.is_set():
                entry = next(queue, None)
                if entry is None:
                    break
                future = pool.submit(analyze_planned_chunk, directory, manifest, entry, model, control=control)
                pending[future] = entry["chunk_id"]

            run["limit"] = limit
            run["running"] = list(pending.values())
            run["elapsed_ms"] = round((monotonic() - started) * 1000)
            save(run)
            if not pending:
                return

            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                chunk_id = pending.pop(future)
                try:
                    outcome = future.result()
                except CancelledError:
                    continue
                except (OSError, RuntimeError, ValueError) as error:
                    run["failures"][chunk_id] = str(error) or "片段分析失败。"
                    run["failed"].append(chunk_id)
                except Exception:
                    logging.exception("片段 %s 分析异常", chunk_id)
                    run["failures"][chunk_id] = "片段分析异常，请查看服务终端。"
                    run["failed"].append(chunk_id)
                else:
                    run["failures"].pop(chunk_id, None)
                    if outcome.cached:
                        run["cached"].append(chunk_id)
                    else:
                        run["generated"].append(chunk_id)
                        if outcome.tokens is not None:
                            run["tokens"] += outcome.tokens
                            run["reported"] += 1
