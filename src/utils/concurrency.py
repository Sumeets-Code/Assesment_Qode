"""
Thin concurrency helpers.

Design choice: threads, not processes or asyncio, for the scraping stage.

Why not multiprocessing?
    Each worker needs its own Selenium/Chrome instance, which is already a
    separate OS process (the browser) doing the heavy lifting. Our Python
    code is I/O-bound (waiting on network + DOM rendering), so the GIL is
    barely a factor. Multiprocessing would mean N Python interpreters +
    N Chrome processes -- much higher memory overhead for no real gain.

Why not asyncio?
    Selenium's sync API isn't awaitable, and Playwright (which has a real
    async API) is arguably the better long-term choice -- see
    docs/TECHNICAL_APPROACH.md for that tradeoff. Given the "no paid APIs,
    Selenium suggested" constraint, threads are the pragmatic fit.

ThreadPoolExecutor also gives us bounded concurrency for free (max_workers),
which matters because each hashtag gets its own Chrome instance -- we don't
want 20 Chrome processes spawned if someone passes 20 hashtags.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Iterable, TypeVar, List, Tuple

T = TypeVar("T")
R = TypeVar("R")


def run_concurrent(items: Iterable[T], fn: Callable[[T], R],
                    max_workers: int = 4) -> List[Tuple[T, R, Exception]]:
    """
    Runs fn(item) for each item concurrently. Never lets one failure kill
    the batch -- each result is (item, result_or_None, exception_or_None)
    so the caller decides how to handle partial failures (which, for a
    24-hour scraping run, WILL happen).
    """
    results: List[Tuple[T, R, Exception]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_item = {pool.submit(fn, item): item for item in items}
        for future in as_completed(future_to_item):
            item = future_to_item[future]
            try:
                results.append((item, future.result(), None))
            except Exception as exc:  # noqa: BLE001 - intentionally broad, logged upstream
                results.append((item, None, exc))
    return results
