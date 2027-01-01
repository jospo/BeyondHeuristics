"""Run independent jobs in worker processes."""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from typing import Any

from tqdm import tqdm


def run_parallel(function: Callable, jobs: list[tuple], workers: int, name: str) -> list[Any]:
    """Results of ``function(*job)`` in the order of the jobs; the first error stops the run."""
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(function, *job) for job in jobs]
        try:
            for future in tqdm(as_completed(futures), total=len(futures), desc=name):
                future.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        return [future.result() for future in futures]
