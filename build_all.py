from pathlib import Path
from base import build_both
from add_intent import extend
from concurrent.futures import ProcessPoolExecutor
from windows import TRAIN, TEST
import sys, time


def process(args):
    build_both(args)
    return extend(args)


def generate(cache, days, jobs):
    parts = sorted(
        range(96),
        key=lambda k: (cache / f"events/part={k}/data_0.parquet").stat().st_size,
        reverse=True,
    )
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, k in enumerate(pool.map(process, [(cache, k, days) for k in parts])):
            if (i + 1) % 8 == 0:
                print("Built", days, i + 1, flush=True)


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    for days in [TRAIN, TEST, [0]]:
        while not all((cache / f"queries{day}.parquet").is_file() for day in days):
            time.sleep(2)
        generate(cache, days, 4)
