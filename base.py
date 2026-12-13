from concurrent.futures import ProcessPoolExecutor

from build import build_part
from buyer_knn import process


def build_both(arg):
    build_part(arg)
    return process(arg)


def main(cache, days, jobs):
    sizes = {
        k: (cache / "events" / f"part={k}" / "data_0.parquet").stat().st_size for k in range(96)
    }
    parts = sorted(sizes, key=sizes.get, reverse=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, k in enumerate(pool.map(build_both, [(cache, k, days) for k in parts])):
            if (i + 1) % 8 == 0:
                print("Built", i + 1, flush=True)
