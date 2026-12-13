"""Generate chronological training and last-view evaluation windows."""

from pathlib import Path
from prepare import prepare
from queries import make_queries
from last_view import make
import shutil
import sys

TRAIN = [-12, -10, -8, -6]
TEST = [-5, -4, -3, -2, -1]


def windows(data, cache):
    prepare(data, cache)
    make_queries(data, cache, TRAIN)
    make(cache, TRAIN + TEST)
    for d in TEST:
        shutil.copyfile(cache / f"latest{d}.parquet", cache / f"queries{d}.parquet")


if __name__ == "__main__":
    windows(Path(sys.argv[1]), Path(sys.argv[2]))
