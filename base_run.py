"""Generate recommendations, refit on the public log, or replay five labelled days."""

import argparse
import json
import os
import tempfile
import zipfile
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from build_all import generate
from windows import windows, TRAIN, TEST
from context import side, Context, prepare_global
from upgrade import write, load_context, fit_context
from check import validate
from coverage_days import coverage
from backtest import replay, restore_reference, calibrate, simulate
from last_view import make as make_last
from prepare import prepare
from fit_index import main as fit_index
from queries import make_queries
from rank import vocabulary
from rerank import fit, load

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"


def unpack(cache):
    index = cache / "index0"
    if (index / "READY").exists():
        return
    index.mkdir(exist_ok=True)
    for shard in sorted(MODELS.glob("index_*.zip")):
        with zipfile.ZipFile(shard) as src:
            for name in src.namelist():
                if Path(name).name != name or not name.endswith(".npz"):
                    raise ValueError(f"Unexpected file {name}")
                (index / name).write_bytes(src.read(name))
    (index / "READY").touch()


def contextualize(data, cache, days, jobs):
    generate(cache, days, jobs)
    prepare_global(data, cache, days)
    for d in days:
        context = Context(cache, d)
        for f in sorted((cache / f"intent{d}").glob("*.npz")):
            side(cache, d, int(f.stem), context)
        print("Context completed:", d, flush=True)


def evaluate(data, cache, jobs):
    windows(data, cache)
    contextualize(data, cache, TRAIN, jobs)
    v = vocabulary(data)
    folder = cache / "evaluation_weights"
    models = fit(cache, TRAIN, v, folder)
    fit_context(cache, TRAIN, v, folder)
    contextualize(data, cache, TEST, jobs)
    replay(cache, data, models, load_context(folder))
    coverage(cache)
    if restore_reference(cache, MODELS):
        print("Reference", calibrate(cache))
        if (data / "requests_extra.parquet").is_file():
            print("Simulation", simulate(cache, data))


def refit(data, cache, jobs, v):
    # The multi-anchor training samples for the original ensemble have a separate cache.
    base = cache / "original_fit"
    days = [-7, -4, -2, -1]
    prepare(data, base)
    make_queries(data, base, days)
    make_last(base, days)
    generate(base, days, jobs)
    folder = cache / "refit"
    models = fit(base, days, v, folder)
    windows(data, cache)
    for block in (TRAIN, TEST):
        contextualize(data, cache, block, jobs)
    fit_context(cache, TRAIN + TEST, v, folder, pair=False)
    fit_index(cache, cache / "index0", jobs)
    return models, load_context(folder, pair=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument(
        "--stage", choices=["predict", "evaluate", "train", "check"], default="predict"
    )
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    cache = args.cache.resolve()
    data = args.data.resolve()
    out = args.output.resolve()
    if args.stage == "check":
        print(json.dumps(validate(data, out), indent=2))
        return
    if args.stage == "evaluate":
        evaluate(data, cache, args.jobs)
        return
    prepare(data, cache)
    make_queries(data, cache, [])
    v = vocabulary(data)
    if args.stage == "train":
        models, extra = refit(data, cache, args.jobs, v)
    else:
        unpack(cache)
        models = load(MODELS)
        extra = load_context(MODELS, pair=False)
    contextualize(data, cache, [0], args.jobs)
    weights = json.loads((HERE / "report.json").read_text())["weights"]
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        csv = Path(tmp) / "answer.csv"
        write(data, cache, v, models, extra, weights, csv)
        checks = validate(data, csv)
        csv.replace(out)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
