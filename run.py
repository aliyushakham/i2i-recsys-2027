"""Reproduce the two-day comparison, refit models, or score the official requests."""

import argparse
import json
import tempfile
from pathlib import Path
from base_run import MODELS, HERE, unpack, contextualize, refit
from alllog import partition
from context import prepare_global
from model5 import fit5, load5, audit, write5
from forecast import forecast
from routes import build_routes
from place import build_geo
from bridge import make_bridge
from rescore import models, make_scores
from stack import train, load_stack
from prepare import prepare
from queries import make_queries
from rank import vocabulary
from windows import windows, TEST, TRAIN
from rerank import fit
from upgrade import fit_context
from check import validate
from concurrent.futures import ProcessPoolExecutor


def walk_block(args):
    cache, d, k = args
    make_bridge(cache, d, k)


def features(data, cache, days, jobs, v, base):
    if all((cache / f"scores{d}/{p}.npz").is_file() for p in range(96) for d in days):
        return
    partition(data, cache)
    contextualize(data, cache, days, jobs)
    parts = sorted(
        range(96),
        key=lambda p: -(cache / f"events/part={p}/data_0.parquet").stat().st_size,
    )
    with ProcessPoolExecutor(max_workers=min(jobs, 3)) as pool:
        for d in days:
            missing = [p for p in parts if not (cache / f"walk{d}/{p}.npz").is_file()]
            list(pool.map(walk_block, [(cache, d, p) for p in missing]))
            missing = [p for p in parts if not (cache / f"scores{d}/{p}.npz").is_file()]
            if missing:
                make_scores(cache, d, v, base, missing)


def enrich_features(data, cache, days, jobs, v, base):
    features(data, cache, days, jobs, v, base)

    def missing(prefix):
        return [
            d
            for d in days
            if any(not (cache / f"{prefix}{d}/{p}.npz").is_file() for p in range(96))
        ]

    geo_days = missing("areas")
    if geo_days:
        prepare_global(data, cache, geo_days)
        build_geo(data, cache, geo_days)
    route_days = missing("routes")
    if route_days:
        partition(data, cache)
        build_routes(cache, route_days, jobs)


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
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    prepare(data, cache)
    v = vocabulary(data)
    if args.stage in ("evaluate", "train"):
        windows(data, cache)
        early = MODELS / "early"
        if args.stage == "train":
            early = cache / "refit_early"
            contextualize(data, cache, TRAIN, args.jobs)
            fit(cache, TRAIN, v, early)
            fit_context(cache, TRAIN, v, early, pair=False)
        enrich_features(data, cache, TEST, args.jobs, v, models(early))
        old_tune = train(cache, TEST[:2], cache / "stack_models" / "tune")
        old_audit = train(cache, TEST[:3], cache / "stack_models" / "audit")
        new_tune = fit5(cache, TEST[:2], cache / "v5tune")
        new_audit = fit5(cache, TEST[:3], cache / "v5audit")
        report = audit(cache, new_tune, new_audit, old_tune, old_audit)
        if args.stage == "evaluate":
            print("Scenario assuming V4 obtained 0.18128", forecast(data, cache))
            return
        stack = train(cache, TEST, cache / "refit_stack")
        extra = fit5(cache, TEST, cache / "v5final")
        primary, more = refit(data, cache, args.jobs, v)
        base = primary + more
    else:
        make_queries(data, cache, [])
        unpack(cache)
        base = models(MODELS)
        stack = load_stack(MODELS)
        extra = load5(MODELS)
        report = json.loads((HERE / "report.json").read_text())
    enrich_features(data, cache, [0], args.jobs, v, base)
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        csv = Path(tmp) / "answer.csv"
        write5(data, cache, stack, extra, report["params"], csv)
        checks = validate(data, csv)
        csv.replace(out)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
