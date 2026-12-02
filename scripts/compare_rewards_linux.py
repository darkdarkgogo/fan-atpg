"""Run paired full-dataset R1/R2 training and evaluate the final checkpoints."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from tempfile import mkstemp

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from fault_order_rl.checkpoint import atomic_write, load_checkpoint, write_json
from fault_order_rl.data import _sha256, load_manifest
from fault_order_rl.testing import (DEFAULT_LIBRARY, DEFAULT_TEST_DIR,
                                    discover_test_manifest, prepare_test_features)
from fault_order_rl.trainer import TrainConfig, evaluate_checkpoint


MODES = ("r1", "r2")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, lambda dest: dest.write(stream.getvalue().encode("utf-8")))


def freeze_experiment(args, manifest):
    settings = {
        "train_manifest": str(manifest.path), "train_manifest_digest": manifest.digest,
        "test_dir": str(args.test_dir), "library": str(args.library),
        "rounds": args.rounds, "seeds": args.seeds, "alpha": args.alpha,
        "device": args.device, "feature_device": args.feature_device,
        "threads": args.threads, "inference_chunk_size": args.inference_chunk_size,
    }
    path = args.output / "experiment.json"
    if path.is_file():
        if read_json(path) != settings:
            raise ValueError("Experiment settings changed. Use the original arguments or a new output directory.")
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Output directory is not empty and has no experiment.json.")
        write_json(path, settings)


def train_all(args, manifest, cases):
    runtime = ["--device", args.device, "--inference-chunk-size", str(args.inference_chunk_size)]
    threads = [] if args.threads is None else ["--threads", str(args.threads)]
    if any(not (run / "latest.pt").is_file() for run in cases.values()):
        subprocess.run([sys.executable, "scripts/prepare_fan_data.py", "--manifest", str(manifest.path),
                        "--device", args.feature_device, *threads], cwd=ROOT, check=True)

    identity = None
    for (seed, mode), run in cases.items():
        latest = run / "latest.pt"
        final = run / "final.pt"
        print(f"[{mode.upper()} / {seed}] {run}", flush=True)
        if not (final.is_file() and (run / "training_summary.json").is_file()):
            if latest.is_file():
                check_checkpoint(latest, "latest", args, manifest, seed, mode)
                source = ["--resume", str(latest)]
            else:
                source = ["--manifest", str(manifest.path), "--output", str(run),
                          "--seed", str(seed), "--reward-mode", mode, "--alpha", str(args.alpha)]
            subprocess.run([sys.executable, "-m", "fault_order_rl", "train", *source,
                            "--rounds", str(args.rounds), *runtime, *threads], cwd=ROOT, check=True)
        saved = check_checkpoint(final, "final", args, manifest, seed, mode)
        current = tuple(saved[key] for key in (
            "solver_digest", "artifacts", "training_protocol", "policy", "torch_version"))
        current += ({k: v for k, v in saved["config"].items() if k not in ("seed", "reward_mode")},)
        if identity is not None and current != identity:
            raise ValueError(f"Training artifacts or PPO settings differ across checkpoints: {final}")
        identity = current
        del saved


def check_checkpoint(path, kind, args, manifest, seed, mode):
    saved = load_checkpoint(path)
    expected = {"seed": seed, "reward_mode": mode, "alpha": args.alpha,
                "rounds": args.rounds, "gamma": 1.0}
    if (saved["kind"] != kind or saved["manifest_digest"] != manifest.digest
            or any(saved["config"].get(k) != value for k, value in expected.items())
            or (kind == "final" and saved["round"] != args.rounds)):
        raise ValueError(f"Checkpoint does not match the paired experiment: {path}")
    return saved


def evaluate_all(args, cases):
    manifest = args.output / "test_manifest.json"
    fd, name = mkstemp(dir=args.output)
    os.close(fd)
    candidate_path = Path(name)
    try:
        discover_test_manifest(args.test_dir, args.library, candidate_path)
        generated = candidate_path.read_bytes()
    finally:
        candidate_path.unlink()
    if manifest.is_file() and manifest.read_bytes() != generated:
        raise ValueError("Test netlists or library changed. Use a new output directory for comparison.")
    atomic_write(manifest, lambda dest: dest.write(generated))
    test_data = load_manifest(manifest)
    prepared = False
    reports = {}
    native_cache = {}
    for case, run in cases.items():
        output = run / "test"
        checkpoint = run / "final.pt"
        path = output / "summary.json"
        if path.is_file():
            report = read_json(path)
            if (report["evaluation_manifest_digest"] != test_data.digest
                    or report["checkpoint_sha256"] != _sha256(checkpoint)):
                raise ValueError(f"Evaluation does not match its checkpoint or test manifest: {path}")
        else:
            if not prepared:
                prepare_test_features(manifest, device=args.feature_device, threads=args.threads)
                prepared = True
            report = evaluate_checkpoint(checkpoint, output, manifest=manifest,
                                         device=args.device, threads=args.threads,
                                         inference_chunk_size=args.inference_chunk_size,
                                         native_cache=native_cache)
        reports[case] = report["comparison_by_circuit"]
    return reports, [circuit.name for circuit in test_data.circuits]


def paired_results(reports, seeds, circuits):
    pairs = []
    for seed in seeds:
        r1, r2 = (reports[seed, mode] for mode in MODES)
        if set(r1) != set(circuits) or set(r2) != set(circuits):
            raise ValueError(f"Incomplete evaluation for seed {seed}")
        for name in circuits:
            first, second = r1[name], r2[name]
            for key in ("native_pattern_count", "native_covered_equivalent_faults"):
                if first[key] != second[key]:
                    raise ValueError(f"Native FAN baseline differs for seed {seed}, {name}")
            row = {"seed": seed, "circuit": name, "native_patterns": first["native_pattern_count"],
                   "both_coverage_eligible": first["coverage_eligible"] and second["coverage_eligible"]}
            for mode, metrics in zip(MODES, (first, second)):
                row.update({f"{mode}_patterns": metrics["model_pattern_count"],
                            f"{mode}_coverage_eligible": metrics["coverage_eligible"],
                            f"{mode}_detected_coverage_pct": 100 * metrics["model_fault_coverage"],
                            f"{mode}_reduction_pct": metrics["pattern_reduction_percent"]})
            row["r2_minus_r1_patterns"] = row["r2_patterns"] - row["r1_patterns"]
            pairs.append(row)
    return pairs


def summary_metrics(rows):
    eligible = [row for row in rows if row["both_coverage_eligible"]]
    metrics = {"pairs": len(rows), "both_coverage_eligible": len(eligible),
               "ties": sum(row["r2_minus_r1_patterns"] == 0 for row in eligible)}
    for mode, sign in zip(MODES, (1, -1)):
        metrics.update({
            f"{mode}_coverage_passes": sum(row[f"{mode}_coverage_eligible"] for row in rows),
            f"{mode}_mean_detected_coverage_pct": mean(row[f"{mode}_detected_coverage_pct"] for row in rows),
            f"{mode}_mean_reduction_pct_both_eligible": (
                mean(row[f"{mode}_reduction_pct"] for row in eligible) if eligible else None),
            f"{mode}_total_patterns_both_eligible": sum(row[f"{mode}_patterns"] for row in eligible),
            f"{mode}_wins": sum(sign * row["r2_minus_r1_patterns"] > 0 for row in eligible),
        })
    return metrics


def training_curves(cases, rounds, circuit_count):
    rows = []
    for (seed, mode), run in cases.items():
        steps = 0
        for number in range(1, rounds + 1):
            path = run / "rounds" / f"round-{number:06d}"
            episodes = [read_json(p) for p in path.glob("circuit-*.json")]
            if len(episodes) != circuit_count:
                raise ValueError(f"Incomplete training data for {path}")
            steps += sum(episode["episode_steps"] for episode in episodes)
            rows.append({"seed": seed, "mode": mode, "round": number,
                         "cumulative_training_steps": steps,
                         "training_patterns_after_stc": sum(e["patterns_after_stc"] for e in episodes),
                         "coverage_passes": sum(e["coverage_valid"] for e in episodes),
                         "circuits": circuit_count})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/reward_ablation_full")
    parser.add_argument("--train-manifest", type=Path, default=ROOT / "configs/fan_train_full.json")
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[14, 15, 16])
    parser.add_argument("--alpha", type=float, default=TrainConfig.alpha)
    parser.add_argument("--device", default=os.environ.get("DEVICE") or "auto")
    parser.add_argument("--feature-device", default=os.environ.get("FEATURE_DEVICE") or None)
    parser.add_argument("--threads", type=int, default=os.environ.get("THREADS") or None)
    parser.add_argument("--inference-chunk-size", type=int,
                        default=os.environ.get("INFERENCE_CHUNK_SIZE") or "16384")
    args = parser.parse_args()
    for key in ("output", "train_manifest", "test_dir", "library"):
        setattr(args, key, getattr(args, key).resolve())
    args.feature_device = args.feature_device or args.device
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain distinct values")
    for seed in args.seeds:
        try:
            TrainConfig(rounds=args.rounds, alpha=args.alpha, seed=seed,
                        threads=1 if args.threads is None else args.threads,
                        inference_chunk_size=args.inference_chunk_size).validate()
        except ValueError as exc:
            parser.error(str(exc))

    train_manifest = load_manifest(args.train_manifest)
    freeze_experiment(args, train_manifest)
    cases = {(seed, mode): args.output / f"{mode}-seed-{seed}"
             for seed in args.seeds for mode in MODES}
    train_all(args, train_manifest, cases)
    write_csv(args.output / "training_curves.csv",
              training_curves(cases, args.rounds, len(train_manifest.circuits)))
    reports, circuits = evaluate_all(args, cases)
    pairs = paired_results(reports, args.seeds, circuits)
    by_seed = [dict(seed=seed, **summary_metrics([row for row in pairs if row["seed"] == seed]))
               for seed in args.seeds]
    summary = {"train_circuits": len(train_manifest.circuits), "test_circuits": len(circuits),
               "training_rounds": args.rounds, "seeds": args.seeds, **summary_metrics(pairs)}
    for mode in MODES:
        values = [row[f"{mode}_mean_reduction_pct_both_eligible"] for row in by_seed
                  if row[f"{mode}_mean_reduction_pct_both_eligible"] is not None]
        summary[f"{mode}_reduction_pct_seed_sd"] = stdev(values) if len(values) > 1 else None
    write_csv(args.output / "paired_by_circuit.csv", pairs)
    write_csv(args.output / "paired_by_seed.csv", by_seed)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted. Run the same command to resume the paired experiment.")
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
