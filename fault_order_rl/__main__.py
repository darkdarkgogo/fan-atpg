"""Command line entry point: validate inputs, train once, test independently."""

import argparse
import json
from pathlib import Path
import sys

from .data import load_all_circuits, load_manifest
from .environment import FanEnvironment
from .trainer import (TrainConfig, Trainer,
                      evaluate_checkpoint)
from .testing import (DEFAULT_TEST_DIR, DEFAULT_LIBRARY, discover_test_manifest,
                      prepare_test_features)
from .runtime import configure_runtime, default_threads


def _print_evaluation_by_circuit(report):
    columns = (
        ("circuit", "circuit"),
        ("checkpoint", "checkpoint_kind"),
        ("round", "round"),
        ("native_cov", "native_fault_coverage"),
        ("model_cov", "model_fault_coverage"),
        ("cov_delta_pp", "fault_coverage_increase_percentage_points"),
        ("native_patterns", "native_pattern_count"),
        ("model_patterns", "model_pattern_count"),
        ("pattern_reduction", "pattern_reduction"),
        ("reduction_pct", "pattern_reduction_percent"),
    )
    print("\t".join(label for label, _ in columns))
    for comparison in report["comparison_by_circuit"].values():
        values = []
        for _, key in columns:
            value = comparison[key]
            if value is None:
                values.append("N/A")
            elif key in ("native_fault_coverage", "model_fault_coverage"):
                values.append("{:.6%}".format(value))
            elif key in ("fault_coverage_increase_percentage_points",
                         "pattern_reduction_percent"):
                values.append("{:+.6f}".format(value))
            else:
                values.append(str(value))
        print("\t".join(values))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Dynamic BFS-filtered ranked-DTC actor-critic PPO with FAN: configurable rounds, "
            "4-circuit rollout batches, 128-transition PPO minibatches, "
            "normalized entropy, TensorBoard monitoring, Primary backtrack=100, "
            "DTC secondary backtrack=50, schema=10; training has no test evaluation"
        ))
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Validate all artifacts without ATPG episodes")
    validate.add_argument("--manifest", type=Path, required=True)
    train = commands.add_parser("train")
    source = train.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--resume", type=Path)
    train.add_argument("--output", type=Path)
    train.add_argument("--rounds", type=int, default=None, help="Positive training rounds (default: 1)")
    train.add_argument("--reward-mode", choices=("r1", "r2"),
                       help="R1 terminal-only or R2 step rewards with terminal correction (default: r2)")
    train.add_argument("--alpha", type=float,
                       help="New-fault detection reward weight for a new run (default: 0.1)")
    train.add_argument("--seed", type=int,
                       help="PPO training seed for a new run (default: 14)")
    evaluate = commands.add_parser(
        "test", aliases=["evaluate"], help="Independent testing of final/latest on arbitrary netlists")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--manifest", type=Path,
                          help="Evaluate the checkpoint on a separate manifest")
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--test-dir",type=Path,default=DEFAULT_TEST_DIR)
    evaluate.add_argument("--library",type=Path,default=DEFAULT_LIBRARY)
    for command in (train, evaluate):
        command.add_argument('--device', default='auto',
                             help='Neural compute device: auto, cpu, cuda or cuda:N')
        command.add_argument('--threads', type=int, default=None,
                             help='CPU tensor threads (default: up to 8 available cores)')
        command.add_argument('--inference-chunk-size', type=int, default=16384,
                             help='Maximum faults per rollout/evaluation scoring chunk')
    evaluate.add_argument('--feature-device', default=None,
                          help='Optional separate DeepGate2 device (default: --device)')
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            manifest = load_manifest(args.manifest)
            circuits = load_all_circuits(manifest, FanEnvironment(manifest.module_dir))
            print(json.dumps({"validated": len(circuits), "faults": {c.name: c.fault_count for c in circuits}}, indent=2))
        elif args.command == "train":
            if args.resume:
                if any(value is not None for value in (
                        args.output, args.reward_mode, args.alpha, args.seed)):
                    raise ValueError("resume preserves the saved output, reward mode, alpha and training seed")
                trainer = Trainer.resume(args.resume, rounds=args.rounds,
                                         device=args.device, threads=args.threads,
                                         inference_chunk_size=args.inference_chunk_size)
            else:
                if args.output is None:
                    raise ValueError("new training requires --output")
                trainer = Trainer.create(
                    args.manifest, TrainConfig(
                        rounds=1 if args.rounds is None else args.rounds,
                        reward_mode=TrainConfig.reward_mode if args.reward_mode is None else args.reward_mode,
                        alpha=TrainConfig.alpha if args.alpha is None else args.alpha,
                        seed=TrainConfig.seed if args.seed is None else args.seed,
                        device=args.device, threads=default_threads() if args.threads is None else args.threads,
                        inference_chunk_size=args.inference_chunk_size), args.output)
            report = trainer.train()
            print(json.dumps({"checkpoint_kind": report["checkpoint_kind"],
                              "round": report["round"],
                              "model_evaluation_executed": False,
                              "training_patterns": report["totals"]["pattern_count"]}, indent=2))
        else:
            # Fail an unavailable explicit CUDA request before costly feature work.
            configure_runtime(args.device, args.threads)
            if args.output is not None:
                output = args.output
            elif args.manifest is not None:
                output = (args.checkpoint.resolve().parent
                          / ("evaluation-" + args.manifest.stem))
            else:
                output = args.checkpoint.resolve().parent / "evaluation"
            manifest=args.manifest
            if manifest is None:
                manifest=discover_test_manifest(args.test_dir,args.library,Path(output)/"test_manifest.json")
            prepare_test_features(manifest, device=args.feature_device or args.device,
                                  threads=args.threads)
            report = evaluate_checkpoint(
                args.checkpoint, output, manifest=manifest, device=args.device,
                threads=args.threads, inference_chunk_size=args.inference_chunk_size)
            _print_evaluation_by_circuit(report)
    except KeyboardInterrupt:
        print("Interrupted; resume from the last committed latest.pt.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
