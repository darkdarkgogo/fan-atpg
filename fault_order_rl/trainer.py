"""Dynamic BFS-filtered ranked-DTC actor-critic PPO training."""

import copy
import csv
from dataclasses import asdict, dataclass, field
import io
import json
import math
from pathlib import Path
import random
import time
import uuid

import numpy as np
import torch

from .checkpoint import (atomic_write, capture_rng, load_checkpoint, restore_rng,
                         save_checkpoint, write_json, write_npz)
from .data import _sha256, load_all_circuits, load_manifest
from .environment import PROTOCOL_CONFIG, FanEnvironment
from .model import FaultActorCritic, build_dynamic_features, score_remaining
from .policy import (joint_action_stats, joint_action_stats_from_scores,
                     sample_candidate_ranking, sample_primary)
from .progress import progress, sample_progress
from .reward import (compute_gae, normalize_advantages, ppo_objective,
                     step_reward, target_return, terminal_correction)
from .runtime import configure_runtime, default_threads, same_torch_release


POLICY_IDENTITY = "fan_verilog_dynamic_bfs_ranked_dtc_actor_critic_ppo_v2"
TRAINING_PROTOCOL = "train_only_normalized_entropy_ppo_v3"
SOLVER_PROTOCOL = {
    **PROTOCOL_CONFIG,
    "compression_algorithm_version": "stuck_at_fan_bfs_ranked_dtc_monotonic_v1",
}


def _create_summary_writer(log_dir):
    from torch.utils.tensorboard import SummaryWriter
    return SummaryWriter(log_dir=str(log_dir))


@dataclass
class TrainConfig:
    rounds: int = 1
    circuit_batch_size: int = 4
    ppo_minibatch_size: int = 128
    learning_rate: float = 1e-4
    gradient_clip: float = 1.0
    alpha: float = 0.1
    beta: float = 10.0
    gamma: float = 1.0
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef_normalized: float = 0.05
    ppo_epochs: int = 4
    temperature: float = 1.0
    seed: int = 14
    backtrack_limit: int = 100
    threads: int = field(default_factory=default_threads)
    device: str = "auto"
    inference_chunk_size: int = 16384
    reward_mode: str = "r2"

    def validate(self):
        if self.reward_mode not in ("r1", "r2"):
            raise ValueError("reward_mode must be r1 or r2")
        for key in (
                "rounds", "circuit_batch_size", "ppo_minibatch_size",
                "ppo_epochs", "backtrack_limit", "threads", "inference_chunk_size"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(key + " must be a positive integer")
        for key in ("learning_rate", "gradient_clip", "beta", "temperature"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(key + " must be finite and positive")
        for key in ("alpha", "value_coef", "entropy_coef_normalized"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(key + " must be finite and non-negative")
        for key in ("gamma", "gae_lambda", "ppo_clip"):
            if not math.isfinite(getattr(self, key)) or not 0 <= getattr(self, key) <= 1:
                raise ValueError(key + " must be in [0, 1]")
        if not 0 <= self.seed < 2**31:
            raise ValueError("seed must be in [0, 2**31)")
        if self.backtrack_limit != 100:
            raise ValueError("the production protocol requires backtrack_limit=100")


def eligible(report, states):
    return report is not None and all(
        report["circuits"][name]["covered_equivalent_faults"]
        >= state["native_covered_equivalent_faults"]
        for name, state in states.items()
    )


def evaluation_key(report):
    """Legacy report comparison utility; never used to select training models."""
    return (report["coverage_shortfall"], report["totals"]["pattern_count"])


def state_dict_equal(first, second):
    return first.keys() == second.keys() and all(
        torch.equal(first[key], second[key]) for key in first)


def _evaluation_totals(results):
    keys = (
        "pattern_count", "detected_equivalent_faults", "detected_collapsed_faults",
        "redundant_equivalent_faults", "covered_equivalent_faults",
        "uncollapsed_faults", "podem_calls", "total_backtracks",
        "aborted_faults", "redundant_faults",
    )
    totals = {key: sum(result[key] for result in results.values()) for key in keys}
    totals["fault_coverage"] = (
        totals["detected_equivalent_faults"] / totals["uncollapsed_faults"]
        if totals["uncollapsed_faults"] else 0.0
    )
    totals["detected_fault_coverage"] = totals["fault_coverage"]
    totals["resolved_fault_fraction"] = (
        totals["covered_equivalent_faults"] / totals["uncollapsed_faults"]
        if totals["uncollapsed_faults"] else 0.0)
    return totals


def _coverage_summary(report, states):
    shortfalls = {
        name: max(0, state["native_covered_equivalent_faults"]
                  - report["circuits"][name]["covered_equivalent_faults"])
        for name, state in states.items()
    }
    report["coverage_shortfall_by_circuit"] = shortfalls
    report["coverage_shortfall"] = sum(shortfalls.values())
    report["eligible"] = report["coverage_shortfall"] == 0
    return report


def _evaluation_export(circuit, scores, order, decisions, trace, metrics):
    count = circuit.fault_count
    ranks = np.empty(count, dtype=np.int64)
    ranks[order] = np.arange(1, count + 1)
    selected_steps = np.full(count, -1, dtype=np.int64)
    selected_scores = np.full(count, np.nan, dtype=np.float32)
    exit_steps = np.full(count, -1, dtype=np.int64)
    exit_reasons = np.full(count, "", dtype="<U32")
    for step_index, (decision, event) in enumerate(zip(decisions, trace)):
        selected = decision["primary_row"]
        selected_steps[selected] = step_index
        selected_scores[selected] = event["selected_score"]
        before = set(decision["remaining_rows"])
        after = (set(decisions[step_index + 1]["remaining_rows"])
                 if step_index + 1 < len(decisions) else set())
        for row in before - after:
            exit_steps[row] = step_index
            exit_reasons[row] = (event["target_status"]
                                 if row == selected else "fault_sim_drop")
    return {
        "fault_ids": np.asarray(circuit.fault_ids),
        "scores": scores.detach().cpu().numpy(),
        "ranks": ranks,
        "permutation": order,
        "selected_rows": np.asarray(
            [decision["primary_row"] for decision in decisions],
            dtype=np.int64),
        "selected_scores": selected_scores,
        "selected_steps": selected_steps,
        "exit_steps": exit_steps,
        "exit_reasons": exit_reasons,
        "patterns_before_stc": np.asarray(metrics["patterns_before_stc"], dtype=np.int64),
        "patterns_after_stc": np.asarray(metrics["patterns_after_stc"], dtype=np.int64),
        "primary_podem_calls": np.asarray(metrics["primary_podem_calls"], dtype=np.int64),
        "dtc_secondary_calls": np.asarray(metrics["dtc_secondary_calls"], dtype=np.int64),
        "primary_backtracks": np.asarray(metrics["primary_backtracks"], dtype=np.int64),
        "dtc_backtracks": np.asarray(metrics["dtc_backtracks"], dtype=np.int64),
        "total_backtracks": np.asarray(metrics["total_backtracks"], dtype=np.int64),
        "_trajectory": trace,
    }


def _check_split_independence(training, validation):
    # Technology definitions may be shared; actual circuit inputs may not.
    def identities(circuits):
        paths, sources, artifacts = set(), set(), set()
        for circuit in circuits:
            spec = circuit.spec
            artifacts.add(circuit.artifact_digest)
            paths.update(path.resolve() for path in (
                spec.netlist_path, spec.graph_path,
                spec.embeddings_path, spec.metadata_path))
            if spec.netlist_path.is_file():
                sources.add(_sha256(spec.netlist_path))
        return paths, sources, artifacts
    if any(left & right for left, right in zip(identities(training), identities(validation))):
        raise ValueError("training and validation artifacts must be independent")


class Trainer:
    def __init__(self, manifest, config, output, environment=None):
        config.validate()
        self.config = config
        self.device = configure_runtime(config.device, config.threads)
        self.manifest = load_manifest(manifest)
        self.environment = environment or FanEnvironment(
            self.manifest.module_dir, config.backtrack_limit, 14)
        self.circuits = load_all_circuits(self.manifest, self.environment)
        self.output = Path(output).resolve()
        self.provenance = {c.name: c.artifact_digest for c in self.circuits}

        module_path = getattr(getattr(self.environment, "module", None), "__file__", None)
        self.solver_digest = _sha256(module_path) if module_path else None
        torch.use_deterministic_algorithms(True)
        self.model = FaultActorCritic().to(self.device)
        self.optimizer = self._optimizer(self.model)
        self.round = 0
        self.next_circuit_index = 0
        self.states = {}
        self.native_metrics = {}
        self.last_training_report = None
        self.run_id = uuid.uuid4().hex
        self.global_optimizer_step = 0
        self.global_rollout_batch_step = 0
        self.writer = None

    def _optimizer(self, model):
        return torch.optim.Adam(model.parameters(), lr=self.config.learning_rate)

    def _round_circuit_indices(self, round_number):
        if (isinstance(round_number, bool)
                or not isinstance(round_number, int)
                or round_number <= 0):
            raise ValueError("round_number must be a positive integer")
        indices = list(range(len(self.circuits)))
        round_seed = (self.config.seed << 32) | round_number
        random.Random(round_seed).shuffle(indices)
        return tuple(indices)

    @classmethod
    def create(cls, manifest, config, output, environment=None):
        output = Path(output).resolve()
        if output.exists() and any(output.iterdir()):
            raise ValueError("output directory is not empty; use --resume or a new directory")
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        self = cls(manifest, config, output, environment)
        for circuit in self.circuits:
            progress("BASELINE", "start", split="train", circuit=circuit.name)
            metrics, elapsed = self._run_native(
                circuit, self.environment, "baseline-train")
            progress(
                "BASELINE", "done", split="train", circuit=circuit.name,
                elapsed_s="{:.3f}".format(elapsed),
            )
            self.native_metrics[circuit.name] = metrics
            self.states[circuit.name] = {
                "native_covered_equivalent_faults": metrics[
                    "covered_equivalent_faults"]
            }
        save_checkpoint(self.output / "latest.pt", self._payload())
        self.writer = _create_summary_writer(self.output / "tensorboard")
        return self

    @classmethod
    def resume(cls, checkpoint, rounds=None, environment=None, *, device="auto",
               threads=None, inference_chunk_size=16384):
        checkpoint = Path(checkpoint).resolve()
        saved = load_checkpoint(checkpoint)
        if saved.get("kind") != "latest":
            raise ValueError("resume requires a latest training checkpoint")
        if saved.get("version") != 10:
            raise ValueError(
                "resume requires schema 10 train-only FAN training; "
                "older checkpoints remain evaluation-only")
        config = TrainConfig(**saved["config"])
        config.device = device
        if threads is not None:
            config.threads = threads
        config.inference_chunk_size = inference_chunk_size
        if rounds is not None:
            if rounds != config.rounds:
                raise ValueError("resume cannot change the saved round target")
        self = cls(
            saved["manifest_path"], config, checkpoint.parent, environment)
        self._check_compatibility(saved)
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.round = saved["round"]
        self.next_circuit_index = saved["next_circuit_index"]
        self.states = saved["states"]
        self.native_metrics = saved["native_metrics"]
        self.last_training_report = saved["last_training_report"]
        self.run_id = saved["run_id"]
        self.global_optimizer_step = saved["global_optimizer_step"]
        self.global_rollout_batch_step = saved["global_rollout_batch_step"]
        restore_rng(saved["rng"])
        if self.round == self.config.rounds and self.next_circuit_index == 0:
            self._publish_final()
        self.writer = _create_summary_writer(self.output / "tensorboard")
        return self

    def _check_compatibility(self, saved):
        checks = (
            (saved["manifest_digest"], self.manifest.digest,
             "checkpoint training manifest changed"),
            (saved["artifacts"], self.provenance,
             "checkpoint training artifacts changed"),
            (saved["training_circuit_order"],
             [circuit.name for circuit in self.circuits],
             "checkpoint training circuit order changed"),
            (saved["solver_digest"], self.solver_digest,
             "checkpoint FAN binary changed"),
            (same_torch_release(saved["torch_version"]), True,
             "checkpoint PyTorch version changed"),
            (saved.get("policy"), POLICY_IDENTITY,
             "checkpoint policy identity changed"),
            (saved.get("training_protocol"), TRAINING_PROTOCOL,
             "checkpoint training protocol changed"),
            (saved.get("solver_protocol"), SOLVER_PROTOCOL,
             "checkpoint solver protocol changed"),
        )
        for actual, expected, message in checks:
            if actual != expected:
                raise ValueError(message)

    def _check_result(self, circuit, result):
        if result["uncollapsed_faults"] != int(circuit.eqv_fault_nums.sum()):
            raise RuntimeError("FAN fault total differs from validated embeddings")
        if result.get("stc_coverage_preserved") is not True:
            raise RuntimeError("FAN STC coverage was not preserved")
        if result["patterns_after_stc"] > result["uncollapsed_faults"]:
            raise RuntimeError("FAN pattern count exceeds initial equivalent faults")

    def _run_native(self, circuit, environment, mode="baseline"):
        start = time.perf_counter()
        session_started = time.perf_counter()
        progress("NATIVE", "session start", circuit=circuit.name, mode=mode)
        session = environment.start_session(
            circuit.spec.netlist_path, circuit.spec.library_path)
        progress(
            "NATIVE", "session ready", circuit=circuit.name, mode=mode,
            selectable=len(session.remaining_fault_ids),
            elapsed_s="{:.3f}".format(time.perf_counter() - session_started),
        )
        step_number = 0
        while session.remaining_fault_ids:
            step_number += 1
            ranking = tuple(session.remaining_fault_ids)
            sampled = sample_progress(step_number, 5, 100)
            if sampled:
                progress(
                    "ATPG", "step start", circuit=circuit.name, mode=mode,
                    step=step_number, selectable=len(ranking), primary=ranking[0],
                )
            step_started = time.perf_counter()
            session.step(ranking[0])
            if sampled:
                progress(
                    "ATPG", "step done", circuit=circuit.name, mode=mode,
                    step=step_number, remaining=len(session.remaining_fault_ids),
                    elapsed_s="{:.3f}".format(time.perf_counter() - step_started),
                )
        finalize_started = time.perf_counter()
        progress("STC", "finalize start", circuit=circuit.name, mode=mode)
        result = session.finish()
        progress(
            "STC", "finalize done", circuit=circuit.name, mode=mode,
            patterns=result.get("patterns_after_stc", result.get("pattern_count", "unknown")),
            elapsed_s="{:.3f}".format(time.perf_counter() - finalize_started),
        )
        self._check_result(circuit, result)
        return result, time.perf_counter() - start

    def _run_policy(self, circuit, model, temperature, stochastic,
                    environment=None):
        environment = environment or self.environment
        start = time.perf_counter()
        session_started = time.perf_counter()
        progress("NATIVE", "session start", circuit=circuit.name, mode="policy")
        session = environment.start_session(
            circuit.spec.netlist_path, circuit.spec.library_path)
        progress(
            "NATIVE", "session ready", circuit=circuit.name, mode="policy",
            selectable=len(session.remaining_fault_ids),
            elapsed_s="{:.3f}".format(time.perf_counter() - session_started),
        )
        row_by_id = {
            identifier: row for row, identifier in enumerate(circuit.fault_ids)}
        eqv_by_id = {
            identifier: int(circuit.eqv_fault_nums[row])
            for row, identifier in enumerate(circuit.fault_ids)}
        initial_eqv = int(circuit.eqv_fault_nums.sum())
        previous_patterns = 0
        decisions, trace = [], []
        step_number = 0
        embeddings = circuit.embeddings.to(next(model.parameters()).device)
        totals = dict(features_s=0.0, forward_s=0.0, fan_s=0.0, bookkeeping_s=0.0)
        while session.remaining_fault_ids:
            step_number += 1
            try:
                rows = tuple(row_by_id[identifier]
                             for identifier in session.remaining_fault_ids)
            except KeyError as exc:
                raise RuntimeError(
                    "FAN remaining fault is absent from embeddings") from exc
            sampled = sample_progress(step_number, 5, 100)
            if sampled:
                progress("POLICY", "score start", circuit=circuit.name,
                         step=step_number, selectable=len(rows), device=embeddings.device)
            timing = {}
            scores, value = score_remaining(
                model, embeddings, rows, self.config.inference_chunk_size, timing)
            # One score transfer per step; Python callbacks and bookkeeping use
            # CPU tensors instead of synchronizing CUDA once per fault.
            scores, value = scores.cpu(), value.cpu()
            bookkeeping_started = time.perf_counter()
            row_positions = {row: index for index, row in enumerate(rows)}
            primary_row = int(sample_primary(
                scores, rows, temperature, stochastic))
            primary_id = circuit.fault_ids[primary_row]
            def rank_batch(candidate_ids, _metadata):
                try:
                    candidate_rows = tuple(row_by_id[identifier]
                                           for identifier in candidate_ids)
                except KeyError as exc:
                    raise RuntimeError(
                        "FAN DTC candidate is absent from embeddings") from exc
                if (primary_row in candidate_rows
                        or any(row not in row_positions for row in candidate_rows)):
                    raise RuntimeError(
                        "FAN DTC candidate is outside the step-start remaining set")
                candidate_scores = scores[torch.tensor(
                    [row_positions[row] for row in candidate_rows], dtype=torch.long)]
                ranking = sample_candidate_ranking(
                    candidate_scores, candidate_rows, candidate_rows, temperature, stochastic)
                return tuple(circuit.fault_ids[int(row)]
                             for row in ranking.tolist())
            timing["bookkeeping_s"] = time.perf_counter() - bookkeeping_started
            if sampled:
                progress(
                    "ATPG", "step start", circuit=circuit.name, mode="policy",
                    step=step_number, selectable=len(rows),
                    primary=primary_id,
                )
            step_started = time.perf_counter()
            step = session.step(primary_id, rank_batch)
            timing["fan_s"] = time.perf_counter() - step_started
            if sampled:
                progress(
                    "ATPG", "step done", circuit=circuit.name, mode="policy",
                    step=step_number, remaining=len(session.remaining_fault_ids),
                    elapsed_s="{:.3f}".format(time.perf_counter() - step_started),
                )
            bookkeeping_started = time.perf_counter()
            dtc_batches = tuple({
                "unknown_po_id": batch["unknown_po_id"],
                "bfs_candidate_rows": tuple(
                    row_by_id[identifier]
                    for identifier in batch["bfs_candidate_fault_ids"]),
                "requested_rows": tuple(
                    row_by_id[identifier]
                    for identifier in batch["requested_fault_ids"]),
                "executed_prefix_rows": tuple(
                    row_by_id[identifier]
                    for identifier in batch["executed_prefix_fault_ids"]),
                "embedded_rows": tuple(
                    row_by_id[identifier]
                    for identifier in batch["embedded_fault_ids"]),
                "select_fault_try": batch["select_fault_try"],
                "visited_wire_count": batch["visited_wire_count"],
            } for batch in step["dtc_batches"])
            with torch.no_grad():
                (old_log_prob, entropy_raw, entropy_normalized,
                 cached_value) = joint_action_stats_from_scores(
                    scores, value, rows, primary_row, dtc_batches,
                    temperature)
            pattern_increment = step["current_pattern_count"] - previous_patterns
            newly_detected_eqv = sum(
                eqv_by_id[identifier]
                for identifier in step["newly_detected_fault_ids"])
            reward = 0.0
            if self.config.reward_mode == "r2":
                reward = step_reward(
                    pattern_increment, newly_detected_eqv, initial_eqv,
                    self.config.alpha)
            selected_local = rows.index(primary_row)
            decisions.append({
                "remaining_rows": rows,
                "primary_row": primary_row,
                "dtc_batches": dtc_batches,
                "old_log_prob": float(old_log_prob),
                "old_value": float(cached_value),
                "entropy_raw": float(entropy_raw),
                "entropy_normalized": float(entropy_normalized),
                "reward": reward,
                "pattern_increment": pattern_increment,
                "newly_detected_eqv": newly_detected_eqv,
            })
            trace.append({
                "selected_fault_id": primary_id,
                "selected_row": primary_row,
                "selected_score": float(scores[selected_local].detach()),
                "dtc_batches": step["dtc_batches"],
                "remaining_count": len(rows),
                "remaining_ratio": len(rows) / circuit.fault_count,
                "target_status": step["target_status"],
                "generated_test_vector": step["generated_test_vector"],
                "dtc_attempted_fault_ids": step["dtc_attempted_fault_ids"],
                "dtc_embedded_fault_ids": step["dtc_embedded_fault_ids"],
                "newly_detected_fault_ids": step["newly_detected_fault_ids"],
                "pattern_increment": pattern_increment,
                "newly_detected_eqv": newly_detected_eqv,
                "step_reward": reward,
                "primary_podem_calls": step["primary_podem_calls"],
                "dtc_secondary_calls": step["dtc_secondary_calls"],
                "primary_backtracks": step["primary_backtracks"],
                "dtc_backtracks": step["dtc_backtracks"],
                "total_backtracks": step["total_backtracks"],
                "current_pattern_count": step["current_pattern_count"],
            })
            previous_patterns = step["current_pattern_count"]
            timing["bookkeeping_s"] += time.perf_counter() - bookkeeping_started
            for key in totals:
                totals[key] += timing[key]
            if sampled:
                progress("POLICY", "step timing", circuit=circuit.name,
                         step=step_number, **{key: "{:.3f}".format(val) for key, val in timing.items()})
        finalize_started = time.perf_counter()
        progress("STC", "finalize start", circuit=circuit.name, mode="policy")
        result = session.finish()
        progress(
            "STC", "finalize done", circuit=circuit.name, mode="policy",
            patterns=result.get("patterns_after_stc", result.get("pattern_count", "unknown")),
            elapsed_s="{:.3f}".format(time.perf_counter() - finalize_started),
        )
        self._check_result(circuit, result)
        progress("POLICY", "episode timing", circuit=circuit.name,
                 steps=step_number, stc_s="{:.3f}".format(time.perf_counter() - finalize_started),
                 **{key: "{:.3f}".format(val) for key, val in totals.items()})
        return result, time.perf_counter() - start, decisions, trace

    def _finish_trajectory(self, circuit, metrics, decisions, baseline):
        shortfall = max(
            0, baseline["native_covered_equivalent_faults"]
            - metrics["covered_equivalent_faults"])
        target = target_return(
            metrics["patterns_after_stc"], int(circuit.eqv_fault_nums.sum()),
            shortfall, self.config.beta)
        correction = terminal_correction(
            [decision["reward"] for decision in decisions], target)
        decisions[-1]["reward"] += correction
        values = [decision["old_value"] for decision in decisions]
        returns, advantages = compute_gae(
            [decision["reward"] for decision in decisions], values,
            self.config.gamma, self.config.gae_lambda)
        for decision, return_value, advantage in zip(
                decisions, returns.tolist(), advantages.tolist()):
            decision["return"] = return_value
            decision["advantage"] = advantage
        return {
            "coverage_shortfall": shortfall,
            "target_return": target,
            "terminal_correction": correction,
            "reward_sum": sum(decision["reward"] for decision in decisions),
        }

    def _ppo_update(self, model, optimizer, rollouts):
        device = next(model.parameters()).device
        samples = [
            (rollout["circuit"], decision)
            for rollout in rollouts
            for decision in rollout["decisions"]
        ]
        if not samples:
            raise ValueError("rollout batch must contain at least one transition")
        old_log_probs = torch.tensor(
            [decision["old_log_prob"] for _, decision in samples],
            dtype=torch.float32, device=device)
        returns = torch.tensor(
            [decision["return"] for _, decision in samples], dtype=torch.float32, device=device)
        advantages = normalize_advantages(torch.tensor(
            [decision["advantage"] for _, decision in samples],
            dtype=torch.float32, device=device))
        transition_count = len(samples)
        minibatch_count = (
            transition_count + self.config.ppo_minibatch_size - 1
        ) // self.config.ppo_minibatch_size
        epochs = []
        model.train()
        for epoch in range(self.config.ppo_epochs):
            permutation = torch.randperm(transition_count)
            minibatches = []
            for start in range(0, transition_count,
                               self.config.ppo_minibatch_size):
                indices = permutation[
                    start:start + self.config.ppo_minibatch_size]
                new_log_probs, raw_entropies = [], []
                normalized_entropies, values = [], []
                active_embeddings = {}
                for index in indices.tolist():
                    circuit, decision = samples[index]
                    if circuit.name not in active_embeddings:
                        active_embeddings[circuit.name] = circuit.embeddings.to(device)
                    (log_prob, entropy_raw,
                     entropy_normalized, value) = joint_action_stats(
                        model, active_embeddings[circuit.name], decision["remaining_rows"],
                        decision["primary_row"], decision["dtc_batches"],
                        self.config.temperature)
                    new_log_probs.append(log_prob)
                    raw_entropies.append(entropy_raw)
                    normalized_entropies.append(entropy_normalized)
                    values.append(value)
                loss, details = ppo_objective(
                    torch.stack(new_log_probs), old_log_probs[indices],
                    advantages[indices], torch.stack(values), returns[indices],
                    torch.stack(raw_entropies),
                    torch.stack(normalized_entropies), self.config.ppo_clip,
                    self.config.value_coef,
                    self.config.entropy_coef_normalized)
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite PPO loss")
                optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), self.config.gradient_clip)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError("non-finite PPO gradient")
                optimizer.step()
                if not all(torch.isfinite(parameter).all()
                           for parameter in model.parameters()):
                    raise RuntimeError("non-finite model after PPO update")
                minibatches.append({
                    "minibatch": len(minibatches) + 1,
                    "sample_count": int(indices.numel()),
                    "loss": float(loss.detach()),
                    "gradient_norm_pre_clip": float(grad_norm),
                    "choice_transition_fraction": float(torch.tensor([
                        len(samples[index][1]["remaining_rows"]) > 1
                        for index in indices.tolist()
                    ], dtype=torch.float32).mean()),
                    **{key: float(value.detach())
                       for key, value in details.items()},
                })
                progress("PPO", "minibatch done", epoch=epoch + 1,
                         minibatch=len(minibatches), minibatches=minibatch_count,
                         device=device)
            epochs.append({"epoch": epoch + 1, "minibatches": minibatches})
        all_minibatches = [
            minibatch
            for epoch in epochs
            for minibatch in epoch["minibatches"]
        ]
        observed_samples = sum(
            minibatch["sample_count"] for minibatch in all_minibatches)
        observed_metrics = {
            key: sum(
                minibatch[key] * minibatch["sample_count"]
                for minibatch in all_minibatches
            ) / observed_samples
            for key in (
                "loss", "actor_loss", "critic_loss", "entropy_raw",
                "entropy_normalized", "choice_transition_fraction",
                "approx_kl", "clip_fraction", "gradient_norm_pre_clip")
        }
        for offset, minibatch in enumerate(all_minibatches, start=1):
            minibatch["optimizer_offset"] = offset
        return {
            "circuits": [rollout["circuit"].name for rollout in rollouts],
            "circuit_count": len(rollouts),
            "transition_count": transition_count,
            "minibatch_count": minibatch_count,
            "optimizer_steps": self.config.ppo_epochs * minibatch_count,
            "epochs": epochs,
            "flat_minibatches": all_minibatches,
            **observed_metrics,
        }

    def evaluate_model(self, model, round_number, circuits=None,
                       environment=None, states=None):
        circuits = self.circuits if circuits is None else circuits
        environment = self.environment if environment is None else environment
        states = self.states if states is None else states
        results, exports = {}, {}
        model.eval()
        with torch.no_grad():
            for circuit in circuits:
                metrics, elapsed, decisions, trace = self._run_policy(
                    circuit, model, self.config.temperature, False, environment)
                metrics = dict(metrics, seconds=elapsed)
                results[circuit.name] = metrics
                first_rows = tuple(range(circuit.fault_count))
                export_started = time.perf_counter()
                progress("EXPORT", "ranking start", circuit=circuit.name)
                scores, _ = score_remaining(
                    model, circuit.embeddings.to(next(model.parameters()).device),
                    first_rows, self.config.inference_chunk_size)
                scores = scores.cpu()
                order = sample_candidate_ranking(
                    scores, first_rows, first_rows, self.config.temperature,
                    False).detach().cpu().numpy()
                exports[circuit.name] = _evaluation_export(
                    circuit, scores, order, decisions, trace, metrics)
                progress("EXPORT", "ranking done", circuit=circuit.name,
                         elapsed_s="{:.3f}".format(time.perf_counter() - export_started))
        report = {
            "round": round_number,
            "circuits": results,
            "totals": _evaluation_totals(results),
        }
        return _coverage_summary(report, states), exports

    def _record(self, circuit, circuit_index, round_number, metrics, elapsed,
                trajectory, decisions, reward_summary, ppo_summary,
                rollout_batch_index):
        advantages = np.asarray(
            [decision["advantage"] for decision in decisions],
            dtype=np.float64)
        return {
            "kind": "episode",
            "circuit": circuit.name,
            "circuit_index": circuit_index,
            "round": round_number,
            "episode_steps": len(decisions),
            "initial_equivalent_faults": int(circuit.eqv_fault_nums.sum()),
            "seed": 14,
            "training_seed": self.config.seed,
            "reward_mode": self.config.reward_mode,
            "checkpoint_identity": self.run_id + ":" + str(round_number),
            "seconds": elapsed,
            "trajectory": trajectory,
            "rollout_batch_index": rollout_batch_index,
            "rollout_batch_circuits": ppo_summary["circuits"],
            "rollout_batch_circuit_count": ppo_summary["circuit_count"],
            "rollout_batch_transition_count": ppo_summary["transition_count"],
            "ppo_minibatch_count": ppo_summary["minibatch_count"],
            "optimizer_steps": ppo_summary["optimizer_steps"],
            "ppo_epochs": ppo_summary["epochs"],
            "coverage_valid": reward_summary["coverage_shortfall"] == 0,
            "episode_return": reward_summary["target_return"],
            "advantage_mean": float(advantages.mean()),
            "advantage_std": float(advantages.std()),
            **reward_summary,
            **metrics,
        }

    def _write_rollout_events(self, ppo_summary, rollouts, optimizer_base,
                              rollout_step):
        if self.writer is None:
            return
        ppo_tags = {
            "loss": "PPO/total_loss",
            "actor_loss": "PPO/actor_loss",
            "critic_loss": "PPO/critic_loss",
            "entropy_raw": "PPO/entropy_raw",
            "entropy_normalized": "PPO/entropy_normalized",
            "choice_transition_fraction": "PPO/choice_transition_fraction",
            "approx_kl": "PPO/approx_kl",
            "clip_fraction": "PPO/clip_fraction",
            "gradient_norm_pre_clip": "PPO/gradient_norm_pre_clip",
        }
        for minibatch in ppo_summary["flat_minibatches"]:
            step = optimizer_base + minibatch["optimizer_offset"]
            for key, tag in ppo_tags.items():
                self.writer.add_scalar(tag, minibatch[key], step)
        self.writer.add_scalar(
            "Rollout/transition_count", ppo_summary["transition_count"],
            rollout_step)
        self.writer.add_scalar(
            "Rollout/episode_return_mean",
            float(np.mean([
                rollout["reward_summary"]["target_return"]
                for rollout in rollouts
            ])), rollout_step)
        self.writer.add_scalar(
            "Rollout/episode_steps_mean",
            float(np.mean([len(rollout["decisions"]) for rollout in rollouts])),
            rollout_step)
        self.writer.flush()

    def step(self):
        if self.round >= self.config.rounds:
            raise ValueError("training already reached the configured round target")
        number = self.round + 1
        circuit_indices = self._round_circuit_indices(number)
        records = []
        while self.next_circuit_index < len(circuit_indices):
            batch_start = self.next_circuit_index
            batch_end = min(
                batch_start + self.config.circuit_batch_size,
                len(circuit_indices))
            rng_before = capture_rng()
            optimizer_base = self.global_optimizer_step
            rollout_base = self.global_rollout_batch_step
            try:
                candidate = copy.deepcopy(self.model)
                optimizer = self._optimizer(candidate)
                optimizer.load_state_dict(copy.deepcopy(
                    self.optimizer.state_dict()))
                candidate.eval()
                rollouts = []
                for position in range(batch_start, batch_end):
                    index = circuit_indices[position]
                    circuit = self.circuits[index]
                    with torch.no_grad():
                        metrics, elapsed, decisions, trace = self._run_policy(
                            circuit, candidate, self.config.temperature, True,
                            self.environment)
                    reward_summary = self._finish_trajectory(
                        circuit, metrics, decisions, self.states[circuit.name])
                    rollouts.append({
                        "circuit": circuit,
                        "circuit_index": index,
                        "metrics": metrics,
                        "elapsed": elapsed,
                        "decisions": decisions,
                        "trace": trace,
                        "reward_summary": reward_summary,
                    })
                ppo_summary = self._ppo_update(candidate, optimizer, rollouts)
                proposed_optimizer_step = (
                    optimizer_base + ppo_summary["optimizer_steps"])
                proposed_rollout_step = rollout_base + 1
                rollout_batch_index = (
                    batch_start // self.config.circuit_batch_size) + 1
                batch_records = [
                    self._record(
                        rollout["circuit"], rollout["circuit_index"], number,
                        rollout["metrics"], rollout["elapsed"],
                        rollout["trace"], rollout["decisions"],
                        rollout["reward_summary"], ppo_summary,
                        rollout_batch_index)
                    for rollout in rollouts
                ]
                for rollout, record in zip(rollouts, batch_records):
                    self._write_circuit(
                        number, rollout["circuit_index"], record,
                        rollout["decisions"])
                payload = self._payload(
                    model=candidate, optimizer=optimizer,
                    next_circuit_index=batch_end,
                    global_optimizer_step=proposed_optimizer_step,
                    global_rollout_batch_step=proposed_rollout_step)
                save_checkpoint(self.output / "latest.pt", payload)
            except BaseException:
                restore_rng(rng_before)
                raise
            self.model = candidate
            self.optimizer = optimizer
            self.next_circuit_index = batch_end
            self.global_optimizer_step = proposed_optimizer_step
            self.global_rollout_batch_step = proposed_rollout_step
            records.extend(batch_records)
            self._write_rollout_events(
                ppo_summary, rollouts, optimizer_base,
                proposed_rollout_step)
            progress(
                "PPO", "rollout batch done",
                circuits=ppo_summary["circuit_count"],
                transition_count=ppo_summary["transition_count"],
                minibatch_count=ppo_summary["minibatch_count"],
                optimizer_steps=ppo_summary["optimizer_steps"],
                approx_kl="{:.6g}".format(ppo_summary["approx_kl"]),
                clip_fraction="{:.6g}".format(ppo_summary["clip_fraction"]),
                gradient_norm_pre_clip="{:.6g}".format(
                    ppo_summary["gradient_norm_pre_clip"]),
                critic_loss="{:.6g}".format(ppo_summary["critic_loss"]),
            )

        # Reuse persisted rollout metrics; never rerun the model for selection.
        directory = self.output / "rounds" / "round-{:06d}".format(number)
        episodes = [json.loads(path.read_text(encoding="utf-8"))
                    for path in sorted(directory.glob("circuit-*.json"))]
        results = {record["circuit"]: record for record in episodes}
        report = {"round": number, "circuits": results,
                  "totals": _evaluation_totals(results), "kind": "training",
                  "model_evaluation_executed": False}
        payload = self._payload(round_number=number, next_circuit_index=0)
        payload["last_training_report"] = report
        save_checkpoint(self.output / "latest.pt", payload)
        self.round = number
        self.next_circuit_index = 0
        self.last_training_report = report
        return records

    def _payload(self, model=None, optimizer=None, round_number=None,
                  next_circuit_index=None,
                  global_optimizer_step=None,
                  global_rollout_batch_step=None):
        model = self.model if model is None else model
        optimizer = self.optimizer if optimizer is None else optimizer
        return {
            "version": 10,
            "kind": "latest",
            "run_id": self.run_id,
            "policy": POLICY_IDENTITY,
            "training_protocol": TRAINING_PROTOCOL,
            "input_dimension": 515,
            "solver_protocol": copy.deepcopy(SOLVER_PROTOCOL),
            "manifest_path": str(self.manifest.path),
            "manifest_digest": self.manifest.digest,
            "artifacts": self.provenance,
            "solver_digest": self.solver_digest,
            "torch_version": str(torch.__version__),
            "config": asdict(self.config),
            "round": self.round if round_number is None else round_number,
            "active_round": (
                (self.round if round_number is None else round_number) + 1
                if (self.round if round_number is None else round_number)
                < self.config.rounds else None),
            "next_circuit_index": (
                self.next_circuit_index if next_circuit_index is None
                else next_circuit_index),
            "global_optimizer_step": (
                self.global_optimizer_step
                if global_optimizer_step is None else global_optimizer_step),
            "global_rollout_batch_step": (
                self.global_rollout_batch_step
                if global_rollout_batch_step is None
                else global_rollout_batch_step),
            "training_circuit_order": [
                circuit.name for circuit in self.circuits],
            "model": copy.deepcopy(model.state_dict()),
            "optimizer": copy.deepcopy(optimizer.state_dict()),
            "states": copy.deepcopy(self.states),
            "native_metrics": copy.deepcopy(self.native_metrics),
            "rng": capture_rng(),
            "last_training_report": copy.deepcopy(self.last_training_report),
        }

    def _write_circuit(self, number, index, record, decisions):
        directory = self.output / "rounds" / "round-{:06d}".format(number)
        stem = directory / "circuit-{:06d}".format(index)
        arrays = {}
        remaining_values, remaining_offsets = [], [0]
        for decision in decisions:
            remaining_values.extend(decision["remaining_rows"])
            remaining_offsets.append(len(remaining_values))
        arrays["remaining_rows"] = np.asarray(remaining_values, dtype=np.int64)
        arrays["remaining_rows_offsets"] = np.asarray(
            remaining_offsets, dtype=np.int64)
        arrays["primary_rows"] = np.asarray(
            [decision["primary_row"] for decision in decisions], dtype=np.int64)

        batches = []
        batch_step_offsets = [0]
        for decision in decisions:
            batches.extend(decision["dtc_batches"])
            batch_step_offsets.append(len(batches))
        arrays["dtc_batch_step_offsets"] = np.asarray(
            batch_step_offsets, dtype=np.int64)
        for output_name, batch_key in (
                ("dtc_candidate_rows", "bfs_candidate_rows"),
                ("dtc_requested_rows", "requested_rows"),
                ("dtc_executed_rows", "executed_prefix_rows"),
                ("dtc_embedded_rows", "embedded_rows")):
            values, offsets = [], [0]
            for batch in batches:
                values.extend(batch[batch_key])
                offsets.append(len(values))
            arrays[output_name] = np.asarray(values, dtype=np.int64)
            arrays[output_name + "_offsets"] = np.asarray(
                offsets, dtype=np.int64)
        arrays["dtc_select_fault_try"] = np.asarray(
            [batch["select_fault_try"] for batch in batches], dtype=np.int64)
        arrays["dtc_visited_wire_count"] = np.asarray(
            [batch["visited_wire_count"] for batch in batches], dtype=np.int64)
        arrays["old_log_probs"] = np.asarray(
            [decision["old_log_prob"] for decision in decisions], dtype=np.float32)
        arrays["old_values"] = np.asarray(
            [decision["old_value"] for decision in decisions], dtype=np.float32)
        arrays["rewards"] = np.asarray(
            [decision["reward"] for decision in decisions], dtype=np.float32)
        arrays["returns"] = np.asarray(
            [decision["return"] for decision in decisions], dtype=np.float32)
        arrays["advantages"] = np.asarray(
            [decision["advantage"] for decision in decisions], dtype=np.float32)
        write_npz(stem.with_suffix(".npz"), **arrays)
        write_json(stem.with_suffix(".json"), record)

    def _publish_final(self):
        payload = self._payload()
        payload.pop("optimizer")
        payload.pop("rng")
        payload["kind"] = "final"
        save_checkpoint(self.output / "final.pt", payload)

    def train(self):
        try:
            while self.round < self.config.rounds:
                self.step()
                print("round {}/{}: train_patterns={}".format(
                    self.round, self.config.rounds,
                    self.last_training_report["totals"]["pattern_count"]), flush=True)
            self._publish_final()
            report = copy.deepcopy(self.last_training_report)
            report["checkpoint_kind"] = "final"
            report["checkpoint"] = str(self.output / "final.pt")
            write_json(self.output / "training_summary.json", report)
            return report
        finally:
            if self.writer is not None:
                self.writer.flush()
                self.writer.close()
                self.writer = None


def _add_native_comparison(report, native_metrics, states, checkpoint_kind):
    report = copy.deepcopy(report)
    report["checkpoint_kind"] = checkpoint_kind
    report["native_metrics"] = native_metrics
    report["native_pattern_total"] = sum(
        metrics["pattern_count"] for metrics in native_metrics.values())
    report["pattern_reduction"] = (
        report["native_pattern_total"] - report["totals"]["pattern_count"])
    comparisons = {}
    for name, metrics in report["circuits"].items():
        native = native_metrics[name]
        reduction = native["pattern_count"] - metrics["pattern_count"]
        reduction_percent = (
            100.0 * reduction / native["pattern_count"]
            if native["pattern_count"] else 0.0)
        coverage_increase = metrics["fault_coverage"] - native["fault_coverage"]
        comparisons[name] = {
            "circuit": name,
            "checkpoint_kind": checkpoint_kind,
            "round": report["round"],
            "native_fault_coverage": native["fault_coverage"],
            "model_fault_coverage": metrics["fault_coverage"],
            "fault_coverage_increase": coverage_increase,
            "fault_coverage_increase_percentage_points": 100.0 * coverage_increase,
            "native_covered_equivalent_faults": native[
                "covered_equivalent_faults"],
            "model_covered_equivalent_faults": metrics[
                "covered_equivalent_faults"],
            "covered_fault_increase": (
                metrics["covered_equivalent_faults"]
                - native["covered_equivalent_faults"]),
            "native_pattern_count": native["pattern_count"],
            "model_pattern_count": metrics["pattern_count"],
            "pattern_reduction": reduction,
            "pattern_reduction_percent": reduction_percent,
            "coverage_eligible": (
                metrics["covered_equivalent_faults"]
                >= native["covered_equivalent_faults"]),
            "native_patterns_before_stc": native["patterns_before_stc"],
            "model_patterns_before_stc": metrics["patterns_before_stc"],
            "native_stc_removed_patterns": native["stc_removed_patterns"],
            "model_stc_removed_patterns": metrics["stc_removed_patterns"],
        }
    report["comparison_by_circuit"] = comparisons
    _coverage_summary(report, states)
    report["coverage_eligible"] = report["eligible"]
    return report


def _complete_report(report, checkpoint, native_metrics, states, checkpoint_kind):
    report = _add_native_comparison(
        report, native_metrics, states, checkpoint_kind)
    report["checkpoint"] = str(checkpoint)
    report["checkpoint_sha256"] = _sha256(checkpoint)
    return report


def _write_evaluation(output, report, exports):
    started = time.perf_counter()
    output = Path(output)
    progress("EXPORT", "report start", output=output)
    for name, arrays in exports.items():
        arrays = dict(arrays)
        trajectory = arrays.pop("_trajectory", [])
        write_npz(output / (name + ".ranking.npz"), **arrays)
        metrics = report["circuits"][name]
        events = [dict(event, kind="decision") for event in trajectory]
        events.append({
            "kind": "stc_summary",
            "patterns_before_stc": metrics["patterns_before_stc"],
            "patterns_after_stc": metrics["patterns_after_stc"],
            "stc_removed_patterns": metrics["stc_removed_patterns"],
            "stc_shuffle_attempts": metrics["stc_shuffle_attempts"],
            "stc_coverage_preserved": metrics["stc_coverage_preserved"],
        })
        encoded = "".join(
            json.dumps(event, allow_nan=False) + "\n" for event in events
        ).encode("utf-8")
        atomic_write(output / (name + ".trajectory.jsonl"),
                     lambda stream, data=encoded: stream.write(data))
    rows = list(report.get("comparison_by_circuit", {}).values())
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(
        stream, fieldnames=list(rows[0]) if rows else ["circuit"],
        lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    encoded = stream.getvalue().encode("utf-8")
    atomic_write(output / "comparison_by_circuit.csv",
                 lambda destination: destination.write(encoded))
    write_json(output / "summary.json", report)
    progress("EXPORT", "report done", output=output,
             elapsed_s="{:.3f}".format(time.perf_counter() - started))


def _standalone_evaluator(saved, output, manifest, environment, *, device="auto",
                          threads=None, inference_chunk_size=16384):
    config_values = dict(saved["config"])
    config_values.update(device=device, threads=default_threads() if threads is None else threads,
                         inference_chunk_size=inference_chunk_size)
    trainer = Trainer(
        manifest, TrainConfig(**config_values), output, environment,
        )
    if saved["solver_digest"] != trainer.solver_digest:
        raise ValueError("checkpoint FAN binary changed")
    if not same_torch_release(saved["torch_version"]):
        raise ValueError("checkpoint PyTorch version changed")
    if saved.get("policy") != POLICY_IDENTITY:
        raise ValueError("checkpoint policy identity changed")
    if saved.get("solver_protocol") != SOLVER_PROTOCOL:
        raise ValueError("checkpoint solver protocol changed")
    trainer.model.load_state_dict(saved["model"])
    return trainer


def evaluate_checkpoint(checkpoint, output, environment=None, manifest=None, *,
                        device="auto", threads=None, inference_chunk_size=16384,
                        native_cache=None):
    """Run independent testing, optionally sharing Native FAN results in memory."""
    checkpoint = Path(checkpoint).resolve()
    saved = load_checkpoint(checkpoint)
    checkpoint_kind = saved.get("kind")
    if checkpoint_kind not in ("latest", "final"):
        raise ValueError("testing requires latest.pt or final.pt")
    if manifest is None:
        from .testing import discover_test_manifest, prepare_test_features
        evaluation_manifest = discover_test_manifest(output=Path(output)/"test_manifest.json")
        prepare_test_features(evaluation_manifest, device=device, threads=threads)
    else:
        evaluation_manifest = Path(manifest).resolve()
    rng = capture_rng()
    try:
        trainer = _standalone_evaluator(
            saved, output, evaluation_manifest, environment, device=device,
            threads=threads, inference_chunk_size=inference_chunk_size)
        native_metrics = {}
        states = {}
        for circuit in trainer.circuits:
            key = (trainer.solver_digest or id(trainer.environment),
                   circuit.name, circuit.artifact_digest)
            if native_cache is not None and key in native_cache:
                metrics = native_cache[key]
            else:
                metrics, _ = trainer._run_native(circuit, trainer.environment)
                if native_cache is not None:
                    native_cache[key] = metrics
            native_metrics[circuit.name] = metrics
            states[circuit.name] = {
                "native_covered_equivalent_faults": metrics[
                    "covered_equivalent_faults"]
            }
        report, exports = trainer.evaluate_model(
            trainer.model, saved["round"], trainer.circuits,
            trainer.environment, states)
        report["training_manifest"] = saved["manifest_path"]
        report["training_manifest_digest"] = saved["manifest_digest"]
        report["evaluation_manifest"] = str(trainer.manifest.path)
        report["evaluation_manifest_digest"] = trainer.manifest.digest
        report = _complete_report(
            report, checkpoint, native_metrics, states, checkpoint_kind)
        _write_evaluation(Path(output).resolve(), report, exports)
        return report
    finally:
        restore_rng(rng)
