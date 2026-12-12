"""Plan, checkpoint and schedule the frozen action-expansion collection.

Everything in this module runs on CPU. Torch and Triton enter only through the
measurement function in ``quartet.action_expansion``, so CPU tests can check run
identity, checkpoint isolation, resume rules and bank-1 selection directly.

A run is named by an explicit run ID. Its checkpoint lives under its own directory,
and a resume must match every identity field of the saved run, including the exact
hardware profile observed in its first session. Repeats therefore never share a
checkpoint, and two experiments cannot be mixed in one artifact.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import subprocess
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quartet.action_configs import action_set_manifest, candidates_for
from quartet.configs import DEFAULT_CONFIGS, DEFAULT_WORKLOADS, Workload
from quartet.errors import ProtocolError
from quartet.hardware import HARDWARE_EXPECTATIONS
from quartet.tooling.artifacts import strict_json_dumps, strict_json_loads, write_bytes_atomic
from quartet.validation import (
    exact_bool,
    exact_fields,
    exact_int,
    finite_float,
    nonblank_string,
    optional_finite_float,
)

RUN_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
RUNNERS = ("modal", "local")
BANKS = (1, 2)
PILOT_M = (1, 7, 31, 1024)
WARMUP_MS = 25
REP_MS = 100
QUANTILES = (0.2, 0.5, 0.8)
ATOL = 1e-2
RTOL = 1e-2
NONFINITE_OUTPUT = "non-finite output"
OUTSIDE_TOLERANCE = "outside unchanged atol=rtol=1e-2 tolerance"
INVALID_TIMING = "non-positive or non-finite timing"
PLAN_PATH = "docs/action-expansion.md"
# Fields a resumed checkpoint must match exactly. Sessions, rows, selections and
# durations accumulate; everything here identifies one experiment.
IDENTITY_FIELDS = (
    "run",
    "pilot",
    "plan_commit",
    "source_commit",
    "hardware",
    "software",
    "precision",
    "protocol",
    "action_set",
)
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_FP16_MAX = 65_504
_FP32_EPS = 2.0**-23
_ROW_FIELDS = (
    "workload_key",
    "workload",
    "bank",
    "family",
    "config_key",
    "config",
    "correct",
    "error",
    "p20_ms",
    "median_ms",
    "p80_ms",
    "max_abs_error",
    "compile_seconds",
    "timing_seconds",
)

Measure = Callable[[int, int, Workload, frozenset[str] | None], list[dict[str, Any]]]


def validate_run_id(run_id: str) -> str:
    """Accept a lowercase directory-safe name, so a run ID can never escape its root."""
    if not isinstance(run_id, str) or RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise ProtocolError(
            "run ID must be 1-64 characters of lowercase letters, digits, '.', '_' or '-', "
            f"starting with a letter or digit; got {run_id!r}"
        )
    return run_id


@dataclass(frozen=True, slots=True)
class RunSpec:
    """Everything that names one collection before any GPU is touched."""

    run_id: str
    runner: str
    gpu: str
    pilot: bool
    source_commit: str
    plan_commit: str
    collector_sha256: str
    source_sha256: str
    allow_unlisted_gpu: bool = False

    def __post_init__(self) -> None:
        validate_run_id(self.run_id)
        if self.runner not in RUNNERS:
            raise ProtocolError(f"runner must be one of {RUNNERS}, got {self.runner!r}")
        if not isinstance(self.gpu, str) or not self.gpu.strip():
            raise ProtocolError("GPU label must be a nonblank string")
        if type(self.pilot) is not bool or type(self.allow_unlisted_gpu) is not bool:
            raise ProtocolError("pilot and allow_unlisted_gpu must be booleans")
        if self.gpu not in HARDWARE_EXPECTATIONS and not self.allow_unlisted_gpu:
            choices = ", ".join(HARDWARE_EXPECTATIONS)
            raise ProtocolError(
                f"GPU {self.gpu!r} has no hardware expectation ({choices}); pass "
                "allow_unlisted_gpu to bind the run to its exact observed profile instead"
            )
        for name in ("source_commit", "plan_commit"):
            if _HEX40.fullmatch(getattr(self, name)) is None:
                raise ProtocolError(f"{name} must be a full 40-character commit hash")
        for name in ("collector_sha256", "source_sha256"):
            if _HEX64.fullmatch(getattr(self, name)) is None:
                raise ProtocolError(f"{name} must be a 64-character SHA-256 digest")

    @property
    def validates_hardware(self) -> bool:
        return self.gpu in HARDWARE_EXPECTATIONS

    def run_record(self) -> dict[str, str]:
        return {
            "run_id": self.run_id,
            "runner": self.runner,
            "gpu": self.gpu,
            "hardware_validation": (
                "registry expectation" if self.validates_hardware else "unlisted GPU label"
            ),
        }


def protocol() -> dict[str, Any]:
    """The frozen measurement protocol, unchanged from the published H100 run."""
    return {
        "warmup_ms": WARMUP_MS,
        "rep_ms": REP_MS,
        "quantiles": list(QUANTILES),
        "atol": ATOL,
        "rtol": RTOL,
        "selection_bank": 1,
        "scoring_bank": 2,
        "selection": "minimum correct bank-1 median, then config-key tie-break",
        "reference": "FP16 operands; torch.mm out_dtype=float32, TF32 disabled only for reference",
        "timed_calls": "allocating CUDA FP16 calls; split-K workspace/reduction included",
        "tensor_seed": "bank * 10000 + index in that bank's shuffled workload order",
        "workload_order_seed": "bank",
        "config_order_seed": "bank * 10000 + workload index + 70000",
    }


def collection_workloads(pilot: bool) -> tuple[Workload, ...]:
    """All 96 named workloads, or the pilot's largest-K workload at each pilot M."""
    if not pilot:
        return DEFAULT_WORKLOADS
    return tuple(
        max((w for w in DEFAULT_WORKLOADS if w.m == m), key=lambda w: (w.k, w.n)) for m in PILOT_M
    )


def bank_order(workloads: Sequence[Workload], bank: int) -> list[Workload]:
    order = list(workloads)
    random.Random(bank).shuffle(order)
    return order


def tensor_seed(bank: int, index: int) -> int:
    return bank * 10000 + index


def timing_order(
    bank: int, index: int, workload: Workload, finalists: frozenset[str] | None
) -> list[str]:
    """Return config keys in timing order: torch first, then the seeded candidate shuffle.

    Bank 2 keeps only the bank-1 finalists before shuffling, exactly as the published
    collector did, so a CPU plan reproduces the GPU order.
    """
    keys = [c.key for c in DEFAULT_CONFIGS] + [c.key for c in candidates_for(workload)]
    if finalists is not None:
        keys = [key for key in keys if key in finalists]
    random.Random(bank * 10000 + index + 70000).shuffle(keys)
    return ["torch", *keys]


def select_finalists(rows: Collection[Mapping[str, Any]]) -> dict[str, str | None]:
    """Pick the minimum valid bank-1 median separately for old and new actions."""
    selection: dict[str, str | None] = {}
    for group in ("old", "new"):
        valid = [
            r
            for r in rows
            if r["family"] != "torch"
            and (r["family"] == "old") == (group == "old")
            and r["correct"]
            and r["error"] is None
            and r["median_ms"] is not None
        ]
        selection[group] = (
            min(valid, key=lambda r: (r["median_ms"], r["config_key"]))["config_key"]
            if valid
            else None
        )
    return selection


def checkpoint_path(root: Path, spec: RunSpec) -> Path:
    """Give every run ID, and its pilot and full collections, a separate checkpoint."""
    return root / spec.run_id / ("pilot" if spec.pilot else "full") / "checkpoint.json"


def default_output(spec: RunSpec) -> Path:
    suffix = "-pilot" if spec.pilot else ""
    return Path("results/action-expansion-runs") / f"{spec.run_id}{suffix}.json"


def new_result(
    spec: RunSpec,
    hardware: Mapping[str, Any],
    versions: Mapping[str, str],
    precision: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "run": spec.run_record(),
        "plan_commit": spec.plan_commit,
        "source_commit": spec.source_commit,
        "pilot": spec.pilot,
        "hardware": dict(hardware),
        "software": {
            **versions,
            "source_sha256": spec.source_sha256,
            "collector_sha256": spec.collector_sha256,
        },
        "precision": dict(precision),
        "protocol": protocol(),
        "action_set": action_set_manifest(),
        "rows": [],
        "selected": {},
        "duration_seconds": 0.0,
        "sessions": [],
    }


def check_frozen_fields(value: object, expected: Mapping[str, object], context: str) -> None:
    """Compare a collector record without accepting True as bank 1 or 0 as a disabled flag."""
    fields = exact_fields(value, required=expected, context=context)
    for name, target in expected.items():
        if type(fields[name]) is not type(target) or fields[name] != target:
            raise ProtocolError(f"{context}.{name} differs from the frozen value {target!r}")


def _check_observation(row: Mapping[str, object], workload: Workload) -> None:
    """Only a completed timing can have quantiles. Earlier failures retain their diagnostics."""
    correct = exact_bool(row["correct"], context="correct")
    error = row["error"]
    stage = reason = None
    if error is not None:
        # The collector embeds str(exc) verbatim, including trailing newlines.
        if type(error) is not str:
            raise ValueError("error must be a string or null")
        stage, _, reason = nonblank_string(error.rstrip(), context="error").partition(":")
        reason = reason.strip()
        if stage not in ("compile", "correctness", "timing") or not reason:
            raise ValueError("error must identify the compile, correctness or timing failure")
    if correct != (stage is None or stage == "timing"):
        raise ValueError("correct flag contradicts the collector failure stage")

    compile_seconds = optional_finite_float(
        row["compile_seconds"], context="compile_seconds", minimum=0
    )
    if (compile_seconds is None) != (stage == "compile"):
        raise ValueError("compile_seconds must be recorded exactly when compilation succeeded")
    maximum = optional_finite_float(row["max_abs_error"], context="max_abs_error", minimum=0)
    if stage == "compile" and maximum is not None:
        raise ValueError("compile failure cannot have a max_abs_error")
    # Only the collector's own ValueErrors identify where the numerical check stopped.
    if reason is not None:
        if reason == f"ValueError: {NONFINITE_OUTPUT}" and (
            stage != "correctness" or maximum is not None
        ):
            raise ValueError("non-finite output must fail correctness before max_abs_error")
        if reason == f"ValueError: {OUTSIDE_TOLERANCE}" and (
            stage != "correctness" or maximum is None or maximum <= ATOL
        ):
            raise ValueError("outside tolerance requires max_abs_error > atol during correctness")
        if reason == f"ValueError: {INVALID_TIMING}" and stage != "timing":
            raise ValueError("invalid timing must be a timing failure")
    if maximum is not None:
        # Each FP16 product is in [-1, 1]. Allow a full FP32 epsilon per term
        # in the reference sum and one more for subtracting the finite FP16 output.
        reference_limit = workload.k * (1 + workload.k * _FP32_EPS)
        if maximum > (_FP16_MAX + reference_limit) * (1 + _FP32_EPS):
            raise ValueError("max_abs_error exceeds the finite FP16 output and reference bound")
    # The actual elementwise limit depends on the unrecorded reference.
    if correct and (maximum is None or maximum > ATOL + RTOL * workload.k):
        raise ValueError("missing or impossible max_abs_error for a passed correctness check")

    if error is not None:
        if any(
            row[name] is not None for name in ("p20_ms", "median_ms", "p80_ms", "timing_seconds")
        ):
            raise ValueError("a failed observation cannot contain timing results")
        return
    wall = finite_float(row["timing_seconds"], context="timing_seconds", strictly_positive=True)
    low, median, high = (
        finite_float(row[name], context=name, strictly_positive=True)
        for name in ("p20_ms", "median_ms", "p80_ms")
    )
    if not low <= median <= high:
        raise ValueError("timing quantiles must be ordered p20 <= median <= p80")
    limit = math.nextafter(wall, math.inf)  # Allow one rounding step in the recorded seconds.
    if high / 1000 > limit:
        raise ValueError("p80_ms exceeds the entire timing_seconds interval")
    # Distinct quantiles rule out a single sample. For even counts the middle
    # pair sums to twice the median; for odd counts at least two samples reach it.
    if low < high and 2 * median / 1000 > limit:
        raise ValueError("distinct quantiles require twice median_ms to fit in timing_seconds")
    if low == high:
        return

    # The sample count was not recorded. Test the small counts separately
    # using linear interpolation at p20, p50 and p80. With four or more
    # samples the middle pair and maximum alone require 2*median + p80.
    slack = 8 * _FP32_EPS * high
    if 2 * median + high <= limit * 1000 + slack:
        return
    # Two timings: p20 and p80 are symmetric and p20 >= .4 * median.
    if low + slack >= 0.4 * median:
        if abs(low + high - 2 * median) <= slack:
            return
        # Three timings: p20=.6*a+.4*b, median=b, p80=.4*b+.6*c.
        total = (low + high - 0.2 * median) / 0.6
        if total <= limit * 1000 + slack:
            return
    raise ValueError("joint timing quantiles cannot fit in timing_seconds")


def _check_session_budget(
    rows: list[dict[str, Any]], start: int, stop: int, duration: float, session_id: str
) -> None:
    # measure_unit runs these intervals serially. Setup, correctness and checkpoint
    # overhead are not recorded per row, so the sum is a lower bound, not an equality.
    try:
        elapsed = math.fsum(
            seconds
            for i in range(start, stop)
            for field in ("compile_seconds", "timing_seconds")
            if (seconds := rows[i][field]) is not None
        )
    except OverflowError as exc:
        raise ProtocolError(f"session {session_id} measurement durations overflow") from exc
    if elapsed - duration > math.ulp(duration):
        raise ProtocolError(
            f"session {session_id}: compile_seconds and timing_seconds total {elapsed}s, "
            f"exceeding duration_seconds {duration}s"
        )


def replay_units(
    result: Mapping[str, Any],
    workloads: Sequence[Workload],
    *,
    completed: set[tuple[int, str]] | None = None,
) -> dict[tuple[int, str], dict[str, dict[str, Any]]]:
    """Validate observations and their schedule; checkpoints may stop between units."""
    sessions, rows, selected = result.get("sessions"), result.get("rows"), result.get("selected")
    if type(sessions) is not list or type(rows) is not list or type(selected) is not dict:
        raise ProtocolError("expected lists of sessions and rows and a selected workload map")
    schedule = (
        (bank, index, workload)
        for bank in BANKS
        for index, workload in enumerate(bank_order(workloads, bank))
    )
    # Both report and checkpoint admission verify the action set before replay.
    actions = {r["config_key"]: r for group in result["action_set"].values() for r in group}
    actions["torch"] = {"family": "torch", "config": None}
    units: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    seen: set[str] = set()
    duration = 0.0
    cursor = 0
    identity = {"hardware": result["hardware"], "source_commit": result["source_commit"]}
    if "run" in result:  # The published collection predates named runs and runners.
        identity["runner"] = result["run"]["runner"]
    for value in sessions:
        session = exact_fields(
            value, required=("id", "units", "duration_seconds", *identity), context="session"
        )
        session_id = nonblank_string(session["id"], context="session id")
        if session_id in seen:
            raise ProtocolError("duplicate session id")
        seen.add(session_id)
        for field, expected in identity.items():
            if strict_json_dumps(session[field]) != strict_json_dumps(expected):
                raise ProtocolError(f"session {field} differs from the run")
        seconds = session["duration_seconds"]
        try:
            budget = finite_float(
                seconds, context="session duration_seconds", strictly_positive=True
            )
        except OverflowError as exc:
            raise ProtocolError("session duration_seconds is out of range") from exc
        if budget != seconds:
            raise ProtocolError("session duration_seconds loses precision")
        recorded = session["units"]
        if type(recorded) is not list or not recorded:
            raise ProtocolError("session units must be a nonempty list")
        start = cursor
        for unit in recorded:
            planned = next(schedule, None)
            if type(unit) is not list or len(unit) != 2 or planned is None:
                raise ProtocolError("unexpected session unit; expected [bank, workload_key]")
            bank, index, workload = planned
            key = workload.key
            if exact_int(unit[0], context="session bank") != bank or unit[1] != key:
                raise ProtocolError(f"session unit differs from frozen workload order: {unit}")
            finalists = None if bank == 1 else frozenset(k for k in selected[key].values() if k)
            workload_fields = workload.to_dict()
            measurements: dict[str, dict[str, Any]] = {}
            for config in timing_order(bank, index, workload, finalists):
                if cursor == len(rows):
                    raise ProtocolError(f"missing bank-{bank} measurement for workload {key}")
                row = exact_fields(rows[cursor], required=_ROW_FIELDS, context="measurement row")
                if (
                    exact_int(row["bank"], context="bank") != bank
                    or row["workload_key"] != key
                    or row["config_key"] != config
                ):
                    raise ProtocolError(
                        f"bank-{bank} missing, inapplicable or out-of-order measurement for {key}"
                    )
                check_frozen_fields(row["workload"], workload_fields, "workload")
                action = actions[config]
                if row["family"] != action["family"]:
                    raise ProtocolError("row family differs from the frozen manifest")
                if config == "torch":
                    if row["config"] is not None:
                        raise ProtocolError("torch must not have a Triton config")
                else:
                    check_frozen_fields(row["config"], action["config"], f"config {config}")
                try:
                    _check_observation(row, workload)
                except ValueError as exc:
                    raise ProtocolError(f"measurement row {cursor + 1}: {exc}") from exc
                measurements[config] = row
                cursor += 1
            if bank == 1:
                choices = select_finalists(measurements.values())
                if selected.get(key) != choices:
                    raise ProtocolError(f"selected actions differ from bank-1 minimum for {key}")
            units[bank, key] = measurements
        _check_session_budget(rows, start, cursor, budget, session_id)
        duration += budget
    if cursor != len(rows) or (completed is not None and units.keys() != completed):
        raise ProtocolError("session rows do not match its completed units")
    if completed is None and next(schedule, None) is not None:
        raise ProtocolError("session workload coverage is incomplete")
    if len(selected) != sum(bank == 1 for bank, _ in units):
        raise ProtocolError("selected workload coverage differs from completed bank 1")
    # Compare the original number. Converting an adjacent integer to float
    # first can turn a mismatched total into an exact match.
    total = result.get("duration_seconds")
    if type(total) not in (int, float) or not math.isfinite(duration) or duration != total:
        raise ProtocolError("session durations differ from the run duration_seconds")
    return units


def start_or_resume(
    path: Path, fresh: Mapping[str, Any], workloads: Sequence[Workload]
) -> tuple[dict[str, Any], set[tuple[int, str]]]:
    """Load a matching checkpoint, or start from ``fresh`` when none exists.

    A changed source commit needs a new run ID even if the package and collector
    digests are unchanged. Only complete units in collector order may be skipped.
    """
    if not path.exists():
        return dict(fresh), set()
    checkpoint = strict_json_loads(path.read_text(encoding="utf-8"), source=path)
    if not isinstance(checkpoint, dict) or set(checkpoint) != {"data", "completed_units"}:
        raise ProtocolError(f"{path} is not an action-expansion checkpoint")
    saved = checkpoint["data"]
    if not isinstance(saved, dict):
        raise ProtocolError(f"{path} has no checkpoint data")
    if saved.keys() != fresh.keys():
        raise ProtocolError(f"{path} has incompatible checkpoint data fields")
    # Canonical JSON distinguishes booleans from integers even in nested
    # records. Dictionary equality alone admits e.g. selection_bank=true.
    for field in ("schema_version", *IDENTITY_FIELDS):
        if strict_json_dumps(saved[field]) != strict_json_dumps(fresh[field]):
            raise ProtocolError(
                f"checkpoint {path} differs in {field}; use a new run ID instead of "
                "mixing experiments"
            )
    planned = {(bank, w.key) for bank in BANKS for w in workloads}
    recorded = checkpoint["completed_units"]
    if type(recorded) is not list:
        raise ProtocolError(f"checkpoint {path} must list completed units")
    completed: set[tuple[int, str]] = set()
    for unit in recorded:
        if (
            type(unit) is not list
            or len(unit) != 2
            or type(unit[0]) is not int
            or type(unit[1]) is not str
            or (unit[0], unit[1]) not in planned
        ):
            raise ProtocolError(f"checkpoint {path} records units outside this run's plan")
        completed.add((unit[0], unit[1]))
    if len(completed) != len(recorded):
        raise ProtocolError(f"checkpoint {path} repeats a completed unit")
    replay_units(saved, workloads, completed=completed)
    return saved, completed


def save_checkpoint(path: Path, result: Mapping[str, Any], completed: set[tuple[int, str]]) -> None:
    payload = {"data": result, "completed_units": sorted([bank, key] for bank, key in completed)}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(path, strict_json_dumps(payload, compact=True).encode("utf-8"))


def begin_session(
    result: dict[str, Any], spec: RunSpec, hardware: Mapping[str, Any], session_id: str
) -> dict[str, Any]:
    session: dict[str, Any] = {
        "id": session_id,
        "runner": spec.runner,
        "source_commit": spec.source_commit,
        "hardware": dict(hardware),
        "units": [],
        "duration_seconds": 0.0,
    }
    result["sessions"].append(session)
    return session


def is_complete(completed: set[tuple[int, str]], workloads: Sequence[Workload]) -> bool:
    return all((bank, w.key) in completed for bank in BANKS for w in workloads)


def run_collection(
    result: dict[str, Any],
    completed: set[tuple[int, str]],
    workloads: Sequence[Workload],
    measure: Measure,
    save: Callable[[dict[str, Any], set[tuple[int, str]]], None],
    *,
    session: dict[str, Any],
    started: float,
    clock: Callable[[], float],
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Measure every unfinished bank/workload unit and checkpoint after each one.

    Bank 1 times every applicable action and selects finalists. Bank 2 times only
    those finalists and torch. Completed units are skipped, so an interrupted run
    resumes where it stopped.
    """
    prior_duration = result["duration_seconds"]
    for bank in BANKS:
        order = bank_order(workloads, bank)
        for index, workload in enumerate(order):
            if (bank, workload.key) in completed:
                continue
            finalists = (
                None
                if bank == 1
                else frozenset(k for k in result["selected"][workload.key].values() if k)
            )
            rows = measure(bank, index, workload, finalists)
            result["rows"].extend(rows)
            if bank == 1:
                result["selected"][workload.key] = select_finalists(rows)
            session["units"].append([bank, workload.key])
            session["duration_seconds"] = clock() - started
            result["duration_seconds"] = prior_duration + session["duration_seconds"]
            completed.add((bank, workload.key))
            save(result, completed)
            log(f"bank={bank} completed={index + 1}/{len(order)} workload={workload.key}")
    return result


def plan_manifest(spec: RunSpec, checkpoint: Path, *, clean_tree: bool) -> dict[str, Any]:
    """Describe a run without a GPU: identity, protocol, unit order, seeds and paths."""
    workloads = collection_workloads(spec.pilot)
    banks = []
    for bank in BANKS:
        units = []
        for index, workload in enumerate(bank_order(workloads, bank)):
            unit: dict[str, Any] = {
                "index": index,
                "workload_key": workload.key,
                "tensor_seed": tensor_seed(bank, index),
                "config_order_seed": bank * 10000 + index + 70000,
            }
            if bank == 1:
                unit["timing_order"] = timing_order(bank, index, workload, None)
            units.append(unit)
        banks.append({"bank": bank, "units": units})
    return {
        "schema_version": 1,
        "kind": "action-expansion run plan (no measurements)",
        "run": spec.run_record(),
        "pilot": spec.pilot,
        "source_commit": spec.source_commit,
        "plan_commit": spec.plan_commit,
        "source_sha256": spec.source_sha256,
        "collector_sha256": spec.collector_sha256,
        "clean_tree": clean_tree,
        "checkpoint": checkpoint.as_posix(),
        "default_output": default_output(spec).as_posix(),
        "protocol": protocol(),
        "action_set": action_set_manifest(),
        "workload_count": len(workloads),
        "expected_units": len(BANKS) * len(workloads),
        "bank2_rule": (
            "bank 2 times torch and only the old/new finalists selected on bank 1, "
            "in the config-order seed's shuffle"
        ),
        "banks": banks,
    }


def git_identity(repository: Path) -> tuple[str, str, bool]:
    """Return HEAD, the last commit touching the analysis plan, and whether the tree is clean."""

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], cwd=repository, check=True, capture_output=True, text=True
        ).stdout.strip()

    clean = not git("status", "--porcelain", "--untracked-files=no")
    plan_commit = git("log", "-1", "--format=%H", "--", PLAN_PATH)
    if not plan_commit:
        raise ProtocolError(f"{PLAN_PATH} has no commit; commit the plan before collecting")
    return git("rev-parse", "HEAD"), plan_commit, clean


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_source_sha256(package: Path) -> str:
    """Digest the package source exactly as the Modal wheel manifest does."""
    if not package.is_dir():
        raise ProtocolError(f"package source directory does not exist: {package}")
    digest = hashlib.sha256()
    paths = sorted(
        path for path in package.rglob("*") if path.is_file() and "__pycache__" not in path.parts
    )
    for path in paths:
        digest.update(f"quartet/{path.relative_to(package).as_posix()}".encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
