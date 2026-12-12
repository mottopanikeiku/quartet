"""Score frozen bank-1 action winners on bank 2, entirely on CPU.

I retain named model projections even when their matrix shapes coincide. Ratios
are candidate / same-session torch (smaller is better); failures remain unscored.
The single-device comparison and timing quantiles are descriptive, not evidence
of statistical significance or a hardware-specific cause.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
from collections.abc import Sequence
from html import escape
from pathlib import Path
from typing import Any, cast

from quartet.action_collection import (
    RUNNERS,
    check_frozen_fields,
    protocol,
    replay_units,
    validate_run_id,
)
from quartet.action_configs import action_set_manifest
from quartet.configs import DEFAULT_WORKLOADS, Workload
from quartet.errors import ArtifactError
from quartet.hardware import HARDWARE_EXPECTATIONS, validate_hardware
from quartet.schema import HardwareProfile
from quartet.tooling.artifacts import strict_json_dumps, strict_json_loads
from quartet.validation import (
    exact_bool,
    exact_fields,
    exact_int,
    exact_object,
    finite_float,
    nonblank_string,
)

_REPO = Path(__file__).resolve().parents[1]
_ARMS = ("old", "new", "union")
_NOTE = (
    "Selection uses only bank 1 (minimum valid median, then config-key tie-break); "
    "scoring uses only the fixed winners and same-workload torch from bank 2. "
    "Expanded union is selected on bank 1, never the faster bank-2 arm. "
    "Quantiles describe timing spread, not confidence intervals. Each scored workload "
    "uses torch from its unit's session; these measurements establish neither "
    "statistical significance nor a hardware-cause claim. "
    "Named workloads are counted separately even when shapes coincide."
)


def _check_provenance(raw: dict[str, object], hardware: HardwareProfile) -> None:
    recorded = exact_object(raw["protocol"], context="protocol")
    if recorded.keys() <= {"selection_bank", "scoring_bank", "quantiles"}:
        raise ValueError(
            "incompatible legacy protocol: bank labels cannot establish timing or correctness"
        )
    check_frozen_fields(recorded, protocol(), "protocol")
    check_frozen_fields(
        raw["precision"],
        {
            "allow_tf32": False,
            "allow_fp16_reduced_precision_reduction": True,
            "float32_matmul_precision": "highest",
        },
        "precision",
    )
    for name in ("plan_commit", "source_commit"):
        if not re.fullmatch("[0-9a-f]{40}", nonblank_string(raw[name], context=name)):
            raise ValueError(f"{name} must be a full commit hash")
    software = exact_fields(
        raw["software"],
        required=("torch", "triton", "numpy", "source_sha256", "collector_sha256"),
        context="software",
    )
    for name in ("source_sha256", "collector_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", nonblank_string(software[name], context=name)):
            raise ValueError(f"software.{name} must be a SHA-256 digest")
    nonblank_string(software["numpy"], context="software.numpy")
    for package, version, runtime in (
        ("torch", "2.8.0", hardware.torch_version),
        ("triton", "3.4.0", hardware.triton_version),
    ):
        # Distribution metadata can omit the runtime's local CUDA build suffix.
        if (
            not runtime
            or runtime.partition("+")[0] != version
            or software[package] not in (version, runtime)
        ):
            raise ValueError(f"software.{package} and hardware must agree on {package} {version}")


def _valid(row: dict[str, Any]) -> bool:
    return row["error"] is None


def _geomean(values: Sequence[float]) -> float | None:
    return (
        math.exp(math.fsum(math.log(value) for value in values) / len(values)) if values else None
    )


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None:
        return None
    result = numerator / denominator
    if not math.isfinite(result) or result <= 0:
        raise ValueError("ratio must be finite and positive")
    return result


def _comparable(workload: dict[str, Any]) -> bool:
    return all(workload[f"{arm}_to_torch"] is not None for arm in _ARMS)


def _aggregate(workloads: Sequence[dict[str, Any]]) -> dict[str, Any]:
    comparable = [w for w in workloads if _comparable(w)]
    arms: dict[str, Any] = {}
    for arm in _ARMS:
        ratios = [w[f"{arm}_to_torch"] for w in comparable]
        scored = sum(w[f"{arm}_to_torch"] is not None for w in workloads)
        arms[arm] = {
            "scored_count": scored,
            "failure_count": len(workloads) - scored,
            "comparable_win_count": sum(r < 1.0 for r in ratios),
            "comparable_tie_count": sum(r == 1.0 for r in ratios),
            "comparable_loss_count": sum(r > 1.0 for r in ratios),
            "geometric_mean_to_torch": _geomean(ratios),
        }
    return {
        "named_workload_count": len(workloads),
        "unique_shape_count": len({tuple(w["shape"]) for w in workloads}),
        "comparable_count": len(comparable),
        "noncomparable_count": len(workloads) - len(comparable),
        "arms": arms,
        "old_new_comparison": {
            "old_faster_count": sum(w["old_ms"] < w["new_ms"] for w in comparable),
            "new_faster_count": sum(w["new_ms"] < w["old_ms"] for w in comparable),
            "tie_count": sum(w["old_ms"] == w["new_ms"] for w in comparable),
            "geometric_mean_new_to_old": _geomean(
                [cast(float, _ratio(w["new_ms"], w["old_ms"])) for w in comparable]
            ),
        },
        "torch_scored_count": sum(w["torch_ms"] is not None for w in workloads),
        "torch_failure_count": sum(w["torch_ms"] is None for w in workloads),
    }


def _arm_result(row: dict[str, Any] | None, selected: dict[str, Any] | None) -> dict[str, Any]:
    if selected is None:
        return {
            "config_key": None,
            "family": None,
            "config": None,
            "status": "no_valid_bank1_candidate",
            "error": None,
            "p20_ms": None,
            "median_ms": None,
            "p80_ms": None,
        }
    if row is None:
        raise ValueError("selected bank-2 candidate is absent")
    return {
        "config_key": row["config_key"],
        "family": row["family"],
        "config": row["config"],
        "status": "scored" if _valid(row) else "bank2_failure",
        "error": row["error"],
        "p20_ms": row["p20_ms"],
        "median_ms": row["median_ms"],
        "p80_ms": row["p80_ms"],
    }


def analyze(
    data: object,
    *,
    expected_workloads: Sequence[Workload] = DEFAULT_WORKLOADS,
) -> dict[str, Any]:
    """Validate full coverage and provenance of selection before calculating ratios.

    The default corpus is the original 96 named workloads / 84 unique shapes.
    An explicitly supplied roster supports separate pilot data and CPU fixtures;
    the CLI never infers or silently accepts a reduced full-run corpus.
    """
    raw = exact_object(data, context="action expansion artifact")
    missing = {"pilot", "precision", "source_commit", "sessions"} - raw.keys()
    if missing:
        raise ValueError(
            f"incompatible legacy artifact: missing protocol provenance {sorted(missing)}"
        )
    metadata: dict[str, Any] = {
        field: raw[field]
        for field in ("run", "pilot", "precision", "source_commit", "cloud", "sessions")
        if field in raw
    }
    raw = exact_fields(
        raw,
        required=(
            "schema_version",
            "plan_commit",
            "hardware",
            "software",
            "protocol",
            "action_set",
            "rows",
            "selected",
            "duration_seconds",
            *metadata,
        ),
        context="action expansion artifact",
    )
    if "run" in metadata:
        run = exact_fields(
            metadata["run"],
            required=("run_id", "runner", "gpu", "hardware_validation"),
            context="run",
        )
        validate_run_id(nonblank_string(run["run_id"], context="run.run_id"))
        if run["runner"] not in RUNNERS:
            raise ValueError(f"run.runner must be one of {RUNNERS}")
        gpu = nonblank_string(run["gpu"], context="run.gpu")
        expected_check = (
            "registry expectation" if gpu in HARDWARE_EXPECTATIONS else "unlisted GPU label"
        )
        if run["hardware_validation"] != expected_check:
            raise ValueError("run.hardware_validation contradicts run.gpu")
    exact_bool(metadata["pilot"], context="pilot")
    if "cloud" in metadata:
        cloud = exact_object(metadata["cloud"], context="cloud")
        for field in ("gpu", "note"):
            if field in cloud:
                nonblank_string(cloud[field], context=f"cloud.{field}")
        if "cpu_cores" in cloud:
            exact_int(cloud["cpu_cores"], context="cloud.cpu_cores", minimum=1)
        for field in ("host_memory_gib", "gpu_rate_usd_per_hour"):
            if field in cloud:
                finite_float(cloud[field], context=f"cloud.{field}", strictly_positive=True)
        for field in ("wall_minutes", "cost_upper_usd"):
            if field in cloud:
                finite_float(cloud[field], context=f"cloud.{field}", minimum=0)
    if exact_int(raw["schema_version"], context="schema_version") != 1:
        raise ValueError("unsupported action expansion schema_version")
    hardware = HardwareProfile.from_dict(raw["hardware"])
    if hardware.gpu in HARDWARE_EXPECTATIONS:
        validate_hardware(hardware, HARDWARE_EXPECTATIONS[hardware.gpu])
    for field in ("run", "cloud"):
        if field in metadata and metadata[field].get("gpu", hardware.gpu) != hardware.gpu:
            raise ValueError(f"{field}.gpu differs from hardware.gpu")
    _check_provenance(raw, hardware)
    finite_float(raw["duration_seconds"], context="duration_seconds", strictly_positive=True)
    manifest = action_set_manifest()
    saved_manifest = exact_fields(raw["action_set"], required=("old", "new"), context="action_set")
    for arm in ("old", "new"):
        records = saved_manifest[arm]
        if type(records) is not list:
            raise ValueError(f"action_set.{arm} must be a list")
        expected_configs = {r["config_key"]: r for r in manifest[arm]}
        for record in records:
            entry = exact_fields(
                record, required=("family", "config_key", "config"), context=f"action_set.{arm}"
            )
            key = nonblank_string(entry["config_key"], context="manifest config_key")
            identity = expected_configs.pop(key, None)
            if not identity or entry["family"] != identity["family"]:
                raise ValueError(f"unexpected or duplicate action_set.{arm} config: {key}")
            check_frozen_fields(entry["config"], identity["config"], f"action_set.{arm}.{key}")
        if expected_configs:
            raise ValueError(f"action_set.{arm} is incomplete")
    roster = {w.key: w for w in expected_workloads}
    if not roster or len(roster) != len(expected_workloads):
        raise ValueError("expected workload roster must be nonempty and unique")
    if metadata.get("pilot") and set(roster) == {w.key for w in DEFAULT_WORKLOADS}:
        raise ValueError("pilot artifacts require an explicitly reduced expected workload roster")
    units = replay_units(raw, expected_workloads)
    # Replay checked every selection against the two bank-1 minima, including absent winners.
    selected = cast(dict[str, dict[str, str | None]], raw["selected"])
    failures = [row for unit in units.values() for row in unit.values() if not _valid(row)]
    summaries: list[dict[str, Any]] = []
    for key, workload in sorted(roster.items(), key=lambda pair: (pair[1].m, pair[0])):
        bank1, bank2 = units[1, key], units[2, key]
        winners = {
            arm: bank1[finalist] if finalist is not None else None
            for arm, finalist in selected[key].items()
        }
        union = min(
            (r for r in winners.values() if r is not None),
            key=lambda r: (r["median_ms"], r["config_key"]),
            default=None,
        )
        results = {
            arm: _arm_result(bank2.get(r["config_key"]) if r is not None else None, r)
            for arm, r in {**winners, "union": union}.items()
        }
        torch_row = bank2["torch"]
        results["torch"] = _arm_result(torch_row, torch_row)
        torch_ms = torch_row["median_ms"] if _valid(torch_row) else None
        item: dict[str, Any] = {
            "workload_key": key,
            "workload": workload.to_dict(),
            "shape": [workload.m, workload.n, workload.k],
            "model": workload.model,
            "projection": workload.projection,
            "regime": workload.regime,
            "label": f"{len(summaries) + 1:03d}",
            "torch_ms": torch_ms,
            "selected": {
                arm: {"config_key": r["config_key"], "family": r["family"]}
                for arm, r in results.items()
                if arm != "torch"
            },
            "bank1_selected_medians_ms": {
                arm: r["median_ms"] if r is not None else None
                for arm, r in {**winners, "union": union}.items()
            },
            "bank2": results,
        }
        for arm in _ARMS:
            result = results[arm]
            latency = result["median_ms"] if result["status"] == "scored" else None
            item[f"{arm}_ms"] = latency
            item[f"{arm}_to_torch"] = _ratio(latency, torch_ms)
        summaries.append(item)
    overall = _aggregate(summaries)
    comparable = [w for w in summaries if _comparable(w)]
    largest = {}
    for arm in _ARMS:
        wins = sorted(
            (w for w in comparable if w[f"{arm}_to_torch"] < 1.0),
            key=lambda w: (w[f"{arm}_to_torch"], w["workload_key"]),
        )[:10]
        largest[arm] = [
            {
                "workload_key": w["workload_key"],
                "label": w["label"],
                "ratio_to_torch": w[f"{arm}_to_torch"],
                "selected": w["selected"][arm],
            }
            for w in wins
        ]
    return {
        **metadata,
        "schema_version": 1,
        "plan_commit": raw["plan_commit"],
        "hardware": raw["hardware"],
        "software": raw["software"],
        "protocol": raw["protocol"],
        "action_set": manifest,
        "duration_seconds": raw["duration_seconds"],
        "selection_bank": 1,
        "scoring_bank": 2,
        "ratio_definition": "candidate bank-2 median / same-workload torch bank-2 median",
        "aggregation_population": "intersection of finite, scored old/new/union-to-torch pairs",
        "interpretation": _NOTE,
        "overall": overall,
        "by_m": [
            {"m": m, **_aggregate([w for w in summaries if w["shape"][0] == m])}
            for m in sorted({w["shape"][0] for w in summaries})
        ],
        "largest_wins": largest,
        "workloads": summaries,
        "failure_row_count": len(failures),
        "failures": sorted(failures, key=lambda r: (r["workload_key"], r["bank"], r["config_key"])),
        "figure_labels": {w["label"]: w["workload_key"] for w in summaries},
    }


def _win_audit(summary: dict[str, Any], rows: Sequence[dict[str, Any]], arm: str) -> dict[str, Any]:
    """Trace selection-pass wins to held-out margins, without reselecting a kernel."""
    first_torch = {
        row["workload_key"]: row["median_ms"] if _valid(row) else None
        for row in rows
        if row["bank"] == 1 and row["family"] == "torch"
    }
    transitions = {status: {"win": 0, "not_win": 0} for status in ("win", "not_win", "unscored")}
    wins = []
    for w in summary["workloads"]:
        if not _comparable(w):
            continue
        key = w["workload_key"]
        selection = _ratio(w["bank1_selected_medians_ms"][arm], first_torch[key])
        before = "unscored" if selection is None else "win" if selection < 1 else "not_win"
        ratio = w[f"{arm}_to_torch"]
        transitions[before]["win" if ratio < 1 else "not_win"] += 1
        if ratio >= 1:
            continue
        candidate, torch = w["bank2"][arm], w["bank2"]["torch"]
        wins.append(
            {
                "workload_key": key,
                "selected": w["selected"][arm],
                "bank1_ratio_to_torch": selection,
                "bank2_ratio_to_torch": ratio,
                "median_margin_us": (torch["median_ms"] - candidate["median_ms"]) * 1000,
                "spread_gap_us": (torch["p20_ms"] - candidate["p80_ms"]) * 1000,
            }
        )
    overall = summary["overall"]
    return {
        "arm": arm,
        "device_name": summary["hardware"]["device_name"],
        "protocol": summary["protocol"],
        "protocol_status": "matches frozen collector metadata and order",
        "collector": "named run" if "run" in summary else "legacy (no run ID)",
        "run": summary.get("run"),
        "plan_commit": summary["plan_commit"],
        "source_commit": summary["source_commit"],
        "software": summary["software"],
        "precision": summary["precision"],
        "session_count": len(summary["sessions"]),
        "population": summary["aggregation_population"],
        "named_workload_count": overall["named_workload_count"],
        "unique_shape_count": overall["unique_shape_count"],
        "old_new_comparison": overall["old_new_comparison"],
        "comparable_count": overall["comparable_count"],
        "noncomparable_count": overall["noncomparable_count"],
        **overall["arms"][arm],
        "bank1_to_bank2": transitions,
        "separated_win_count": sum(w["spread_gap_us"] > 0 for w in wins),
        "wins": sorted(wins, key=lambda w: (w["median_margin_us"], w["workload_key"])),
        "interpretation": (
            "Strictly lower than same-bank torch; ties are not wins. Bank 1 selects the "
            "configuration, so its wins are in-sample. Bank 2 median margin = torch minus "
            "candidate. Positive spread gap means candidate p80 < torch p20; these are "
            "within-run quantiles, not confidence intervals or tests of significance. "
            "Torch was timed first within each workload. This replay checks recorded "
            "diagnostics, not the original elementwise comparison."
        ),
    }


def render_svg(
    summary: dict[str, Any], *, result_href: str = "action-expansion-summary.json"
) -> str:
    """Render deterministic horizontal ratios, grouped by M with explicit failures."""
    workloads = summary["workloads"]
    ratios = [
        w[f"{a}_to_torch"]
        for w in workloads
        for a in ("old", "new")
        if w[f"{a}_to_torch"] is not None
    ]
    low = min(-1, math.floor(math.log2(min([1.0, *ratios]))))
    high = max(1, math.ceil(math.log2(max([1.0, *ratios]))))
    left, right, width = 700, 1140, 1320

    def x(ratio: float) -> float:
        return left + (math.log2(ratio) - low) / (high - low) * (right - left)

    groups = len(summary["by_m"])
    height = 160 + len(workloads) * 28 + groups * 30
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Action expansion: fixed bank-1 winners scored on bank 2</title>',
        '<desc id="desc">Horizontal log-scale candidate-to-torch ratios. Blue circles show old actions; orange squares show new actions. Lower is faster. Missing ratios are marked unscored. Labels map to named workloads in the linked summary.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="12" fill="#17212b">',
        '<text x="20" y="28" font-size="19">Action expansion — bank-1 selection / bank-2 scoring</text>',
        '<text x="20" y="50">Candidate / same-session torch; smaller is better. Named workloads retained; no bank-2 oracle selection.</text>',
        '<circle cx="26" cy="72" r="4" fill="#1261a0"/><text x="38" y="76">Old 36-action winner</text>',
        '<rect x="235" y="68" width="8" height="8" fill="#b54c00"/><text x="251" y="76">New-action winner</text>',
        f'<a href="{escape(result_href, quote=True)}"><text x="470" y="76" fill="#1261a0" text-decoration="underline">JSON results / full label mapping</text></a>',
        '<text x="20" y="97">Descriptive single-device timing; quantile spread is in JSON, not statistical uncertainty. Union winner and failures are in JSON.</text>',
    ]
    tick_step = max(1, math.ceil((high - low) / 8))
    ticks = sorted({low, high, 0, *range(low, high + 1, tick_step)})
    for tick in ticks:
        position = left + (tick - low) / (high - low) * (right - left)
        color = "#444" if tick == 0 else "#ddd"
        parts.append(
            f'<line x1="{position:.2f}" y1="125" x2="{position:.2f}" y2="{height - 26}" stroke="{color}"/>'
        )
        label = f"{2.0**tick:.3g}" if -1074 <= tick <= 1023 else f"2^{tick}"
        parts.append(f'<text x="{position:.2f}" y="119" text-anchor="middle">{label}×</text>')
    parts.append('<text x="1215" y="119" text-anchor="middle">Unscored</text>')
    y, previous_m = 140, None
    for w in workloads:
        m = w["shape"][0]
        if m != previous_m:
            parts.append(f'<text x="20" y="{y}" font-weight="bold">M = {m}</text>')
            y += 30
            previous_m = m
        name = f"{w['label']}  {w['model']} / {w['projection']}  [{m}, {w['shape'][1]}, {w['shape'][2]}]"
        parts.append(f'<g id="w{w["label"]}"><title>{escape(w["workload_key"])}</title>')
        parts.append(
            f'<a href="{escape(result_href, quote=True)}"><text x="20" y="{y + 4}">{escape(name)}</text></a>'
        )
        for arm, offset, color in (("old", -4, "#1261a0"), ("new", 5, "#b54c00")):
            ratio = w[f"{arm}_to_torch"]
            cy = y + offset
            if ratio is None:
                status = w["bank2"][arm]["status"]
                if w["torch_ms"] is None:
                    status += "; torch failure"
                parts.append(
                    f'<text x="1160" y="{cy + 3}" font-size="10" fill="{color}">{arm}: unscored<title>{escape(status)}</title></text>'
                )
                continue
            cx = x(ratio)
            parts.append(
                f'<line x1="{x(1):.2f}" y1="{cy}" x2="{cx:.2f}" y2="{cy}" stroke="{color}" stroke-opacity="0.5"/>'
            )
            tooltip = escape(f"{arm}: {ratio:.6g}× torch; {w['selected'][arm]['config_key']}")
            if arm == "old":
                parts.append(
                    f'<circle cx="{cx:.2f}" cy="{cy}" r="3.5" fill="{color}"><title>{tooltip}</title></circle>'
                )
            else:
                parts.append(
                    f'<rect x="{cx - 3.5:.2f}" y="{cy - 3.5}" width="7" height="7" fill="{color}"><title>{tooltip}</title></rect>'
                )
        parts.append("</g>")
        y += 28
    parts.extend(["</g>", "</svg>"])
    return "\n".join(parts) + "\n"


def _path_identity(path: Path) -> Path | tuple[int, int]:
    """Catch hard links as well as aliases of destinations that don't exist yet."""
    resolved = path.resolve()
    try:
        info = resolved.stat()
    except FileNotFoundError:
        return resolved
    return info.st_dev, info.st_ino


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=_REPO / "results/action-expansion-raw.json")
    parser.add_argument(
        "--output", type=Path, default=_REPO / "results/action-expansion-summary.json"
    )
    parser.add_argument("--figure", type=Path, default=_REPO / "results/action-expansion.svg")
    parser.add_argument(
        "--win-audit",
        choices=_ARMS,
        help="print selection-to-scoring win counts and held-out margins as JSON; write nothing",
    )
    args = parser.parse_args(argv)
    if not args.win_audit:
        paths = (args.input, args.output, args.figure)
        if len({_path_identity(path) for path in paths}) != len(paths):
            raise ValueError("input, output, and figure paths must be distinct")
    # Bind the report to the exact bytes decoded, not a second read of the path.
    try:
        payload = args.input.read_bytes()
        decoded = strict_json_loads(payload.decode("utf-8"), source=args.input)
    except (OSError, UnicodeError) as exc:
        raise ArtifactError(f"cannot read JSON artifact {args.input}: {exc}") from exc
    raw = exact_object(decoded, context="action expansion artifact")
    summary = analyze(raw)
    digest = hashlib.sha256(payload).hexdigest()
    if args.win_audit:
        rows = cast(list[dict[str, Any]], raw["rows"])
        audit = _win_audit(summary, rows, args.win_audit)
        audit["input_sha256"] = digest
        print(strict_json_dumps(audit), end="")
        return 0
    summary["input_sha256"] = digest
    href = Path(os.path.relpath(args.output.resolve(), args.figure.resolve().parent)).as_posix()
    figure = render_svg(summary, result_href=href)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(strict_json_dumps(summary), encoding="utf-8")
    args.figure.write_text(figure, encoding="utf-8")
    print(strict_json_dumps(summary["overall"]), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
