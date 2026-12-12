from __future__ import annotations

import builtins
import copy
import importlib.util
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any
from xml.etree import ElementTree

import pytest

from quartet.action_collection import (
    BANKS,
    RunSpec,
    bank_order,
    begin_session,
    new_result,
    run_collection,
    save_checkpoint,
    start_or_resume,
    timing_order,
)
from quartet.action_configs import candidates_for
from quartet.configs import DEFAULT_CONFIGS, DEFAULT_WORKLOADS, Workload
from quartet.errors import ProtocolError
from quartet.schema import HardwareProfile

_REPO = Path(__file__).resolve().parents[1]
_PATH = _REPO / "scripts/analyze_action_expansion.py"
_WORKLOADS = (
    Workload(7, 64, 32, "model-a", "attention-out", "decode-7"),
    Workload(7, 64, 32, "model-b", "attention-out", "decode-7"),
)


def _load_analyzer(name: str = "_test_action_expansion_analysis") -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_ANALYZER = _load_analyzer()


def _row(
    workload: Workload,
    bank: int,
    family: str,
    key: str,
    config: dict[str, Any] | None,
    median: float,
) -> dict[str, Any]:
    return {
        "workload_key": workload.key,
        "workload": workload.to_dict(),
        "bank": bank,
        "family": family,
        "config_key": key,
        "config": config,
        "correct": True,
        "error": None,
        "p20_ms": median * 0.9,
        "median_ms": median,
        "p80_ms": median * 1.1,
        "max_abs_error": 0.001,
        "compile_seconds": 0.0,
        "timing_seconds": 0.125,
    }


_SPEC = RunSpec("h100-repeat-1", "local", "H100", False, "b" * 40, "a" * 40, "c" * 64, "d" * 64)


def _fresh(spec: RunSpec) -> dict[str, Any]:
    hardware = HardwareProfile(
        "H100", "NVIDIA H100", (9, 0), 132, 80.0, "12.8", "2.8.0+cu128", "3.4.0"
    ).to_dict()
    return new_result(
        spec,
        hardware,
        {"torch": "2.8.0", "triton": "3.4.0", "numpy": "2.4.6"},
        {
            "allow_tf32": False,
            "allow_fp16_reduced_precision_reduction": True,
            "float32_matmul_precision": "highest",
        },
    )


def _artifact(workloads: tuple[Workload, ...] = _WORKLOADS) -> dict[str, Any]:
    data = _fresh(_SPEC)
    session = begin_session(data, _SPEC, data["hardware"], "s1")
    old = sorted(c.key for c in DEFAULT_CONFIGS)
    actions = {c["config_key"]: c for arm in data["action_set"].values() for c in arm}
    actions["torch"] = {"family": "torch", "config": None}
    for bank in BANKS:
        for index, w in enumerate(bank_order(workloads, bank)):
            session["units"].append([bank, w.key])
            if bank == 1:
                new = sorted(c.key for c in candidates_for(w))
                data["selected"][w.key] = {"old": old[0], "new": new[0]}
                times = {key: 1.0 + i for i, key in enumerate(old)}
                times.update({key: 2.0 + i for i, key in enumerate(new)})
                times["torch"] = 3.0
                finalists = None
            else:
                choices = data["selected"][w.key]
                times = {choices["old"]: 1.0, choices["new"]: 1.5, "torch": 2.0}
                finalists = frozenset(choices.values())
            for key in timing_order(bank, index, w, finalists):
                action = actions[key]
                data["rows"].append(
                    _row(w, bank, action["family"], key, copy.copy(action["config"]), times[key])
                )
    data["duration_seconds"] = session["duration_seconds"] = len(data["rows"]) * 0.15
    return data


def _analyze(data: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = _ANALYZER.analyze(data, expected_workloads=_WORKLOADS)
    return summary


def _find(data: dict[str, Any], workload: Workload, bank: int, arm: str) -> dict[str, Any]:
    key = "torch" if arm == "torch" else data["selected"][workload.key][arm]
    return next(
        r
        for r in data["rows"]
        if r["workload_key"] == workload.key and r["bank"] == bank and r["config_key"] == key
    )


def _set_timing(row: dict[str, Any], median: float) -> None:
    row.update(p20_ms=median * 0.9, median_ms=median, p80_ms=median * 1.1)


def _fail(row: dict[str, Any], error: str = "compile: candidate failed") -> None:
    row.update(
        correct=False,
        error=error,
        max_abs_error=None,
        compile_seconds=None,
        timing_seconds=None,
        p20_ms=None,
        median_ms=None,
        p80_ms=None,
    )


def test_ratios_counts_named_duplicates_and_descriptive_quantiles() -> None:
    summary = _analyze(_artifact())
    assert summary["overall"]["named_workload_count"] == 2
    assert summary["overall"]["unique_shape_count"] == 1
    assert summary["overall"]["comparable_count"] == 2
    assert summary["by_m"][0]["m"] == 7
    assert summary["by_m"][0]["named_workload_count"] == 2
    for w in summary["workloads"]:
        assert w["shape"] == [7, 64, 32]
        assert w["projection"] == "attention-out"
        assert w["torch_ms"] == 2.0
        assert w["old_to_torch"] == 0.5
        assert w["new_to_torch"] == 0.75
        assert w["union_to_torch"] == 0.5
        assert w["selected"]["old"]["family"] == "old"
        assert w["selected"]["new"]["family"] in {"tile", "persistent", "split_k"}
        assert w["bank2"]["old"]["p20_ms"] == 0.9
    for arm in ("old", "new", "union"):
        counts = summary["overall"]["arms"][arm]
        assert counts["scored_count"] == counts["comparable_win_count"] == 2
        assert counts["failure_count"] == counts["comparable_tie_count"] == 0
    assert summary["overall"]["arms"]["old"]["geometric_mean_to_torch"] == 0.5
    assert summary["overall"]["old_new_comparison"]["geometric_mean_new_to_old"] == 1.5
    assert len(summary["largest_wins"]["new"]) == 2
    assert "not confidence intervals" in summary["interpretation"]
    assert "neither statistical significance" in summary["interpretation"]


def test_union_is_bank1_winner_not_bank2_oracle() -> None:
    data = _artifact()
    _set_timing(_find(data, _WORKLOADS[0], 2, "new"), 0.1)
    summary = _analyze(data)
    w = summary["workloads"][0]
    assert w["new_to_torch"] == 0.05
    assert w["union_ms"] == w["old_ms"] == 1.0
    assert w["selected"]["union"] == w["selected"]["old"]
    assert w["bank1_selected_medians_ms"] == {"old": 1.0, "new": 2.0, "union": 1.0}
    _set_timing(_find(data, _WORKLOADS[0], 1, "new"), 0.5)
    w = _analyze(data)["workloads"][0]
    assert w["selected"]["union"] == w["selected"]["new"]
    assert w["union_ms"] == 0.1


def test_bad_bank2_selection_is_rejected() -> None:
    data = _artifact()
    old = sorted(DEFAULT_CONFIGS, key=lambda c: c.key)
    selected_row = _find(data, _WORKLOADS[0], 2, "old")
    selected_row.update(config_key=old[1].key, config=old[1].to_dict())
    _set_timing(selected_row, 0.01)
    data["selected"][_WORKLOADS[0].key]["old"] = old[1].key
    with pytest.raises(ValueError, match="bank-1 minimum"):
        _analyze(data)


def test_bank1_ties_use_config_key_not_row_order() -> None:
    data = _artifact()
    w = _WORKLOADS[0]
    old_rows = [
        r
        for r in data["rows"]
        if r["workload_key"] == w.key and r["bank"] == 1 and r["family"] == "old"
    ]
    for row in old_rows:
        _set_timing(row, 1.0)
    _set_timing(_find(data, w, 1, "new"), 1.0)
    summary = _analyze(data)
    result = summary["workloads"][0]
    assert result["selected"]["old"]["config_key"] == min(r["config_key"] for r in old_rows)
    assert result["selected"]["union"]["config_key"] == min(data["selected"][w.key].values())
    # A reordered artifact is not evidence of the collector's seeded timing order.
    with pytest.raises(ValueError, match="order"):
        _analyze({**data, "rows": list(reversed(data["rows"]))})


def test_bank2_failure_is_visible_and_never_replaced_by_scored_arm() -> None:
    data = _artifact()
    _fail(_find(data, _WORKLOADS[0], 2, "old"), "compile: launch failed")
    summary = _analyze(data)
    w = summary["workloads"][0]
    assert w["old_ms"] is w["old_to_torch"] is w["union_to_torch"] is None
    assert w["new_to_torch"] == 0.75
    assert w["bank2"]["old"]["status"] == "bank2_failure"
    assert w["bank2"]["union"]["error"] == "compile: launch failed"
    assert summary["failure_row_count"] == 1
    assert summary["failures"][0]["error"] == "compile: launch failed"
    overall = summary["overall"]
    assert overall["comparable_count"] == 1
    assert overall["arms"]["new"]["scored_count"] == 2
    assert overall["arms"]["new"]["comparable_win_count"] == 1
    assert overall["arms"]["old"]["failure_count"] == 1
    assert overall["arms"]["old"]["geometric_mean_to_torch"] == 0.5


def test_torch_failure_blocks_all_ratios_but_preserves_candidate_medians() -> None:
    data = _artifact()
    _fail(_find(data, _WORKLOADS[0], 2, "torch"), "compile: torch failed")
    summary = _analyze(data)
    w = summary["workloads"][0]
    assert w["torch_ms"] is None
    assert w["old_ms"] == 1.0 and w["new_ms"] == 1.5
    assert all(w[f"{arm}_to_torch"] is None for arm in ("old", "new", "union"))
    assert summary["overall"]["torch_failure_count"] == 1


def test_no_valid_bank1_candidates_are_explicit_unscored_failures() -> None:
    data = _artifact()
    for row in data["rows"]:
        if row["bank"] == 1 and row["family"] == "old":
            _fail(row)
    data["rows"] = [r for r in data["rows"] if not (r["bank"] == 2 and r["family"] == "old")]
    for choices in data["selected"].values():
        choices["old"] = None
    summary = _analyze(data)
    assert summary["overall"]["comparable_count"] == 0
    assert summary["overall"]["arms"]["old"]["failure_count"] == 2
    assert summary["overall"]["arms"]["new"]["geometric_mean_to_torch"] is None
    assert summary["overall"]["arms"]["new"]["comparable_win_count"] == 0
    for w in summary["workloads"]:
        assert w["bank2"]["old"]["status"] == "no_valid_bank1_candidate"
        assert w["selected"]["union"] == w["selected"]["new"]
        assert w["union_to_torch"] == 0.75
    assert summary["failure_row_count"] == 2 * len(DEFAULT_CONFIGS)


def test_strict_wins_ties_and_geometric_means_use_common_pairs() -> None:
    data = _artifact()
    _set_timing(_find(data, _WORKLOADS[0], 2, "old"), 2.0)
    _set_timing(_find(data, _WORKLOADS[1], 2, "old"), 8.0)
    _set_timing(_find(data, _WORKLOADS[0], 2, "new"), 2.0)
    summary = _analyze(data)
    old = summary["overall"]["arms"]["old"]
    assert old["comparable_win_count"] == 0
    assert old["comparable_tie_count"] == old["comparable_loss_count"] == 1
    assert old["geometric_mean_to_torch"] == 2.0
    assert summary["overall"]["old_new_comparison"]["tie_count"] == 1
    assert summary["largest_wins"]["old"] == []


@pytest.mark.parametrize(
    "kind",
    [
        "duplicate",
        "missing_bank1",
        "missing_bank2",
        "extra_bank2",
        "missing_workload",
        "extra_workload",
        "missing_selection",
    ],
)
def test_rejects_duplicate_or_incomplete_coverage(kind: str) -> None:
    data = _artifact()
    if kind == "duplicate":
        data["rows"].append(copy.deepcopy(data["rows"][0]))
    elif kind == "missing_bank1":
        data["rows"].pop(0)
    elif kind == "missing_bank2":
        data["rows"].remove(_find(data, _WORKLOADS[0], 2, "old"))
    elif kind == "extra_bank2":
        extra = copy.deepcopy(data["rows"][1])
        extra["bank"] = 2
        data["rows"].append(extra)
    elif kind == "missing_workload":
        data["rows"] = [r for r in data["rows"] if r["workload_key"] != _WORKLOADS[0].key]
    elif kind == "extra_workload":
        extra = copy.deepcopy(data["rows"][0])
        extra["workload"]["model"] = "unexpected"
        extra["workload_key"] = Workload.from_dict(extra["workload"]).key
        data["rows"].append(extra)
    else:
        del data["selected"][_WORKLOADS[0].key]
    with pytest.raises(ValueError):
        _analyze(data)


@pytest.mark.parametrize("failure", ["incorrect", "error"])
def test_failed_bank1_candidate_with_fast_timing_cannot_be_selected(failure: str) -> None:
    data = _artifact()
    row = _find(data, _WORKLOADS[0], 1, "old")
    if failure == "incorrect":
        row["correct"] = False
    else:
        row["error"] = "timing: launch failed"
    with pytest.raises(ValueError, match="correct flag|failed observation"):
        _analyze(data)


def test_split_k_is_rejected_outside_predeclared_applicability() -> None:
    workload = Workload(96, 64, 32, "model-a", "attention-out", "mixed-96")
    data = _artifact((workload,))
    summary = _ANALYZER.analyze(data, expected_workloads=(workload,))
    assert summary["overall"]["named_workload_count"] == 1
    split = next(r for r in data["action_set"]["new"] if r["family"] == "split_k")
    data["rows"].insert(
        1, _row(workload, 1, split["family"], split["config_key"], split["config"], 0.001)
    )
    with pytest.raises(ValueError, match="inapplicable"):
        _ANALYZER.analyze(data, expected_workloads=(workload,))


@pytest.mark.parametrize("field", ["p20_ms", "median_ms", "p80_ms"])
@pytest.mark.parametrize("value", [0, -1, math.nan, math.inf, -math.inf, True])
def test_rejects_bad_timings_even_for_failed_candidates(field: str, value: object) -> None:
    data = _artifact()
    row = data["rows"][1]
    row[field] = value
    with pytest.raises(ValueError, match=field):
        _analyze(data)
    _fail(row)
    row[field] = value
    with pytest.raises(ValueError, match="failed observation"):
        _analyze(data)


@pytest.mark.parametrize(
    "kind",
    [
        "manifest",
        "config",
        "family",
        "partial_quantiles",
        "unordered_quantiles",
        "missing_success_timing",
    ],
)
def test_rejects_inconsistent_row_or_manifest(kind: str) -> None:
    data = _artifact()
    row = _find(data, _WORKLOADS[0], 1, "old")
    if kind == "manifest":
        data["action_set"]["old"].pop()
    elif kind == "config":
        row["config"]["block_m"] *= 2
    elif kind == "family":
        row["family"] = "tile"
    elif kind == "partial_quantiles":
        row["p80_ms"] = None
    elif kind == "unordered_quantiles":
        row["p20_ms"] = 5.0
    else:
        row.update(p20_ms=None, median_ms=None, p80_ms=None)
    with pytest.raises(ValueError):
        _analyze(data)


def test_default_roster_requires_96_named_and_retains_84_shapes() -> None:
    with pytest.raises(ValueError, match="workload"):
        _ANALYZER.analyze(_artifact())
    summary = _ANALYZER.analyze(_artifact(DEFAULT_WORKLOADS))
    assert summary["overall"]["named_workload_count"] == 96
    assert summary["overall"]["unique_shape_count"] == 84
    assert len(summary["workloads"]) == len(summary["figure_labels"]) == 96


def test_figure_is_deterministic_valid_svg_with_failure_and_label_mapping() -> None:
    data = _artifact()
    _fail(_find(data, _WORKLOADS[0], 2, "new"))
    summary = _analyze(data)
    svg = _ANALYZER.render_svg(summary, result_href="summary.json")
    assert svg == _ANALYZER.render_svg(summary, result_href="summary.json")
    root = ElementTree.fromstring(svg)
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert 'href="summary.json"' in svg
    assert "M = 7" in svg and "1×" in svg
    assert "new: unscored" in svg
    assert 'id="w001"' in svg and 'id="w002"' in svg
    for w in summary["workloads"]:
        assert w["model"] in svg and w["workload_key"] in svg
        assert summary["figure_labels"][w["label"]] == w["workload_key"]


def test_import_and_analysis_never_import_gpu_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    original = builtins.__import__

    def guarded(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in {"torch", "triton", "modal"}:
            raise AssertionError(f"GPU dependency imported: {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    module = _load_analyzer("_test_action_expansion_cpu_only")
    summary = module.analyze(_artifact(), expected_workloads=_WORKLOADS)
    assert summary["overall"]["comparable_count"] == 2
    assert "<svg" in module.render_svg(summary)


def test_cli_reproduces_summary_and_figure_without_machine_local_paths(tmp_path: Path) -> None:
    source = tmp_path / "raw.json"
    output = tmp_path / "output/summary.json"
    figure = tmp_path / "figure/chart.svg"
    source.write_text(json.dumps(_artifact(DEFAULT_WORKLOADS)), encoding="utf-8")
    args = ["--input", str(source), "--output", str(output), "--figure", str(figure)]
    assert _ANALYZER.main(args) == 0
    saved_json, saved_svg = output.read_bytes(), figure.read_bytes()
    assert _ANALYZER.main(args) == 0
    assert output.read_bytes() == saved_json and figure.read_bytes() == saved_svg
    summary = json.loads(saved_json)
    assert summary["overall"]["named_workload_count"] == 96
    assert len(summary["input_sha256"]) == 64
    assert str(tmp_path) not in saved_json.decode() and str(tmp_path) not in saved_svg.decode()
    assert "../output/summary.json" in saved_svg.decode()


def test_win_audit_separates_selection_from_scoring_and_counts_touching_spreads() -> None:
    data = _artifact()
    first, second = _WORKLOADS
    # A bank-1 winner loses on bank 2; a bank-1 tie becomes a narrow win.
    _set_timing(_find(data, first, 2, "new"), 2.1)
    _set_timing(_find(data, second, 1, "torch"), 2.0)
    _find(data, second, 2, "new")["p80_ms"] = 1.8
    audit = _ANALYZER._win_audit(_analyze(data), data["rows"], "new")
    assert audit["bank1_to_bank2"]["win"] == {"win": 0, "not_win": 1}
    assert audit["bank1_to_bank2"]["not_win"] == {"win": 1, "not_win": 0}
    assert audit["separated_win_count"] == 0
    (win,) = audit["wins"]
    assert win["workload_key"] == second.key
    assert win["bank1_ratio_to_torch"] == 1.0
    assert win["bank2_ratio_to_torch"] == 0.75
    assert win["median_margin_us"] == 500
    assert win["spread_gap_us"] == 0


def test_win_audit_keeps_bank1_torch_failure_and_excludes_noncomparable_alias() -> None:
    data = _artifact()
    _fail(_find(data, _WORKLOADS[0], 1, "torch"))
    _fail(_find(data, _WORKLOADS[1], 2, "new"))
    audit = _ANALYZER._win_audit(_analyze(data), data["rows"], "union")
    assert audit["comparable_count"] == audit["noncomparable_count"] == 1
    assert audit["named_workload_count"] == 2 and audit["unique_shape_count"] == 1
    assert audit["old_new_comparison"]["old_faster_count"] == 1
    assert audit["bank1_to_bank2"]["unscored"] == {"win": 1, "not_win": 0}
    (win,) = audit["wins"]
    assert win["bank1_ratio_to_torch"] is None
    assert win["selected"]["family"] == "old"
    assert win["spread_gap_us"] == pytest.approx(700)
    assert audit["separated_win_count"] == 1


def test_win_audit_cli_all_wins_not_just_top_ten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = _artifact(DEFAULT_WORKLOADS)
    # The union must stick with the selected old arm despite a faster new arm on bank 2.
    _set_timing(_find(data, DEFAULT_WORKLOADS[0], 2, "new"), 0.5)
    _set_timing(_find(data, DEFAULT_WORKLOADS[0], 2, "old"), 1.9)
    source = tmp_path / "raw.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    output, figure = tmp_path / "summary.json", tmp_path / "chart.svg"
    args = [
        "--input",
        str(source),
        "--win-audit",
        "union",
        "--output",
        str(output),
        "--figure",
        str(figure),
    ]
    assert _ANALYZER.main(args) == 0
    audit = json.loads(capsys.readouterr().out)
    assert len(audit["wins"]) == audit["comparable_win_count"] == 96
    assert audit["wins"][0]["median_margin_us"] == pytest.approx(100)
    assert audit["wins"][0]["spread_gap_us"] < 0
    assert audit["separated_win_count"] == 95
    assert not output.exists() and not figure.exists()


def test_report_rejects_hard_link_aliases_before_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, output, figure = tmp_path / "raw.json", tmp_path / "out.json", tmp_path / "chart.svg"
    original = (_REPO / "results/action-expansion-raw.json").read_bytes()
    source.write_bytes(original)
    args = ["--input", str(source), "--output", str(output), "--figure", str(figure)]
    for alias in (output, figure):
        alias.hardlink_to(source)
        with pytest.raises(ValueError, match="distinct"):
            _ANALYZER.main(args)
        assert not capsys.readouterr().out
        assert source.read_bytes() == alias.read_bytes() == original
        alias.unlink()
        assert not output.exists() and not figure.exists()

    output.write_bytes(b"previous report")
    figure.hardlink_to(output)
    with pytest.raises(ValueError, match="distinct"):
        _ANALYZER.main(args)
    assert output.read_bytes() == figure.read_bytes() == b"previous report"
    assert not capsys.readouterr().out
    assert _ANALYZER.main([*args, "--win-audit", "new"]) == 0
    assert json.loads(capsys.readouterr().out)["comparable_count"] == 96
    assert output.read_bytes() == figure.read_bytes() == b"previous report"


def test_cli_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    source = tmp_path / "raw.json"
    source.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON"):
        _ANALYZER.main(
            [
                "--input",
                str(source),
                "--output",
                str(tmp_path / "out.json"),
                "--figure",
                str(tmp_path / "out.svg"),
            ]
        )


@pytest.mark.parametrize(
    "error", ["timing: launch failed", "timing: ValueError: non-positive or non-finite timing"]
)
def test_timing_error_after_correctness_is_unscored_not_malformed(error: str) -> None:
    data = _artifact()
    row = _find(data, _WORKLOADS[0], 2, "old")
    row.update(
        correct=True,
        error=error,
        p20_ms=None,
        median_ms=None,
        p80_ms=None,
        timing_seconds=None,
    )
    summary = _analyze(data)
    assert summary["workloads"][0]["old_to_torch"] is None
    assert summary["workloads"][0]["bank2"]["old"]["error"] == error
    assert summary["failure_row_count"] == 1


def test_collector_metadata_is_preserved_and_pilot_cannot_enter_full_analysis() -> None:
    data = _artifact()
    data["pilot"] = True
    summary = _analyze(data)
    for field in ("pilot", "source_commit", "precision"):
        assert summary[field] == data[field]
    with pytest.raises(ValueError, match="pilot"):
        _ANALYZER.analyze(data)
    data["pilot"] = False
    with pytest.raises(ValueError, match="workload"):
        _ANALYZER.analyze(data)


def test_run_identity_is_preserved_and_validated() -> None:
    data = _artifact()
    run = data["run"]
    summary = _analyze(data)
    assert summary["run"] == run
    assert _ANALYZER._win_audit(summary, data["rows"], "new")["run"] == run
    for broken, message in (
        ({**run, "run_id": "../escape"}, "run ID"),
        ({**run, "runner": "slurm"}, "runner"),
        ({**run, "gpu": ""}, "run.gpu"),
        ({**run, "gpu": "A100-80GB"}, "run.gpu"),
        ({**run, "hardware_validation": "unlisted GPU label"}, "run.hardware_validation"),
        ({k: v for k, v in run.items() if k != "runner"}, "run"),
    ):
        data["run"] = broken
        with pytest.raises(ValueError, match=message):
            _analyze(data)


def test_cloud_estimate_is_preserved_without_changing_selection() -> None:
    data = _artifact()
    baseline = _analyze(data)
    data["cloud"] = {
        "gpu": "H100",
        "cpu_cores": 1,
        "host_memory_gib": 4,
        "wall_minutes": 7.5,
        "cost_upper_usd": 0.5,
        "gpu_rate_usd_per_hour": 3.9492,
        "note": "Conservative wall-time estimate, not a provider invoice",
        "extra_metadata": {"billing_status": "estimated"},
    }
    summary = _analyze(data)
    assert summary["cloud"] == data["cloud"]
    assert {k: v for k, v in summary.items() if k != "cloud"} == baseline


@pytest.mark.parametrize(
    "field,value",
    [
        ("cpu_cores", 0),
        ("host_memory_gib", 0),
        ("wall_minutes", -1),
        ("cost_upper_usd", math.inf),
        ("gpu_rate_usd_per_hour", math.nan),
    ],
)
def test_cloud_known_scalars_are_validated(field: str, value: object) -> None:
    data = _artifact()
    data["cloud"] = {field: value}
    with pytest.raises(ValueError, match="cloud"):
        _analyze(data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("selection_bank", True),
        ("scoring_bank", 1),
        ("selection", "minimum bank-2 median"),
        ("warmup_ms", 0),
        ("rep_ms", 0),
        ("quantiles", [0.1, 0.5, 0.9]),
        ("atol", 10),
        ("rtol", 10),
        ("reference", "FP16 accumulation"),
        ("timed_calls", "split-K reduction excluded"),
        ("tensor_seed", "constant"),
        ("workload_order_seed", "constant"),
        ("config_order_seed", "constant"),
        ("exclude_workspace", True),
    ],
)
def test_rejects_contradictory_protocol_fields(field: str, value: object) -> None:
    data = _artifact()
    data["protocol"][field] = value
    with pytest.raises(ValueError, match=field):
        _analyze(data)


def test_missing_protocol_is_not_inferred_from_bank_labels() -> None:
    data = _artifact()
    del data["protocol"]["rep_ms"]
    with pytest.raises(ValueError, match="rep_ms"):
        _analyze(data)
    data["protocol"] = {"selection_bank": 1, "scoring_bank": 2}
    with pytest.raises(ValueError, match="incompatible legacy protocol"):
        _analyze(data)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("precision", "allow_tf32", 0),
        ("precision", "allow_fp16_reduced_precision_reduction", False),
        ("software", "torch", "2.7.0"),
        ("hardware", "triton_version", "3.3.0"),
        ("software", "collector_sha256", "not a digest"),
    ],
)
def test_recorded_environment_must_match_protocol(section: str, field: str, value: object) -> None:
    data = _artifact()
    data[section][field] = value
    with pytest.raises(ValueError, match="precision|software"):
        _analyze(data)


@pytest.mark.parametrize(
    "bank,arm,field,value",
    [
        (1, "old", "max_abs_error", None),
        (1, "torch", "max_abs_error", True),
        (2, "torch", "max_abs_error", -1),
        (2, "new", "max_abs_error", math.inf),
        (2, "new", "max_abs_error", 1.0),
        (2, "old", "compile_seconds", None),
        (2, "new", "timing_seconds", None),
        (1, "new", "timing_seconds", 0),
        (2, "torch", "timing_seconds", 0.0001),
    ],
)
def test_passed_observations_require_plausible_diagnostics(
    bank: int, arm: str, field: str, value: object
) -> None:
    data = _artifact()
    _find(data, _WORKLOADS[0], bank, arm)[field] = value
    with pytest.raises(ValueError, match=field):
        _analyze(data)


@pytest.mark.parametrize("maximum", [None, 0.0, 0.01])
def test_outside_tolerance_requires_an_error_above_atol(maximum: float | None) -> None:
    data = _artifact()
    row = _find(data, _WORKLOADS[0], 2, "new")
    _fail(row, "correctness: ValueError: outside unchanged atol=rtol=1e-2 tolerance")
    row.update(compile_seconds=0.01, max_abs_error=maximum)
    with pytest.raises(ValueError, match="max_abs_error"):
        _analyze(data)


@pytest.mark.parametrize(
    "error",
    [
        "correctness: ValueError: outside unchanged atol=rtol=1e-2 tolerance",
        "correctness: RuntimeError: comparison failed",
    ],
)
def test_finite_output_bounds_even_a_failed_comparison(error: str) -> None:
    data = _artifact()
    workload = _WORKLOADS[0]
    row = _find(data, workload, 2, "new")
    _fail(row, error)
    row.update(compile_seconds=0.01, max_abs_error=65_504 + workload.k)
    assert _analyze(data)["overall"]["noncomparable_count"] == 1
    row["max_abs_error"] = 1_000_000
    with pytest.raises(ValueError, match="max_abs_error"):
        _analyze(data)


def test_nonfinite_output_precedes_the_error_reduction() -> None:
    data = _artifact()
    row = _find(data, _WORKLOADS[0], 2, "new")
    _fail(row, "correctness: ValueError: non-finite output")
    row["compile_seconds"] = 0.01
    assert _analyze(data)["overall"]["noncomparable_count"] == 1
    row["max_abs_error"] = 0.0
    with pytest.raises(ValueError, match="max_abs_error"):
        _analyze(data)


def test_runtime_failure_text_is_preserved_but_cannot_be_blank() -> None:
    data = _artifact()
    row = _find(data, _WORKLOADS[0], 2, "new")
    message = "compile: RuntimeError: compiler failed\n  detail  \n"
    _fail(row, message)
    assert _analyze(data)["failures"][0]["error"] == message
    row["error"] = "compile:  \n"
    with pytest.raises(ValueError, match="error"):
        _analyze(data)


def test_correctness_failure_keeps_its_error_but_cannot_have_timings() -> None:
    data = _artifact()
    row = _find(data, _WORKLOADS[0], 2, "new")
    _fail(row, "correctness: ValueError: outside unchanged atol=rtol=1e-2 tolerance")
    row.update(compile_seconds=0.01, max_abs_error=1.0)
    summary = _analyze(data)
    assert summary["failures"][0]["max_abs_error"] == 1.0
    assert summary["overall"]["noncomparable_count"] == 1
    _set_timing(row, 0.001)
    with pytest.raises(ValueError, match="failed observation"):
        _analyze(data)


def test_persistent_config_flags_are_not_integer_switches() -> None:
    data = _artifact()
    row = next(r for r in data["rows"] if r["family"] == "persistent")
    row["config"]["warp_specialize"] = 0
    with pytest.raises(ValueError, match="warp_specialize"):
        _analyze(data)


def test_audit_identifies_legacy_collector_and_rejects_tampered_winner(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _REPO / "results/action-expansion-raw.json"
    saved = json.loads((_REPO / "results/action-expansion-summary.json").read_bytes())
    assert _ANALYZER.main(["--input", str(source), "--win-audit", "new"]) == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["input_sha256"] == saved["input_sha256"]
    assert audit["protocol"] == saved["protocol"]
    assert audit["plan_commit"] == saved["plan_commit"]
    assert audit["source_commit"] == saved["source_commit"]
    assert audit["collector"] == "legacy (no run ID)" and audit["run"] is None
    assert audit["separated_win_count"] == 2
    assert sum(w["median_margin_us"] < 1 for w in audit["wins"]) == 7

    data = json.loads(source.read_bytes())
    best = saved["largest_wins"]["new"][0]
    winner = next(
        row
        for row in data["rows"]
        if row["bank"] == 2
        and row["workload_key"] == best["workload_key"]
        and row["config_key"] == best["selected"]["config_key"]
    )
    original = winner["max_abs_error"]
    winner["max_abs_error"] = None
    modified = tmp_path / "modified.json"
    args = ["--input", str(modified), "--win-audit", "new"]
    modified.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="max_abs_error"):
        _ANALYZER.main(args)
    winner["max_abs_error"] = original
    data["protocol"].update(
        selection="bank-2 oracle", atol=10, rep_ms=0, timed_calls="partials only"
    )
    modified.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol"):
        _ANALYZER.main(args)
    assert not capsys.readouterr().out


def test_gpu_name_must_match_the_reported_device() -> None:
    data = _artifact()
    data["hardware"]["device_name"] = "NVIDIA H200"
    with pytest.raises(ValueError, match="hardware name mismatch"):
        _analyze(data)


@pytest.mark.parametrize(
    "indices,intervals,reason",
    [
        ((4320, 4323, 4326), ("compile_seconds", "timing_seconds"), "session .*duration_seconds"),
        ((4392, 4527, 4596), (), "twice median_ms"),
        ((4323, 4347, 4518), (), "joint timing quantiles"),
        ((4392, 4527, 4596), (), "joint timing quantiles"),
    ],
)
def test_both_reports_reject_rescaled_scoring_times_before_reporting_a_win(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    indices: tuple[int, ...],
    intervals: tuple[str, ...],
    reason: str,
) -> None:
    data = json.loads((_REPO / "results/action-expansion-raw.json").read_bytes())
    # Either triple alone would reverse the held-out geometric mean.
    for index in indices:
        row = data["rows"][index]
        assert row["bank"] == 2 and row["config_key"] == "torch"
        if reason == "joint timing quantiles" and indices[0] == 4392:
            row.update(p20_ms=20.0, median_ms=40.0, p80_ms=100.0)
        else:
            for field in ("p20_ms", "median_ms", "p80_ms", *intervals):
                row[field] *= 1000
    source = tmp_path / "wrong-units.json"
    output, figure = tmp_path / "summary.json", tmp_path / "chart.svg"
    source.write_text(json.dumps(data), encoding="utf-8")
    args = ["--input", str(source), "--output", str(output), "--figure", str(figure)]
    for mode in ([], ["--win-audit", "new"]):
        with pytest.raises(ValueError, match=reason):
            _ANALYZER.main([*args, *mode])
        assert not capsys.readouterr().out
        assert not output.exists() and not figure.exists()


def test_distinct_quantiles_require_two_samples_but_equal_quantiles_may_be_one() -> None:
    data = _artifact()
    row = _find(data, _WORKLOADS[0], 2, "torch")
    median = row["median_ms"]
    row["timing_seconds"] = math.nextafter(2 * median / 1000, 0.0)
    assert _analyze(data)["overall"]["torch_scored_count"] == 2
    row["timing_seconds"] -= 1e-9
    with pytest.raises(ValueError, match="twice median_ms"):
        _analyze(data)
    row.update(p20_ms=median, p80_ms=median, timing_seconds=median / 1000)
    assert _analyze(data)["overall"]["torch_scored_count"] == 2
    row["timing_seconds"] -= 1e-9
    with pytest.raises(ValueError, match="p80_ms"):
        _analyze(data)


@pytest.mark.parametrize(
    "low,median,high,wall",
    [(2, 2, 2, 0.002), (1.4, 2, 2.6, 0.004), (1.4, 2, 3.2, 0.007)],
)
def test_short_valid_timing_samples_can_still_be_reported(
    low: float, median: float, high: float, wall: float
) -> None:
    data = _artifact()
    row = _find(data, _WORKLOADS[0], 2, "torch")
    row.update(p20_ms=low, median_ms=median, p80_ms=high, timing_seconds=wall)
    assert _analyze(data)["overall"]["torch_scored_count"] == 2


def test_session_budget_allows_only_rounding_slack() -> None:
    data = _artifact()
    (session,) = data["sessions"]
    elapsed = math.fsum(row["timing_seconds"] for row in data["rows"])
    rounded = math.nextafter(elapsed, 0.0)
    data["duration_seconds"] = session["duration_seconds"] = rounded
    assert _analyze(data)["overall"]["comparable_count"] == len(_WORKLOADS)
    data["duration_seconds"] = session["duration_seconds"] = rounded - 1e-9
    with pytest.raises(ValueError, match="session .*duration_seconds"):
        _analyze(data)


def test_collection_sessions_are_preserved_without_changing_selection() -> None:
    data = _artifact()
    baseline = _analyze(data)
    (session,) = data["sessions"]
    data["sessions"] = [
        {
            **session,
            "id": f"session-{bank}",
            "units": [unit for unit in session["units"] if unit[0] == bank],
            "duration_seconds": sum(r["bank"] == bank for r in data["rows"]) * 0.15,
        }
        for bank in BANKS
    ]
    summary = _analyze(data)
    assert summary == {**baseline, "sessions": data["sessions"]}

    # Spare time from selection cannot pay for an overrun during scoring.
    failed = _find(data, _WORKLOADS[0], 2, "new")
    _fail(failed, "correctness: ValueError: non-finite output")
    failed["compile_seconds"] = 0.5
    with pytest.raises(ValueError, match="session-2.*duration_seconds"):
        _analyze(data)


def test_checkpoint_transition_at_the_bank_boundary(tmp_path: Path) -> None:
    reference = _artifact()
    checkpoint = tmp_path / "checkpoint.json"

    def measure(
        bank: int, index: int, workload: Workload, finalists: frozenset[str] | None
    ) -> list[dict[str, Any]]:
        rows = [
            r for r in reference["rows"] if r["bank"] == bank and r["workload_key"] == workload.key
        ]
        assert [r["config_key"] for r in rows] == timing_order(bank, index, workload, finalists)
        return rows

    def save(result: dict[str, Any], completed: set[tuple[int, str]]) -> None:
        save_checkpoint(checkpoint, result, completed)
        if len(completed) == len(_WORKLOADS):
            raise InterruptedError("between banks")

    def collect(spec: RunSpec, session_id: str) -> dict[str, Any]:
        result, completed = start_or_resume(checkpoint, _fresh(spec), _WORKLOADS)
        session = begin_session(result, spec, result["hardware"], session_id)
        return run_collection(
            result,
            completed,
            _WORKLOADS,
            measure,
            save,
            session=session,
            started=0.0,
            clock=iter((6.0, 12.0)).__next__,
        )

    with pytest.raises(InterruptedError, match="between banks"):
        collect(_SPEC, "first")
    with pytest.raises(ProtocolError, match="source_commit"):
        collect(replace(_SPEC, source_commit="e" * 40), "changed")
    resumed = collect(_SPEC, "second")
    assert resumed["rows"] == reference["rows"]
    assert _analyze(resumed)["overall"] == _analyze(reference)["overall"]
    assert [s["id"] for s in resumed["sessions"]] == ["first", "second"]


@pytest.mark.parametrize(
    "problem", ["missing", "duplicate", "order", "hardware", "source_commit", "runner", "duration"]
)
def test_session_must_identify_the_same_measurements(problem: str) -> None:
    data = _artifact()
    (session,) = data["sessions"]
    units = session["units"]
    if problem == "missing":
        units.pop()
    elif problem == "duplicate":
        units.append(units[0])
    elif problem == "order":
        units[0], units[1] = units[1], units[0]
    elif problem == "hardware":
        session["hardware"] = {**data["hardware"], "gpu": "A100-80GB"}
    elif problem == "runner":
        session["runner"] = "modal"
    elif problem == "duration":
        session["duration_seconds"] *= 2
    else:
        session["source_commit"] = "c" * 40
    with pytest.raises(ValueError, match="session"):
        _analyze(data)


def test_collection_sessions_must_be_objects_in_a_list() -> None:
    data = _artifact()
    data["sessions"] = ["session-a"]
    with pytest.raises(ValueError, match="session"):
        _analyze(data)


def test_committed_full_results_are_reproducible(tmp_path: Path) -> None:
    output = tmp_path / "action-expansion-summary.json"
    figure = tmp_path / "action-expansion.svg"
    assert (
        _ANALYZER.main(
            [
                "--input",
                str(_REPO / "results/action-expansion-raw.json"),
                "--output",
                str(output),
                "--figure",
                str(figure),
            ]
        )
        == 0
    )
    assert output.read_bytes() == (_REPO / "results/action-expansion-summary.json").read_bytes()
    assert figure.read_bytes() == (_REPO / "results/action-expansion.svg").read_bytes()
