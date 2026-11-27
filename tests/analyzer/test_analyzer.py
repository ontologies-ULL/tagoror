import json

from tagoror.analyzer.analyzer import Analyzer


def test_generates_report_data_and_charts_from_telemetry_logs(tmp_path):
    logs_dir = tmp_path / "logs" / "detailed"
    logs_dir.mkdir(parents=True)
    span = {
        "name": "local_studio.query",
        "attributes": {
            "llm.model": "local_studio/test-model",
            "llm.temperature": 0.3,
            "llm.duration_ms": 120,
            "llm.tokens_consumed": 8,
            "llm.tokens_in": 5,
            "llm.tokens_out": 3,
            "llm.cost_usd": 0.000011,
            "llm.cost_per_m_in_usd": 0.000005,
            "llm.cost_per_m_out_usd": 0.000006,
            "llm.response.raw": json.dumps(
                {
                    "status": "SUCCESS",
                    "reasoning": "Validated.",
                    "findings": [],
                }
            ),
        },
        "events": [
            {
                "name": "lm_studio.model_load_state",
                "attributes": {"phase": "before", "loaded": True},
            }
        ],
    }
    (logs_dir / "telemetry.json").write_text(
        json.dumps(span),
        encoding="utf-8",
    )
    results_file = tmp_path / "logs" / "Reports" / "analysis_results.json"
    analyzer = Analyzer(logs_path=logs_dir, target_file=results_file)

    report_path = analyzer.generate_report()

    assert report_path == results_file.with_suffix(".txt")
    assert report_path.is_file()
    report_data = json.loads(results_file.read_text(encoding="utf-8"))
    assert report_data["summary"]["local_studio/test-model"]["calls"] == 1
    assert report_data["summary"]["local_studio/test-model"][
        "median_duration_ms"
    ] == 120
    assert report_data["summary"]["local_studio/test-model"][
        "stddev_duration_ms"
    ] == 0
    assert report_data["summary"]["local_studio/test-model"][
        "median_duration_ms_warm"
    ] == 120
    assert report_data["summary"]["local_studio/test-model"][
        "avg_cost_input_usd"
    ] == 0.000005
    assert report_data["records"][0]["tokens_input"] == 5
    assert report_data["records"][0]["cost_usd"] == 0.000011
    assert (results_file.parent / "duration.png").is_file()
    assert (results_file.parent / "tokens.png").is_file()
    assert (results_file.parent / "cost.png").is_file()


def _write_comparison_log(
    log_file,
    expected_status=None,
    task_ids=("sample_task",),
    single_temperature=False,
):
    branches = (
        [
            ("model-a", 0.0, "failure", ["Finding A"], 100),
            ("model-b", 0.0, "failure", ["Finding A"], 200),
        ]
        if single_temperature
        else [
            ("model-a", 0.0, "failure", ["Finding A"], 100),
            ("model-a", 0.5, "failure", ["Finding A"], 200),
            ("model-b", 0.0, "failure", ["Finding A"], 300),
            ("model-b", 0.5, "success", ["Finding B"], 400),
        ]
    )
    spans = []
    for task_id in task_ids:
        for model, temperature, status, findings, duration in branches:
            attributes = {
                "llm.model": model,
                "llm.temperature": temperature,
                "llm.duration_ms": duration,
                "llm.tokens_consumed": duration // 10,
                "llm.task_id": task_id,
                "llm.evaluation_id": f"{task_id}:case-1",
                "llm.response.raw": json.dumps(
                    {"status": status, "reasoning": "", "findings": findings}
                ),
            }
            if expected_status is not None:
                attributes["llm.expected_status"] = expected_status
            spans.append({"attributes": attributes})
    log_file.write_text(
        "".join(json.dumps(span) for span in spans),
        encoding="utf-8",
    )


def test_reports_unlabelled_branch_agreement_and_findings_overlap(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    _write_comparison_log(logs_dir / "telemetry.json")
    results_file = tmp_path / "report" / "analysis_results.json"

    Analyzer(logs_dir, results_file).generate_report()

    report_data = json.loads(results_file.read_text(encoding="utf-8"))
    assert report_data["summary"]["model-a"]["stddev_duration_ms"] == 50
    assert report_data["summary"]["model-a"]["median_duration_ms"] == 150
    assert report_data["by_model_temperature"]["model-a"]["0.0"][
        "expected_accuracy"
    ] is None
    assert report_data["by_model_temperature"]["model-a"]["0.0"][
        "branch_agreement"
    ]["rate"] == 0.666667
    assert report_data["by_model_temperature"]["model-b"]["0.5"][
        "branch_agreement"
    ]["rate"] == 0
    assert report_data["comparisons"]["findings"]["mean_jaccard"] == 0.5
    assert report_data["comparisons"]["cases"][0]["findings"][
        "common_findings"
    ] == []
    assert (results_file.parent / "temperature_agreement.png").is_file()
    assert not (results_file.parent / "temperature_accuracy.png").exists()


def test_reports_accuracy_only_when_expected_status_is_recorded(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    _write_comparison_log(logs_dir / "telemetry.json", expected_status="failure")
    results_file = tmp_path / "report" / "analysis_results.json"

    analyzer = Analyzer(logs_dir, results_file)
    analyzer.generate_report()

    report_data = json.loads(results_file.read_text(encoding="utf-8"))
    assert report_data["by_model_temperature"]["model-a"]["0.0"][
        "expected_accuracy"
    ]["rate"] == 1
    assert report_data["by_model_temperature"]["model-b"]["0.5"][
        "expected_accuracy"
    ]["rate"] == 0
    assert report_data["by_model_temperature"]["model-b"]["0.5"][
        "expected_error_rate"
    ]["rate"] == 1
    assert report_data["by_model_temperature"]["model-a"]["0.0"][
        "branch_agreement"
    ]["rate"] == 0.666667
    assert analyzer.statistics.heatmap_by_task_temperature("agreement")[
        "sample_task"
    ] == {
        "model-a": {"0.0": (2, 3), "0.5": (2, 3)},
        "model-b": {"0.0": (2, 3), "0.5": (0, 3)},
    }
    assert (results_file.parent / "temperature_accuracy.png").is_file()
    assert (results_file.parent / "temperature_error.png").is_file()


def test_agreement_is_independent_from_expected_accuracy(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    _write_comparison_log(
        logs_dir / "telemetry.json",
        expected_status="success",
    )
    results_file = tmp_path / "report" / "analysis_results.json"

    Analyzer(logs_dir, results_file).generate_report()

    report_data = json.loads(results_file.read_text(encoding="utf-8"))
    assert report_data["summary"]["model-a"]["expected_accuracy"]["rate"] == 0
    assert report_data["summary"]["model-a"]["branch_agreement"]["rate"] == 0.666667


def test_generates_a_temperature_heatmap_for_each_hallucination(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    task_ids = (
        "structural_evaluation",
        "semantic_evaluation",
        "contextual_evaluation",
        "factuality_evaluation",
    )
    _write_comparison_log(
        logs_dir / "telemetry.json",
        expected_status="failure",
        task_ids=task_ids,
    )
    results_file = tmp_path / "report" / "analysis_results.json"

    Analyzer(logs_dir, results_file).generate_report()

    for task_id in task_ids:
        assert (
            results_file.parent / f"{task_id}_accuracy_by_temperature.png"
        ).is_file()
        assert (
            results_file.parent / f"{task_id}_agreement_by_temperature.png"
        ).is_file()
        assert (
            results_file.parent / f"{task_id}_error_by_temperature.png"
        ).is_file()


def test_combines_all_hallucinations_when_only_one_temperature_exists(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    task_ids = (
        "structural_evaluation",
        "semantic_evaluation",
        "contextual_evaluation",
        "factuality_evaluation",
    )
    _write_comparison_log(
        logs_dir / "telemetry.json",
        expected_status="failure",
        task_ids=task_ids,
        single_temperature=True,
    )
    results_file = tmp_path / "report" / "analysis_results.json"

    Analyzer(logs_dir, results_file).generate_report()

    assert (results_file.parent / "hallucinations_accuracy.png").is_file()
    assert (results_file.parent / "hallucinations_error.png").is_file()
    assert not list(results_file.parent.glob("*_by_temperature.png"))


def test_combines_unlabelled_hallucinations_as_agreement_without_temperature(
    tmp_path,
):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    _write_comparison_log(
        logs_dir / "telemetry.json",
        task_ids=("structural_evaluation", "semantic_evaluation"),
        single_temperature=True,
    )
    results_file = tmp_path / "report" / "analysis_results.json"

    Analyzer(logs_dir, results_file).generate_report()

    assert (results_file.parent / "hallucinations_agreement.png").is_file()
    assert (results_file.parent / "hallucinations_error.png").is_file()
