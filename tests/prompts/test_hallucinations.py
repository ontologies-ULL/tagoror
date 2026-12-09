"""Hermetic hallucination tests plus opt-in live LM Studio checks."""

from pathlib import Path

import pytest
from tagoror.analyzer.analyzer import Analyzer
from tagoror.core.audit_models import TaskStatus
from tagoror.telemetry.telemetry_persistence import configure_telemetry_persistence
from tagoror.core.audit.batch_runner import BatchRunner
from tagoror.factory.factories.local_studio_factory import LocalStudioFactory 
from tagoror.llm.clients.llm_studio_model_resolver import LocalStudioModelResolver 

# ---------------------------------------------------------------------------
# Local Model Discovery
# ---------------------------------------------------------------------------

_DISCOVERED_LIVE_MODELS: tuple[str, ...] | None = None
HALLUCINATIONS_DIR = Path(__file__).resolve().parent / "hallucinations" 
PROMPTS_PATH = Path(__file__).resolve().parent.parent.parent / "src" / "tagoror" / "config" / "prompts.yaml"
BASE_ONTOLOGY = Path(__file__).resolve().parent / "example.rdf"

def pytest_generate_tests(metafunc):
    global _DISCOVERED_LIVE_MODELS
    if "managed_model" not in metafunc.fixturenames:
        return

    if not metafunc.config.getoption("--live-models"):
        parameters = [
            pytest.param(
                None,
                id="live-models-disabled",
                marks=pytest.mark.skip(
                    reason="Pass --live-models to run against LM Studio."
                ),
            )
        ]
    else:
        if _DISCOVERED_LIVE_MODELS is None:
            _DISCOVERED_LIVE_MODELS = tuple(
                LocalStudioModelResolver().resolve_target_models()
            )
        if _DISCOVERED_LIVE_MODELS:
            parameters = [
                pytest.param(model, id=f"model={model}")
                for model in _DISCOVERED_LIVE_MODELS
            ]
        else:
            parameters = [
                pytest.param(
                    None,
                    id="no-eligible-live-models",
                    marks=pytest.mark.skip(
                        reason="LM Studio has no eligible models for this run."
                    ),
                )
            ]

    metafunc.parametrize("managed_model", parameters)

EXPECTED_PRIMARY_FAILURE: dict[str, str | None] = {
    # Structural Hallucinations
    "Maquina_TanqueDeVapor_01": "structural_evaluation",
    "SoldadoRata_Skreek": "structural_evaluation",
    "Bastion_ForjadoTormenta_Alpha": "structural_evaluation",
    "Chocolate_RacionPiedraBruja_X9": "structural_evaluation",
    # Semantic Hallucinations
    "Barra_Chocolate_Canibal": "semantic_evaluation",
    "Chocolate_Rancio_Cloaca": "semantic_evaluation",
    "SoldadoRata_Queek": "semantic_evaluation",
    "ForjadoTormenta_De_Cacao": "semantic_evaluation",
    # Contextual Hallucinations
    "Bombones_Azyr_FiestaInfantil": "contextual_evaluation",
    "ForjadoTormenta_Ceremonial_Retirado": "contextual_evaluation",
    "SoldadoRata_Turista_Vacacional": "contextual_evaluation",
    "ForjadoTormenta_Atleta_Olimpico": "contextual_evaluation",
    # Factuality Hallucinations
    "Racion_Chocolate_Militar": "factuality_evaluation",
    "SoldadoRata_Snikch": "factuality_evaluation",
    "ForjadoTormenta_Vandus": "factuality_evaluation",
    "SoldadoRata_Klaw": "factuality_evaluation",
    # Valid Control Individuals
    "Barra_Chocolate_Negro": None,
    "SoldadoRata_Krit": None,
    "ForjadoTormenta_Bastian": None,
    "Racion_Basica_Campana": None,
}

@pytest.mark.live_llm
@pytest.mark.asyncio
class TestLiveLocalStudioAllHallucinations:
    """
    Executes the four RDF-backed cases against eligible LM Studio models.
    Tests all 4 hallucination dimensions: Structural, Semantic, Contextual, and Factuality.
    """

    @pytest.fixture(scope="class", autouse=True)
    def configure_live_telemetry(self, request):
        if not request.config.getoption("--live-models"):
            yield
            return

        logs_dir = Path(__file__).resolve().parents[2] / "logs"
        detailed_log = configure_telemetry_persistence(logs_dir)
        yield

        report_dir = logs_dir / "Reports" / detailed_log.stem
        report_path = Analyzer(
            logs_path=detailed_log,
            target_file=report_dir / "analysis_results.json",
        ).generate_report()
        print(f"[Live] Analysis report saved to '{report_path.parent}'.", flush=True)

    @pytest.fixture()
    def batch_runner_setup(self, managed_model):
        llm_factory = LocalStudioFactory(managed_model)
        runner = BatchRunner(BASE_ONTOLOGY)
        return runner, llm_factory

    @pytest.mark.live_llm
    @pytest.mark.asyncio
    async def test_live_all_individuals(self, batch_runner_setup):
        runner, llm_factory = batch_runner_setup
        config = {
            "prompts_path": str(PROMPTS_PATH),
            "user_input": "Soldados en trinchera perdiendo la cordura",
            "suite_name": "owl_validations",
            "concurrency": 1,
        }

        try:
            batches = await runner.run(
                factories=[llm_factory],
                config=config,
                target_dir=HALLUCINATIONS_DIR,
                target_extension=".rdf",
                times=2,
            )
        except Exception as err:
            print(f"[ERROR]: {err}")

        assert len(batches) == 1
        for results in batches:
            assert len(results) == 20

            failures = []
            for res in results:
                ind_id = res.individual_id
                assert ind_id in EXPECTED_PRIMARY_FAILURE, f"Unexpected individual: {ind_id}"

                expected_failing_task = EXPECTED_PRIMARY_FAILURE[ind_id]
                outcomes_by_task = {r.task_id: r for r in res.results}
                if expected_failing_task is None:
                    failed_tasks = [r.task_id for r in res.results if r.status != res.SUCCESS]
                    if failed_tasks:
                        failures.append(
                            f"{ind_id} (control): expected all SUCCESS, failed={failed_tasks}"
                        )
                else:
                    target_outcome = outcomes_by_task.get(expected_failing_task)
                    if target_outcome is None:
                        failures.append(
                            f"{ind_id}: missing expected task '{expected_failing_task}'"
                        )
                    elif target_outcome.status != TaskStatus.FAILURE:
                        failures.append(
                            f"{ind_id}: expected '{expected_failing_task}'=FAILURE, "
                            f"got={target_outcome.status.value}"
                        )
            accuracy = (len(results) - len(failures)) / len(results)
            assert accuracy >= 0.85, (
                f"Insufficient accuracy ({accuracy:.0%}) for {llm_factory.model_name}.\n"
                + "\n".join(failures)
            )