import yaml
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / "prompts.yaml"

# TODO: Maybe is useless
class HallucinationReader:
    def __init__(self, config_file: Path = DEFAULT_CONFIG):
        self.filename: Path = config_file
        print(DEFAULT_CONFIG.name)
        self.hallucinations_names: list[str] | None = None

    def extract_names(self, target_evaluation: str = "owl_validations") -> list[str]:
        old_names = self.hallucinations_names
        self.hallucinations_names = None
        with open(self.filename.resolve()) as stream:
            try:
                yaml_file = yaml.safe_load(stream)
                for name in yaml_file["evaluation_suites"][target_evaluation]["tasks"]:
                    self.hallucinations_names.append(name)
            except yaml.YAMLError as err:
                self.hallucinations_names = old_names
                raise err
        return self.hallucinations_names
