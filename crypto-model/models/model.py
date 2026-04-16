from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from fetcher.get_tokens import GetTokens
from models.core.hmm import HMMConfig, ManagedHMM, ManagedHMMSettings


@dataclass
class ModelSettings(ManagedHMMSettings):
    pass


class Model:
    CONFIG_FILENAME = "model_config.json"

    def __init__(
        self,
        settings: ModelSettings,
        fetcher: GetTokens | None = None,
    ) -> None:
        self.settings = settings
        self.engine = ManagedHMM(settings=settings, fetcher=fetcher)

    @property
    def model(self):
        return self.engine.model

    def train(
        self,
        now: datetime | str | None = None,
        save: bool = False,
        model_path: str | Path | None = None,
    ) -> dict[str, Any]:
        resolved_model_path = self._resolve_model_file(model_path)
        result = self.engine.retrained(
            now=now,
            save=save,
            model_path=resolved_model_path,
        )
        if save:
            self._save_configuration(resolved_model_path.parent, resolved_model_path)
        return result

    def retrained(
        self,
        now: datetime | str | None = None,
        save: bool = False,
        model_path: str | Path | None = None,
    ) -> dict[str, Any]:
        return self.train(now=now, save=save, model_path=model_path)

    def predict(
        self,
        now: datetime | str | None = None,
        retrained: bool = False,
        save: bool = False,
        model_path: str | Path | None = None,
    ) -> dict[str, Any]:
        return self.engine.run(
            now=now,
            retrained=retrained,
            save=save,
            model_path=model_path,
        )

    def run(
        self,
        now: datetime | str | None = None,
        retrained: bool = False,
        save: bool = False,
        model_path: str | Path | None = None,
    ) -> dict[str, Any]:
        return self.predict(
            now=now,
            retrained=retrained,
            save=save,
            model_path=model_path,
        )

    @classmethod
    def load(
        cls,
        identifier: str | Path,
        fetcher: GetTokens | None = None,
    ) -> "Model":
        model_dir = cls._resolve_model_dir(identifier)
        config_path = model_dir / cls.CONFIG_FILENAME
        if not config_path.exists():
            raise FileNotFoundError(f"Model config not found: {config_path}")

        payload = json.loads(config_path.read_text(encoding="utf-8"))
        settings = cls._settings_from_payload(payload, model_dir)
        instance = cls(settings=settings, fetcher=fetcher)
        instance.engine.load(instance._resolve_model_file())
        return instance

    def load_local(self, model_path: str | Path | None = None) -> Path:
        return self.engine.load(model_path=self._resolve_model_file(model_path))

    def get_state(self) -> dict[str, Any]:
        return self.engine.get_state()

    def _resolve_model_file(self, model_path: str | Path | None = None) -> Path:
        if model_path is not None:
            candidate = Path(model_path)
        elif self.settings.model_path:
            candidate = Path(self.settings.model_path)
        else:
            candidate = self._default_model_dir() / "model.pkl"

        if candidate.suffix:
            return candidate
        return candidate / "model.pkl"

    def _default_model_dir(self) -> Path:
        model_id = self.settings.model_name or self.settings.token.lower()
        return Path("data") / model_id

    def _save_configuration(self, model_dir: Path, model_file: Path) -> Path:
        model_dir.mkdir(parents=True, exist_ok=True)
        payload = self._settings_to_payload(model_dir, model_file)
        config_path = model_dir / self.CONFIG_FILENAME
        config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return config_path

    def _settings_to_payload(self, model_dir: Path, model_file: Path) -> dict[str, Any]:
        settings_payload = asdict(self.settings)
        settings_payload["model_path"] = model_file.relative_to(model_dir).as_posix()

        predict_at = settings_payload.get("predict_at")
        if isinstance(predict_at, datetime):
            settings_payload["predict_at"] = predict_at.isoformat()

        return {"settings": settings_payload}

    @staticmethod
    def _settings_from_payload(payload: dict[str, Any], model_dir: Path) -> ModelSettings:
        settings_payload = dict(payload.get("settings", {}))
        hmm_config_payload = settings_payload.get("hmm_config", {})
        if not isinstance(hmm_config_payload, dict):
            raise ValueError("Invalid model config: hmm_config must be an object.")

        model_path_value = settings_payload.get("model_path")
        if model_path_value:
            settings_payload["model_path"] = str(model_dir / model_path_value)
        else:
            settings_payload["model_path"] = str(model_dir / "model.pkl")

        settings_payload["hmm_config"] = HMMConfig(**hmm_config_payload)
        return ModelSettings(**settings_payload)

    @classmethod
    def _resolve_model_dir(cls, identifier: str | Path) -> Path:
        candidate = Path(identifier)

        if candidate.exists():
            return candidate if candidate.is_dir() else candidate.parent

        data_candidate = Path("data") / str(identifier)
        if data_candidate.exists():
            return data_candidate if data_candidate.is_dir() else data_candidate.parent

        if candidate.suffix:
            return candidate.parent
        if len(candidate.parts) > 1 or candidate.is_absolute():
            return candidate
        return data_candidate
