"""Configuration loading: YAML + environment overrides (see docs/design/02 §2)."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class ConfigError(RuntimeError):
    """Raised when the configuration is missing required fields or malformed."""


class Config:
    """Thin attribute wrapper around the parsed YAML config dict."""

    def __init__(self, data: dict[str, Any]):
        self._data = data

    # -- generic access -------------------------------------------------
    def get(self, path: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def section(self, name: str) -> dict[str, Any]:
        value = self._data.get(name)
        if not isinstance(value, dict):
            raise ConfigError(f"missing config section: {name}")
        return value

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    # -- derived paths --------------------------------------------------
    @property
    def server(self) -> dict[str, Any]:
        return self.section("server")

    @property
    def storage(self) -> dict[str, Any]:
        return self.section("storage")

    @property
    def ffmpeg(self) -> dict[str, Any]:
        return self.section("ffmpeg")

    @property
    def pipeline(self) -> dict[str, Any]:
        return self.section("pipeline")

    @property
    def loudness(self) -> dict[str, Any]:
        return self.section("loudness")

    @property
    def encode(self) -> dict[str, Any]:
        return self.section("encode")

    @property
    def split(self) -> dict[str, Any]:
        return self.section("split")

    @property
    def reprocess(self) -> dict[str, Any]:
        return self.section("reprocess")

    @property
    def moss(self) -> dict[str, Any]:
        value = self._data.get("moss")
        return value if isinstance(value, dict) else {}

    @property
    def queue(self) -> dict[str, Any]:
        return self.section("queue")

    @property
    def data_dir(self) -> Path:
        raw = os.environ.get("AIVLOG_DATA_DIR") or self.storage.get("data_dir") or "./data"
        return _resolve_path(raw)

    @property
    def _data_dir_env_override(self) -> bool:
        return bool(os.environ.get("AIVLOG_DATA_DIR"))

    def _storage_path(self, key: str, default_name: str, *, follow_data_dir: bool = True) -> Path:
        # AIVLOG_DATA_DIR relocates the runtime data root (workspaces/tmp/logs)
        # unless the YAML value was explicitly changed away from ./data/<name>.
        # Model cache is a persistent asset: it keeps ./data/models unless set.
        raw = self.storage.get(key)
        default_rel = f"./data/{default_name}"
        if not raw:
            return (self.data_dir / default_name) if follow_data_dir else (PROJECT_ROOT / default_rel).resolve()
        if follow_data_dir and self._data_dir_env_override and _is_default_rel(raw, default_rel):
            return self.data_dir / default_name
        return _resolve_path(raw)

    @property
    def workspaces_dir(self) -> Path:
        return self._storage_path("workspaces_dir", "workspaces")

    @property
    def upload_tmp_dir(self) -> Path:
        return self._storage_path("upload_tmp_dir", "tmp")

    @property
    def logs_dir(self) -> Path:
        return self._storage_path("logs_dir", "logs")

    @property
    def model_cache_dir(self) -> Path:
        return self._storage_path("model_cache_dir", "models", follow_data_dir=False)

    @property
    def fake_models(self) -> bool:
        return os.environ.get("AIVLOG_FAKE_MODELS", "").strip() in {"1", "true", "True", "yes"}

    @property
    def log_level(self) -> str:
        return os.environ.get("AIVLOG_LOG_LEVEL", "INFO").upper()

    @property
    def upload_max_bytes(self) -> int:
        return int(self.server.get("max_upload_mb", 8192)) * 1024 * 1024

    @property
    def disk_min_free_bytes(self) -> int:
        return int(self.server.get("disk_min_free_gb", 20)) * 1024 * 1024 * 1024

    # -- profiles -------------------------------------------------------
    def profile_name(self) -> str:
        name = self._data.get("model_profile") or "default"
        if name not in (self._data.get("profiles") or {}):
            raise ConfigError(f"unknown model_profile: {name}")
        return name

    def profile(self, name: str | None = None) -> dict[str, Any]:
        name = name or self.profile_name()
        profiles = self._data.get("profiles") or {}
        if name not in profiles:
            raise ConfigError(f"unknown profile: {name}")
        base = copy.deepcopy(profiles[name])
        # ensure all sub-sections exist
        for sec in ("enhance", "sr", "asr"):
            base.setdefault(sec, {})
        return base

    def public_config(self) -> dict[str, Any]:
        """Non-sensitive config subset exposed via GET /api/config."""
        name = self.profile_name()
        prof = self.profile()
        return {
            "model_profile": name,
            "profiles": sorted((self._data.get("profiles") or {}).keys()),
            "profile": {
                "enhance": {
                    "enabled": bool(prof["enhance"].get("enabled", False)),
                    "model": prof["enhance"].get("model"),
                },
                "sr": {
                    "enabled": bool(prof["sr"].get("enabled", False)),
                    "model": prof["sr"].get("model"),
                    "output_sr": prof["sr"].get("output_sr"),
                },
                "asr": {
                    "device": prof["asr"].get("device"),
                    "model": prof["asr"].get("model"),
                    "vad_model": prof["asr"].get("vad_model"),
                    "punc_model": prof["asr"].get("punc_model"),
                    "spk_model": prof["asr"].get("spk_model"),
                    "spk_mode": prof["asr"].get("spk_mode"),
                    "input_source": prof["asr"].get("input_source"),
                    "low_confidence_threshold": prof["asr"].get("low_confidence_threshold", 0.5),
                },
            },
            "pipeline": self.pipeline,
            "loudness": self.loudness,
            "encode": self.encode,
            "reprocess": self.reprocess,
            "limits": {
                "max_upload_mb": int(self.server.get("max_upload_mb", 8192)),
            },
        }


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p.resolve()


def _is_default_rel(raw: str, default_rel: str) -> bool:
    try:
        return Path(raw).as_posix().lstrip("./") == Path(default_rel).as_posix().lstrip("./")
    except Exception:  # noqa: BLE001
        return False


def _apply_env_overrides(data: dict[str, Any]) -> None:
    """Apply AIVLOG_<SECTION>__<KEY> overrides (nested keys supported with __)."""
    for key, value in os.environ.items():
        if not key.startswith("AIVLOG_"):
            continue
        rest = key[len("AIVLOG_"):]
        if rest in {"CONFIG", "DATA_DIR", "FAKE_MODELS", "LOG_LEVEL"}:
            continue
        parts = [p.lower() for p in rest.split("__")]
        if len(parts) < 2:
            continue
        node = data
        valid_path = True
        for part in parts[:-1]:
            nxt = node.get(part)
            if not isinstance(nxt, dict):
                valid_path = False
                break
            node = nxt
        if valid_path:
            node[parts[-1]] = _coerce_scalar(value)


def _coerce_scalar(value: str) -> Any:
    lowered = value.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none", "~"}:
        return None
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def _validate(data: dict[str, Any]) -> None:
    for section in ("server", "storage", "profiles"):
        if not isinstance(data.get(section), dict):
            raise ConfigError(f"missing required config section: {section}")
    profile_name = data.get("model_profile") or "default"
    profiles = data["profiles"]
    if profile_name not in profiles:
        raise ConfigError(f"model_profile {profile_name!r} not found in profiles")
    for name, prof in profiles.items():
        if not isinstance(prof, dict):
            raise ConfigError(f"profile {name!r} must be a mapping")
        for sub in ("enhance", "sr", "asr"):
            if not isinstance(prof.get(sub), dict):
                raise ConfigError(f"profile {name!r} missing section {sub!r}")
        asr = prof["asr"]
        if asr.get("spk_model") and not asr.get("vad_model"):
            raise ConfigError(f"profile {name!r}: spk_model requires vad_model")


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    cfg_path = Path(path or os.environ.get("AIVLOG_CONFIG") or DEFAULT_CONFIG_PATH)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    if not cfg_path.exists():
        raise ConfigError(f"config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError("config file must contain a mapping")
    _apply_env_overrides(data)
    _validate(data)
    return Config(data)


def ensure_runtime_dirs(cfg: Config) -> None:
    """Create runtime data directories (data/, workspaces/, tmp/, logs/, models/)."""
    for d in (cfg.data_dir, cfg.workspaces_dir, cfg.upload_tmp_dir, cfg.logs_dir, cfg.model_cache_dir):
        d.mkdir(parents=True, exist_ok=True)


def setup_model_env(cfg: Config) -> None:
    """Point model cache env vars at configured directories before model imports."""
    models_dir = str(cfg.model_cache_dir)
    default_ms = os.path.join(models_dir, "modelscope")
    default_hf = os.path.join(models_dir, "huggingface")
    os.environ.setdefault("MODELSCOPE_CACHE", default_ms)
    os.environ.setdefault("HF_HOME", default_hf)
    os.environ.setdefault("HF_HUB_CACHE", os.path.join(default_hf, "hub"))
