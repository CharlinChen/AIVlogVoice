"""Task-level options: preprocessing toggle and ASR engine selection (docs/design/06 §1)."""
from __future__ import annotations

from typing import Any

ASR_ENGINES = ("funasr", "moss")

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


class InvalidOption(ValueError):
    """Raised when an upload option is malformed."""


def parse_bool_option(raw: Any, name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    raise InvalidOption(f"invalid {name}: {raw!r} (expected true/false)")


def parse_upload_options(
    profile: dict[str, Any],
    *,
    enhance_raw: Any = None,
    asr_engine_raw: Any = None,
) -> dict[str, Any]:
    """Validate upload form options; defaults follow the profile / funasr."""
    default_enhance = bool(profile["enhance"].get("enabled"))
    if enhance_raw is None or str(enhance_raw).strip() == "":
        enhance = default_enhance
    else:
        enhance = parse_bool_option(enhance_raw, "enhance")
    engine = "funasr"
    if asr_engine_raw not in (None, ""):
        engine = str(asr_engine_raw).strip().lower()
    if engine not in ASR_ENGINES:
        raise InvalidOption(f"invalid asr_engine: {asr_engine_raw!r} (expected funasr or moss)")
    return {"enhance": enhance, "asr_engine": engine}


def resolve_task_options(task: dict[str, Any] | None, profile: dict[str, Any]) -> dict[str, Any]:
    """Resolve stored task options; legacy tasks without options use defaults."""
    raw = task.get("options") if isinstance(task, dict) else None
    raw = raw if isinstance(raw, dict) else {}
    enh = raw.get("enhance")
    if not isinstance(enh, bool):
        enh = bool(profile["enhance"].get("enabled"))
    engine = raw.get("asr_engine")
    if engine not in ASR_ENGINES:
        engine = "funasr"
    return {"enhance": bool(enh), "asr_engine": engine}


def effective_enhance(profile: dict[str, Any], options: dict[str, Any]) -> bool:
    """Preprocessing runs only when both the task option and the profile enable it."""
    return bool(options.get("enhance")) and bool(profile["enhance"].get("enabled"))
