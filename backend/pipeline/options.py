"""Task audio processing and ASR engine options (docs/design/06 §1)."""
from __future__ import annotations

from typing import Any

ASR_ENGINES = ("funasr", "moss")
DEFAULT_ENHANCE_MODEL = "MossFormerGAN_SE_16K"
ENHANCE_MODEL_SAMPLE_RATES = {
    "FRCRN_SE_16K": 16000,
    "MossFormer2_SE_48K": 48000,
    DEFAULT_ENHANCE_MODEL: 16000,
}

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


def parse_enhance_model(raw: Any) -> str:
    if not isinstance(raw, str) or raw not in ENHANCE_MODEL_SAMPLE_RATES:
        raise InvalidOption("请选择支持的降噪模型。")
    return raw


def parse_upload_options(
    profile: dict[str, Any],
    *,
    enhance_raw: Any = None,
    enhance_model_raw: Any = None,
    asr_engine_raw: Any = None,
    processing: dict[str, Any] | None = None,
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
    options: dict[str, Any] = {"enhance": enhance, "asr_engine": engine}
    if enhance_model_raw is not None:
        options["enhance_model"] = parse_enhance_model(enhance_model_raw)
    if processing is not None:
        for name in ("enhance", "sr", "loudness"):
            pre, post = f"pre_{name}", f"post_{name}"
            before = processing.get(pre)
            after = processing.get(post)
            options[pre] = (enhance if name == "enhance" else False) if before is None else parse_bool_option(before, pre)
            requested = True if after is None else parse_bool_option(after, post)
            options[post] = options[pre] or requested
        options["enhance"] = options["pre_enhance"]
    return options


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
    model = raw.get("enhance_model")
    if not isinstance(model, str) or model not in ENHANCE_MODEL_SAMPLE_RATES:
        model = None
    return parse_upload_options(
        profile, enhance_raw=enh, enhance_model_raw=model, asr_engine_raw=engine,
        processing=raw if "pre_enhance" in raw else None,
    )


def apply_task_enhance_model(
    profile: dict[str, Any], options: dict[str, Any], previous_result: dict[str, Any] | None = None,
) -> None:
    saved_profile = (previous_result or {}).get("pipeline_config") or {}
    saved_enhance = saved_profile.get("enhance") or {}
    model = options.get("enhance_model") or saved_enhance.get("model")
    if isinstance(model, str) and model in ENHANCE_MODEL_SAMPLE_RATES:
        profile["enhance"]["model"] = model


def effective_enhance(profile: dict[str, Any], options: dict[str, Any]) -> bool:
    """Use explicit task choices, respecting the profile gate for legacy tasks."""
    if "pre_enhance" in options:
        return options["pre_enhance"]
    return bool(options.get("enhance")) and bool(profile["enhance"].get("enabled"))


def prepared_source(options: dict[str, Any]) -> str:
    """Full-band track used for recognition and cutting, including on manual edits."""
    if options.get("pre_loudness"):
        return "work/audio_normalized.wav"
    if options.get("pre_sr"):
        return "work/audio_superres_48k.wav"
    if options.get("pre_enhance"):
        return "work/audio_enhanced.wav"
    return "work/audio_original_16k.wav"


def remaining_steps(options: dict[str, Any], *, recovered: bool = False) -> dict[str, bool] | None:
    if "pre_enhance" not in options:
        return None  # legacy task
    # Recovery starts from original audio, so only enhancement has already run.
    return {name: options[f"post_{name}"] and not (
        name == "enhance" if recovered else options[f"pre_{name}"]
    ) for name in ("enhance", "sr", "loudness")}
