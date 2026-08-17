"""Minimal OpenPI runtime transform for admitted weak primitive prompts."""

from __future__ import annotations

from collections.abc import Mapping
import json
from numbers import Integral
import os
from pathlib import Path
from typing import Any


ENV_NAME = "OPENPI_PRIMITIVE_PROMPT_SIDECAR"
SCHEMA = "robodojo-official-1200-weak-primitive-window-index-v1"
REVISION = "c037c1b3183a030724e694d69a08cb62369ed285"
INFO_SHA256 = "92c53f4b509aa70a55c70433c3e8a4b3038e25cf98059ca0fc0fdcfbf6318231"


class PrimitivePromptRuntimeError(ValueError):
    pass


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
        raise PrimitivePromptRuntimeError(f"{label} must be a non-negative integer")
    return int(value)


def _key(episode_index: int, frame_index: int) -> str:
    return f"{episode_index}:{frame_index}"


def _safe_file(value: str | Path) -> Path:
    supplied = Path(value).expanduser()
    if supplied.is_symlink():
        raise PrimitivePromptRuntimeError("primitive prompt sidecar must not be a symlink")
    path = supplied.resolve()
    lowered = str(path).replace("\\", "/").lower()
    if lowered == "/mnt/f" or lowered.startswith("/mnt/f/") or lowered.startswith("f:") or ".production" in lowered:
        raise PrimitivePromptRuntimeError("primitive prompt sidecar violates path policy")
    if not path.is_file():
        raise PrimitivePromptRuntimeError("primitive prompt sidecar must be a regular file")
    return path


def _load(path: str | Path) -> Mapping[str, Any]:
    source = _safe_file(path)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PrimitivePromptRuntimeError("cannot read primitive prompt sidecar") from exc
    if not isinstance(document, Mapping):
        raise PrimitivePromptRuntimeError("primitive prompt sidecar must be a JSON object")
    return document


def validate_document(document: Mapping[str, Any]) -> None:
    if document.get("schema") != SCHEMA or document.get("status") != "WEAK_LABELS_REVIEW_REQUIRED":
        raise PrimitivePromptRuntimeError("primitive prompt sidecar schema/status mismatch")
    if document.get("dataset_revision") != REVISION or document.get("dataset_info_sha256") != INFO_SHA256:
        raise PrimitivePromptRuntimeError("primitive prompt sidecar dataset identity mismatch")
    if document.get("window_size") != 50:
        raise PrimitivePromptRuntimeError("primitive prompt sidecar must use 50-step windows")
    if document.get("execution_authorized") is not False or document.get("training_eligible") is not False:
        raise PrimitivePromptRuntimeError("weak sidecar cannot authorize execution or training")
    if document.get("random_variants", {}).get("training_admission") != "forbidden":
        raise PrimitivePromptRuntimeError("random task training admission is forbidden")
    records = document.get("records")
    if not isinstance(records, list) or not records:
        raise PrimitivePromptRuntimeError("primitive prompt sidecar contains no records")


class PrimitivePromptTransform:
    def __init__(self, document: Mapping[str, Any]) -> None:
        validate_document(document)
        prompts: dict[str, str] = {}
        samples: dict[int, str] = {}
        for record in document["records"]:
            if not isinstance(record, Mapping) or record.get("initial_training_admitted") is not True:
                continue
            episode_index = _integer(record.get("episode_index"), "episode_index")
            frame_index = _integer(record.get("frame_index"), "frame_index")
            sample_index = _integer(record.get("sample_index"), "sample_index")
            if record.get("window_end_exclusive") != frame_index + 50:
                raise PrimitivePromptRuntimeError("primitive prompt window identity mismatch")
            task = record.get("task_prompt")
            primitive = record.get("primitive_id")
            active_arm = record.get("active_arm")
            subgoal = record.get("subgoal")
            if not all(isinstance(value, str) and value.strip() for value in (task, primitive, active_arm, subgoal)):
                raise PrimitivePromptRuntimeError("primitive prompt fields must be non-empty strings")
            key = _key(episode_index, frame_index)
            if key in prompts or sample_index in samples:
                raise PrimitivePromptRuntimeError("duplicate primitive prompt identity")
            prompts[key] = (
                f"{task.strip()}\nPrimitive: {primitive.strip()}"
                f"\nActive arm: {active_arm.strip()}\nSubgoal: {subgoal.strip()}"
            )
            samples[sample_index] = key
        if not prompts:
            raise PrimitivePromptRuntimeError("no initially admitted primitive prompts")
        self._prompts = prompts
        self._samples = samples

    @classmethod
    def from_file(cls, path: str | Path) -> "PrimitivePromptTransform":
        return cls(_load(path))

    def __call__(self, data: Mapping[str, Any]) -> dict[str, Any]:
        episode_index = _integer(data.get("episode_index"), "episode_index")
        frame_index = _integer(data.get("frame_index"), "frame_index")
        key = _key(episode_index, frame_index)
        if "index" in data:
            sample_index = _integer(data["index"], "index")
            if self._samples.get(sample_index) != key:
                raise PrimitivePromptRuntimeError("dataset index differs from primitive sidecar identity")
        prompt = self._prompts.get(key)
        if prompt is None:
            raise PrimitivePromptRuntimeError("sample has no admitted primitive prompt")
        return {**data, "prompt": prompt}


def from_environment(environ: Mapping[str, str] | None = None) -> PrimitivePromptTransform:
    environment = os.environ if environ is None else environ
    path = environment.get(ENV_NAME)
    if not path:
        raise PrimitivePromptRuntimeError(f"{ENV_NAME} is required")
    return PrimitivePromptTransform.from_file(path)
