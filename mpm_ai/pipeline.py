"""Immich pipeline adapted 2026-12-30 to resolve allowlisted complete tasks. See NOTICE.md."""

import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .constants import ModelTask, Submodel
from .contracts import Options
from .errors import Failure
from .schemas import SLOT_OPTIONS


class Slot(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    model_name: str = Field(alias="modelName", min_length=1, max_length=256)
    options: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class Entry:
    task: str
    model_name: str
    options: Options


def unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    parsed = dict(items)
    if len(parsed) != len(items):
        raise ValueError
    return parsed


def get_entries(entries: str, *, text: bool) -> list[Entry]:
    try:
        request = json.loads(entries, object_pairs_hook=unique)
        if not isinstance(request, dict) or not request:
            raise ValueError
        result = []
        for key, slots in request.items():
            task = ModelTask(key)
            if text and task != ModelTask.SEARCH:
                raise ValueError
            expected = SLOT_OPTIONS[task]
            required = {Submodel.TEXTUAL if text else Submodel.VISUAL} if task == ModelTask.SEARCH else set(expected)
            if not isinstance(slots, dict) or slots.keys() != required:
                raise ValueError
            names: set[str] = set()
            options: Options = {}
            for name, raw in slots.items():
                slot = Slot.model_validate(raw)
                names.add(slot.model_name)
                validated = expected[Submodel(name)].model_validate(slot.options)
                options[name] = validated.model_dump(by_alias=True, exclude_unset=True)
            if len(names) != 1:
                raise ValueError
            result.append(Entry(key, names.pop(), options))
        return result
    except (ValueError, TypeError, RecursionError, OverflowError):
        raise Failure(422, "invalid_entries") from None
