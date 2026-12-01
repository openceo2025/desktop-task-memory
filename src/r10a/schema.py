"""Stable, JSON-compatible contracts for the R10 procedural graph.

One node contains exactly one primitive. Embeddings describe its discovery
address; experience changes edges, never that address.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import math
from typing import Any
from uuid import uuid4


def new_id() -> str:
    return uuid4().hex


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class Primitive(str, Enum):
    MOVE = "move"
    CLICK_LEFT = "click_left"
    CLICK_RIGHT = "click_right"
    CLICK_MIDDLE = "click_middle"
    DOUBLE_CLICK = "double_click"
    MOUSE_DOWN = "mouse_down"
    MOUSE_UP = "mouse_up"
    DRAG = "drag"
    SCROLL = "scroll"
    KEY_DOWN = "key_down"
    KEY_UP = "key_up"
    KEY_CHORD = "key_chord"
    TYPE_TEXT = "type_text"
    WAIT = "wait"


class BindingKind(str, Enum):
    FIXED = "fixed"
    SLOT = "slot"
    NODE_OUTPUT = "node_output"
    EXPRESSION = "expression"
    VISION = "vision"


class ValueType(str, Enum):
    NUMBER = "number"
    INTEGER = "integer"
    STRING = "string"
    BOOLEAN = "boolean"
    POINT = "point"
    RECT = "rect"
    KEYS = "keys"
    ANY = "any"


class EdgeKind(str, Enum):
    NORMAL = "normal"
    BRANCH = "branch"
    LOOP = "loop"
    RETURN = "return"
    ERROR = "error"


@dataclass
class ArgumentBinding:
    """A typed argument source.

    fixed: JSON value; slot: slot name; node_output: {node_id, key};
    expression: safe arithmetic expression; vision: a visual target descriptor.
    Expressions and vision descriptors are interpreted by the runtime.
    """

    kind: BindingKind | str = BindingKind.FIXED
    value: Any = None
    type: ValueType | str = ValueType.ANY

    def __post_init__(self) -> None:
        self.kind = BindingKind(self.kind)
        self.type = ValueType(self.type)
        if self.kind == BindingKind.FIXED:
            validate_value(self.value, self.type)

    @classmethod
    def fixed(cls, value: Any, type: ValueType | str = ValueType.ANY) -> ArgumentBinding:
        return cls(BindingKind.FIXED, value, type)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArgumentBinding:
        return cls(**data)


def validate_value(value: Any, value_type: ValueType | str) -> None:
    kind = ValueType(value_type)
    number = lambda item: isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item)
    valid = {
        ValueType.ANY: lambda: True,
        ValueType.NUMBER: lambda: number(value),
        ValueType.INTEGER: lambda: isinstance(value, int) and not isinstance(value, bool),
        ValueType.STRING: lambda: isinstance(value, str),
        ValueType.BOOLEAN: lambda: isinstance(value, bool),
        ValueType.POINT: lambda: isinstance(value, (list, tuple)) and len(value) == 2 and all(number(v) for v in value),
        ValueType.RECT: lambda: isinstance(value, (list, tuple)) and len(value) == 4 and all(number(v) for v in value) and value[2] > 0 and value[3] > 0,
        ValueType.KEYS: lambda: isinstance(value, (list, tuple)) and bool(value) and all(isinstance(v, str) and bool(v) for v in value),
    }[kind]()
    if not valid:
        raise ValueError(f"Value {value!r} does not satisfy {kind.value}")


# Required and optional arguments. Pointer values are primary-monitor pixels.
PRIMITIVE_ARGUMENTS: dict[Primitive, tuple[dict[str, ValueType], dict[str, ValueType]]] = {
    Primitive.MOVE: ({"target": ValueType.POINT}, {"duration": ValueType.NUMBER}),
    Primitive.CLICK_LEFT: ({"target": ValueType.POINT}, {}),
    Primitive.CLICK_RIGHT: ({"target": ValueType.POINT}, {}),
    Primitive.CLICK_MIDDLE: ({"target": ValueType.POINT}, {}),
    Primitive.DOUBLE_CLICK: ({"target": ValueType.POINT}, {"interval": ValueType.NUMBER}),
    Primitive.MOUSE_DOWN: ({"button": ValueType.STRING}, {"target": ValueType.POINT}),
    Primitive.MOUSE_UP: ({"button": ValueType.STRING}, {"target": ValueType.POINT}),
    Primitive.DRAG: ({"start": ValueType.POINT, "end": ValueType.POINT}, {"duration": ValueType.NUMBER, "button": ValueType.STRING}),
    Primitive.SCROLL: ({"amount": ValueType.INTEGER}, {"target": ValueType.POINT, "delta": ValueType.INTEGER}),
    Primitive.KEY_DOWN: ({"key": ValueType.STRING}, {}),
    Primitive.KEY_UP: ({"key": ValueType.STRING}, {}),
    Primitive.KEY_CHORD: ({"keys": ValueType.KEYS}, {}),
    Primitive.TYPE_TEXT: ({"text": ValueType.STRING}, {}),
    Primitive.WAIT: ({"seconds": ValueType.NUMBER}, {}),
}


@dataclass
class Node:
    primitive: Primitive | str
    args: dict[str, ArgumentBinding | dict[str, Any]]
    id: str = field(default_factory=new_id)
    label: str = ""
    embedding: list[float] = field(default_factory=list)
    embedding_model: str = ""
    requires_approval: bool = False
    expected: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utcnow)
    merged_into: str | None = None

    def __post_init__(self) -> None:
        self.primitive = Primitive(self.primitive)
        self.args = {name: value if isinstance(value, ArgumentBinding) else ArgumentBinding.from_dict(value) for name, value in self.args.items()}
        self.embedding = [float(value) for value in self.embedding]
        if not all(math.isfinite(value) for value in self.embedding):
            raise ValueError("Embedding values must be finite")
        required, optional = PRIMITIVE_ARGUMENTS[self.primitive]
        missing = required.keys() - self.args.keys()
        unknown = self.args.keys() - required.keys() - optional.keys()
        if missing or unknown:
            raise ValueError(f"Invalid {self.primitive.value} arguments: missing={sorted(missing)}, unknown={sorted(unknown)}")
        for name, binding in self.args.items():
            expected_type = required.get(name, optional.get(name))
            if binding.type not in (ValueType.ANY, expected_type):
                raise ValueError(f"Argument {name} requires {expected_type.value}")
            if binding.kind == BindingKind.FIXED:
                validate_value(binding.value, expected_type)
                if name in {"duration", "seconds", "interval"} and binding.value < 0:
                    raise ValueError(f"Argument {name} must be nonnegative")
                if name == "button" and binding.value not in {"left", "right", "middle"}:
                    raise ValueError("Mouse button must be left, right, or middle")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Node:
        return cls(**data)


@dataclass
class Observation:
    node_id: str
    screenshot_path: str
    id: str = field(default_factory=new_id)
    crop_path: str | None = None
    raw_event: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utcnow)
    deleted_at: str | None = None
    retention: int = 0

    @property
    def timestamp(self) -> str:
        return self.created_at

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Edge:
    source: str
    target: str
    kind: EdgeKind | str = EdgeKind.NORMAL
    id: str = field(default_factory=new_id)
    weight: float = 0.0
    condition: dict[str, Any] = field(default_factory=dict)
    context: str = ""
    stats: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utcnow)

    def __post_init__(self) -> None:
        self.kind = EdgeKind(self.kind)
        if not self.source or not self.target:
            raise ValueError("An edge requires a source and target")
        if not math.isfinite(self.weight):
            raise ValueError("Edge weight must be finite")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Edge:
        return cls(**data)
