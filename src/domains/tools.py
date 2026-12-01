"""Turn a domain spec's declarative tools into real agent tools over in-memory fixtures.

Handlers never execute code. They read and modify copies of the spec's fixture tables,
so every eval run starts from the same data and leaves nothing behind.
"""

from __future__ import annotations

import copy
import json
import string
from typing import Any, Dict, List, Optional, Tuple

from src.tools.base import BaseTool, ToolRegistry, ToolResult


def _norm(value: Any) -> str:
    return str(value).strip().lower()


def _row_matches(row: Dict[str, Any], match: Dict[str, Any]) -> bool:
    return all(_norm(row.get(field)) == _norm(expected) for field, expected in match.items())


class FixtureStore:
    """Mutable copy of a domain's tables."""

    def __init__(self, fixtures: Dict[str, List[Dict[str, Any]]]):
        self.tables: Dict[str, List[Dict[str, Any]]] = copy.deepcopy(fixtures)

    def find(self, table: str, match: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [row for row in self.tables.get(table, []) if _row_matches(row, match)]

    def create(self, table: str, record: Dict[str, Any], id_field: str, id_prefix: str) -> Dict[str, Any]:
        rows = self.tables.setdefault(table, [])
        if id_field not in record:
            numbers = []
            for row in rows:
                raw = str(row.get(id_field, ""))
                tail = raw[len(id_prefix):] if id_prefix and raw.startswith(id_prefix) else raw
                if tail.isdigit():
                    numbers.append(int(tail))
            record[id_field] = f"{id_prefix}{(max(numbers) + 1) if numbers else 1}"
        rows.append(record)
        return record

    def snapshot(self) -> Dict[str, List[Dict[str, Any]]]:
        return copy.deepcopy(self.tables)


def _coerce(name: str, ptype: str, value: Any) -> Any:
    if ptype == "string":
        if isinstance(value, (dict, list)):
            raise ValueError(f"parameter '{name}' must be text")
        return str(value)
    if ptype == "integer":
        if isinstance(value, bool):
            raise ValueError(f"parameter '{name}' must be a whole number")
        try:
            return int(str(value).strip())
        except ValueError:
            raise ValueError(f"parameter '{name}' must be a whole number") from None
    if ptype == "number":
        if isinstance(value, bool):
            raise ValueError(f"parameter '{name}' must be a number")
        try:
            return float(str(value).strip())
        except ValueError:
            raise ValueError(f"parameter '{name}' must be a number") from None
    if ptype == "boolean":
        if isinstance(value, bool):
            return value
        text = _norm(value)
        if text in {"true", "yes", "1"}:
            return True
        if text in {"false", "no", "0"}:
            return False
        raise ValueError(f"parameter '{name}' must be true or false")
    return value


def _resolve(field_map: Dict[str, Dict[str, Any]], params: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for field_name, ref in field_map.items():
        if "param" in ref:
            if ref["param"] in params:
                out[field_name] = params[ref["param"]]
        else:
            out[field_name] = ref.get("value")
    return out


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


class DomainTool(BaseTool):
    """Agent tool built from a declarative tool spec."""

    def __init__(self, spec: Dict[str, Any], store: FixtureStore):
        self.spec = spec
        self.store = store
        self.name = spec["name"]
        self.description = spec["description"]
        properties = {}
        required = []
        for pname, pdef in spec["parameters"].items():
            properties[pname] = {"type": pdef["type"], "description": pdef.get("description", "")}
            if pdef.get("required", True):
                required.append(pname)
        self.parameters_schema = {"type": "object", "properties": properties, "required": required}

    def _clean_params(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        defs = self.spec["parameters"]
        unexpected = [k for k in raw if k not in defs]
        if unexpected:
            raise ValueError(f"unexpected parameters {unexpected}; expected {list(defs)}")
        out: Dict[str, Any] = {}
        for pname, pdef in defs.items():
            if pname not in raw or raw[pname] is None or raw[pname] == "":
                if pdef.get("required", True):
                    raise ValueError(f"missing required parameter '{pname}'")
                continue
            out[pname] = _coerce(pname, pdef["type"], raw[pname])
        return out

    def execute(self, **kwargs) -> ToolResult:
        try:
            params = self._clean_params(kwargs)
        except ValueError as exc:
            return ToolResult(success=False, output="", error=f"InvalidParameters: {exc}")

        handler = self.spec["handler"]
        kind = handler["type"]
        try:
            if kind == "static":
                text = string.Template(handler["template"]).safe_substitute({k: str(v) for k, v in params.items()})
                return ToolResult(success=True, output=text)

            table = handler["table"]
            if kind == "lookup":
                match = _resolve(handler["match"], params)
                rows = self.store.find(table, match)
                if not rows:
                    return ToolResult(success=False, output="", error=f"NotFound: no record in '{table}' matching {_json(match)}")
                return ToolResult(success=True, output=_json(rows[0]), metadata={"table": table})

            if kind == "search":
                query = _norm(params.get(handler["query_param"], ""))
                tokens = [t for t in query.split() if t]
                filters = _resolve(handler.get("filters") or {}, params)
                hits = []
                for row in self.store.tables.get(table, []):
                    if filters and not _row_matches(row, filters):
                        continue
                    haystack = " ".join(_norm(row.get(f, "")) for f in handler["fields"])
                    if all(tok in haystack for tok in tokens):
                        hits.append(row)
                    if len(hits) >= handler["limit"]:
                        break
                return ToolResult(success=True, output=_json(hits), metadata={"table": table, "count": len(hits)})

            if kind == "update":
                match = _resolve(handler["match"], params)
                rows = self.store.find(table, match)
                if not rows:
                    return ToolResult(success=False, output="", error=f"NotFound: no record in '{table}' matching {_json(match)}")
                changes = _resolve(handler["set"], params)
                rows[0].update(changes)
                return ToolResult(success=True, output=_json(rows[0]), metadata={"table": table, "updated": True})

            if kind == "create":
                record = _resolve(handler["fields"], params)
                created = self.store.create(table, record, handler["id_field"], handler["id_prefix"])
                return ToolResult(success=True, output=_json(created), metadata={"table": table, "created": True})
        except Exception as exc:
            return ToolResult(success=False, output="", error=f"ToolError: {type(exc).__name__}: {exc}")

        return ToolResult(success=False, output="", error=f"UnsupportedHandler: {kind}")


def build_registry(spec: Dict[str, Any]) -> Tuple[ToolRegistry, FixtureStore]:
    """Fresh tool registry and fixture copy for one run."""
    store = FixtureStore(spec.get("fixtures") or {})
    registry = ToolRegistry()
    for tool_spec in spec["tools"]:
        registry.register(DomainTool(tool_spec, store))
    return registry, store


def tool_schemas(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    registry, _ = build_registry(spec)
    return registry.get_all_schemas()
