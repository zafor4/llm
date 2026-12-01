"""Domain spec: declarative description of a domain's agent behaviour.

A spec is plain JSON. It contains no code, so it can be authored in the UI, stored,
and evaluated safely.

    {
      "name": "Support desk",
      "description": "...",
      "system_prompt": "...",
      "fixtures": {"orders": [{"id": "1001", "status": "shipped"}]},
      "tools": [{"name": "get_order", "description": "...", "parameters": {...}, "handler": {...}}],
      "tasks": [{"id": "T1", "goal": "...", "expect": {...}, "reference_plan": [...]}]
    }
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Tuple

PARAM_TYPES = ("string", "integer", "number", "boolean")
HANDLER_TYPES = ("lookup", "search", "update", "create", "static")

MAX_TOOLS = 40
MAX_TASKS = 200
MAX_FIXTURE_ROWS = 5000
MAX_PLAN_STEPS = 30
TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
TABLE_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,39}$")
TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,39}$")


class SpecError(ValueError):
    """Raised when a domain spec is invalid. `errors` lists every problem found."""

    def __init__(self, errors: List[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors[:5]) + (" ..." if len(self.errors) > 5 else ""))


def spec_hash(spec: Dict[str, Any]) -> str:
    """Stable fingerprint so eval runs can say which spec they ran against."""
    raw = json.dumps(spec, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def default_system_prompt(name: str, description: str = "") -> str:
    lines = [
        f"You are an assistant for the domain: {name}.",
    ]
    if description:
        lines.append(description.strip())
    lines += [
        "Use the available tools to look up or change real data. Never invent data a tool did not return.",
        "Call one tool at a time and read its observation before deciding the next step.",
        "When the goal is complete, set is_finish to true and put the answer for the user in final_answer.",
    ]
    return "\n".join(lines)


def _str(value: Any, default: str = "") -> str:
    return value.strip() if isinstance(value, str) else default


def _validate_parameters(raw: Any, path: str, errors: List[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if raw is None:
        return out
    if not isinstance(raw, dict):
        errors.append(f"{path}: must be an object of parameter definitions")
        return out
    for pname, pdef in raw.items():
        ppath = f"{path}.{pname}"
        if not isinstance(pname, str) or not re.match(r"^[a-z][a-z0-9_]{0,39}$", pname):
            errors.append(f"{ppath}: parameter names must be lowercase letters, digits, underscores")
            continue
        if pdef is None:
            pdef = {}
        if isinstance(pdef, str):
            pdef = {"type": pdef}
        if not isinstance(pdef, dict):
            errors.append(f"{ppath}: must be an object like {{\"type\": \"string\"}}")
            continue
        ptype = _str(pdef.get("type"), "string") or "string"
        if ptype not in PARAM_TYPES:
            errors.append(f"{ppath}.type: '{ptype}' is not one of {', '.join(PARAM_TYPES)}")
            continue
        out[pname] = {
            "type": ptype,
            "description": _str(pdef.get("description")),
            "required": bool(pdef.get("required", True)),
        }
    return out


def _field_map(raw: Any, params: Dict[str, Any], path: str, errors: List[str], *, allow_literal: bool) -> Dict[str, Any]:
    """Map record fields to a parameter name (`"status": "status_param"`) or a literal."""
    out: Dict[str, Any] = {}
    if not isinstance(raw, dict) or not raw:
        errors.append(f"{path}: must be a non-empty object")
        return out
    for field_name, ref in raw.items():
        fpath = f"{path}.{field_name}"
        if isinstance(ref, str):
            if ref not in params:
                errors.append(f"{fpath}: unknown parameter '{ref}'")
                continue
            out[field_name] = {"param": ref}
        elif isinstance(ref, dict) and "param" in ref:
            if ref["param"] not in params:
                errors.append(f"{fpath}: unknown parameter '{ref['param']}'")
                continue
            out[field_name] = {"param": ref["param"]}
        elif allow_literal and isinstance(ref, dict) and "value" in ref:
            out[field_name] = {"value": ref["value"]}
        else:
            hint = ' or {"value": ...}' if allow_literal else ""
            errors.append(f'{fpath}: use a parameter name, {{"param": "name"}}{hint}')
    return out


def _validate_handler(raw: Any, params: Dict[str, Any], fixtures: Dict[str, Any], path: str, errors: List[str]) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        errors.append(f"{path}: handler is required")
        return {}
    htype = _str(raw.get("type"))
    if htype not in HANDLER_TYPES:
        errors.append(f"{path}.type: must be one of {', '.join(HANDLER_TYPES)}")
        return {}

    if htype == "static":
        template = raw.get("template")
        if not isinstance(template, str) or not template.strip():
            errors.append(f"{path}.template: required text (use $param to insert a parameter)")
            return {}
        return {"type": "static", "template": template}

    table = _str(raw.get("table"))
    if table not in fixtures:
        errors.append(f"{path}.table: '{table}' is not defined in fixtures")
        return {}
    out: Dict[str, Any] = {"type": htype, "table": table}

    if htype == "lookup":
        out["match"] = _field_map(raw.get("match"), params, f"{path}.match", errors, allow_literal=False)
    elif htype == "search":
        fields = raw.get("fields")
        if not isinstance(fields, list) or not fields or not all(isinstance(f, str) for f in fields):
            errors.append(f"{path}.fields: list of record fields to search")
        else:
            out["fields"] = fields
        qp = _str(raw.get("query_param"))
        if qp not in params:
            errors.append(f"{path}.query_param: unknown parameter '{qp}'")
        else:
            out["query_param"] = qp
        filters = raw.get("filters")
        if filters:
            out["filters"] = _field_map(filters, params, f"{path}.filters", errors, allow_literal=False)
        limit = raw.get("limit", 5)
        out["limit"] = limit if isinstance(limit, int) and 1 <= limit <= 20 else 5
    elif htype == "update":
        out["match"] = _field_map(raw.get("match"), params, f"{path}.match", errors, allow_literal=False)
        out["set"] = _field_map(raw.get("set"), params, f"{path}.set", errors, allow_literal=True)
    elif htype == "create":
        out["fields"] = _field_map(raw.get("fields"), params, f"{path}.fields", errors, allow_literal=True)
        out["id_field"] = _str(raw.get("id_field"), "id") or "id"
        out["id_prefix"] = _str(raw.get("id_prefix"))
    return out


def _validate_tools(raw: Any, fixtures: Dict[str, Any], errors: List[str]) -> List[Dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        errors.append("tools: must be a list")
        return []
    if len(raw) > MAX_TOOLS:
        errors.append(f"tools: at most {MAX_TOOLS} tools")
        raw = raw[:MAX_TOOLS]
    tools: List[Dict[str, Any]] = []
    seen = set()
    for i, item in enumerate(raw):
        path = f"tools[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{path}: must be an object")
            continue
        name = _str(item.get("name"))
        if not TOOL_NAME_RE.match(name):
            errors.append(f"{path}.name: '{name}' must be lowercase letters, digits, underscores (max 40)")
            continue
        if name in seen:
            errors.append(f"{path}.name: duplicate tool '{name}'")
            continue
        seen.add(name)
        description = _str(item.get("description"))
        if not description:
            errors.append(f"{path}.description: describe what the tool does so a model can choose it")
        params = _validate_parameters(item.get("parameters"), f"{path}.parameters", errors)
        handler = _validate_handler(item.get("handler"), params, fixtures, f"{path}.handler", errors)
        tools.append({"name": name, "description": description, "parameters": params, "handler": handler})
    return tools


def _validate_fixtures(raw: Any, errors: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        errors.append("fixtures: must be an object of tables")
        return {}
    out: Dict[str, List[Dict[str, Any]]] = {}
    total = 0
    for table, rows in raw.items():
        path = f"fixtures.{table}"
        if not isinstance(table, str) or not TABLE_NAME_RE.match(table):
            errors.append(f"{path}: table names must start with a letter (letters, digits, underscores)")
            continue
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            errors.append(f"{path}: must be a list of row objects")
            continue
        total += len(rows)
        out[table] = [dict(r) for r in rows]
    if total > MAX_FIXTURE_ROWS:
        errors.append(f"fixtures: at most {MAX_FIXTURE_ROWS} rows in total (got {total})")
    return out


def _validate_plan(raw: Any, tool_names: set, path: str, errors: List[str]) -> List[Dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        errors.append(f"{path}: must be a list of steps")
        return []
    if len(raw) > MAX_PLAN_STEPS:
        errors.append(f"{path}: at most {MAX_PLAN_STEPS} steps")
        raw = raw[:MAX_PLAN_STEPS]
    steps: List[Dict[str, Any]] = []
    for i, step in enumerate(raw):
        spath = f"{path}[{i}]"
        if not isinstance(step, dict):
            errors.append(f"{spath}: must be an object")
            continue
        tool = _str(step.get("tool"))
        is_finish = bool(step.get("is_finish", not tool))
        if tool and tool not in tool_names:
            errors.append(f"{spath}.tool: unknown tool '{tool}'")
            continue
        params = step.get("params") or {}
        if not isinstance(params, dict):
            errors.append(f"{spath}.params: must be an object")
            continue
        if not tool and not is_finish:
            errors.append(f"{spath}: a step needs a tool, or is_finish true")
            continue
        steps.append(
            {
                "thought": _str(step.get("thought")) or ("Finishing." if is_finish else f"Calling {tool}."),
                "tool": tool,
                "params": params,
                "is_finish": is_finish,
                "final_answer": step.get("final_answer") if isinstance(step.get("final_answer"), str) else None,
            }
        )
    if steps and not (steps[-1]["is_finish"] or not steps[-1]["tool"]):
        errors.append(f"{path}: the last step must finish (is_finish true)")
    return steps


def _validate_expect(raw: Any, tool_names: set, fixtures: Dict[str, Any], path: str, errors: List[str]) -> Dict[str, Any]:
    if not isinstance(raw, dict) or not raw:
        errors.append(f"{path}: add at least one check (tools_called, tools_forbidden, final_contains, state)")
        return {}
    out: Dict[str, Any] = {}
    for key in ("tools_called", "tools_forbidden"):
        if key in raw:
            names = raw[key]
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                errors.append(f"{path}.{key}: list of tool names")
                continue
            unknown = [n for n in names if n not in tool_names]
            if unknown:
                errors.append(f"{path}.{key}: unknown tools {unknown}")
                continue
            out[key] = names
    if "final_contains" in raw:
        items = raw["final_contains"]
        if not isinstance(items, list) or not all(isinstance(s, str) and s for s in items):
            errors.append(f"{path}.final_contains: list of non-empty strings")
        else:
            out["final_contains"] = items
    if "state" in raw:
        checks = raw["state"]
        if not isinstance(checks, list):
            errors.append(f"{path}.state: list of table checks")
        else:
            norm = []
            for j, chk in enumerate(checks):
                cpath = f"{path}.state[{j}]"
                if not isinstance(chk, dict):
                    errors.append(f"{cpath}: must be an object")
                    continue
                table = _str(chk.get("table"))
                if table not in fixtures:
                    errors.append(f"{cpath}.table: '{table}' is not defined in fixtures")
                    continue
                match = chk.get("match")
                if not isinstance(match, dict) or not match:
                    errors.append(f"{cpath}.match: non-empty object of field values")
                    continue
                item = {"table": table, "match": match}
                if chk.get("absent"):
                    item["absent"] = True
                else:
                    equals = chk.get("equals")
                    if not isinstance(equals, dict) or not equals:
                        errors.append(f"{cpath}: add equals (field values to expect) or absent true")
                        continue
                    item["equals"] = equals
                norm.append(item)
            if norm:
                out["state"] = norm
    if not out:
        errors.append(f"{path}: no usable checks")
    return out


def _validate_tasks(raw: Any, tool_names: set, fixtures: Dict[str, Any], errors: List[str]) -> List[Dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        errors.append("tasks: must be a list")
        return []
    if len(raw) > MAX_TASKS:
        errors.append(f"tasks: at most {MAX_TASKS} tasks")
        raw = raw[:MAX_TASKS]
    tasks: List[Dict[str, Any]] = []
    seen = set()
    for i, item in enumerate(raw):
        path = f"tasks[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{path}: must be an object")
            continue
        tid = _str(item.get("id")) or f"T{i + 1}"
        if not TASK_ID_RE.match(tid):
            errors.append(f"{path}.id: '{tid}' may use letters, digits, '_', '-', '.'")
            continue
        if tid in seen:
            errors.append(f"{path}.id: duplicate task id '{tid}'")
            continue
        seen.add(tid)
        goal = _str(item.get("goal"))
        if not goal:
            errors.append(f"{path}.goal: required")
            continue
        max_steps = item.get("max_steps", 8)
        if not isinstance(max_steps, int) or not 1 <= max_steps <= 20:
            errors.append(f"{path}.max_steps: whole number from 1 to 20")
            max_steps = 8
        expect = _validate_expect(item.get("expect"), tool_names, fixtures, f"{path}.expect", errors)
        plan = _validate_plan(item.get("reference_plan"), tool_names, f"{path}.reference_plan", errors)
        tasks.append({"id": tid, "goal": goal, "max_steps": max_steps, "expect": expect, "reference_plan": plan})
    return tasks


def validate_spec(data: Any) -> Tuple[Dict[str, Any], List[str]]:
    """Return `(normalized_spec, errors)`. A spec is usable only when `errors` is empty."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return {}, ["spec: must be a JSON object"]

    name = _str(data.get("name"))
    if not name:
        errors.append("name: required")
    elif len(name) > 80:
        errors.append("name: at most 80 characters")
    description = _str(data.get("description"))
    system_prompt = _str(data.get("system_prompt")) or default_system_prompt(name or "this domain", description)

    fixtures = _validate_fixtures(data.get("fixtures"), errors)
    tools = _validate_tools(data.get("tools"), fixtures, errors)
    if not tools:
        errors.append("tools: add at least one tool")
    tool_names = {t["name"] for t in tools}
    tasks = _validate_tasks(data.get("tasks"), tool_names, fixtures, errors)

    spec = {
        "name": name,
        "description": description,
        "system_prompt": system_prompt,
        "fixtures": fixtures,
        "tools": tools,
        "tasks": tasks,
    }
    return spec, errors


def require_valid(data: Any) -> Dict[str, Any]:
    spec, errors = validate_spec(data)
    if errors:
        raise SpecError(errors)
    return spec
