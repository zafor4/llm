"""Convert recorded agent traces into training samples.

Each step becomes one sample: the exact planner prompt the model sees at run time,
followed by the decision JSON it should produce. Only traces that passed their task
checks are exported, so a model learns from correct behaviour.
"""

from __future__ import annotations

from typing import Any, Dict, List

from src.agent.backends import PLANNER_PROMPT_SUFFIX, AgentDecision, build_planner_prompt, decision_to_json
from src.domains.tools import tool_schemas


def _decision_text(decision: Dict[str, Any]) -> str:
    return decision_to_json(
        AgentDecision(
            thought=decision.get("thought", ""),
            tool_name=decision.get("tool", ""),
            tool_params=decision.get("params") or {},
            is_finish=bool(decision.get("is_finish", False)),
            final_answer=decision.get("final_answer"),
        )
    )


def trace_to_samples(spec: Dict[str, Any], result: Dict[str, Any]) -> List[str]:
    schemas = tool_schemas(spec)
    samples: List[str] = []
    for step in result.get("trace", []):
        prompt = build_planner_prompt(spec["system_prompt"], schemas, step["context"])
        samples.append(f"{prompt} {_decision_text(step['decision'])}")
    return samples


def build_training_texts(spec: Dict[str, Any], results: List[Dict[str, Any]], *, only_passed: bool = True) -> List[str]:
    texts: List[str] = []
    for result in results:
        if only_passed and not result.get("passed"):
            continue
        texts.extend(trace_to_samples(spec, result))
    return texts


def split_sample(text: str) -> Dict[str, str]:
    """Split an exported sample back into prompt and completion."""
    cut = text.rfind(PLANNER_PROMPT_SUFFIX)
    if cut < 0:
        return {"prompt": text, "completion": ""}
    end = cut + len(PLANNER_PROMPT_SUFFIX)
    return {"prompt": text[:end], "completion": text[end:].strip()}
