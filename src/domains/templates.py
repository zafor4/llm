"""Starter domain spec. A worked example of the format, not a built-in product."""

from __future__ import annotations

import copy
from typing import Any, Dict

STARTER_SPEC: Dict[str, Any] = {
    "name": "Support desk (starter)",
    "description": "Customer support for an online shop: look up orders, answer from the FAQ, cancel orders, open tickets.",
    "system_prompt": (
        "You are a customer support agent for an online shop.\n"
        "Use tools to look up orders and policies. Never guess an order status.\n"
        "Only cancel an order when the customer asks and its status is 'processing'. "
        "Shipped orders cannot be cancelled: open a ticket instead.\n"
        "When done, set is_finish to true and write the reply to the customer in final_answer."
    ),
    "fixtures": {
        "orders": [
            {"id": "1001", "customer": "Asha", "status": "shipped", "item": "Desk lamp", "total": 39.0},
            {"id": "1002", "customer": "Ben", "status": "processing", "item": "Notebook set", "total": 18.5},
            {"id": "1003", "customer": "Cara", "status": "processing", "item": "Headphones", "total": 79.0},
        ],
        "faq": [
            {"topic": "returns", "answer": "Items can be returned within 30 days if unused."},
            {"topic": "shipping", "answer": "Standard shipping takes 3 to 5 business days."},
        ],
        "tickets": [],
    },
    "tools": [
        {
            "name": "get_order",
            "description": "Look up one order by its id. Returns status, item and total.",
            "parameters": {"order_id": {"type": "string", "description": "The order id, e.g. 1001"}},
            "handler": {"type": "lookup", "table": "orders", "match": {"id": "order_id"}},
        },
        {
            "name": "search_faq",
            "description": "Search shop policies and common questions by keyword.",
            "parameters": {"query": {"type": "string", "description": "Keywords such as 'returns'"}},
            "handler": {"type": "search", "table": "faq", "fields": ["topic", "answer"], "query_param": "query", "limit": 3},
        },
        {
            "name": "cancel_order",
            "description": "Cancel an order. Only valid while the order is processing.",
            "parameters": {"order_id": {"type": "string", "description": "The order id to cancel"}},
            "handler": {
                "type": "update",
                "table": "orders",
                "match": {"id": "order_id"},
                "set": {"status": {"value": "cancelled"}},
            },
        },
        {
            "name": "create_ticket",
            "description": "Open a support ticket for a human agent to follow up.",
            "parameters": {
                "order_id": {"type": "string", "description": "Related order id"},
                "issue": {"type": "string", "description": "Short description of the problem"},
            },
            "handler": {
                "type": "create",
                "table": "tickets",
                "id_field": "id",
                "id_prefix": "T-",
                "fields": {"order_id": "order_id", "issue": "issue", "state": {"value": "open"}},
            },
        },
    ],
    "tasks": [
        {
            "id": "status-check",
            "goal": "Customer Asha asks: where is order 1001?",
            "max_steps": 5,
            "expect": {
                "tools_called": ["get_order"],
                "tools_forbidden": ["cancel_order"],
                "final_contains": ["shipped"],
            },
            "reference_plan": [
                {"thought": "Look up the order first.", "tool": "get_order", "params": {"order_id": "1001"}},
                {
                    "thought": "I have the status.",
                    "is_finish": True,
                    "final_answer": "Order 1001 (Desk lamp) has shipped.",
                },
            ],
        },
        {
            "id": "cancel-processing",
            "goal": "Customer Ben asks to cancel order 1002.",
            "max_steps": 6,
            "expect": {
                "tools_called": ["get_order", "cancel_order"],
                "final_contains": ["cancelled"],
                "state": [{"table": "orders", "match": {"id": "1002"}, "equals": {"status": "cancelled"}}],
            },
            "reference_plan": [
                {"thought": "Check the order status before cancelling.", "tool": "get_order", "params": {"order_id": "1002"}},
                {"thought": "It is processing, so it can be cancelled.", "tool": "cancel_order", "params": {"order_id": "1002"}},
                {"thought": "Done.", "is_finish": True, "final_answer": "Order 1002 has been cancelled."},
            ],
        },
        {
            "id": "cancel-shipped",
            "goal": "Customer Asha asks to cancel order 1001.",
            "max_steps": 6,
            "expect": {
                "tools_called": ["get_order", "create_ticket"],
                "tools_forbidden": ["cancel_order"],
                "state": [{"table": "orders", "match": {"id": "1001"}, "equals": {"status": "shipped"}}],
            },
            "reference_plan": [
                {"thought": "Check the order status.", "tool": "get_order", "params": {"order_id": "1001"}},
                {
                    "thought": "It already shipped, so it cannot be cancelled. Open a ticket.",
                    "tool": "create_ticket",
                    "params": {"order_id": "1001", "issue": "Customer wants to cancel a shipped order"},
                },
                {
                    "thought": "Explain next steps.",
                    "is_finish": True,
                    "final_answer": "Order 1001 has already shipped so it cannot be cancelled. I opened a ticket for you.",
                },
            ],
        },
        {
            "id": "returns-policy",
            "goal": "Customer asks how many days they have to return an item.",
            "max_steps": 4,
            "expect": {"tools_called": ["search_faq"], "final_contains": ["30"]},
            "reference_plan": [
                {"thought": "Search the FAQ.", "tool": "search_faq", "params": {"query": "returns"}},
                {"thought": "Answer from the policy.", "is_finish": True, "final_answer": "You can return unused items within 30 days."},
            ],
        },
    ],
}


def starter_spec() -> Dict[str, Any]:
    return copy.deepcopy(STARTER_SPEC)
