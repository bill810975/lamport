"""``lamport legal``: which splits an engine accepts, and why not (engine profiles §8).

The verdicts come from the Rust evaluator (``_core.legality``): each engine's profile, or its
hand-coded rules for an engine without one. This module only renders them.
"""

from __future__ import annotations

import json
from typing import Any

from lamport import _core


def legality(config: str, engines: list[str], devices: int) -> dict[str, Any]:
    """The ``legality-v1`` document for one model, a device count and some engines."""
    doc: dict[str, Any] = json.loads(_core.legality(config, engines, devices))
    return doc


def _split(s: dict[str, Any]) -> str:
    return f"tp{s['tp']} dp{s['dp']} pp{s['pp']}" + (" ep" if s["ep"] else "")


def render(doc: dict[str, Any], explain: bool = False) -> str:
    """A table: one row per split, one column per engine; with ``explain``, each refused
    split's rules, sources, nearest legal split and model counterfactuals."""
    engines = list(doc["engines"])
    head = ", ".join(f"{e}: {doc['engines'][e]['profile'] or 'hand-coded rules'}" for e in engines)
    lines = [f"{doc['model']} on {doc['devices']} devices ({head})", ""]
    rows = [doc["engines"][e]["splits"] for e in engines]
    width = max((len(_split(v["split"])) for v in rows[0]), default=5) + 2
    lines.append("split".ljust(width) + "  ".join(e.ljust(24) for e in engines).rstrip())
    for i, v in enumerate(rows[0]):
        cells = []
        for r in rows:
            refusals = r[i]["refusals"]
            cells.append(
                "legal" if not refusals else "refused: " + ", ".join(x["rule"] for x in refusals)
            )
        lines.append(
            _split(v["split"]).ljust(width) + "  ".join(c.ljust(24) for c in cells).rstrip()
        )
        if not explain:
            continue
        for e, r in zip(engines, rows, strict=True):
            verdict = r[i]
            for x in verdict["refusals"]:
                where = f" on {x['module']}" if x["module"] else ""
                lines.append(f"    {e}: {x['rule']}{where}: {x['source']}")
            if verdict.get("nearest"):
                n = verdict["nearest"]
                extra = (
                    ""
                    if n["tp"] * n["dp"] * n["pp"] == doc["devices"]
                    else (f" ({n['tp'] * n['dp'] * n['pp']} devices)")
                )
                lines.append(f"    {e}: nearest legal split: {_split(n)}{extra}")
            for c in verdict.get("counterfactuals", []):
                alts = " or ".join(str(x) for x in (c["below"], c["above"]) if x is not None)
                if alts:
                    lines.append(
                        f"    {e}: {c['rule']} would hold with {c['field']} = {alts}"
                        f" (model has {c['value']})"
                    )
    return "\n".join(lines) + "\n"
