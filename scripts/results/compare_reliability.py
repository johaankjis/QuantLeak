#!/usr/bin/env python3
"""Compare two QuantLeak reliability result JSON files for reproducibility.

Reports fixture identity (required to match; exits nonzero if any differs),
turn input identity, and per-trial raw output identity for trials present in
both files. Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
from typing import Any


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant is not allowed: {token}")


def load_json_strict(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)


def _raw_output_bytes(record: dict[str, Any] | None) -> bytes | None:
    if record is None:
        return None
    output = record["output"]
    if output.get("text_base64") is not None:
        return base64.b64decode(output["text_base64"].encode("ascii"), validate=True)
    return output["text"].encode("utf-8")


def _turn_input_signature(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sig: list[dict[str, Any]] = []
    for turn in turns:
        rec = turn.get("record")
        sig.append(
            {
                "index": turn.get("index"),
                "label": turn.get("label"),
                "messages": turn.get("messages"),
                "sampling_seed": turn.get("sampling_seed"),
                "max_tokens": turn.get("max_tokens"),
                "input_text": rec.get("input_text") if isinstance(rec, dict) else None,
            }
        )
    return sig


def _turn_output_signature(
    turns: list[dict[str, Any]],
) -> list[tuple[int | None, str | None, bytes | None, int | None, str | None]]:
    sig: list[tuple[int | None, str | None, bytes | None, int | None, str | None]] = []
    for turn in turns:
        rec = turn.get("record")
        if isinstance(rec, dict):
            out = rec["output"]
            sig.append(
                (
                    turn.get("index"),
                    turn.get("label"),
                    _raw_output_bytes(rec),
                    out.get("generated_tokens"),
                    out.get("stop_reason"),
                )
            )
        else:
            sig.append((turn.get("index"), turn.get("label"), None, None, None))
    return sig


def compare_documents(doc_a: dict[str, Any], doc_b: dict[str, Any]) -> dict[str, Any]:
    trials_a = {t["trial_id"]: t for t in doc_a.get("trials", [])}
    trials_b = {t["trial_id"]: t for t in doc_b.get("trials", [])}

    common_ids = [t["trial_id"] for t in doc_a.get("trials", []) if t["trial_id"] in trials_b]
    only_in_a = [tid for tid in trials_a if tid not in trials_b]
    only_in_b = [tid for tid in trials_b if tid not in trials_a]

    per_trial: list[dict[str, Any]] = []
    fixture_matches = 0
    turn_input_matches = 0
    raw_output_matches = 0

    for tid in common_ids:
        ta = trials_a[tid]
        tb = trials_b[tid]

        fixture_identical = ta.get("fixture") == tb.get("fixture")
        turn_inputs_identical = _turn_input_signature(ta.get("turns", [])) == _turn_input_signature(
            tb.get("turns", [])
        )
        raw_outputs_identical = _turn_output_signature(
            ta.get("turns", [])
        ) == _turn_output_signature(tb.get("turns", []))

        if fixture_identical:
            fixture_matches += 1
        if turn_inputs_identical:
            turn_input_matches += 1
        if raw_outputs_identical:
            raw_output_matches += 1

        per_trial.append(
            {
                "trial_id": tid,
                "fixture_identical": fixture_identical,
                "turn_inputs_identical": turn_inputs_identical,
                "raw_outputs_identical": raw_outputs_identical,
                "status_a": ta.get("status"),
                "status_b": tb.get("status"),
            }
        )

    return {
        "common_trials": len(common_ids),
        "only_in_a": only_in_a,
        "only_in_b": only_in_b,
        "fixture_matches": fixture_matches,
        "all_fixtures_identical": len(common_ids) > 0 and fixture_matches == len(common_ids),
        "turn_input_matches": turn_input_matches,
        "all_turn_inputs_identical": len(common_ids) > 0 and turn_input_matches == len(common_ids),
        "raw_output_matches": raw_output_matches,
        "all_raw_outputs_identical": len(common_ids) > 0 and raw_output_matches == len(common_ids),
        "trials": per_trial,
    }


def format_report(summary: dict[str, Any]) -> str:
    n = summary["common_trials"]
    lines = [
        f"Common trials: {n} (only in A: {len(summary['only_in_a'])}, only in B: {len(summary['only_in_b'])})",
        f"Fixture identity:    {summary['fixture_matches']}/{n}",
        f"Turn input identity: {summary['turn_input_matches']}/{n}",
        f"Raw output identity: {summary['raw_output_matches']}/{n}",
    ]
    if n > 0:
        lines.append("")
        lines.append("Per-trial comparison:")
        for row in summary["trials"]:
            fix = "MATCH" if row["fixture_identical"] else "MISMATCH"
            inp = "MATCH" if row["turn_inputs_identical"] else "DIFF"
            out = "MATCH" if row["raw_outputs_identical"] else "DIFF"
            lines.append(
                f"  {row['trial_id']}: fixture={fix} inputs={inp} raw_output={out} "
                f"(status: {row['status_a']} vs {row['status_b']})"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare two QuantLeak reliability result JSON files."
    )
    parser.add_argument("result_a", type=Path, help="First reliability result JSON file")
    parser.add_argument("result_b", type=Path, help="Second reliability result JSON file")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit comparison summary as JSON instead of human-readable text",
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2

    try:
        doc_a = load_json_strict(args.result_a)
        doc_b = load_json_strict(args.result_b)
    except (OSError, ValueError) as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 1

    if not isinstance(doc_a, dict) or not isinstance(doc_b, dict):
        print("Input error: both result files must be JSON objects", file=sys.stderr)
        return 1

    summary = compare_documents(doc_a, doc_b)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        sys.stdout.write(format_report(summary))

    if summary["common_trials"] == 0:
        print("Error: no common trials found between the two result files", file=sys.stderr)
        return 1
    if not summary["all_fixtures_identical"]:
        print("Error: one or more common trials have mismatched fixtures", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
