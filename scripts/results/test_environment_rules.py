from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
import compat
import environment_rules as er


def make_environment(doc: dict, backend: str = "cpu") -> dict:
    """A normative fixture environment, rebuilt to agree with doc."""
    cases = json.loads(
        (ROOT / "tests/fixtures/environment/compatibility-cases.json").read_text("utf-8")
    )["cases"]
    case = next(c for c in cases if c["name"] == f"identical_{backend}")
    environment = copy.deepcopy(case["recorded"]["environment"])
    environment["build"].update(
        source_revision=doc["quantleak"]["git_revision"],
        source_dirty=doc["quantleak"]["git_dirty"],
        compiler=doc["quantleak"]["compiler"],
        build_type=doc["quantleak"]["build_type"],
        llama_cpp_revision=doc["llama_cpp"]["revision"],
    )
    return environment


class EnvironmentRuleTests(unittest.TestCase):
    def test_field_tables_match_the_comparison(self) -> None:
        strict = {f"environment.{k}": v for k, v in er.STRICT_FIELDS.items()}
        strict["environment"] = ("fingerprint_version",)
        strict["resolved_execution"] = er.RESOLVED_EXECUTION_FIELDS
        self.assertEqual(strict, compat.STRICT)
        self.assertEqual(
            {f"environment.{k}": v for k, v in er.RECORDED_CHANGE_FIELDS.items()},
            compat.RECORDED,
        )


if __name__ == "__main__":
    unittest.main()
