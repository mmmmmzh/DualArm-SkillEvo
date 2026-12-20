"""Offline recovery fixtures, including bad narrative and intact code objects."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from rsi_loop.response_recovery import extract_code_proposal, materialize_recovered_candidate


PARENT = "GRIP_RAISE = 0.06\nRELEASE_UP = 0.06\nLIFT_MIN = 0.04\n"
CODE = "GRIP_RAISE = 0.08\nRELEASE_UP = 0.04\nLIFT_MIN = 0.04\n"
POLICY = {"generated_strict": True, "generated_profile": "bin-motion-parameters-v1",
          "allowed_sites": ["assignment:GRIP_RAISE", "assignment:RELEASE_UP"]}
TEST_TMP = Path(__file__).resolve().parents[1] / "runs" / "test-tmp"


def local_temp():
    TEST_TMP.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="response-recovery-", dir=TEST_TMP)


def response(code=CODE, bad_reason=True, **fields):
    proposal = {"name": "put_bottles_dustbin", "kind": "update", "category": "program/robotwin",
                "new_code": code, "rationale": "Test a motion hypothesis; no success claim."}
    proposal.update(fields)
    reason = '"诊断: instructions say "Refine from the actual tested failure"; hypothesis only."' if bad_reason else json.dumps("诊断: hypothesis only", ensure_ascii=False)
    return '{\n  "decision": "defer",\n  "reason": ' + reason + ',\n  "code_proposal": ' + json.dumps(proposal, ensure_ascii=False) + '\n}'


class ResponseRecoveryTests(unittest.TestCase):
    def test_accepts_only_intact_proposal_from_bad_reason(self):
        raw = response()
        with self.assertRaises(json.JSONDecodeError):
            json.loads(raw)
        self.assertEqual(extract_code_proposal(raw)["new_code"], CODE)
        self.assertEqual(extract_code_proposal(response(bad_reason=False))["new_code"], CODE)
        valid = json.loads(response(bad_reason=False))
        valid["reason"] = 'A valid quoted "key": explanation.'
        self.assertEqual(extract_code_proposal(json.dumps(valid, ensure_ascii=False, indent=2))["new_code"], CODE)

    def test_rejects_repeated_anchor_other_fields_decision_and_suffix(self):
        raw = response()
        variants = [raw + '\n  "code_proposal": {}', raw + '\n{}', raw[:-1] + ', "extra": 1}',
                    raw.replace('"decision": "defer"', '"decision": "approve"'),
                    raw.replace('  "reason":', '  "decision": "defer",\n  "reason":'),
                    raw.replace('  "code_proposal":', '  "extra": 1,\n  "code_proposal":'),
                    raw.replace('  "code_proposal":', ' "code_proposal":')]
        for variant in variants:
            with self.subTest(variant=variant[:90]):
                with self.assertRaises(ValueError):
                    extract_code_proposal(variant)

    def test_rejects_duplicate_keys_nan_bad_strings_or_wrong_field_types(self):
        raw = response()
        variants = [raw.replace('"kind": "update"', '"kind": "update", "kind": "update"'),
                    raw.replace('"rationale": "Test a motion hypothesis; no success claim."', '"rationale": NaN'),
                    raw.replace('"rationale": "Test a motion hypothesis; no success claim."', '"rationale": Infinity'),
                    raw.replace('"new_code": ', '"new_code": "unterminated '),
                    response(new_code=None), response(rationale=12), response(name=""),
                    response(category="base/libero"), response(kind="patch"), response(extra={})]
        for variant in variants:
            with self.subTest(variant=variant[-120:]):
                with self.assertRaises(ValueError):
                    extract_code_proposal(variant)

    def test_compiles_without_executing_and_rejects_compiler_errors(self):
        # This would raise if executed. Extraction only compiles it.
        self.assertIn("raise", extract_code_proposal(response(code="raise RuntimeError('never execute')\n"))["new_code"])
        for code in ("return 1\n", "def f():\n    break\n", "x = '\n", "x = '\ud800'\n"):
            with self.subTest(code=repr(code)):
                with self.assertRaises(ValueError):
                    extract_code_proposal(response(code=code))

    def test_materialization_binds_utf8_span_and_leaves_original_files_untouched(self):
        with local_temp() as folder:
            root = Path(folder)
            raw_path, parent_path = root / "raw_response.txt", root / "parent.py"
            raw_bytes = response().encode("utf-8")
            raw_path.write_bytes(raw_bytes)
            parent_path.write_bytes(PARENT.encode("utf-8"))
            generation = root / "generation.json"
            generation.write_bytes(b'{"status":"invalid_response"}\n')
            record = materialize_recovered_candidate(raw_path, parent_path, POLICY, root / "recovery")
            self.assertFalse(record["outer_json_valid"])
            self.assertEqual(record["raw_sha256"], hashlib.sha256(raw_bytes).hexdigest())
            self.assertEqual(record["candidate_sha256"], hashlib.sha256(CODE.encode()).hexdigest())
            span = record["proposal_span_utf8"]
            proposal = json.loads(raw_bytes[span["start"]:span["end"]])
            self.assertEqual(proposal["new_code"].encode(), (root / "recovery/candidate.py").read_bytes())
            self.assertEqual(raw_path.read_bytes(), raw_bytes)
            self.assertEqual(generation.read_bytes(), b'{"status":"invalid_response"}\n')
            self.assertEqual(set(path.name for path in (root / "recovery").iterdir()),
                             {"candidate.py", "proposal.json", "recovery.json"})
            with self.assertRaises(FileExistsError):
                materialize_recovered_candidate(raw_path, parent_path, POLICY, root / "recovery")

    def test_materialization_rejects_echo_comments_only_and_outside_scope(self):
        with local_temp() as folder:
            root = Path(folder)
            raw_path, parent_path = root / "raw_response.txt", root / "parent.py"
            parent_path.write_text(PARENT, encoding="utf-8")
            for index, code in enumerate((PARENT, "# comment\n" + PARENT, CODE.replace("LIFT_MIN = 0.04", "LIFT_MIN = 0.0"))):
                with self.subTest(code=code):
                    raw_path.write_text(response(code=code), encoding="utf-8")
                    output = root / f"reject-{index}"
                    with self.assertRaises(ValueError):
                        materialize_recovered_candidate(raw_path, parent_path, POLICY, output)
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
