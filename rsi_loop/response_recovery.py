"""Extract an intact proposal without repairing narrative or generated code.

The deliberately narrow envelope is decision, reason, then one two-space-indented
code_proposal field. Only the reason may be malformed. This offline recovery is
separate from the original generation verdict and never calls a model or code.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re

from .review import review_program


_ANCHOR = re.compile(r'(?m)^  "code_proposal":\s*')
_PREFIX = re.compile(r'\A\s*\{\s*"decision"\s*:\s*"defer"\s*,\s*"reason"\s*:\s*"[\s\S]*"\s*,\s*\Z')
_KEYLIKE = re.compile(r'"([^"\r\n]*)"\s*:')
_FIELDS = {"name", "kind", "category", "new_code", "rationale"}


def _unique_pairs(items):
    value = {}
    for key, item in items:
        if key in value:
            raise ValueError("Duplicate JSON key: " + key)
        value[key] = item
    return value


def _nonfinite(value):
    raise ValueError("Non-finite JSON constant: " + value)


def _extract(raw: str) -> tuple[dict, dict]:
    if not isinstance(raw, str) or not raw:
        raise ValueError("Expected original UTF-8 response text")
    try:
        raw_bytes = raw.encode("utf-8")
    except UnicodeError as error:
        raise ValueError("Response is not valid UTF-8 text") from error
    anchors = list(_ANCHOR.finditer(raw))
    if len(anchors) != 1:
        raise ValueError("Expected exactly one code_proposal line anchor")
    anchor = anchors[0]
    prefix = raw[:anchor.start()]
    decoder = json.JSONDecoder(object_pairs_hook=_unique_pairs, parse_constant=_nonfinite)
    try:
        outer = decoder.decode(raw)
    except json.JSONDecodeError:
        outer_valid = False
    else:
        if (not isinstance(outer, dict) or set(outer) != {"decision", "reason", "code_proposal"} or
                outer["decision"] != "defer" or not isinstance(outer["reason"], str)):
            raise ValueError("Unexpected outer response contract")
        outer_valid = True
    if (_PREFIX.fullmatch(prefix) is None or
            (not outer_valid and _KEYLIKE.findall(prefix) != ["decision", "reason"])):
        raise ValueError("Only decision=defer and one narrative reason may precede the proposal")
    try:
        proposal, end = decoder.raw_decode(raw, anchor.end())
    except (json.JSONDecodeError, UnicodeError) as error:
        raise ValueError("The proposal object itself is not intact strict JSON") from error
    if raw[end:].strip() != "}":
        raise ValueError("Only the closing outer brace may follow the proposal")
    if not isinstance(proposal, dict) or set(proposal) != _FIELDS:
        raise ValueError("Proposal must contain exactly name/kind/category/new_code/rationale")
    for key in _FIELDS:
        if not isinstance(proposal[key], str) or not proposal[key].strip():
            raise ValueError("Proposal field must be a nonempty string: " + key)
        try:
            proposal[key].encode("utf-8")
        except UnicodeError as error:
            raise ValueError("Proposal field is not valid UTF-8: " + key) from error
    if proposal["kind"] not in ("new", "update") or proposal["category"] != "program/robotwin":
        raise ValueError("Unsupported program proposal kind/category")
    try:
        compile(proposal["new_code"], "<recovered-model-candidate>", "exec", dont_inherit=True)
    except (SyntaxError, UnicodeError, ValueError) as error:
        raise ValueError("Recovered new_code does not compile") from error
    if outer_valid and outer["code_proposal"] != proposal:
        raise ValueError("Decoded proposal disagrees with the original outer response")
    return proposal, {
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(), "raw_utf8_bytes": len(raw_bytes),
        "proposal_span_utf8": {"start": len(raw[:anchor.end()].encode("utf-8")),
                               "end": len(raw[:end].encode("utf-8"))},
        "span_convention": "zero-based proposal object bytes; start inclusive, end exclusive",
        "outer_json_valid": outer_valid,
        "extraction_kind": ("strict_unique_code_proposal_from_outer_json" if outer_valid else
                            "strict_unique_code_proposal_ignoring_malformed_outer_reason"),
    }


def extract_code_proposal(raw: str) -> dict:
    """Return one strict proposal; ignore only a malformed outer reason string."""
    proposal, _ = _extract(raw)
    return proposal


class _Source:
    def __init__(self, text: str):
        self.text = text

    def read_text(self, **kwargs):
        return self.text


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def materialize_recovered_candidate(raw_path, parent_path, policy: dict, output) -> dict:
    """Write only a new recovery directory; leave original generation untouched."""
    if not isinstance(policy, dict):
        raise ValueError("A frozen review policy is required")
    raw_path, parent_path, output = Path(raw_path).resolve(), Path(parent_path).resolve(), Path(output).resolve()
    raw_bytes, parent_bytes = raw_path.read_bytes(), parent_path.read_bytes()
    try:
        raw, parent = raw_bytes.decode("utf-8"), parent_bytes.decode("utf-8")
    except UnicodeError as error:
        raise ValueError("Raw response and parent must be UTF-8") from error
    proposal, metadata = _extract(raw)
    code = proposal["new_code"]
    if ast.dump(ast.parse(parent)) == ast.dump(ast.parse(code)):
        raise ValueError("Recovered proposal is an unchanged parent echo")
    review = review_program(_Source(parent), _Source(code), policy)
    if not review["passed"]:
        raise ValueError("Recovered proposal failed frozen static review: " + str(review))
    if raw_path.read_bytes() != raw_bytes or parent_path.read_bytes() != parent_bytes:
        raise ValueError("Recovery input changed during inspection")
    candidate_bytes = code.encode("utf-8")
    record = {"schema": "robotwin-rsi.response-recovery.v1", "status": "recovered_candidate",
              **metadata, "raw_path": str(raw_path), "parent_path": str(parent_path),
              "parent_sha256": hashlib.sha256(parent_bytes).hexdigest(),
              "candidate_path": str(output / "candidate.py"), "candidate_utf8_bytes": len(candidate_bytes),
              "candidate_sha256": hashlib.sha256(candidate_bytes).hexdigest(),
              "policy_sha256": hashlib.sha256(_json_bytes(policy)).hexdigest(), "static_review": review,
              "code_source": "Exact decoded JSON string code_proposal.new_code, re-encoded as UTF-8; no code changes",
              "original_generation_record_untouched": True,
              "scope": "Offline extraction and static review only; no API, code execution or physical validation"}
    output.mkdir(parents=True, exist_ok=False)
    for name, content in (("candidate.py", candidate_bytes), ("proposal.json", _json_bytes(proposal)),
                          ("recovery.json", _json_bytes(record))):
        with (output / name).open("xb") as stream:
            stream.write(content)
    return record
