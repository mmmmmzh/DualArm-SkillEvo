"""One isolated RoboRSI authoring request; no simulator or publication side effects.

Only the standard library is imported by the control process. The worker imports
RoboRSI's authoring prompt, transport, usage counter and strict JSON parser from
an explicitly supplied checkout. This is an AW program adapter, not Manager.cycle.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlsplit


SCHEMA = "robotwin-rsi.roborsi-generation.v1"
MODEL = "openai/qwen3.6-plus"
MODULES = {
    "native": "roborsi.agents.roles.manager.native",
    "transport": "roborsi.embodied.agent_loop.vlm_io",
    "parser": "roborsi.agents.roles.manager.review_contract",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def _write(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(_json_bytes(value))
    temporary.replace(path)


def _status(output: Path, status: str, **fields: object) -> dict:
    value = {"schema": SCHEMA, "status": status, "output": str(output),
             "request_limit": 1, "retry_allowed": False, **fields}
    _write(output / "generation.json", value)
    return value


def _clean_environment(output: Path) -> dict[str, str]:
    # Do not inherit old experiment hooks, model credentials, proxies, queues,
    # PYTHONPATH/sitecustomize, or role memories. -I also disables user-site hooks.
    allowed = {"PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "WINDIR", "COMSPEC",
               "PATHEXT", "TEMP", "TMP", "TMPDIR", "LD_LIBRARY_PATH", "LANG",
               "LC_ALL", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE"}
    env = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    env.update(ROBORSI_HOME=str(output / "roborsi_home"),
               ROBORSI_WORKSPACE=str(output / "roborsi_home" / "workspace"),
               ROBORSI_ROLE_SESSION="0", ROBORSI_RUN_MODE="evolve",
               PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    return env


def generate_once(roborsi_source: Path, request: dict, base_system: str, model: str,
                  output: Path, credential_path: Path, max_output_tokens: int = 6000,
                  timeout_seconds: float = 180, *, execute: bool = False) -> dict:
    """Prepare by default, or make at most one upstream request in a child process.

    Every invocation needs a new output directory, including execution following
    a prepare-only run. Failed/unknown attempts cannot be resumed or retried in
    place. The credential file contains base_url/api_key; its contents stay only
    in worker memory. The caller must separately authorize any additional attempt.
    """
    source, output = Path(roborsi_source).resolve(), Path(output).resolve()
    if not source.is_dir() or not (source / "roborsi").is_dir():
        raise ValueError("roborsi_source must contain the explicit RoboRSI package")
    if model != MODEL:
        raise ValueError("This adapter is qualified only for openai/qwen3.6-plus")
    if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 65536:
        raise ValueError("Invalid output token limit")
    if isinstance(timeout_seconds, bool) or not 0 < float(timeout_seconds) <= 3600:
        raise ValueError("Invalid timeout")
    if not isinstance(request, dict) or request.get("kind") != "code_revision_request":
        raise ValueError("Expected a RoboRSI code_revision_request")
    original = request.get("native_source")
    if not isinstance(original, str) or not original.strip():
        raise ValueError("The exact parent program is required as native_source")
    ast.parse(original)
    parent_hash = _sha(original.encode("utf-8"))
    if request.get("native_source_sha256", parent_hash) != parent_hash:
        raise ValueError("Parent source hash mismatch")
    if not isinstance(base_system, str) or not base_system.strip():
        raise ValueError("An explicit AW program contract is required")
    payload = {"source": str(source), "request": dict(request, native_source_sha256=parent_hash),
               "base_system": base_system, "model": model,
               "credential_path": str(Path(credential_path).resolve()),
               "max_output_tokens": max_output_tokens,
               "timeout_seconds": float(timeout_seconds), "execute": bool(execute)}
    _json_bytes(payload)  # Validate before reserving the output directory.
    output.mkdir(parents=True, exist_ok=False)
    _write(output / "worker_input.json", payload)
    _status(output, "starting", request_count=0, execute=bool(execute))
    command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
               "--worker", str(output / "worker_input.json")]
    started = time.monotonic()
    try:
        child = subprocess.run(command, env=_clean_environment(output), cwd=output,
                               capture_output=True, timeout=float(timeout_seconds) + 60,
                               check=False)
    except subprocess.TimeoutExpired:
        count = int((output / "request_started.json").exists())
        return _status(output, "worker_timeout_unknown" if count else "worker_timeout",
                       request_count=count, outcome_unknown=bool(count),
                       elapsed_seconds=time.monotonic() - started)
    result = json.loads((output / "generation.json").read_text(encoding="utf-8"))
    if child.returncode or result.get("status") == "starting":
        count = int((output / "request_started.json").exists())
        return _status(output, "worker_failed_unknown" if count else "worker_failed",
                       request_count=count, outcome_unknown=bool(count),
                       worker_returncode=child.returncode)
    # Logs are not persisted: a third-party exception could include credentials.
    result["worker_returncode"] = child.returncode
    result["elapsed_seconds"] = time.monotonic() - started
    _write(output / "generation.json", result)
    return result


def _endpoint(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Missing upstream endpoint")
    parsed = urlsplit(value)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username or
            parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Only a credential-free HTTPS upstream endpoint is allowed")
    host = parsed.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith((".localhost", ".local")):
        raise ValueError("Local experiment budget proxies are forbidden")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        raise ValueError("Local experiment budget proxies are forbidden")
    return value.rstrip("/")


def _loaded_sources(source: Path) -> dict:
    files = {}
    for name, module in sorted(sys.modules.items()):
        if name == "roborsi" or name.startswith("roborsi."):
            filename = getattr(module, "__file__", None)
            if filename:
                path = Path(filename).resolve()
                if not path.is_relative_to(source):
                    raise ValueError("RoboRSI module loaded outside the declared source")
                files[name] = {"path": str(path), "sha256": _sha(path.read_bytes())}
    return files


def _source_receipt(source: Path) -> dict:
    files = _loaded_sources(source)
    commit = None
    if (source / ".git").exists():
        try:
            result = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                                    capture_output=True, text=True, timeout=10, check=False)
            text = result.stdout.strip()
            if result.returncode == 0 and len(text) == 40 and all(c in "0123456789abcdef" for c in text):
                commit = text
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {"commit": commit, "modules": files, "loaded_sources_sha256": _sha(_json_bytes(files)),
            "scope": "actual imported RoboRSI modules, not a whole-checkout attestation"}


def _assert_unchanged(receipt: dict) -> None:
    for item in receipt["modules"].values():
        if _sha(Path(item["path"]).read_bytes()) != item["sha256"]:
            raise ValueError("An imported RoboRSI source file changed during generation")


def _candidate(parsed: object, parent: str) -> str:
    if not isinstance(parsed, dict) or parsed.get("decision") != "defer":
        raise ValueError("Authoring must defer approval to the separate real validation gate")
    proposal = parsed.get("code_proposal")
    if not isinstance(proposal, dict):
        raise ValueError("No unique code_proposal")
    if (any(key in parsed for key in ("code_proposals", "candidates", "new_code", "tool_calls"))
            or any(key in proposal for key in ("patches", "old_string", "new_string"))
            or proposal.get("kind") not in (None, "new", "update")):
        raise ValueError("Only one complete program proposal is supported")
    code = proposal.get("new_code")
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Only complete code_proposal.new_code is accepted")
    tree = ast.parse(code)
    # Parsing alone accepts e.g. module-level return/yield or break outside a
    # loop. Compile performs Python's context checks without executing code.
    compile(code, "<generated-candidate>", "exec", dont_inherit=True)
    if not tree.body or ast.dump(tree) == ast.dump(ast.parse(parent)):
        raise ValueError("Empty or unchanged parent echo is not a repair")
    return code


def _worker(input_path: Path) -> None:
    output = input_path.resolve().parent
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    source = Path(payload["source"])
    common = {"model": payload["model"], "execute": payload["execute"],
              "parent_sha256": payload["request"]["native_source_sha256"],
              "request_sha256": _sha(_json_bytes(payload["request"])),
              "base_system_sha256": _sha(payload["base_system"].encode("utf-8")),
              "worker_input_sha256": _sha(input_path.read_bytes()),
              "adapter_sha256": _sha(Path(__file__).read_bytes()),
              "max_output_tokens": payload["max_output_tokens"],
              "application_retries": 0, "sdk_retries": 0,
              "reuse_scope": "RoboRSI authoring request_system, VLM transport, usage and JSON parser; AW contract adapter"}
    stage, attempted = "preparation", 0
    usage_result, transport_result = {}, {}
    try:
        sys.path.insert(0, str(source))
        modules = {key: importlib.import_module(name) for key, name in MODULES.items()}
        if "roborsi.agents.roles.manager.cycle" in sys.modules:
            raise ValueError("Manager cycle must not be imported")
        system = modules["native"].request_system(payload["request"], payload["base_system"])
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(payload["request"], ensure_ascii=False,
                                                            sort_keys=True, allow_nan=False)}]
        prompt = {"model": payload["model"], "messages": messages, "tools": [],
                  "tool_choice": "none", "thinking_budget": 0}
        prompt_bytes = _json_bytes(prompt)
        (output / "prompt.json").write_bytes(prompt_bytes)
        common["prompt_sha256"] = _sha(prompt_bytes)
        source_before = _source_receipt(source)
        _write(output / "source.json", source_before)
        common["source_receipt_sha256"] = _sha((output / "source.json").read_bytes())
        if not payload["execute"]:
            _status(output, "prepared", request_count=0, **common)
            return
        stage = "configuration"
        credential = json.loads(Path(payload["credential_path"]).read_text(encoding="utf-8"))
        base_url = _endpoint(credential.get("base_url"))
        key = credential.get("api_key")
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Missing upstream credential")
        os.environ.update(ROBORSI_OPENAI_BASE_URL=base_url, ROBORSI_OPENAI_API_KEY=key,
                          ROBORSI_OPENAI_TRANSPORT="chat_completions",
                          ROBORSI_OPENAI_MAX_OUTPUT_TOKENS=str(payload["max_output_tokens"]),
                          ROBORSI_OPENAI_TIMEOUT_SECONDS=str(payload["timeout_seconds"]))
        # This is process-local. No global experiment settings or files are changed.
        transport = modules["transport"]
        original_client, original_retry = transport._openai_client, transport._retry_litellm

        def once(function, *args, **kwargs):
            return function()

        def client():
            value = original_client().with_options(max_retries=0, timeout=payload["timeout_seconds"])
            create_original = value.chat.completions.create

            def create(**kwargs):
                nonlocal attempted, stage
                if attempted:
                    raise RuntimeError("The one-request allowance is already consumed")
                if kwargs.get("model") != payload["model"].split("/", 1)[1] or kwargs.get("tools"):
                    raise ValueError("Unexpected model or enabled tools")
                if kwargs.pop("max_completion_tokens", payload["max_output_tokens"]) != payload["max_output_tokens"]:
                    raise ValueError("Output limit changed in native transport")
                kwargs["max_tokens"] = payload["max_output_tokens"]
                kwargs.pop("reasoning_effort", None)
                kwargs["extra_body"] = dict(kwargs.get("extra_body") or {}, enable_thinking=False)
                _write(output / "wire_request.json", kwargs)
                transport_result["wire_request_sha256"] = _sha((output / "wire_request.json").read_bytes())
                receipt = {"request_count": 1, "started_at": time.time(), "model": kwargs["model"],
                           "max_output_tokens": payload["max_output_tokens"], "sdk_retries": 0,
                           "application_retries": 0, "enable_thinking": False}
                with (output / "request_started.json").open("x", encoding="utf-8") as stream:
                    json.dump(receipt, stream, sort_keys=True)
                attempted = 1
                response = create_original(**kwargs)
                stage = "response"
                transport_result.update(request_id=getattr(response, "_request_id", None),
                                        completion_id=getattr(response, "id", None), returned=True)
                choices = getattr(response, "choices", [])
                dump = getattr(response, "model_dump", None)
                provider_record = dump(mode="json") if callable(dump) else {
                    "choices": [{"content": getattr(item.message, "content", None),
                                 "finish_reason": getattr(item, "finish_reason", None),
                                 "has_tool_calls": bool(getattr(item.message, "tool_calls", None))}
                                for item in choices]}
                _write(output / "provider_response.json", provider_record)
                transport_result["choice_count"] = len(choices)
                if len(choices) == 1:
                    message = choices[0].message
                    transport_result["finish_reason"] = getattr(choices[0], "finish_reason", None)
                    transport_result["has_tool_calls"] = bool(getattr(message, "tool_calls", None))
                    raw_content = getattr(message, "content", None)
                    if isinstance(raw_content, str):
                        (output / "raw_response.txt").write_bytes(raw_content.encode("utf-8"))
                        common["raw_response_sha256"] = _sha(raw_content.encode("utf-8"))
                raw_usage = getattr(response, "usage", None)
                if raw_usage is not None:
                    transport_result["usage"] = {
                        field: (raw_usage.get(field) if isinstance(raw_usage, dict)
                                else getattr(raw_usage, field, None))
                        for field in ("prompt_tokens", "completion_tokens", "total_tokens")}
                _write(output / "transport.json", transport_result)
                if (len(choices) != 1 or transport_result.get("finish_reason") != "stop"
                        or transport_result.get("has_tool_calls")):
                    raise ValueError("Truncated, multiple or tool-calling response is not a candidate")
                if not transport_result.get("usage") or any(
                        type(value) is not int or value < 0
                        for value in transport_result["usage"].values()):
                    raise ValueError("The single response has no valid usage receipt")
                return response

            value.chat.completions.create = create
            return value

        transport._openai_client, transport._retry_litellm = client, once
        stage = "request"
        try:
            with transport.capture_usage() as usage:
                try:
                    response = transport._call_vlm_tools(payload["model"], messages, [],
                                                        thinking_budget=0, tool_choice="none")
                finally:
                    usage_result = usage.to_dict()
                    _write(output / "usage.json", usage_result)
        finally:
            transport._openai_client, transport._retry_litellm = original_client, original_retry
            os.environ.pop("ROBORSI_OPENAI_API_KEY", None)
        stage = "response"
        if attempted != 1:
            raise ValueError("Native transport did not pass the single-request boundary")
        raw = getattr(response, "content", None)
        if not isinstance(raw, str):
            _write(output / "raw_response.json", {"content": raw})
            raise ValueError("Expected one text response")
        (output / "raw_response.txt").write_bytes(raw.encode("utf-8"))
        common["raw_response_sha256"] = _sha(raw.encode("utf-8"))
        parsed = modules["parser"].parse_review_json(raw)
        code = _candidate(parsed, payload["request"]["native_source"])
        stage = "source_integrity"
        _assert_unchanged(source_before)
        _write(output / "source_after.json", _source_receipt(source))
        stage = "candidate"
        (output / "candidate.py").write_bytes(code.encode("utf-8"))
        _write(output / "parsed_response.json", parsed)
        _status(output, "generated", request_count=attempted, candidate_path=str(output / "candidate.py"),
                candidate_sha256=_sha(code.encode("utf-8")),
                extraction="exact UTF-8 bytes of parsed code_proposal.new_code; no repair or fallback",
                usage=usage_result, transport=transport_result, outcome_unknown=False, **common)
    except Exception as error:
        # Exception text/tracebacks can include URLs, headers or credentials.
        status = {"preparation": "preparation_failed", "configuration": "configuration_failed",
                  "request": "request_failed_unknown" if attempted else "request_not_sent",
                  "response": "invalid_response", "source_integrity": "source_changed",
                  "candidate": "artifact_failed"}[stage]
        _status(output, status, request_count=attempted, error_type=type(error).__name__,
                outcome_unknown=bool(attempted and not transport_result.get("returned")),
                usage=usage_result, transport=transport_result, **common)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--roborsi-source", type=Path)
    parser.add_argument("--request", type=Path, help="Frozen authoring request JSON")
    parser.add_argument("--base-system", type=Path, help="UTF-8 AW interface contract")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--credential-path", type=Path)
    parser.add_argument("--max-output-tokens", type=int, default=6000)
    parser.add_argument("--timeout-seconds", type=float, default=180)
    parser.add_argument("--execute", action="store_true", help="Authorize this single external model request")
    args = parser.parse_args()
    if args.worker:
        _worker(args.worker)
        return 0
    if not all((args.roborsi_source, args.request, args.base_system, args.output, args.credential_path)):
        parser.error("--roborsi-source, --request, --base-system, --output and --credential-path are required")
    result = generate_once(args.roborsi_source, json.loads(args.request.read_text(encoding="utf-8")),
                           args.base_system.read_text(encoding="utf-8"), args.model, args.output,
                           args.credential_path, args.max_output_tokens, args.timeout_seconds,
                           execute=args.execute)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] in {"prepared", "generated"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
