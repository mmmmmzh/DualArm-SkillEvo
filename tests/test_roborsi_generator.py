"""CPU-only contract tests with a fake RoboRSI package and fake SDK boundary."""
import ast
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rsi_loop.roborsi_generator import MODEL, _endpoint, generate_once


FAKE_NATIVE = '''
import json
import os
from pathlib import Path
def request_system(proposal, base_system):
    out = Path(os.environ['ROBORSI_HOME']).parent
    (out / 'native_called.json').write_text(json.dumps({'kind': proposal['kind'],
        'paper_present': any(k.startswith('ROBORSI_PAPER') for k in os.environ),
        'pythonpath_present': 'PYTHONPATH' in os.environ,
        'proxy_present': 'HTTPS_PROXY' in os.environ,
        'home': os.environ['ROBORSI_HOME']}))
    return base_system + '\\nNATIVE AUTHORING STAGE'
'''

FAKE_PARSER = '''
import json
def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate')
        result[key] = value
    return result
def parse_review_json(raw):
    return json.loads(raw, object_pairs_hook=unique)
'''

FAKE_TRANSPORT = '''
import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
OUT = Path(os.environ['ROBORSI_HOME']).parent
SOURCE = Path(__file__).resolve().parents[2]
def mode():
    return (SOURCE / 'fixture_mode').read_text()
class Usage:
    def to_dict(self):
        return {'prompt_tokens': 10, 'completion_tokens': 20, 'total_tokens': 30}
@contextmanager
def capture_usage():
    (OUT / 'capture_called').write_text('yes')
    yield Usage()
class FakeClient:
    def __init__(self):
        self.chat = NS(completions=NS(create=self.create))
    def with_options(self, **kwargs):
        (OUT / 'client_options.json').write_text(json.dumps(kwargs))
        return self
    def create(self, **kwargs):
        path = OUT / 'actual_calls.json'
        count = json.loads(path.read_text()) if path.exists() else 0
        path.write_text(json.dumps(count + 1))
        (OUT / 'wire.json').write_text(json.dumps(kwargs))
        if mode() in ('timeout', '429'):
            raise TimeoutError('DO_NOT_LOG_SECRET ' + os.environ['ROBORSI_OPENAI_API_KEY'])
        raw = json.dumps({'decision': 'defer', 'code_proposal': {'kind': 'update', 'new_code': 'x = 2\\n'}})
        if mode() == 'duplicate':
            raw = '{"decision":"defer","code_proposal":{"new_code":"x=2"},"code_proposal":{"new_code":"x=3"}}'
        if mode() == 'echo':
            raw = json.dumps({'decision': 'defer', 'code_proposal': {'new_code': '# echoed parent\\nx=1\\n'}})
        if mode() == 'syntax':
            raw = json.dumps({'decision': 'defer', 'code_proposal': {'new_code': 'def broken('}})
        if mode() in ('module_return', 'module_yield', 'loop_break'):
            code = {'module_return': 'return 1', 'module_yield': 'yield 1', 'loop_break': 'break'}[mode()]
            raw = json.dumps({'decision': 'defer', 'code_proposal': {'new_code': code}})
        if mode() == 'patch':
            raw = json.dumps({'decision': 'defer', 'code_proposal': {'patches': [], 'new_code': 'x=2'}})
        if mode() == 'missing':
            raw = json.dumps({'decision': 'defer', 'new_code': 'x=2'})
        if mode() == 'multiple_json':
            raw += raw
        message = NS(content=raw, tool_calls=[{'name': 'bad'}] if mode() == 'tools' else None)
        choice = NS(message=message, finish_reason='length' if mode() == 'length' else 'stop')
        usage = None if mode() == 'no_usage' else NS(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        if mode() == 'mutate':
            native = SOURCE / 'agents/roles/manager/native.py'
            native.write_text(native.read_text() + '\\n# changed during request\\n')
        return NS(choices=[choice, choice] if mode() == 'multi_choice' else [choice],
                  usage=usage, _request_id='fake-request-1', id='fake-completion-1')
def _openai_client():
    return FakeClient()
def _retry_litellm(function, attempts=4):
    last = None
    for _ in range(attempts):
        try:
            return function()
        except Exception as error:
            last = error
    raise last
def _call_vlm_tools(model, messages, tools, thinking_budget=0, tool_choice=None, prefill=None):
    (OUT / 'dispatcher.json').write_text(json.dumps({'model': model, 'tools': tools,
        'thinking_budget': thinking_budget, 'tool_choice': tool_choice}))
    def call():
        response = _openai_client().chat.completions.create(model=model.split('/', 1)[1],
            messages=messages, tools=tools or None, tool_choice=None,
            max_completion_tokens=int(os.environ['ROBORSI_OPENAI_MAX_OUTPUT_TOKENS']),
            reasoning_effort='low')
        return response.choices[0].message
    value = _retry_litellm(call)
    if mode() == 'double':
        return _retry_litellm(call)
    return value
'''


class RoboRSIGeneratorTests(unittest.TestCase):
    def setUp(self):
        test_base = Path(__file__).resolve().parents[1] / "runs"
        test_base.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="rsi generator ", dir=test_base)
        self.root = Path(self.temp.name)
        self.source = self.root / "fake source"
        files = {
            "roborsi/agents/roles/manager/native.py": FAKE_NATIVE,
            "roborsi/agents/roles/manager/review_contract.py": FAKE_PARSER,
            "roborsi/embodied/agent_loop/vlm_io.py": FAKE_TRANSPORT,
        }
        for relative, text in files.items():
            path = self.source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            folder = path.parent
            while folder != self.source:
                (folder / "__init__.py").write_text("", encoding="utf-8")
                folder = folder.parent
        self.mode = self.source / "roborsi/fixture_mode"
        self.mode.write_text("ok")
        self.credential = self.root / "credential.json"
        self.credential.write_text(json.dumps({"base_url": "https://example.invalid/v1",
                                               "api_key": "NOT_A_REAL_KEY_123"}))
        self.request = {"kind": "code_revision_request", "native_source": "x = 1\n",
                        "revision_request": "Repair only from the observed natural failure"}
        self.counter = 0

    def tearDown(self):
        self.temp.cleanup()

    def run_generator(self, *, execute=True, **kwargs):
        self.counter += 1
        out = self.root / f"generation {self.counter}"
        result = generate_once(self.source, self.request, "AW program contract", MODEL, out,
                               self.credential, max_output_tokens=6000, timeout_seconds=15,
                               execute=execute, **kwargs)
        return result, out

    def test_prepare_never_reads_credentials_or_consumes_a_request(self):
        self.credential.unlink()
        result, out = self.run_generator(execute=False)
        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["request_count"], 0)
        self.assertTrue((out / "prompt.json").is_file())
        self.assertFalse((out / "request_started.json").exists())
        self.assertFalse((out / "actual_calls.json").exists())

    def test_single_native_chain_qwen_conversion_and_exact_candidate_provenance(self):
        result, out = self.run_generator()
        self.assertEqual(result["status"], "generated", result)
        self.assertEqual(json.loads((out / "actual_calls.json").read_text()), 1)
        self.assertTrue((out / "capture_called").exists())
        dispatcher = json.loads((out / "dispatcher.json").read_text())
        self.assertEqual(dispatcher["tools"], [])
        self.assertEqual(dispatcher["tool_choice"], "none")
        options = json.loads((out / "client_options.json").read_text())
        self.assertEqual(options["max_retries"], 0)
        wire = json.loads((out / "wire.json").read_text())
        self.assertNotIn("max_completion_tokens", wire)
        self.assertNotIn("reasoning_effort", wire)
        self.assertEqual(wire["max_tokens"], 6000)
        self.assertIs(wire["extra_body"]["enable_thinking"], False)
        raw = (out / "raw_response.txt").read_bytes()
        code = json.loads(raw)["code_proposal"]["new_code"].encode()
        self.assertEqual((out / "candidate.py").read_bytes(), code)
        self.assertEqual(result["candidate_sha256"], hashlib.sha256(code).hexdigest())
        self.assertEqual(result["raw_response_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(result["transport"]["request_id"], "fake-request-1")
        self.assertTrue(json.loads((out / "source.json").read_text())["modules"])
        for path in out.rglob("*"):
            if path.is_file():
                self.assertNotIn(b"NOT_A_REAL_KEY_123", path.read_bytes(), str(path))

    def test_old_environment_and_pythonpath_are_not_inherited(self):
        with patch.dict(os.environ, {"ROBORSI_PAPER_CONFIG": "old", "PYTHONPATH": "old",
                                     "HTTPS_PROXY": "old", "ROBORSI_OPENAI_API_KEY": "old"}):
            result, out = self.run_generator()
        self.assertEqual(result["status"], "generated")
        observed = json.loads((out / "native_called.json").read_text())
        self.assertFalse(observed["paper_present"])
        self.assertFalse(observed["pythonpath_present"])
        self.assertFalse(observed["proxy_present"])
        self.assertTrue(Path(observed["home"]).is_relative_to(out))

    def test_failure_and_second_dispatch_never_make_a_second_sdk_call(self):
        for mode in ("timeout", "429", "double"):
            with self.subTest(mode=mode):
                self.mode.write_text(mode)
                result, out = self.run_generator()
                self.assertNotEqual(result["status"], "generated")
                self.assertEqual(result["request_count"], 1)
                self.assertEqual(json.loads((out / "actual_calls.json").read_text()), 1)
                self.assertTrue((out / "request_started.json").exists())
                self.assertFalse((out / "candidate.py").exists())
                self.assertNotIn("NOT_A_REAL_KEY_123", (out / "generation.json").read_text())
                if mode != "double":
                    self.assertTrue(result["outcome_unknown"])

    def test_invalid_model_responses_have_no_fallback_candidate(self):
        for mode in ("duplicate", "echo", "syntax", "patch", "missing", "multiple_json",
                     "tools", "length", "no_usage", "multi_choice"):
            with self.subTest(mode=mode):
                self.mode.write_text(mode)
                result, out = self.run_generator()
                self.assertEqual(result["status"], "invalid_response", result)
                self.assertEqual(result["request_count"], 1)
                self.assertTrue((out / "provider_response.json").exists())
                self.assertFalse((out / "candidate.py").exists())

    def test_changed_generator_source_is_not_accepted(self):
        self.mode.write_text("mutate")
        result, out = self.run_generator()
        self.assertEqual(result["status"], "source_changed", result)
        self.assertFalse((out / "candidate.py").exists())

    def test_context_invalid_python_is_rejected_after_parsing_without_execution(self):
        for mode, code in (("module_return", "return 1"), ("module_yield", "yield 1"),
                           ("loop_break", "break")):
            with self.subTest(mode=mode):
                ast.parse(code)  # These inputs pass the old parse-only gate.
                with self.assertRaises(SyntaxError):
                    compile(code, "<test-candidate>", "exec", dont_inherit=True)
                self.mode.write_text(mode)
                result, out = self.run_generator()
                self.assertEqual(result["status"], "invalid_response", result)
                self.assertEqual(result["error_type"], "SyntaxError")
                self.assertEqual(result["request_count"], 1)
                self.assertTrue((out / "raw_response.txt").exists())
                self.assertFalse((out / "candidate.py").exists())

    def test_same_output_cannot_be_reused_even_after_prepare(self):
        _, out = self.run_generator(execute=False)
        with self.assertRaises(FileExistsError):
            generate_once(self.source, self.request, "AW contract", MODEL, out, self.credential,
                          execute=True)
        self.assertFalse((out / "request_started.json").exists())

    def test_local_proxy_and_credentials_in_url_are_rejected_before_call(self):
        for url in ("http://127.0.0.1:9090/v1", "https://localhost/v1",
                    "https://127.0.0.1/v1", "https://[::1]/v1",
                    "https://user:secret@example.invalid/v1", "https://example.invalid/v1?key=bad"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                _endpoint(url)
        self.credential.write_text(json.dumps({"base_url": "http://127.0.0.1:9090/v1", "api_key": "x"}))
        result, out = self.run_generator()
        self.assertEqual(result["status"], "configuration_failed")
        self.assertEqual(result["request_count"], 0)
        self.assertFalse((out / "actual_calls.json").exists())

    def test_wrong_parent_hash_is_rejected_without_any_output(self):
        self.request["native_source_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.run_generator()
        self.assertFalse((self.root / "generation 1").exists())

    def test_control_module_has_only_standard_library_imports(self):
        path = Path(__file__).parents[1] / "rsi_loop/roborsi_generator.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module.split(".")[0])
        self.assertFalse(names.intersection({"roborsi", "torch", "openai", "requests"}))


if __name__ == "__main__":
    unittest.main()
