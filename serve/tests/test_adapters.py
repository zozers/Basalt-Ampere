"""Adapter entries: `base` and `adapter` in a config file, their errors, and requests that name them (mock engines)."""
from __future__ import annotations

import http.client
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve import adapters  # noqa: E402
from serve.adapted import AdaptedService  # noqa: E402
from serve.config import bench_args, build_parser, load_config_file, model_settings, start_items  # noqa: E402
from serve.config_check import problems  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.prompt import ADAPTER_KEY, checked_lora  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.startup import Registry  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

BASE = {"alias": "Qwen4", "model": "q.basalt", "temperature": 0.9}
MSGS = [{"role": "user", "content": "hi"}]


class Files(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name).resolve()

    def file(self, *entries, **sections) -> str:
        path = self.here / "c.json"
        path.write_text(json.dumps({"version": 2, **sections, "models": list(entries)}), encoding="utf-8")
        return str(path)


class Config(Files):
    def test_the_base_engine_gets_every_entry_by_name(self):
        path = self.file({"alias": "tone/1, new", "base": "Qwen4", "adapter": ["a", {"file": "b.gguf", "scale": 0.8}]},
                         {**BASE, "adapter": "always"},
                         {"alias": "steered", "base": "Qwen4", "temperature": 0.2, "reasoning-effort": "low",
                          "adapter": {"file": "~/v.gguf", "mode": "project", "layers": [4, 44], "decode-only": True}},
                         engine={"top-p": 0.9, "kv": "int8"})
        settings = model_settings(build_parser(), ["--config", path])
        self.assertEqual(len(settings), 1)
        a, _, words, _ = settings[0]
        got = [words[i + 1] for i, w in enumerate(words) if w == "--adapter"]
        self.assertEqual(got, [str(self.here / "always"), str(self.here / "a") + ",name=tone/1%2C%20new", str(self.here / "b.gguf") + ",scale=0.8,name=tone/1%2C%20new",
                               str(Path.home() / "v.gguf") + ",layers=4-44,mode=project,decode-only=1,name=steered"])
        self.assertEqual([(e.alias, own.temperature, own.top_p, own.reasoning_effort) for e, own in a.adapters],
                         [("tone/1, new", None, 0.9, None), ("steered", 0.2, 0.9, "low")])
        self.assertEqual([x for x in start_items(words, []) if x.startswith("adapter")], [f"adapter={self.here / 'always'}"])
        self.assertEqual((a.temperature, a.adapter_files), (0.9, [str(self.here / "always")]))

    def test_errors_name_the_entry(self):
        one = {"alias": "x", "base": "Qwen4", "adapter": "a"}
        for entries, path, text in (
                ([BASE, {**one, "base": "Qwen"}], "models[1].base", 'no model entry has the alias "Qwen" (there is "Qwen4")'),
                ([BASE, one, {**one, "alias": "y", "base": "x"}], "models[2].base", '"x" is an adapter entry itself'),
                ([BASE, {"alias": "x", "adapter": "a"}], "models[1].adapter", 'needs "model" beside it, or "base"'),
                ([BASE, {**one, "kv": "int8"}], "models[1].kv", "the engine is the base entry's"),
                ([BASE, {**one, "max-running": 2}], "models[1].max-running", "the engine is the base entry's"),
                ([BASE, {**one, "model": "q.basalt"}], "models[1].model", 'leave "model" out'),
                ([BASE, {"alias": "x", "base": "Qwen4"}], "models[1]", 'needs an "adapter"'),
                ([BASE, {"base": "Qwen4", "adapter": "a"}], "models[1]", 'needs an "alias"'),
                ([BASE, {**one, "alias": "Qwen4"}], "models[1].alias", "names two entries"),
                ([BASE, {**one, "adapter": {"file": "a", "scale": 0}}], "models[1].adapter", "scale is a number other than 0"),
                ([BASE, {**one, "adapter": {"file": "a", "scale": True}}], "models[1].adapter", "scale is a number other than 0"),
                ([BASE, {**one, "adapter": {"file": "a", "layers": [5, 4]}}], "models[1].adapter", "layers is [first, last]"),
                ([BASE, {**one, "adapter": "a,scale=2"}], "models[1].adapter", "cannot be given to the engine"),
                ([BASE, {**one, "adapter": "a,decode-only=1"}], "models[1].adapter", "cannot be given to the engine"),
                ([BASE, {**one, "adapter": {"file": "a", "decode-only": 1}}], "models[1].adapter", "decode-only is true or false"),
                ([BASE, {**one, "adapter": [{"file": "a", "decode-only": True}, "b"]}], "models[1].adapter", "decode-only must match"),
                ([{**BASE, "adapter": {"path": "a"}}], "models[0].adapter", "'path' is not a setting of an adapter")):
            found = problems(self.file(*entries))
            self.assertEqual([e["path"] for e in found], [path], found)
            self.assertIn(text, found[0]["message"])
            with self.assertRaises(ValueError):
                load_config_file(self.file(*entries), build_parser())
        self.assertEqual([e["path"] for e in problems(self.file(BASE, engine={"adapter": "a"}))], ["engine.adapter"])

    def test_every_error_of_an_entry_is_listed(self):
        found = problems(self.file(BASE, {"base": "no", "kv": "int8", "gpu": 1}))
        self.assertEqual([e["path"] for e in found], ["models[1].base", "models[1]", "models[1]", "models[1].kv", "models[1].gpu"])

    def test_the_benchmark_runs_the_model_entry(self):
        path = self.file({**BASE, "adapter": "always"}, {"alias": "x", "base": "Qwen4", "adapter": "a"})
        from unittest import mock
        with mock.patch("serve.config.engine_flags_of", return_value=None), self.assertRaisesRegex(ValueError, "cannot run"):
            bench_args(path, "engine")
        with mock.patch("serve.config.engine_flags_of", return_value={"--adapter"}):
            self.assertEqual(bench_args(path, "engine")[-2:], ["--adapter", str(self.here / "always")])

    def test_toggle_loads_the_adapter_under_its_own_name(self):
        path = self.file({**BASE, "adapter": {"file": "lowdrift", "toggle": True, "scale": 0.5}})
        settings = model_settings(build_parser(), ["--config", path])
        a, _, words, _ = settings[0]
        got = [words[i + 1] for i, w in enumerate(words) if w == "--adapter"]
        self.assertEqual(got, [str(self.here / "lowdrift") + ",scale=0.5,name=lora"])
        self.assertEqual(a.toggle_adapter, "lora")
        self.assertEqual(a.adapter_files, [str(self.here / "lowdrift")])
        # without "toggle" the entry's adapter stays always-on and unnamed, as before
        settings = model_settings(build_parser(), ["--config", self.file({**BASE, "adapter": "always"})])
        a, _, words, _ = settings[0]
        self.assertEqual([words[i + 1] for i, w in enumerate(words) if w == "--adapter"], [str(self.here / "always")])
        self.assertIsNone(a.toggle_adapter)

    def test_toggle_errors(self):
        for entries, path, text in (
                ([BASE, {"alias": "x", "base": "Qwen4", "adapter": {"file": "a", "toggle": True}}],
                 "models[1].adapter", "always runs with its adapter"),
                ([{**BASE, "adapter": {"file": "a", "toggle": 1}}], "models[0].adapter", "toggle is true or false"),
                ([{**BASE, "adapter": [{"file": "a", "toggle": True}, "b"]}], "models[0].adapter", "toggle must match")):
            found = problems(self.file(*entries))
            self.assertEqual([e["path"] for e in found], [path], found)
            self.assertIn(text, found[0]["message"])
            with self.assertRaises(ValueError):
                load_config_file(self.file(*entries), build_parser())


class Requests(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, ["Hello."], max_context=4096)
        self.engine.model_path = "/packs/q.basalt"
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="Qwen4",
                           sampling_defaults={"temperature": 0.9})
        self.view = AdaptedService(self.svc, "Qwen4 pi", adapters.engine_name("Qwen4 pi"), {"sampling_defaults": {"temperature": 0.2}})
        router = Router([self.svc])
        router.adapted.append(self.view)
        self.httpd = serve(router, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def ask(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            c.request(method, path, body=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def chat(self, model, **extra):
        return self.ask("POST", "/v1/chat/completions", {"model": model, "messages": MSGS, "max_tokens": 8, **extra})

    def test_the_name_picks_the_adapter_and_its_settings(self):
        for name, adapter, temperature in (("Qwen4", None, 0.9), ("Qwen4 pi", "Qwen4%20pi", 0.2), ("q.basalt", None, 0.9)):
            status, reply = self.chat(name)
            self.assertEqual((status, reply["model"]), (200, "Qwen4" if name == "q.basalt" else name))
            sampling = self.engine.requests[-1][1]
            self.assertEqual((sampling.get(ADAPTER_KEY), sampling["temperature"]), (adapter, temperature))
        self.assertEqual(ProcessEngine.sampling_keys(sampling | {ADAPTER_KEY: "Qwen4%20pi"}), " adapter=Qwen4%20pi temperature=0.9")
        self.assertEqual(self.svc.sampling_defaults, {"temperature": 0.9})

    def test_the_adapter_name_wins_over_its_base_file(self):
        self.engine.model_path = "/packs/Qwen4 pi"
        status, reply = self.chat("Qwen4 pi")
        self.assertEqual((status, reply["model"]), (200, "Qwen4 pi"))
        self.assertEqual(self.engine.requests[-1][1][ADAPTER_KEY], "Qwen4%20pi")

    def test_raw_completions_take_the_name_too(self):
        self.assertEqual(self.ask("POST", "/v1/completions", {"model": "Qwen4 pi", "prompt": "hi", "max_tokens": 4})[0], 200)
        self.assertEqual(self.engine.requests[-1][1][ADAPTER_KEY], "Qwen4%20pi")

    def test_no_request_field_picks_an_adapter(self):
        for field in ("adapter", "_adapter", "('adapter',)"):
            self.chat("Qwen4", **{field: "Qwen4%20pi"})
            self.assertNotIn("adapter=", ProcessEngine.sampling_keys(self.engine.requests[-1][1]))

    def test_lora_field_opts_into_the_entrys_toggle_adapter(self):
        self.svc.lora_adapter = "lora"
        status, reply = self.chat("Qwen4", lora=True)
        self.assertEqual(status, 200)
        sampling = self.engine.requests[-1][1]
        self.assertEqual(sampling.get(ADAPTER_KEY), "lora")
        self.assertIn("adapter=lora", ProcessEngine.sampling_keys(sampling))
        for extra in ({}, {"lora": False}):                 # absent and false run the base: no adapter word on the line
            self.assertEqual(self.chat("Qwen4", **extra)[0], 200)
            self.assertNotIn("adapter=", ProcessEngine.sampling_keys(self.engine.requests[-1][1]))
        self.assertEqual(self.ask("POST", "/v1/completions",
                                  {"model": "Qwen4", "prompt": "hi", "max_tokens": 4, "lora": True})[0], 200)
        self.assertEqual(self.engine.requests[-1][1][ADAPTER_KEY], "lora")

    def test_lora_field_is_refused_where_nothing_toggles(self):
        for body in ({"lora": True}, {"lora": "yes"}, {"lora": 1}, {"lora": False}):   # the field itself is the error there
            self.assertEqual(self.chat("Qwen4", **body)[0], 400)
        self.svc.lora_adapter = "lora"
        for body in ({"lora": True}, {"lora": False}):      # an adapter entry always runs with its adapter
            self.assertEqual(self.chat("Qwen4 pi", **body)[0], 400)

    def test_models_flags_the_toggle_entry(self):
        rows = self.ask("GET", "/v1/models")[1]["data"]
        self.assertNotIn("lora_runtime", rows[0].get("basalt") or {})
        self.svc.lora_adapter = "lora"
        rows = self.ask("GET", "/v1/models")[1]["data"]
        self.assertTrue(rows[0]["basalt"]["lora_runtime"])
        self.assertNotIn("lora_runtime", rows[1].get("basalt") or {})   # the adapter entry's row carries none

    def test_checked_lora(self):
        self.assertIsNone(checked_lora({}, "Qwen4", "lora"))
        self.assertIsNone(checked_lora({"lora": False}, "Qwen4", "lora"))
        self.assertEqual(checked_lora({"lora": True}, "Qwen4", "lora"), "lora")
        for req, model, name, adapted in (({"lora": "yes"}, "Qwen4", "lora", False), ({"lora": 1}, "Qwen4", "lora", False),
                                          ({"lora": True}, "Qwen4", None, False), ({"lora": True}, "Qwen4 pi", None, True),
                                          ({"lora": False}, "Qwen4 pi", None, True)):
            with self.assertRaises(ValueError, msg=f"{req} {model} {adapted}"):
                checked_lora(req, model, name, adapted=adapted)

    def test_models_lists_the_parent(self):
        rows = self.ask("GET", "/v1/models")[1]["data"]
        self.assertEqual([(m["id"], m.get("parent")) for m in rows], [("Qwen4", None), ("Qwen4 pi", "Qwen4")])
        self.assertEqual(self.ask("GET", "/v1/models/Qwen4%20pi")[1]["parent"], "Qwen4")

    def test_a_wrong_name_is_a_404_beside_adapters(self):
        self.assertEqual(self.chat("Qwen4 pie")[0], 404)
        self.assertEqual(self.ask("POST", "/v1/chat/completions", {"messages": MSGS})[0], 404)

    def test_both_names_share_the_base_state(self):
        self.chat("Qwen4 pi")
        self.assertIs(self.view.engine, self.svc.engine)
        self.assertIs(self.view.fifo, self.svc.fifo)
        self.view.start_tries = 7
        self.assertEqual(self.svc.start_tries, 7)
        self.view.model = "other"
        self.assertEqual(self.svc.model, "Qwen4")

    def test_a_pool_runs_it_on_the_granted_replica(self):
        other = Service(MockEngine(ByteTokenizer(), ["x"]), ByteTokenizer(), self.svc.template, model_name="Qwen4")
        there = self.view.on(other)
        self.assertEqual((there.model, there.adapter, there.sampling_defaults), ("Qwen4 pi", "Qwen4%20pi", {"temperature": 0.2}))
        self.assertIs(there.engine, other.engine)

    def test_a_start_lists_the_entries_before_the_model_is_checked(self):
        registry = Registry([("Qwen4", "q.basalt", 0, ["Qwen4 pi"])])
        router = Router([], shared=self.svc, registry=registry)
        self.assertEqual([(m["id"], m.get("parent"), m["status"]["value"]) for m in router.models()],
                         [("Qwen4", None, "starting"), ("Qwen4 pi", "Qwen4", "starting")])
        router.add_service(self.svc, 0, (), [self.view])
        registry.finish()
        router.await_model("Qwen4 pi")
        self.assertIs(router.service_for("Qwen4 pi"), self.view)
        self.assertEqual([m["id"] for m in router.models()], ["Qwen4", "Qwen4 pi"])


if __name__ == "__main__":
    unittest.main()
