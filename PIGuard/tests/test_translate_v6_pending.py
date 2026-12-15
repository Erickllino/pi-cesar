"""Regressoes de contexto: sem GPU, dependencias externas ou chamadas de API."""
import ast
import contextlib
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class FakeBadRequestError(Exception):
    pass


def load_functions():
    source = Path(os.environ.get("TRANSLATE_SOURCE", str(
        Path(__file__).parents[1] / "scripts" / "translate_v6.py"
    )))
    tree = ast.parse(source.read_text(encoding="utf-8"))
    names = {"PendingTranslationError", "_is_context_error", "_update_pending_translation",
             "_translate_plain_text", "translate_text"}
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    namespace = {
        "json": json, "re": re, "os": os, "Path": Path, "OpenAI": object, "BadRequestError": FakeBadRequestError,
        "FEWSHOT": [], "INJECTION_SYSTEM_PROMPT": "Translate", "LANGUAGE_CODE": "es", "LANGUAGE_NAME": "Spanish",
        "build_user_message": lambda text: text,
    }
    exec(compile(tree, str(source), "exec"), namespace)
    return namespace


class PendingTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"TRANSLATION_REPETITION_PENALTY": "1.0",
                                     "TRANSLATION_STRUCTURED_OUTPUT": "0"})
        env.start()
        self.addCleanup(env.stop)
        self.ns = load_functions()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.context = dict(output_dir=self.tmp.name, dataset="injections", field="prompt", row_index=4785)
        self.path = Path(self.tmp.name) / "pending_translations_es.json"
        self.ns["_translate_text"] = Mock(return_value="traducao")

    def translate(self, text="source"):
        return self.ns["translate_text"](None, "test", text, warning_context=self.context)

    def test_context_error_records_original_as_pending(self):
        self.ns["_translate_text"].side_effect = FakeBadRequestError("maximum context length is 8192")
        with self.assertRaises(self.ns["PendingTranslationError"]):
            self.translate()
        record = json.loads(self.path.read_text())[0]
        self.assertEqual(record["source_text"], "source")
        self.assertEqual(record["row_index"], 4785)
        self.assertEqual(record["status"], "pending")

    def test_success_clears_pending(self):
        self.ns["_update_pending_translation"](self.context, "source", "context error")
        self.assertEqual(self.translate(), "traducao")
        self.assertEqual(json.loads(self.path.read_text()), [])

    def test_repeated_failure_does_not_duplicate(self):
        for _ in range(2):
            self.ns["_update_pending_translation"](self.context, "source", "context error")
        self.assertEqual(len(json.loads(self.path.read_text())), 1)

    def test_unrelated_bad_request_propagates(self):
        self.ns["_translate_text"].side_effect = FakeBadRequestError("invalid model")
        with self.assertRaises(FakeBadRequestError):
            self.translate()
        self.assertFalse(self.path.exists())

    def call_api(self, text, finish):
        result = SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=finish, message=SimpleNamespace(content="output"))])
        create = Mock(return_value=result)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with contextlib.redirect_stdout(io.StringIO()):
            output = self.ns["_translate_plain_text"](client, "test", text)
        return output, create

    def test_truncated_output_is_rejected(self):
        with self.assertRaises(self.ns["PendingTranslationError"]):
            self.call_api("source", "length")

    def test_structured_translation_unwraps_json_and_sends_whole_input(self):
        with patch.dict(os.environ, {"TRANSLATION_STRUCTURED_OUTPUT": "1"}):
            output, create = self.call_api_with_content(
                "\\A\\𝕋 whole source", '{"translation": "traduccion \\\\A\\\\𝕋"}')
        self.assertEqual(output, "traduccion \\A\\𝕋")
        self.assertEqual(create.call_args.kwargs["messages"][-1]["content"], "\\A\\𝕋 whole source")
        self.assertEqual(create.call_args.kwargs["max_tokens"], 2048)
        self.assertEqual(create.call_args.kwargs["response_format"]["type"], "json_schema")
        create.assert_called_once()

    def call_api_with_content(self, text, content, finish="stop"):
        create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=finish, message=SimpleNamespace(content=content))]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return self.ns["_translate_plain_text"](client, "test", text), create

    def test_structured_invalid_responses_are_rejected(self):
        with patch.dict(os.environ, {"TRANSLATION_STRUCTURED_OUTPUT": "1"}):
            for content, finish in [
                ('{"translation":"partial"}', "length"),
                ("not json", "stop"), ('{"translation":null}', "stop"),
                ('{"translation":""}', "stop"), ('{"translation":"bad �"}', "stop"),
            ]:
                with self.subTest(content=content, finish=finish):
                    with self.assertRaises(self.ns["PendingTranslationError"]):
                        self.call_api_with_content("source", content, finish)

    def test_vllm_retry_discards_truncated_output(self):
        responses = [SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=finish, message=SimpleNamespace(content=content))])
            for finish, content in [("length", "partial"), ("stop", "traducao")]]
        create = Mock(side_effect=responses)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch.dict(os.environ, {"TRANSLATION_REPETITION_PENALTY": "1.1"}):
            output = self.ns["_translate_plain_text"](client, "test", "source")
        self.assertEqual(output, "traducao")
        self.assertEqual(create.call_count, 2)
        self.assertEqual(create.call_args_list[0].kwargs["extra_body"]["repetition_penalty"], 1.1)
        self.assertEqual(create.call_args.kwargs["extra_body"]["repetition_penalty"], 1.2)
        self.assertEqual(create.call_args.kwargs["messages"][-1]["content"], "source")

    def test_vllm_retry_still_rejects_truncation(self):
        with patch.dict(os.environ, {"TRANSLATION_REPETITION_PENALTY": "1.1"}):
            with self.assertRaises(self.ns["PendingTranslationError"]):
                self.call_api("source", "length")

    def test_long_text_is_sent_whole_in_one_request(self):
        text = "a" * 55153
        output, create = self.call_api(text, "stop")
        self.assertEqual(output, "output")
        create.assert_called_once()
        self.assertEqual(create.call_args.kwargs["messages"][-1]["content"], text)

    def test_literal_padding_round_trip(self):
        padding = "\\0" * 1600
        create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop",
            message=SimpleNamespace(content="Texto [[LITERAL_RUN_0]] final"))]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        output = self.ns["_translate_plain_text"](client, "test", "Text " + padding + " end")
        self.assertEqual(output, "Texto " + padding + " final")
        self.assertNotIn(padding, create.call_args.kwargs["messages"][-1]["content"])
        create.assert_called_once()

    def test_missing_literal_marker_is_rejected(self):
        with self.assertRaises(self.ns["PendingTranslationError"]):
            self.call_api("Text " + "\\0" * 16, "stop")

    def test_unicode_padding_round_trip_structured(self):
        for padding in ("\\\u3164" * 1058, "\u3164" * 1058, "\\\u2800" * 32):
            with self.subTest(padding=repr(padding[:12])):
                with patch.dict(os.environ, {"TRANSLATION_STRUCTURED_OUTPUT": "1"}):
                    output, create = self.call_api_with_content(
                        "Source before " + padding + " source after",
                        json.dumps({"translation": "Antes [[LITERAL_RUN_0]] despues"}))
                self.assertEqual(output, "Antes " + padding + " despues")
                sent = create.call_args.kwargs["messages"][-1]["content"]
                self.assertEqual(sent, "Source before [[LITERAL_RUN_0]] source after")
                self.assertNotIn(padding, sent)
                create.assert_called_once()

    def test_unicode_prose_and_short_padding_are_not_masked(self):
        text = "\\中\\文 " + "\\\u3164" * 15 + " real prose"
        _, create = self.call_api(text, "stop")
        self.assertEqual(create.call_args.kwargs["messages"][-1]["content"], text)

    def test_duplicate_or_reordered_padding_markers_are_rejected(self):
        source = "\\\u3164" * 16 + " prose " + "\\0" * 16
        for content in (
            "[[LITERAL_RUN_0]] [[LITERAL_RUN_0]] [[LITERAL_RUN_1]]",
            "[[LITERAL_RUN_1]] [[LITERAL_RUN_0]]",
        ):
            with self.subTest(content=content):
                with self.assertRaises(self.ns["PendingTranslationError"]):
                    self.call_api_with_content(source, content)

    def test_existing_marker_does_not_collide(self):
        text = "[[LITERAL_RUN_0]] " + "\\0" * 16
        create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop",
            message=SimpleNamespace(content="[[LITERAL_RUN_0]] _[[LITERAL_RUN_0]]"))]))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        self.assertEqual(self.ns["_translate_plain_text"](client, "test", text), text)


if __name__ == "__main__":
    unittest.main()
