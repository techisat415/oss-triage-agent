import base64
import unittest
from unittest.mock import Mock, patch

from src.agent.planning import commands, issue_context
from src.retrieval.code import overlap, references, retrieve


class Planning(unittest.TestCase):
    def test_binding_entry_and_script(self):
        files = {
            "bindings/bun/package.json": '{"exports":"./src/raven.ts","scripts":{"test":"bun run src/example.ts --test"}}',
            "bindings/bun/src/raven.ts": "export function createWindow() {}",
            "bindings/bun/src/example.ts": "export function checkWindow() {}",
            "tools/vscode-raven/test/script.ts": "function editor() {}",
            "src/android/Example.java": "class Example {}",
        }
        api = Mock()

        def fetch(path, *args, **kwargs):
            if "trees" in path:
                return {
                    "truncated": False,
                    "tree": [
                        {
                            "type": "blob",
                            "sha": p,
                            "path": p,
                            "size": 866038 if p.endswith(".ts") else 100,
                        }
                        for p in files
                    ],
                }
            return {
                "content": base64.b64encode(files[path.split("/blobs/")[1]].encode())
            }

        api.request.side_effect = fetch
        with patch("src.retrieval.code.semantic", return_value=[]) as dense:
            evidence, *_ = retrieve(
                api,
                "o/r",
                "a" * 40,
                "JavaScript/typescript support\nBuild a desktop app",
            )
        self.assertEqual(
            {e.path for e in evidence}, {p for p in files if p.startswith("bindings/")}
        )
        self.assertLessEqual(api.request.call_count, 14)
        self.assertLessEqual(len(dense.call_args.args[0]), 40)
        self.assertFalse(
            any(overlap(a, b) for i, a in enumerate(evidence) for b in evidence[:i])
        )
        self.assertEqual(
            [(c["command"], c["working_directory"]) for c in commands(evidence)],
            [("bun run test", "bindings/bun")],
        )

    def test_context_and_local_imports(self):
        text = issue_context(
            {
                "title": "Crash",
                "body": "Parser",
                "comments": {
                    "nodes": [
                        {
                            "authorAssociation": "NONE",
                            "body": "unrelated editor discussion goes here",
                        },
                        {
                            "authorAssociation": "MEMBER",
                            "body": "Check the streaming decoder first",
                        },
                    ]
                },
            }
        )
        self.assertIn("Parser", text)
        self.assertIn("decoder", text)
        self.assertNotIn("editor", text)
        refs = references(
            "src/main.ts",
            'export {parse} from "./parse"; import "./setup";',
            {"src/parse.ts", "src/setup.js"},
        )
        self.assertEqual(set(refs), {"src/parse.ts", "src/setup.js"})

    def test_retry_skips_cited_definitions(self):
        from src.retrieval.code import additional_evidence, intent, parse

        self.assertNotIn("java", intent("JavaScript support"))
        source = "def restore(): pass\ndef restore_cache(): pass"
        chunks = parse("o/r", "abc", "a.py", source)
        extra = additional_evidence(
            "o/r", "abc", "restore cache", {"a.py": source}, chunks[:1]
        )
        self.assertEqual([(c.id, c.symbol) for c in extra], [("E2", "restore_cache")])
