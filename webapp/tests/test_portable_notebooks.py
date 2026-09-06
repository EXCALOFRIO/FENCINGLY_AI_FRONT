import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import tokenize
import unittest
from unittest.mock import patch
import zipfile

from fencingly_v2 import artifact_bundle as A

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ("01_Data_and_Evidence.ipynb", "02_Training.ipynb", "03_Shared_Web_App.ipynb")
TEST_ROOT = ROOT / "agents" / "deep_colab_20260905"


def notebook(name):
    directory = ROOT / "notebooks" if (ROOT / "notebooks").is_dir() else ROOT.parent / "colab" / "notebooks"
    return json.loads((directory / name).read_text(encoding="utf-8"))


def source(cell):
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


class PortableNotebookTests(unittest.TestCase):
    def test_every_cell_compiles_no_python_comments_no_saved_execution(self):
        for name in NOTEBOOKS:
            value = notebook(name)
            self.assertEqual(value["nbformat"], 4)
            for index, cell in enumerate(value["cells"]):
                if cell["cell_type"] != "code":
                    continue
                with self.subTest(notebook=name, cell=index):
                    text = source(cell)
                    compile(text, name + str(index), "exec")
                    comments = [token for token in tokenize.generate_tokens(io.StringIO(text).readline) if token.type == tokenize.COMMENT]
                    self.assertEqual(comments, [])
                    self.assertIsNone(cell["execution_count"])
                    self.assertEqual(cell["outputs"], [])
                    self.assertNotIn("extractall", text)
                    self.assertNotIn("git", [node.id for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Name)])
                    self.assertNotIn("allow_legacy=True", text)
                    self.assertNotIn("gradio", text.lower())

    def test_source_bootstrap_digest_matches_the_actual_helper(self):
        digest = A.sha256_file(ROOT / "fencingly_v2" / "artifact_bundle.py")
        for name in NOTEBOOKS:
            value = notebook(name)
            self.assertEqual(value["metadata"]["fencingly"]["release_helper_sha256"], digest)
            bootstrap = next(source(cell) for cell in value["cells"] if cell["cell_type"] == "code" and "HELPER_SHA256 =" in source(cell))
            self.assertIn(digest, bootstrap)
            self.assertLess(bootstrap.index("hashlib.sha256(helper_bytes)"), bootstrap.index("exec(compile(helper_bytes"))
            self.assertIn("extract_release_to_new_directory", bootstrap)

    def test_markdown_explains_limits_and_no_sports_claim(self):
        data, train, web = ("\n".join(source(cell) for cell in notebook(name)["cells"] if cell["cell_type"] == "markdown") for name in NOTEBOOKS)
        for word in ("140.739", "1.100", "962", "960", "5.000", "GLOBAL", "0,65", "raw", "checkpoint"):
            self.assertIn(word.casefold(), data.casefold())
        for word in ("188.063", "post", "p_timewarp=0", "aux_weight=0", "ECE", "baseline", "optimizador", "FP32", "LLM", "test"):
            self.assertIn(word.casefold(), train.casefold())
        for word in ("opcional", "mismo", "React", "serve_kernel_port", "fixtures"):
            self.assertIn(word.casefold(), web.casefold())
        self.assertGreater(len(data.split()), 2000)
        self.assertGreater(len(train.split()), 1500)
        for word in ("OneCycle", "pesos actuales", "num_workers=0", "EXPERIMENTAL_CUDA_RESUME", "frontera", "sin pickle"):
            self.assertIn(word.casefold(), train.casefold())
        for word in ("balanced960", "fast640", "max_observed", "16 datasets"):
            self.assertIn(word, data)
        self.assertNotIn("no ofrece checkpoint de optimizador", train)

    def test_all_default_code_cells_execute_without_download_training_or_server(self):
        from fencingly_v2 import colab_workflow as C, training_recipe as R
        with tempfile.TemporaryDirectory(prefix="notebook_defaults_", dir=TEST_ROOT) as tmp:
            environment = {"FENCINGLY_RELEASE_ROOT": str(ROOT), "FENCINGLY_RUN_PARENT": tmp}
            with patch.dict(os.environ, environment, clear=True), patch.object(C, "download_mp4", side_effect=AssertionError("no download")), \
                 patch.object(C, "create_extractor", side_effect=AssertionError("no YOLO")), patch.object(R, "run_training", side_effect=AssertionError("no optimizer")), \
                 patch.object(C, "start_shared_web", side_effect=AssertionError("no server")):
                for name in NOTEBOOKS:
                    with self.subTest(notebook=name), contextlib.redirect_stdout(io.StringIO()):
                        namespace = {"display": lambda *args, **kwargs: None}
                        for index, cell in enumerate(notebook(name)["cells"]):
                            if cell["cell_type"] == "code":
                                exec(compile(source(cell), name + str(index), "exec"), namespace)
                        self.assertFalse(namespace.get("RUN_DATA", False))
                        self.assertFalse(namespace.get("RUN_TRAINING", False))
                        self.assertFalse(namespace.get("RUN_WEB", False))

    def test_bootstrap_rejects_an_untrusted_helper_before_exec(self):
        text = next(source(cell) for cell in notebook(NOTEBOOKS[0])["cells"] if cell["cell_type"] == "code" and "HELPER_SHA256 =" in source(cell))
        with tempfile.TemporaryDirectory(prefix="bootstrap_reject_", dir=TEST_ROOT) as tmp:
            path = Path(tmp) / "release.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("FENCINGLY/webapp/fencingly_v2/artifact_bundle.py", "raise AssertionError('malicious helper ran')")
            with patch.dict(os.environ, {"FENCINGLY_RELEASE_ZIP": str(path)}, clear=True):
                with self.assertRaisesRegex(ValueError, "no coincide"):
                    exec(compile(text, "bootstrap", "exec"), {})

    def test_owned_python_helpers_have_no_new_comment_tokens(self):
        for name in ("artifact_bundle.py", "colab_workflow.py", "training_recipe.py", "epoch_checkpoint.py"):
            text = (ROOT / "fencingly_v2" / name).read_text(encoding="utf-8")
            with self.subTest(file=name):
                self.assertEqual([token for token in tokenize.generate_tokens(io.StringIO(text).readline) if token.type == tokenize.COMMENT], [])


if __name__ == "__main__":
    unittest.main()
