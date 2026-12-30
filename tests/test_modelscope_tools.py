"""ModelScope 上传/下载脚本的离线行为测试。"""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from tools import modelscope_download, modelscope_upload


class UploadPlanningTests(unittest.TestCase):
    def test_dry_run_selects_parquet_and_ignores_hf_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "nested").mkdir()
            (root / ".cache" / "huggingface").mkdir(parents=True)
            (root / "nested" / "train-001.parquet").write_bytes(b"abc")
            (root / "readme.txt").write_text("x", encoding="utf-8")
            (root / ".cache" / "huggingface" / "state.parquet").write_bytes(b"ignored")

            files = modelscope_upload.collect_files(
                root,
                include=["*.parquet"],
                ignore=modelscope_upload.DEFAULT_IGNORE,
            )
            self.assertEqual([relative for _, relative, _ in files], ["nested/train-001.parquet"])
            self.assertEqual(files[0][2], 3)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = modelscope_upload.main(
                    [
                        "owner/dataset",
                        "--source",
                        str(root),
                        "--include",
                        "*.parquet",
                        "--dry-run",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("计划上传：1 个文件", output.getvalue())
            self.assertIn("nested/train-001.parquet", output.getvalue())


class DownloadTests(unittest.TestCase):
    def test_download_uses_report_api_and_resume_tracker(self) -> None:
        report = SimpleNamespace(
            status="PARTIAL",
            succeeded=2,
            total=3,
            failed=1,
            pending=0,
            deferred=0,
            report_path=Path("tracker.json"),
            global_error=None,
            complete=False,
        )
        fake_api = MagicMock()
        fake_api.download_repo_report.return_value = report
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary) / "dataset"
            fake_hub = MagicMock(return_value=fake_api)
            with patch.object(modelscope_download, "HubApi", fake_hub):
                code = modelscope_download.main(
                    [
                        "owner/dataset",
                        "--local-dir",
                        str(output_dir),
                        "--revision",
                        "v1",
                        "--include",
                        "*.parquet",
                        "--max-workers",
                        "3",
                        "--retry-failed",
                    ]
                )
            self.assertEqual(code, 3)
            fake_hub.assert_called_once_with(token=None, download_total_timeout=None)
            fake_api.download_repo_report.assert_called_once()
            call = fake_api.download_repo_report.call_args
            self.assertEqual(call.args, ("owner/dataset", "dataset"))
            self.assertEqual(call.kwargs["revision"], "v1")
            self.assertEqual(call.kwargs["local_dir"], output_dir.resolve())
            self.assertEqual(call.kwargs["allow_patterns"], ["*.parquet"])
            self.assertEqual(call.kwargs["max_workers"], 3)
            self.assertTrue(call.kwargs["retry_failed"])
            self.assertEqual(
                call.kwargs["tracker_path"],
                output_dir.resolve().parent / ".dataset.modelscope-download.json",
            )


if __name__ == "__main__":
    unittest.main()
