"""从 ModelScope Dataset 断点续传并校验下载。"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from modelscope_hub import HubApi, HubError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="下载 ModelScope Dataset；保留已完成分片并自动续传。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("repo_id", help="源数据集，格式为 owner/name")
    parser.add_argument(
        "--local-dir", type=Path, default=None, help="下载目录；默认 data/raw/<name>"
    )
    parser.add_argument("--revision", default=None, help="分支、标签或 commit")
    parser.add_argument("--include", action="append", default=[], help="只下载匹配的 glob，可重复")
    parser.add_argument("--exclude", action="append", default=[], help="排除匹配的 glob，可重复")
    parser.add_argument("--max-workers", type=int, default=8, help="并发下载数")
    parser.add_argument("--tracker", type=Path, default=None, help="断点报告 JSON 路径")
    parser.add_argument("--retry-failed", action="store_true", help="重置上次失败文件的恢复预算")
    parser.add_argument(
        "--total-timeout",
        type=float,
        default=None,
        help="单文件总时限（秒）；0 表示不限时",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if "/" not in args.repo_id or args.repo_id.startswith("/") or args.repo_id.endswith("/"):
        parser.error("repo_id 必须符合 owner/name")
    if args.max_workers <= 0:
        parser.error("--max-workers 必须大于 0")
    if args.total_timeout is not None and args.total_timeout < 0:
        parser.error("--total-timeout 不能为负数")

    local_dir = args.local_dir or Path("data/raw") / args.repo_id.split("/", 1)[1]
    local_dir = local_dir.expanduser().resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    tracker = args.tracker or local_dir.parent / f".{local_dir.name}.modelscope-download.json"
    tracker = tracker.expanduser().resolve()

    token = os.environ.get("MODELSCOPE_API_TOKEN")
    api = HubApi(token=token, download_total_timeout=args.total_timeout)

    print(f"数据集：{args.repo_id} @ {args.revision or '默认分支'}")
    print(f"本地目录：{local_dir}")
    try:
        report = api.download_repo_report(
            args.repo_id,
            "dataset",
            revision=args.revision,
            local_dir=local_dir,
            allow_patterns=args.include or None,
            ignore_patterns=args.exclude or None,
            max_workers=args.max_workers,
            tracker_path=tracker,
            retry_failed=args.retry_failed,
        )
    except HubError as exc:
        print(f"ModelScope 下载失败：{exc}", file=sys.stderr)
        return 1

    print(
        f"状态 {report.status}：成功 {report.succeeded} / 总计 {report.total}，"
        f"失败 {report.failed}，待续传 {report.pending + report.deferred}"
    )
    print(f"断点报告：{report.report_path}")
    if report.global_error:
        print(f"全局错误：{report.global_error}", file=sys.stderr)
    if not report.complete:
        print("下载尚未完整完成；重新运行同一命令即可续传。", file=sys.stderr)
        return 3
    print(f"下载完成：{local_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
