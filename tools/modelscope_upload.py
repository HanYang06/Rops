"""上传文件或目录到 ModelScope Dataset。"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from modelscope_hub import HubApi, HubError, NotFoundError

DEFAULT_IGNORE = (
    ".cache/**",
    "**/.cache/**",
    ".git/**",
    "__pycache__/**",
    "**/__pycache__/**",
    "*.tmp",
    "**/*.tmp",
    "*.partial",
    "**/*.partial",
    ".DS_Store",
    "Thumbs.db",
    "**/Thumbs.db",
)


def format_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{value} B"


def _matches(relative: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(relative, pattern) for pattern in patterns)


def collect_files(
    source: Path,
    *,
    include: Sequence[str],
    ignore: Sequence[str],
) -> list[tuple[Path, str, int]]:
    """返回 (本地路径, 仓库内相对路径, 字节数)，不访问网络。"""
    paths = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.is_file())
    selected: list[tuple[Path, str, int]] = []
    for path in paths:
        relative = path.name if source.is_file() else path.relative_to(source).as_posix()
        if include and not _matches(relative, include):
            continue
        if _matches(relative, ignore):
            continue
        selected.append((path, relative, path.stat().st_size))
    return selected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="上传文件或目录到 ModelScope Dataset，支持断点恢复和过滤。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("repo_id", help="目标数据集，格式为 owner/name")
    parser.add_argument("--source", required=True, type=Path, help="本地文件或目录")
    parser.add_argument("--path-in-repo", default="", help="仓库内目标目录；空字符串表示根目录")
    parser.add_argument("--revision", default=None, help="目标分支（默认使用服务端默认分支）")
    parser.add_argument("--commit-message", default="Upload ROPS dataset files")
    parser.add_argument("--include", action="append", default=[], help="只上传匹配的 glob，可重复")
    parser.add_argument("--exclude", action="append", default=[], help="额外排除的 glob，可重复")
    parser.add_argument("--max-workers", type=int, default=4, help="并发上传数")
    parser.add_argument(
        "--use-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="启用上传恢复缓存",
    )
    parser.add_argument("--disable-tqdm", action="store_true", help="关闭 SDK 进度条")
    parser.add_argument("--dry-run", action="store_true", help="只列出将上传的文件和总大小")
    parser.add_argument(
        "--create",
        action="store_true",
        help="数据集不存在时先创建（默认要求已存在）",
    )
    parser.add_argument(
        "--visibility",
        choices=("private", "public", "internal"),
        default="private",
        help="--create 时使用的新数据集可见性",
    )
    parser.add_argument("--license", default="apache-2.0", help="--create 时使用的许可证")
    parser.add_argument("--chinese-name", default=None, help="--create 时使用的中文名称")
    parser.add_argument("--description", default=None, help="--create 时使用的简介")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if "/" not in args.repo_id or args.repo_id.startswith("/") or args.repo_id.endswith("/"):
        parser.error("repo_id 必须符合 owner/name")
    if args.max_workers <= 0:
        parser.error("--max-workers 必须大于 0")
    source = args.source.expanduser().resolve()
    if not source.exists():
        parser.error(f"本地路径不存在：{source}")

    ignore = [*DEFAULT_IGNORE, *args.exclude]
    files = collect_files(source, include=args.include, ignore=ignore)
    if not files:
        parser.error("过滤后没有可上传的文件")
    total_size = sum(size for _, _, size in files)
    print(f"本地来源：{source}")
    print(f"计划上传：{len(files):,} 个文件，共 {format_bytes(total_size)}")
    if args.dry_run:
        for _, relative, size in files[:20]:
            print(f"  {relative}  ({format_bytes(size)})")
        if len(files) > 20:
            print(f"  ... 另有 {len(files) - 20:,} 个文件")
        return 0

    token = os.environ.get("MODELSCOPE_API_TOKEN")
    try:
        api = HubApi(token=token) if token else HubApi()
        user = api.whoami()
        print(f"已认证用户：{getattr(user, 'username', user)}")
        if args.create:
            try:
                api.get_dataset(args.repo_id)
            except NotFoundError:
                api.create_repo(
                    args.repo_id,
                    "dataset",
                    visibility=args.visibility,
                    license=args.license,
                    chinese_name=args.chinese_name,
                    description=args.description,
                )
                print(f"已创建数据集：{args.repo_id}（{args.visibility}）")

        if source.is_file():
            remote_path = args.path_in_repo.strip("/")
            if not remote_path or args.path_in_repo.endswith("/"):
                remote_path = f"{remote_path}/{source.name}".lstrip("/")
            api.upload_file(
                args.repo_id,
                "dataset",
                source,
                remote_path,
                commit_message=args.commit_message,
                revision=args.revision,
                disable_tqdm=args.disable_tqdm,
            )
        else:
            api.upload_folder(
                args.repo_id,
                "dataset",
                source,
                path_in_repo=args.path_in_repo.strip("/"),
                commit_message=args.commit_message,
                revision=args.revision,
                allow_patterns=args.include or None,
                ignore_patterns=ignore,
                max_workers=args.max_workers,
                use_cache=args.use_cache,
                disable_tqdm=args.disable_tqdm,
            )
        print(f"上传完成：https://modelscope.cn/datasets/{args.repo_id}")
        return 0
    except HubError as exc:
        print(f"ModelScope 上传失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
