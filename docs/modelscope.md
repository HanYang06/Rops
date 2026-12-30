# ModelScope（魔搭）数据集上传与下载

ROPS 直接使用官方轻量 CLI `ms-hub`，不再维护自定义上传/下载封装。`modelscope-hub` 属于开发依赖组 `dev`，本地 `uv sync` 后会安装。

## 登录

```bash
uv run ms-hub login
```

也可以在 shell 中设置 Token，避免写进命令历史：

```bash
export MODELSCOPE_API_TOKEN='<token>'
```

PowerShell：

```powershell
$env:MODELSCOPE_API_TOKEN = '<token>'
```

## 创建数据集

第一次上传前创建私有数据集；`--exist-ok` 表示已存在时不报错：

```bash
uv run ms-hub create owner/my-dataset \
  --repo-type dataset \
  --visibility private \
  --license apache-2.0 \
  --description 'ROPS pretraining shards' \
  --exist-ok
```

## 上传目录

把本地分片目录上传到数据集的 `data/ultrafineweb_zh` 路径：

```bash
uv run ms-hub upload owner/my-dataset \
  data/raw/ultrafineweb-zh/data/ultrafineweb_zh \
  data/ultrafineweb_zh \
  --repo-type dataset \
  --include '*.parquet' \
  --exclude '.cache/**' '.git/**' '__pycache__/**' '*.tmp' '*.partial' \
  --use-cache \
  --max-workers 4 \
  --commit-message 'Add Ultra-FineWeb Chinese shards'
```

`--use-cache` 启用上传恢复缓存，中断后重新执行同一命令即可续传。不要加 `--sync`，它会删除远端存在但本地不存在的文件。

上传单个文件时把远端路径写完整：

```bash
uv run ms-hub upload owner/my-dataset \
  data/raw.7z archives/raw.7z \
  --repo-type dataset \
  --commit-message 'Add compressed raw archive'
```

## 下载

公开数据集无需登录。默认模式下载完整快照：

```bash
uv run ms-hub download owner/my-dataset \
  --repo-type dataset \
  --revision master \
  --local-dir data/raw/my-dataset \
  --max-workers 8
```

只下载 Parquet：

```bash
uv run ms-hub download owner/my-dataset \
  --repo-type dataset \
  --revision master \
  --local-dir data/raw/my-dataset \
  --include 'data/ultrafineweb_zh/*.parquet' \
  --max-workers 8
```

大文件下载支持 HTTP Range 续传、并发分块、重试、大小及可用 SHA-256 校验。需要跨过孤立文件失败并继续下载其余文件时：

```bash
uv run ms-hub download owner/my-dataset \
  --repo-type dataset \
  --local-dir data/raw/my-dataset \
  --continue-on-error \
  --tracker-path artifacts/downloads/my-dataset.json
```

部分失败时命令返回退出码 `3`，已完成分片会保留。重新执行相同命令即可续传；失败文件的恢复预算耗尽时可增加 `--retry-failed`。

完整参数以以下命令为准：

```bash
uv run ms-hub upload --help
uv run ms-hub download --help
```
