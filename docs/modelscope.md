# ModelScope（魔搭）数据集上传与下载

ROPS 使用轻量官方客户端 [`modelscope-hub`](https://pypi.org/project/modelscope-hub/) 0.7.x。它位于独立的 `hub` extra 中，训练环境不安装它。脚本只处理 `dataset` 类型，不依赖完整的 ModelScope 训练框架。

## 登录

推荐先交互登录一次：

```bash
uv run --extra hub ms-hub login
```

也可以在当前 shell 中设置访问令牌，避免把 Token 写进命令历史或仓库：

```bash
export MODELSCOPE_API_TOKEN='<token>'
```

PowerShell：

```powershell
$env:MODELSCOPE_API_TOKEN = '<token>'
```

脚本不接受 `--token` 参数。Token 只会由 SDK 从环境变量或本机凭据存储读取。

## 上传

先做本地 dry-run，确认将上传哪些分片以及总大小：

```bash
uv run --extra hub python tools/modelscope_upload.py owner/my-dataset \
  --source data/raw/ultrafineweb-zh/data/ultrafineweb_zh \
  --include '*.parquet' \
  --dry-run
```

第一次上传时创建私有数据集并启用断点恢复缓存：

```bash
uv run --extra hub python tools/modelscope_upload.py owner/my-dataset \
  --source data/raw/ultrafineweb-zh/data/ultrafineweb_zh \
  --include '*.parquet' \
  --path-in-repo data/ultrafineweb_zh \
  --create --visibility private --license apache-2.0 \
  --commit-message 'Add Ultra-FineWeb Chinese shards' \
  --max-workers 4
```

如果数据集已存在，可以省略 `--create`；即使保留 `--create`，脚本也会先查询，只有确实不存在时才创建。上传中断后重新执行同一命令即可复用上传缓存。

上传脚本默认排除 `.cache/**`、`.git/**`、`__pycache__`、临时文件与系统垃圾文件，也可以重复传 `--exclude` 添加规则。`--path-in-repo` 为空时，目录内容上传到数据集根目录。

上传单个文件时可省略目录过滤：

```bash
uv run --extra hub python tools/modelscope_upload.py owner/my-dataset \
  --source data/raw.7z \
  --path-in-repo archives/raw.7z
```

## 下载

公开数据集不需要 Token。默认下载到 `data/raw/<数据集名>`：

```bash
uv run --extra hub python tools/modelscope_download.py owner/my-dataset \
  --revision master \
  --include '*.parquet' \
  --max-workers 8
```

也可以明确指定目录：

```bash
uv run --extra hub python tools/modelscope_download.py owner/my-dataset \
  --local-dir data/raw/ultrafineweb-zh-modelscope \
  --include 'data/ultrafineweb_zh/*.parquet'
```

下载由 `modelscope-hub` 执行 HTTP Range 续传、并发分块、重试、大小及可用 SHA-256 校验。断点报告默认放在本地目录旁边，文件名形如 `.<local-dir>.modelscope-download.json`，不会污染数据集目录。

部分文件失败时脚本退出码为 `3`，已完成分片会保留。重新运行同一命令继续；若上次失败文件的恢复预算已经耗尽，可以加 `--retry-failed`。
