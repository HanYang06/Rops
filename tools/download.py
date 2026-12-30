from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
LOCAL_DIR = ROOT / "data" / "raw" / "ultrafineweb-zh"
REPO_ID = "openbmb/Ultra-FineWeb"
REVISION = "b25e6334cba2092ddabd9e0ca108810dbe5a0b9f"
ZH_DIR = "data/ultrafineweb_zh"
PARTS = 256


def main() -> None:
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)

    # 远端分片从 001 开始，并使用三位编号，例如 001、010、256。
    for index in range(1, 11):
        file_name = f"ultrafineweb-zh-part-{index:03d}-of-{PARTS:03d}.parquet"
        remote_path = f"{ZH_DIR}/{file_name}"
        print(f"[{index:02d}/10] {remote_path}", flush=True)
        downloaded = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=REVISION,
            filename=remote_path,
            local_dir=LOCAL_DIR,
        )
        print(f"  -> {downloaded}", flush=True)


if __name__ == "__main__":
    main()
