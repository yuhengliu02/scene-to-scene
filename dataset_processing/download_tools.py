import argparse

from huggingface_hub import hf_hub_download, snapshot_download

from common import REPO

DEPTH_REPO = "depth-anything/Video-Depth-Anything-Large"
CAPTIONER_REPO = "Qwen/Qwen3-VL-30B-A3B-Instruct"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tools", nargs="*", choices=("depth", "captioner"), default=["depth", "captioner"])
    args = parser.parse_args()
    if "depth" in args.tools:
        path = hf_hub_download(repo_id=DEPTH_REPO, filename="video_depth_anything_vitl.pth",
                               local_dir=str(REPO / "models" / "Video-Depth-Anything-Large"))
        print(f"Video Depth Anything downloaded to {path}")
    if "captioner" in args.tools:
        path = snapshot_download(repo_id=CAPTIONER_REPO, local_dir=str(REPO / "models" / CAPTIONER_REPO))
        print(f"Qwen3-VL captioner downloaded to {path}")


if __name__ == "__main__":
    main()
