import argparse

from huggingface_hub import snapshot_download

REPOS = {
    "1.3B": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    "14B": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("1.3B", "14B", "all"), default="1.3B")
    args = parser.parse_args()
    for name in (REPOS if args.model == "all" else [args.model]):
        local_dir = snapshot_download(repo_id=REPOS[name], local_dir=f"models/{REPOS[name]}")
        print(f"Wan2.1-T2V-{name} downloaded to {local_dir}")


if __name__ == "__main__":
    main()
