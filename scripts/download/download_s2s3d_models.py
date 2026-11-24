import argparse

from huggingface_hub import snapshot_download

REPO = "Yuheng02/S2S3D"
MODELS = {
    "wan2.1-1.3b": "Wan2.1-1.3B/*",
    "wan2.1-14b": "Wan2.1-14B/*",
    "h3-teacher": "H3-Teacher/*",
    "h3-student": "H3-Student/*",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", choices=list(MODELS), default=list(MODELS))
    args = parser.parse_args()
    local_dir = snapshot_download(repo_id=REPO, repo_type="model", local_dir="models/S2S3D",
                                  allow_patterns=[MODELS[name] for name in args.models])
    print(f"S2S3D checkpoints ({', '.join(args.models)}) downloaded to {local_dir}")


if __name__ == "__main__":
    main()
