import argparse

from huggingface_hub import snapshot_download

REPO = "Yuheng02/scene-to-scene"
MODELS = {
    "wan2.1-1.3b": "s2s3d_wan21_1_3_lora/*",
    "wan2.1-14b": "s2s3d_wan21_14_lora/*",
    "h3-teacher": "s2s3d_h3_lora/*",
    "h3-student": "s2s3d_h3_pdd/*",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", choices=list(MODELS), default=list(MODELS))
    args = parser.parse_args()
    local_dir = snapshot_download(repo_id=REPO, repo_type="model", local_dir="models/S2S3D",
                                  allow_patterns=["config.json"] + [MODELS[name] for name in args.models])
    print(f"S2S3D checkpoints ({', '.join(args.models)}) downloaded to {local_dir}")


if __name__ == "__main__":
    main()
