import argparse

from huggingface_hub import snapshot_download

REPO = "MiniMaxAI/MiniMax-H3"
COMPONENTS = {
    "transformer": ["Ref2VA/transformer/*"],
    "text_encoder": ["Ref2VA/text_encoder/*", "Ref2VA/tokenizer/*"],
    "video_vae": ["Ref2VA/video_vae/*"],
    "audio_vae": ["Ref2VA/audio_vae/*"],
    "processor": ["Ref2VA/processor/*"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--components", nargs="*", choices=list(COMPONENTS), default=list(COMPONENTS))
    args = parser.parse_args()
    patterns = [p for name in args.components for p in COMPONENTS[name]]
    local_dir = snapshot_download(repo_id=REPO, local_dir=f"models/{REPO}", allow_patterns=patterns)
    print(f"MiniMax-H3 Ref2VA ({', '.join(args.components)}) downloaded to {local_dir}")


if __name__ == "__main__":
    main()
