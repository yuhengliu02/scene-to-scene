import argparse

from common import add_common_args, list_scenes, load_config

from s2s3d.gaussians import decolorize


def main():
    args = add_common_args(argparse.ArgumentParser()).parse_args()
    cfg = load_config(args.config)
    scenes = list_scenes(args, required=("gaussians.ply",))
    for scene in scenes:
        dst = scene / "decolored.ply"
        if dst.is_file() and not args.overwrite:
            continue
        count = decolorize(scene / "gaussians.ply", dst, gray=cfg["decolorization"]["gray"])
        print(f"[{scene.name}] {count} gaussians -> {dst}", flush=True)


if __name__ == "__main__":
    main()
