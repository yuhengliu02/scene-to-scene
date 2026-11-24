import sys
import zlib
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_CONFIG = REPO / "configs" / "dataset.yaml"


def load_config(path=None):
    return yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())


def add_common_args(parser):
    parser.add_argument("--data_root", type=Path, default=REPO / "data" / "DL3DV-S2S3D")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--split", type=int, nargs="*", default=[1])
    parser.add_argument("--total_split", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def shard(items, split, total_split, name=str):
    wanted = {s - 1 for s in split}
    return [item for item in items if zlib.crc32(name(item).encode()) % total_split in wanted]


def list_scenes(args, required=()):
    root = Path(args.data_root)
    scenes = sorted(p.parent for p in root.glob("*/cameras.json"))
    if args.scenes:
        scenes = [s for s in scenes if s.name in set(args.scenes)]
    scenes = [s for s in scenes if all((s / name).exists() for name in required)]
    return shard(scenes, args.split, args.total_split, name=lambda scene: scene.name)
