import os

import numpy as np


def write_video(path, frames, gray=False, crf=14, fps=24):
    import imageio.v2 as iio
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    writer = iio.get_writer(path, format="ffmpeg", codec="libx264", fps=fps, macro_block_size=1,
                            pixelformat="gray" if gray else "yuv444p",
                            output_params=["-crf", str(crf), "-preset", "veryfast"])
    for frame in frames:
        writer.append_data(frame)
    writer.close()
    reader = iio.get_reader(path, "ffmpeg")
    count = sum(1 for _ in reader)
    reader.close()
    if count != len(frames):
        raise RuntimeError(f"{path}: encoder produced {count} of {len(frames)} frames")


def write_preview(path, frames, fps=24, crf=18):
    import imageio.v2 as iio
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    writer = iio.get_writer(path, format="ffmpeg", codec="libx264", fps=fps, macro_block_size=1,
                            pixelformat="yuv420p", output_params=["-crf", str(crf)])
    for frame in frames:
        writer.append_data(frame)
    writer.close()


def read_video(path, gray=False):
    import imageio.v2 as iio
    reader = iio.get_reader(path, "ffmpeg")
    frames = np.stack([im for im in reader])
    reader.close()
    if gray and frames.ndim == 4:
        frames = frames[..., 0]
    return frames


def to_u8_rgb(x):
    return (x.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def to_u8_gray(x):
    return (x.clamp(0, 1) * 255).round().byte().cpu().numpy()
