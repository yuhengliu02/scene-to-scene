import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import REPO, add_common_args, list_scenes

from s2s3d.video_io import read_video

VIDEO_PROMPT = """
    You are a video captioning specialist whose goal is to generate high-quality English prompts by referring to the details of the user's input videos. Your task is to carefully analyze the content, context, and actions within the video, and produce a complete, expressive, and natural-sounding caption that accurately conveys the scene. The caption should preserve the original intent and meaning of the video while enhancing its clarity and descriptive richness. Strictly adhere to the formatting of the examples provided.

    Task Requirements:
    1. You need to describe the main subject of the video in detail, including their appearance, actions, expressions, and the surrounding environment.
    2. You should never describe any details about the camera movement or camera angles.
    3. Your output should convey natural movement attributes, incorporating natural actions related to the described subject category, using simple and direct verbs as much as possible.
    4. You should reference the detailed information in the video, such as character actions, clothing, backgrounds, and emphasize the details in the photo.
    5. Control the output prompt to around 80-100 words.
    6. No matter what language the user inputs, you must always output in English.

    Example of the English prompt:
    1. A Japanese fresh film-style photo of a young East Asian girl with double braids sitting by the boat. The girl wears a white square collar puff sleeve dress, decorated with pleats and buttons. She has fair skin, delicate features, and slightly melancholic eyes, staring directly at the camera. Her hair falls naturally, with bangs covering part of her forehead. She rests her hands on the boat, appearing natural and relaxed. The background features a blurred outdoor scene, with hints of blue sky, mountains, and some dry plants. The photo has a vintage film texture. A medium shot of a seated portrait.
    2. An anime illustration in vibrant thick painting style of a white girl with cat ears holding a folder, showing a slightly dissatisfied expression. She has long dark purple hair and red eyes, wearing a dark gray skirt and a light gray top with a white waist tie and a name tag in bold Chinese characters that says "紫阳" (Ziyang). The background has a light yellow indoor tone, with faint outlines of some furniture visible. A pink halo hovers above her head, in a smooth Japanese cel-shading style. A close-up shot from a slightly elevated perspective.
    3. CG game concept digital art featuring a huge crocodile with its mouth wide open, with trees and thorns growing on its back. The crocodile's skin is rough and grayish-white, resembling stone or wood texture. Its back is lush with trees, shrubs, and thorny protrusions. With its mouth agape, the crocodile reveals a pink tongue and sharp teeth. The background features a dusk sky with some distant trees, giving the overall scene a dark and cold atmosphere. A close-up from a low angle.
    4. In the style of an American drama promotional poster, Walter White sits in a metal folding chair wearing a yellow protective suit, with the words "Breaking Bad" written in sans-serif English above him, surrounded by piles of dollar bills and blue plastic storage boxes. He wears glasses, staring forward, dressed in a yellow jumpsuit, with his hands resting on his knees, exuding a calm and confident demeanor. The background shows an abandoned, dim factory with light filtering through the windows. There's a noticeable grainy texture. A medium shot with a straight-on close-up of the character.

    Directly output the English text.
"""


def sample_frames(clip, folder, count, short_side):
    frames = read_video(str(clip / "gt.mp4"))
    index = np.linspace(0, len(frames) - 1, count).round().astype(int)
    paths = []
    for i in index:
        image = Image.fromarray(frames[i])
        scale = short_side / min(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
        path = Path(folder) / f"{clip.parent.parent.name}_{clip.name}_{int(i):05d}.png"
        image.save(path)
        paths.append(str(path))
    return paths, [int(i) for i in index], len(frames)


@torch.inference_mode()
def caption(model, processor, batch, folder, frames, short_side, max_new_tokens):
    messages, metadata = [], []
    for clip in batch:
        paths, positions, total = sample_frames(clip, folder, frames, short_side)
        messages.append([{"role": "system", "content": [{"type": "text", "text": VIDEO_PROMPT}]},
                         {"role": "user", "content": [{"type": "video", "video": paths}]}])
        metadata.append({"fps": 12.0, "total_num_frames": total, "frames_indices": positions})
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt", padding=True, padding_side="left",
                                           do_sample_frames=False, video_metadata=metadata)
    inputs = inputs.to(model.device).to(model.dtype)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True)
    texts = processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)
    return [t.strip() for t in texts]


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--captioner", type=Path, default=REPO / "models" / "Qwen" / "Qwen3-VL-30B-A3B-Instruct")
    parser.add_argument("--caption_frames", type=int, default=16)
    parser.add_argument("--short_side", type=int, default=270)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    clips = [clip for scene in list_scenes(args) for clip in sorted((scene / "clips").glob("*/"))
             if (clip / "gt.mp4").is_file() and (args.overwrite or not (clip / "caption.txt").is_file())]
    print(f"{len(clips)} clips to caption", flush=True)
    if not clips:
        return

    from transformers import Qwen3VLMoeForConditionalGeneration, Qwen3VLProcessor
    model = Qwen3VLMoeForConditionalGeneration.from_pretrained(str(args.captioner), dtype="auto", device_map="auto")
    processor = Qwen3VLProcessor.from_pretrained(str(args.captioner))
    torch.manual_seed(args.seed)

    todo = [clips[i:i + args.batch_size] for i in range(0, len(clips), args.batch_size)]
    done = 0
    start = time.time()
    with tempfile.TemporaryDirectory() as folder:
        while todo:
            batch = todo.pop(0)
            try:
                texts = caption(model, processor, batch, folder, args.caption_frames, args.short_side,
                                args.max_new_tokens)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(batch) == 1:
                    print(f"[{batch[0]}] out of memory, skipped", flush=True)
                    continue
                half = len(batch) // 2
                todo[:0] = [batch[:half], batch[half:]]
                continue
            for clip, text in zip(batch, texts):
                (clip / "caption.txt").write_text(text + "\n", encoding="utf-8")
                done += 1
                print(f"[{done}/{len(clips)}] {clip.parent.parent.name}/{clip.name}: {text[:90]}", flush=True)
    print(f"{done} captions in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
