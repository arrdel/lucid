"""Frozen CLIP patch tokens shared by every CLEVR method.

The checkpoint is a perception front-end, not the claim. Coconut-style
continuous thoughts, broadcast credit, and state-measured credit all read
the same tokens.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torchvision.transforms.functional import to_pil_image

from cdr.clevr_data import ClevrYesNo

CLIP_ID = "openai/clip-vit-base-patch32"
N_SLOTS = 49
FEAT_DIM = 768
QUESTION_DIM = 512


def cache_path(root: str | Path, split: str, mode: str, limit: int) -> Path:
    return Path(root) / "cdr_clip" / f"{mode}_{split}_{limit}.pt"


@torch.inference_mode()
def build_clip_cache(
    root: str | Path,
    split: str,
    mode: str,
    limit: int,
    device: torch.device,
    batch_size: int = 32,
) -> Path:
    dest = cache_path(root, split, mode, limit)
    if dest.exists():
        return dest
    from transformers import CLIPModel, CLIPProcessor

    data = ClevrYesNo(root, split, limit=limit, mode=mode)
    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    model = CLIPModel.from_pretrained(CLIP_ID).eval().to(device)
    scenes = []
    questions = []
    answers = []
    relations = []
    unrelated = []
    sides = []
    for start in range(0, len(data), batch_size):
        rows = [data[i] for i in range(start, min(start + batch_size, len(data)))]
        images = [to_pil_image(row["scene"]) for row in rows]
        texts = [data.rows[i]["question"] for i in range(start, start + len(rows))]
        image_inputs = processor(images=images, return_tensors="pt")
        text_inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        image_inputs = {key: value.to(device) for key, value in image_inputs.items()}
        text_inputs = {key: value.to(device) for key, value in text_inputs.items()}
        patches = model.vision_model(**image_inputs).last_hidden_state[:, 1:, :]
        text = model.get_text_features(**text_inputs)
        scenes.append(patches.float().cpu())
        questions.append(text.float().cpu())
        answers.append(torch.stack([row["answer"] for row in rows]).cpu())
        relations.append(torch.stack([row["relation"] for row in rows]).cpu())
        unrelated.append(torch.stack([row["unrelated"] for row in rows]).cpu())
        sides.append(torch.stack([row["side"] for row in rows]).cpu())
        print(f"clip {split} {start + len(rows)}/{len(data)}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "scene": torch.cat(scenes),
            "question": torch.cat(questions),
            "answer": torch.cat(answers),
            "relation": torch.cat(relations),
            "unrelated": torch.cat(unrelated),
            "side": torch.cat(sides),
            "clip_id": CLIP_ID,
            "n_slots": N_SLOTS,
            "feat_dim": FEAT_DIM,
            "question_dim": QUESTION_DIM,
        },
        dest,
    )
    del model
    return dest


class CachedClevr(torch.utils.data.Dataset):
    def __init__(self, path: str | Path):
        blob = torch.load(path, weights_only=False)
        self.scene = blob["scene"]
        self.question = blob["question"]
        self.answer = blob["answer"]
        self.relation = blob["relation"]
        self.unrelated = blob["unrelated"]
        self.side = blob["side"]
        self.rows = [{"answer": "yes" if int(bit) == 1 else "no"} for bit in self.answer]

    def __len__(self) -> int:
        return int(self.answer.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "scene": self.scene[index],
            "question": self.question[index],
            "answer": self.answer[index].long(),
            "relation": self.relation[index].long(),
            "unrelated": self.unrelated[index].long(),
            "factor_id": torch.tensor(0),
            "side": self.side[index],
        }
