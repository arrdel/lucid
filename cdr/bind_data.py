"""Two-hop binding questions from CLEVR scene graphs.

Each object is one slot (color, shape, normalized 3D position). The question
asks whether the unique object of color A is left of the unique object of
color B, using image x. A reasoning state that may read only one object
cannot answer; two states can.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from cdr.clevr_data import COLORS, SHAPES

N_OBJECTS = 10
FEAT_DIM = len(COLORS) + len(SHAPES) + 3 + 1
QUESTION_DIM = len(COLORS) * 2
SIDE_DIM = 4


def cache_path(root: str | Path, split: str, limit: int) -> Path:
    return Path(root) / "cdr_bind" / f"{split}_{limit}.pt"


def _object_features(obj: dict) -> torch.Tensor:
    feat = torch.zeros(FEAT_DIM)
    feat[COLORS.index(obj["color"])] = 1.0
    feat[len(COLORS) + SHAPES.index(obj["shape"])] = 1.0
    pixel_x, pixel_y, _ = obj["pixel_coords"]
    coords = torch.tensor(
        [pixel_x / 480.0, pixel_y / 320.0, obj["3d_coords"][2] / 3.0],
        dtype=torch.float32,
    )
    feat[len(COLORS) + len(SHAPES) : len(COLORS) + len(SHAPES) + 3] = coords
    feat[-1] = 1.0
    return feat


def _pairs(scene: dict) -> list[dict]:
    groups: dict[str, list[int]] = {color: [] for color in COLORS}
    for index, obj in enumerate(scene["objects"]):
        groups[obj["color"]].append(index)
    unique = [color for color, indexes in groups.items() if len(indexes) == 1]
    rows = []
    objects = scene["objects"]
    for color_a in unique:
        for color_b in unique:
            if color_a == color_b:
                continue
            obj_a = objects[groups[color_a][0]]
            obj_b = objects[groups[color_b][0]]
            left = obj_a["pixel_coords"][0] < obj_b["pixel_coords"][0]
            slots = torch.zeros(N_OBJECTS, FEAT_DIM)
            for index, obj in enumerate(objects[:N_OBJECTS]):
                slots[index] = _object_features(obj)
            question = torch.zeros(QUESTION_DIM)
            question[COLORS.index(color_a)] = 1.0
            question[len(COLORS) + COLORS.index(color_b)] = 1.0
            count = min(len(objects), 5)
            coords = torch.tensor([obj["3d_coords"] for obj in objects], dtype=torch.float32)
            side = torch.cat([torch.tensor([len(objects) / 10.0]), coords.mean(dim=0) / 3.0])
            rows.append(
                {
                    "scene": slots,
                    "question": question,
                    "answer": torch.tensor(1 if left else 0),
                    "relation": torch.tensor(count),
                    "unrelated": torch.tensor(int(any(obj["material"] == "metal" for obj in objects))),
                    "side": side,
                }
            )
    return rows


def build_bind_cache(root: str | Path, split: str, limit: int, seed: int = 0) -> Path:
    dest = cache_path(root, split, limit)
    if dest.exists():
        return dest
    scenes = json.loads((Path(root) / "scenes" / f"CLEVR_{split}_scenes.json").read_text())["scenes"]
    rows: list[dict] = []
    for scene in scenes:
        rows.extend(_pairs(scene))
        if len(rows) >= limit * 4:
            break
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(rows), generator=generator)[:limit]
    chosen = [rows[int(index)] for index in order]
    blob = {key: torch.stack([row[key] for row in chosen]) for key in chosen[0]}
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, dest)
    return dest


class BindSet(Dataset):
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
