"""CLEVR yes/no questions with scene-graph measurements.

The scene-graph vector is an executable function of the rendered scene. It is
the grounding target and the source of the structural reward. It is not the
question answer.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision.io import read_image
from torchvision.transforms.functional import resize

from cdr.tasks import Batch

COLORS = ("gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow")
SHAPES = ("cube", "sphere", "cylinder")
SPATIAL = ("left", "right", "front", "behind")
SIDE_DIM = 1 + len(COLORS) + len(SHAPES) + 3


def question_vector(text: str, dim: int = 64) -> torch.Tensor:
    vec = torch.zeros(dim)
    for token in text.lower().replace("?", " ").split():
        digest = hashlib.md5(token.encode()).hexdigest()
        vec[int(digest, 16) % dim] += 1.0
    return vec / vec.norm().clamp_min(1.0)


def scene_vector(scene: dict) -> tuple[torch.Tensor, int, int]:
    objects = scene["objects"]
    count = len(objects)
    colors = torch.zeros(len(COLORS))
    shapes = torch.zeros(len(SHAPES))
    coords = []
    has_red = 0
    for obj in objects:
        if obj["color"] in COLORS:
            colors[COLORS.index(obj["color"])] += 1
        if obj["color"] == "red":
            has_red = 1
        if obj["shape"] in SHAPES:
            shapes[SHAPES.index(obj["shape"])] += 1
        coords.append(obj["3d_coords"])
    if count:
        colors = colors / count
        shapes = shapes / count
        mean = torch.tensor(coords, dtype=torch.float32).mean(dim=0)
    else:
        mean = torch.zeros(3)
    feat = torch.cat([torch.tensor([count / 10.0]), colors, shapes, mean])
    return feat, min(count, 5), has_red


def exist_color_rows(scenes: list[dict], split: str, limit: int | None) -> list[dict]:
    """Yes/no color existence. A pooled image encoder can learn this."""
    rows = []
    for scene in scenes:
        index = scene["image_index"]
        name = f"CLEVR_{split}_{index:06d}.png"
        for color in COLORS:
            present = any(obj["color"] == color for obj in scene["objects"])
            rows.append(
                {
                    "question": f"is there a {color} thing ?",
                    "answer": "yes" if present else "no",
                    "image_filename": name,
                    "image_index": index,
                }
            )
            if limit is not None and len(rows) >= limit:
                return rows
    return rows


def relate_hops(program: list) -> int:
    return sum(1 for step in program if str(step.get("function", "")).startswith("relate"))


def compose_path(root: Path, split: str) -> Path:
    return root / "cdr_slim" / f"compose_{split}.json"


def build_compose(root: str | Path, split: str, min_hops: int = 2) -> Path:
    """Yes/no questions with at least two relational hops.

    A single glance cannot answer these; they are the headroom check for
    extra reasoning states. Programs are counted from the official JSON and
    then dropped.
    """
    root = Path(root)
    dest = compose_path(root, split)
    if dest.exists():
        return dest
    questions = json.loads((root / "questions" / f"CLEVR_{split}_questions.json").read_text())
    scenes = json.loads((slim_path(root, split)).read_text())["scenes"]
    by_index = {scene["image_index"]: scene for scene in scenes}
    rows = []
    used = set()
    for question in questions["questions"]:
        if question["answer"] not in ("yes", "no"):
            continue
        if relate_hops(question.get("program", [])) < min_hops:
            continue
        if question["image_index"] not in by_index:
            continue
        rows.append(
            {
                "question": question["question"],
                "answer": question["answer"],
                "image_filename": question["image_filename"],
                "image_index": question["image_index"],
            }
        )
        used.add(question["image_index"])
    compact = [by_index[index] for index in sorted(used)]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"questions": rows, "scenes": compact, "min_hops": min_hops}))
    return dest


def _keep(question: dict, spatial_only: bool) -> bool:
    if question["answer"] not in ("yes", "no"):
        return False
    if not spatial_only:
        return True
    text = question["question"].lower()
    return any(word in text for word in SPATIAL)


def slim_path(root: Path, split: str) -> Path:
    return root / "cdr_slim" / f"{split}.json"


def build_slim(root: str | Path, split: str) -> Path:
    """Drop CLEVR programs and relationship tables. Those dominate parse time."""
    root = Path(root)
    dest = slim_path(root, split)
    if dest.exists():
        return dest
    questions = json.loads((root / "questions" / f"CLEVR_{split}_questions.json").read_text())
    scenes = json.loads((root / "scenes" / f"CLEVR_{split}_scenes.json").read_text())
    by_index = {scene["image_index"]: scene for scene in scenes["scenes"]}
    rows = []
    used = set()
    for question in questions["questions"]:
        if not _keep(question, True):
            continue
        rows.append(
            {
                "question": question["question"],
                "answer": question["answer"],
                "image_filename": question["image_filename"],
                "image_index": question["image_index"],
            }
        )
        used.add(question["image_index"])
    if len(rows) < 1000:
        rows = []
        used = set()
        for question in questions["questions"]:
            if not _keep(question, False):
                continue
            rows.append(
                {
                    "question": question["question"],
                    "answer": question["answer"],
                    "image_filename": question["image_filename"],
                    "image_index": question["image_index"],
                }
            )
            used.add(question["image_index"])
    compact_scenes = []
    for index in sorted(used):
        scene = by_index[index]
        compact_scenes.append(
            {
                "image_index": index,
                "objects": [
                    {"color": obj["color"], "shape": obj["shape"], "3d_coords": obj["3d_coords"]}
                    for obj in scene["objects"]
                ],
            }
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"questions": rows, "scenes": compact_scenes}))
    return dest


class ClevrYesNo(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        limit: int | None = None,
        image_size: int = 128,
        spatial_only: bool = True,
        mode: str = "spatial",
    ):
        root = Path(root)
        cached = compose_path(root, split) if mode == "compose" else slim_path(root, split)
        if cached.exists():
            payload = json.loads(cached.read_text())
            by_index = {scene["image_index"]: scene for scene in payload["scenes"]}
            if mode == "exist":
                rows = exist_color_rows(payload["scenes"], split, limit)
                limit = None
            else:
                rows = payload["questions"]
        else:
            questions = json.loads((root / "questions" / f"CLEVR_{split}_questions.json").read_text())
            scenes = json.loads((root / "scenes" / f"CLEVR_{split}_scenes.json").read_text())
            by_index = {scene["image_index"]: scene for scene in scenes["scenes"]}
            if mode == "exist":
                rows = exist_color_rows(scenes["scenes"], split, limit)
                limit = None
            else:
                rows = [q for q in questions["questions"] if _keep(q, spatial_only)]
                if spatial_only and len(rows) < 1000:
                    rows = [q for q in questions["questions"] if _keep(q, False)]
        if limit is not None:
            rows = rows[:limit]
        self.root = root
        self.split = split
        self.image_size = image_size
        self.rows = rows
        self.scenes = by_index
        self.images: dict[str, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _image(self, name: str) -> torch.Tensor:
        cached = self.images.get(name)
        if cached is None:
            path = self.root / "images" / self.split / name
            image = read_image(str(path))[:3].float() / 255.0
            cached = resize(image, [self.image_size, self.image_size])
            self.images[name] = cached
        return cached

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        scene = self.scenes[row["image_index"]]
        side, count_bucket, has_red = scene_vector(scene)
        return {
            "scene": self._image(row["image_filename"]),
            "question": question_vector(row["question"]),
            "answer": torch.tensor(1 if row["answer"] == "yes" else 0),
            "relation": torch.tensor(count_bucket),
            "unrelated": torch.tensor(has_red),
            "factor_id": torch.tensor(0),
            "side": side,
        }


def collate_clevr(rows: list[dict[str, torch.Tensor]]) -> Batch:
    def stack(key: str) -> torch.Tensor:
        return torch.stack([row[key] for row in rows])

    return Batch(
        scene=stack("scene"),
        question=stack("question"),
        answer=stack("answer"),
        relation=stack("relation"),
        unrelated=stack("unrelated"),
        factor_id=stack("factor_id"),
        side=stack("side"),
    )
