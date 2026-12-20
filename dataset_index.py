"""Validate the original archive layout before training or evaluation."""
from pathlib import Path
from collections import Counter
import sys

CLASSES = ("Late Blight", "Healthy", "Early Blight")
MARKERS = ("rs_lb", "potato_healthy", "rs_early.b")


def index(root, split):
    folder = Path(root) / split
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing dataset folder: {folder}")
    rows = []
    for path in sorted(folder.glob("*/*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        labels = [i for i, marker in enumerate(MARKERS) if marker in path.name.lower()]
        if len(labels) != 1:
            raise ValueError(f"Unknown or ambiguous label: {path.name}")
        rows.append((str(path), labels[0]))
    if set(i for _, i in rows) != set(range(len(CLASSES))):
        raise ValueError(f"Expected all three classes in {folder}")
    return rows


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "dataset"
    for split in ("Train", "Test"):
        entries = index(root, split)
        print(split, len(entries), dict(Counter(CLASSES[i] for _, i in entries)))
