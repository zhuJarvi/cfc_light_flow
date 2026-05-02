from __future__ import annotations

import argparse
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare FlyingChairs split file")
    parser.add_argument("--root", type=str, required=True, help="Path to FlyingChairs_release")
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Output split file path. Default: <root>/FlyingChairs_train_val.txt",
    )
    parser.add_argument("--train-ratio", type=float, default=0.95, help="Train split ratio")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    data_root = root / "data" if (root / "data").exists() else root
    img1_files = sorted(data_root.glob("*_img1.ppm"))
    if not img1_files:
        raise ValueError(f"No '*_img1.ppm' found under {data_root}")

    n = len(img1_files)
    indices = list(range(n))
    rnd = random.Random(args.seed)
    rnd.shuffle(indices)

    n_train = int(n * args.train_ratio)
    train_set = set(indices[:n_train])
    labels = [1 if i in train_set else 2 for i in range(n)]

    out_path = Path(args.out) if args.out else (root / "FlyingChairs_train_val.txt")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(str(v) for v in labels) + "\n", encoding="utf-8")

    print(f"Total pairs: {n}")
    print(f"Train: {sum(1 for x in labels if x == 1)}  Val: {sum(1 for x in labels if x == 2)}")
    print(f"Split file written to: {out_path}")


if __name__ == "__main__":
    main()

