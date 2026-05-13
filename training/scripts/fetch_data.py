import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_REP = ROOT / "training" / "data_rep"
if not DATA_REP.parent.exists():
    DATA_REP = ROOT / "data_rep"

FILES = [
    ("1-lUhnAZHPCPfZjZ3wnn4I1tEeQomNgXc", "markup/ru_cat_v4_train_raw_markup.tsv", "markup", 84),
    ("1SPCMUEGaqQRZpxtF6RCW7WjXUsvesqoy", "markup/ru_cat_v4_train_annot.json", "markup", 8),
    ("1eRCTnRGCBOMfXzd4jwbK4V0i0huN2UOU", "markup/ru_cat_v4_train_manual_annot.json", "markup", 3),
    ("1o3Y6SxYKC4cr7fKBS9eshj6fMpVam_pg", "markup/ru_cat_v4_test_raw_markup.tsv", "markup", 22),
    ("1iMlSyuxhWk1yLzr73JEQ6pRJ5jDbUlYX", "markup/ru_cat_v4_test_annot.json", "markup", 2),
    ("1uqO5vtxzt62z-2nx9wlABZ1N6jzEkQh-", "markup/ft_ru_cat_v4_train.txt", "markup", 8),
    ("1LpFBR0gQYeNa3qCs-2O2YbJ4FVNsBOoh", "markup/ft_ru_cat_v4_train_manual.txt", "markup", 3),
    ("1sr1P8V7DXEz1ecwIQkf0FP9Lwq3Z-JT8", "markup/ft_ru_cat_v4_test.txt", "markup", 2),
    ("1Ty9719nVVA9k1ZD_4P6cfd6L-zoBgyPl", "markup/en_cat_v4_train_annot.json", "markup", 11),
    ("1gp5muxVkVUEeyv4IrpmHtmzzOpPhMkiK", "markup/en_cat_v4_test_annot.json", "markup", 2),
    ("1i1JCaXmjncQ4cs91GAwVLKpVY9FfKRlI", "markup/ft_en_cat_v4_train.txt", "markup", 11),
    ("1Li3DKCXmmuQbX1w1ihnIMPUO2a5voAL4", "markup/ft_en_cat_v4_test.txt", "markup", 2),
    ("1mSGxwqO5fQPYzoJQL0FeNDGG3hKnOAr5", "markup/ru_pairs_raw_markup.tsv", "markup", 45),
    ("14KPI39f8qN_gkjq4RAh8KqQahPy3UfPa", "markup/ru_clustering_0517.tsv", "markup", 14),
    ("1JV3KRqfi64XZriFMVkTx-XxEFKGzj4p8", "markup/en_pairs_raw_markup.tsv", "markup", 33),
    ("1DVtNZxqE5FT0J6PX8521-4QwVj7HtHor", "data/ru_tg_1101_0510.jsonl.tar.gz", "data", 34),
    ("1GladZkatPuqYJMsKJS5RnhBbpREP0IV_", "data/ru_tg_0511_0517.jsonl.tar.gz", "data", 40),
    ("1OiN3qi9c4cDNL21Dg3IT4ML1L71QbK-W", "data/en_tg_1101_0510.jsonl.tar.gz", "data", 585),
    ("1mAmXi6bQlEI7THgShT6wXSePzLrrT5vS", "data/en_tg_0511_0517.jsonl.tar.gz", "data", 40),
]


def _download(file_id, dst):
    try:
        import gdown
    except ImportError:
        print("error: install gdown first → pip install gdown", file=sys.stderr)
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={file_id}"
    try:
        out = gdown.download(url, str(dst), quiet=False)
        return bool(out)
    except Exception as exc:
        print(f"  ✗ {dst.name}: {exc}")
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=("markup", "data", "all"), default="all")
    p.add_argument("--skip-existing", action="store_true",
                   help="Don't re-download files that already exist")
    p.add_argument("--dst", default=str(DATA_REP),
                   help=f"Target directory (default: {DATA_REP})")
    args = p.parse_args()

    dst_root = Path(args.dst)
    selected = [
        (fid, dst_root / rel, group, mb)
        for (fid, rel, group, mb) in FILES
        if args.only in ("all", group)
    ]
    total_mb = sum(mb for _, _, _, mb in selected)
    print(f"will fetch {len(selected)} files (≈ {total_mb:,} MB total) → {dst_root}")

    ok = fail = skipped = 0
    for fid, dst, _, _ in selected:
        if args.skip_existing and dst.exists() and dst.stat().st_size > 0:
            print(f"  · {dst.name}: skipped (exists)")
            skipped += 1
            continue
        print(f"  ⬇  {dst.name}")
        if _download(fid, dst):
            ok += 1
        else:
            fail += 1

    print(f"\nDone. ok={ok}, failed={fail}, skipped={skipped}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
