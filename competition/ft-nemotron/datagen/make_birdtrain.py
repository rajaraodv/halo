"""Build the `birdtrain` dataset for auto-ontology-eval from the official BIRD train split.

This is the code that was actually run (an inline `uv run python - <<'E' ... E` block,
executed from the auto-ontology-eval checkout). The only changes from the inline
version are: the download path is a CLI argument instead of a hard-coded absolute
path, the logic is wrapped in main(), and comments were added. Selection logic,
seed and ordering are unchanged.

Run from the root of an auto-ontology-eval checkout (it imports
scripts/seed/seed_bird.py for `_write_metadata_json`, and needs the BIRD dev
databases already seeded at datasets/bird/dev/ so they can be excluded):

    uv run python path/to/make_birdtrain.py path/to/bird_train_dl

where bird_train_dl/train/ contains train.json and train_databases.zip, extracted
from https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip.

Output:
  datasets/birdtrain/dev/<db_id>/...         (sqlite + BIRD description CSVs + metadata.json)
  datasets/birdtrain/evaluation.json         (questions, BIRD evaluation.json layout)

Original run printed: 47 / questions 1851 tables in metadata 355 missing sqlite []
"""

import collections
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path


def main(dl: Path) -> None:
    sys.path.insert(0, "scripts/seed")
    import seed_bird as sb  # auto-ontology-eval's BIRD seeder

    z = zipfile.ZipFile(dl / "train/train_databases.zip")
    # uncompressed size of each <db_id>.sqlite
    sz = {
        i.filename.split("/")[1]: i.file_size
        for i in z.infolist()
        if i.filename.startswith("train_databases/") and i.filename.endswith(".sqlite")
    }
    qs = json.load(open(dl / "train/train.json"))
    cnt = collections.Counter(r["db_id"] for r in qs)
    # BIRD dev (Mini-Dev test) databases: never used for training data.
    dev_dbs = set(p.name for p in Path("datasets/bird/dev").iterdir())
    # Keep train DBs that are <= 70 MiB, have >= 20 questions, and are not dev DBs.
    pick = sorted(d for d in cnt if sz.get(d, 1e12) <= 70 * 2**20 and cnt[d] >= 20 and d not in dev_dbs)
    print(len(pick))

    dest = Path("datasets/birdtrain/dev")
    dest.mkdir(parents=True, exist_ok=True)
    for i in z.infolist():
        n = i.filename
        if not n.startswith("train_databases/") or n.endswith("/"):
            continue
        db = n.split("/")[1]
        if db not in pick:
            continue
        rel = Path(*Path(n).parts[1:])
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        with z.open(i) as src, open(out, "wb") as f:
            shutil.copyfileobj(src, f)

    tabs = 0
    for db in pick:
        tabs += sb._write_metadata_json(dest / db)

    # Up to 40 random questions per DB, seed 0, DBs in sorted order.
    random.seed(0)
    ev = []
    for db in pick:
        rows = [r for r in qs if r["db_id"] == db and r.get("SQL") and r.get("question")]
        random.shuffle(rows)
        ev += rows[:40]
    for i, r in enumerate(ev):
        r.setdefault("question_id", i)
        r["question_id"] = 100000 + i  # task_id in the SFT rows is "birdtrain-<question_id>"
        r.setdefault("difficulty", "unknown")  # BIRD train has no difficulty labels
    json.dump(ev, open("datasets/birdtrain/evaluation.json", "w"), indent=1)
    print(
        "questions", len(ev), "tables in metadata", tabs,
        "missing sqlite", [d for d in pick if not (dest / d / f"{d}.sqlite").exists()],
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
