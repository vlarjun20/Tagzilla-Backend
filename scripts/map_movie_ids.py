#!/usr/bin/env python3
import json
import re
import sys
from pathlib import Path

ROOT = Path(r"A:\vs _codes\Tagzilla_cts\be\Dataset")
SCENES_DIR = ROOT / "Scenes"
FINAL_JSON = ROOT / "final.json"
BACKUP_JSON = ROOT / "final.json.bak"

# Build map from imdb 7-digit code (e.g., 0147800) -> movie_id from Scenes files
suffix_to_movie_id = {}

scene_files = list(SCENES_DIR.glob("*.json"))
for sf in scene_files:
    # Expect filename like "Title_0147800.json"
    m = re.search(r"_(\d{7})\.json$", sf.name)
    if not m:
        continue
    imdb7 = m.group(1)
    try:
        with sf.open("r", encoding="utf-8") as f:
            data = json.load(f)
        movie_id = data.get("movie_id")
        if isinstance(movie_id, int):
            suffix_to_movie_id[imdb7] = movie_id
    except Exception as e:
        print(f"WARN: failed reading {sf}: {e}")

if not FINAL_JSON.exists():
    print(f"ERROR: {FINAL_JSON} not found")
    sys.exit(1)

# Load final.json (array of movie dicts)
with FINAL_JSON.open("r", encoding="utf-8") as f:
    final_data = json.load(f)

updated = 0
skipped_no_match = 0
already_set = 0

for entry in final_data:
    # We only update if movie_id is null/None
    if entry.get("movie_id") is not None:
        already_set += 1
        continue
    imdbid_raw = entry.get("imdbid")
    if not imdbid_raw:
        skipped_no_match += 1
        continue
    # imdbid in final.json appears as digits like "120770" for tt0120770
    # pad to 7 digits
    try:
        imdb_num = int(str(imdbid_raw))
        imdb7 = f"{imdb_num:07d}"
    except Exception:
        # If imdbid is not numeric, try to extract trailing digits
        m = re.search(r"(\d{7})$", str(imdbid_raw))
        if m:
            imdb7 = m.group(1)
        else:
            skipped_no_match += 1
            continue

    movie_id = suffix_to_movie_id.get(imdb7)
    if movie_id is not None:
        entry["movie_id"] = movie_id
        updated += 1
    else:
        skipped_no_match += 1

# Backup then write
if updated:
    if not BACKUP_JSON.exists():
        FINAL_JSON.replace(BACKUP_JSON)
        # after replace, BACKUP_JSON has original, FINAL_JSON missing; write new final to FINAL_JSON
    else:
        # If a backup already exists, do not overwrite it; just write final.json directly
        pass
    with FINAL_JSON.open("w", encoding="utf-8") as f:
        json.dump(final_data, f, ensure_ascii=False, indent=2)

print(json.dumps({
    "scene_files": len(scene_files),
    "mappable": len(suffix_to_movie_id),
    "updated": updated,
    "already_set": already_set,
    "skipped_no_match": skipped_no_match
}, ensure_ascii=False))

