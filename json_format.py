import json
import os
from pathlib import Path

input_folder = Path("output")
output_folder = Path("normalized_output")
output_folder.mkdir(exist_ok=True)

def normalize_scene(entries, scene_id):
    scene = {
        "scene_id": f"scene_{scene_id:03d}",
        "location": None,
        "time": None,
        "characters": [],
        "dialogues": [],
        "topics": []
    }

    characters = set()

    for entry in entries:
        if not isinstance(entry, dict):
            continue

        head = entry.get("head_text", {})
        text = entry.get("text", "")

        # Location & time
        if "location" in head and not scene["location"]:
            loc = head["location"]
            if isinstance(loc, list):
                flat = []
                for item in loc:
                    if isinstance(item, list):
                        flat.extend(item)
                    else:
                        flat.append(item)
                scene["location"] = " ".join(str(x) for x in flat)
            else:
                scene["location"] = str(loc)

        if "ToD" in head and not scene["time"]:
            scene["time"] = head["ToD"]

        # Speaker (character)
        speaker = head.get("subj")
        if speaker:
            characters.add(speaker.upper())
            scene["dialogues"].append({
                "speaker": speaker.upper(),
                "text": text,
                "sentiment": None,   # placeholder
                "entities": []       # placeholder
            })
        else:
            if text:
                scene["dialogues"].append({
                    "speaker": None,
                    "text": text,
                    "sentiment": None,
                    "entities": []
                })

    scene["characters"] = list(characters)
    return scene

def process_file(file_path, scene_counter):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Flatten nested lists
    def flatten(entries):
        for e in entries:
            if isinstance(e, list):
                yield from flatten(e)
            else:
                yield e

    flat_entries = list(flatten(data))
    scene = normalize_scene(flat_entries, scene_counter)
    return scene

if __name__ == "__main__":
    scene_counter = 1
    for file in input_folder.glob("*.json"):
        scene = process_file(file, scene_counter)
        scene_counter += 1

        out_path = output_folder / file.name
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(scene, f, indent=2, ensure_ascii=False)

    print(f"Normalized files written to: {output_folder.resolve()}")
