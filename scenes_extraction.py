import json
import re

def normalize_text(text):
    """Normalize text: lowercase, strip punctuation, remove extra spaces."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()  # remove extra spaces
    return text

def search_dialogue(json_file, dialogue_input):
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    matches = []
    normalized_input = normalize_text(dialogue_input)

    # If the JSON is a scene dict (not a list)
    if isinstance(data, dict) and "dialogues" in data:
        scenes = [data]
    # If JSON is a list of scenes
    elif isinstance(data, list):
        scenes = data
    else:
        return []

    for scene in scenes:
        dialogues = scene.get("dialogues", [])
        for entry in dialogues:
            text = entry.get("text", "")
            if normalized_input in normalize_text(text):
                matches.append({
                    "scene_id": scene.get("scene_id"),
                    "location": scene.get("location"),
                    "time": scene.get("time"),
                    "speaker": entry.get("speaker"),
                    "text": text,
                    "sentiment": entry.get("sentiment"),
                    "entities": entry.get("entities", [])
                })

    return matches


if __name__ == "__main__":
    json_path = "A:/vs _codes/Tagzilla_cts/be/Dataset/Scenes_output/2 Broke Girls_1845307.json"
    dialogue = input("Enter a dialogue to search: ")
    matches = search_dialogue(json_path, dialogue)

    if matches:
        print(json.dumps(matches, indent=2, ensure_ascii=False))
    else:
        print("No matches found.")
