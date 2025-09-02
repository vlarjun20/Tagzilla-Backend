import json
from pathlib import Path
from groq import Groq

# Initialize Groq client
client = Groq(api_key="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")

scene_folder = Path("dataset/scenes")
final_file = Path("dataset/final.json")

# Step 1: Collect movie_id mappings from scene files
scene_map = {}
for scene_file in scene_folder.glob("*.json"):
    try:
        with open(scene_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                movie_id = data.get("movie_id")
            elif isinstance(data, list) and len(data) > 0:
                movie_id = data[0].get("movie_id")
            else:
                movie_id = None
        if movie_id is not None:
            scene_map[scene_file.stem] = movie_id
    except Exception as e:
        print(f"⚠️ Error reading {scene_file}: {e}")

# Step 2: Load final.json
with open(final_file, "r", encoding="utf-8") as f:
    movies = json.load(f)

# Step 3: Ask Groq to map titles to filenames
prompt = f"""
You are given two sets of information:

1. Movie mapping from scene files (filename -> movie_id):
{json.dumps(scene_map, indent=2)}

2. A list of movies with titles (from final.json):
{json.dumps([m["title"] for m in movies], indent=2)}

Task: For each movie title, find the best matching filename and return a mapping {{"title": movie_id}}.
If no match, set movie_id = null.
"""

response = client.chat.completions.create(
    model="llama-3.1-8b-instant",  # you can swap with "llama3-70b" if you want better matching
    messages=[{"role": "user", "content": prompt}],
    temperature=0
)

mapping_text = response.choices[0].message["content"]
print("Groq Mapping Output:\n", mapping_text)

# Step 4: Parse Groq's output as JSON
try:
    groq_map = json.loads(mapping_text)
except:
    # If LLM returns extra text, strip it
    groq_map = json.loads(mapping_text.split("```")[-2])

# Step 5: Update final.json with movie_ids
for movie in movies:
    title = movie["title"]
    movie["movie_id"] = groq_map.get(title, None)

# Step 6: Save updated final.json
with open(final_file, "w", encoding="utf-8") as f:
    json.dump(movies, f, indent=2, ensure_ascii=False)

print("✅ final.json updated with movie_id from Groq matching")
