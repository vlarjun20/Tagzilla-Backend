import json
import pandas as pd
import re
from groq import Groq
from difflib import SequenceMatcher

client = Groq(api_key="your api key here")

movie_df = pd.read_json(r"A:/vs _codes/Tagzilla_cts/archive/movie_metadata/final.json")

def normalize(text):
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()

def fuzzy_match(a, b, threshold=0.6):
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio() >= threshold

def truncate(text, limit=300):
    return str(text)[:limit] + "..." if pd.notna(text) and len(str(text)) > limit else str(text)

def extract_scenes(scene_json_path, dialogue_input, max_results=5):
    with open(scene_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    all_entries = []
    def flatten(entries):
        for e in entries:
            if isinstance(e, list):
                flatten(e)
            else:
                all_entries.append(e)
    flatten(data)
    matched = []
    for entry in all_entries:
        if not isinstance(entry, dict):
            continue
        text = entry.get("text", "")
        if fuzzy_match(dialogue_input, text):
            matched.append({
                "location": entry.get("head_text", {}).get("location") or entry.get("head_text", {}).get("subj"),
                "speaker": entry.get("head_text", {}).get("subj"),
                "title": entry.get("head_type"),
                "text": text
            })
        if len(matched) >= max_results:
            break
    return matched

def extract_data_with_groq(movie_name, dialogue_input, scene_json_path):
    if 'title' not in movie_df.columns:
        return {"error": "'title' column not found in movie JSON."}
    movie_matches = movie_df[movie_df['title'].str.contains(movie_name, case=False, na=False)]
    if movie_matches.empty:
        return {"error": "Movie not found in metadata."}
    movie_matches = movie_matches.head(3)
    columns_to_include = [
        "title", "genres", "year", "budget", "production companies",
        "countries", "imdb user rating", "awards", "plot", "cast", "keywords"
    ]
    movie_context = "\n".join(
        movie_matches[columns_to_include].astype(str)
        .apply(lambda row: " | ".join(truncate(x) for x in row), axis=1)
    )
    matched_scenes = extract_scenes(scene_json_path, dialogue_input)
    scene_context = json.dumps(matched_scenes, ensure_ascii=False)
    prompt = f"""
    You are an AI assistant. Extract structured JSON from the given movie and scene context.

    Movie Context:
    {movie_context}

    Scene Context (matching dialogue):
    {scene_context}

    Task:
    - Return a JSON object with two keys: movie_details and scenes
    - movie_details must contain:
      dialogue (use plot), genre (genres), year, box_office (budget),
      production (production companies), country (countries), awards,
      imdb_rating (imdb user rating), top_scenes_sentiment (null),
      keywords, movie_name (title), characters (cast)
    - scenes must be a list of objects with: location, speaker, title, text
    - If any field is missing, use null or empty list
    - Output valid JSON ONLY
    """
    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}]
    )
    response_text = completion.choices[0].message.content.strip()
    response_text = re.sub(r"^json\s*|\s*$", "", response_text, flags=re.DOTALL).strip()
    try:
        return json.loads(response_text)
    except Exception as e:
        return {"error": f"Failed to parse JSON: {e}", "raw_response": response_text}

if __name__ == "__main__":
    movie_query = "Alone in the Dark"
    dialogue_query = "The sign on the front reads: OUR LADY OF PERPETUAL LIGHT ORPHANAGE"
    scene_file = r"output/Alone in the Dark_0369226.json"
    result = extract_data_with_groq(movie_query, dialogue_query, scene_file)
    print(json.dumps(result, indent=2, ensure_ascii=False))
