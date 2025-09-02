#!/usr/bin/env python3
"""
Simple Movie Dataset Creator

Creates a focused dataset with:
- Movie name (from scene filename)
- IMDb rating
- Box office
- Cast

Uses existing data from final.json where available.
"""

import json
import re
from pathlib import Path

ROOT = Path(r"A:\vs _codes\Tagzilla_cts\be\Dataset")
SCENES_DIR = ROOT / "Scenes"
OUTPUT_JSON = ROOT / "simple_movie_dataset.json"

def extract_movie_info_from_filename(filename: str):
    """Extract movie title and IMDb ID from scene filename."""
    match = re.match(r"^(.+)_(\d{7})\.json$", filename)
    if not match:
        return None
    
    return {
        "name": match.group(1).strip(),
        "imdb_id": match.group(2)
    }

def main():
    print("Simple Movie Dataset Creator")
    print("=" * 40)
    
    # Load existing data from final.json
    final_json_path = ROOT / "final.json"
    existing_data = {}
    
    if final_json_path.exists():
        print("Loading existing data from final.json...")
        with final_json_path.open('r', encoding='utf-8') as f:
            final_data = json.load(f)
            for movie in final_data:
                if movie.get('imdbid'):
                    imdb_id = f"{int(movie['imdbid']):07d}"
                    existing_data[imdb_id] = movie
        print(f"Loaded data for {len(existing_data)} movies")
    
    # Process scene files
    print("Processing scene files...")
    scene_files = list(SCENES_DIR.glob("*.json"))
    
    movies = []
    with_data = 0
    without_data = 0
    
    for scene_file in scene_files:
        movie_info = extract_movie_info_from_filename(scene_file.name)
        if not movie_info:
            continue
        
        # Create movie entry
        movie_entry = {
            "movie_name": movie_info["name"],
            "imdb_rating": None,
            "box_office": None,
            "cast": []
        }
        
        # Add data from final.json if available
        if movie_info["imdb_id"] in existing_data:
            final_movie = existing_data[movie_info["imdb_id"]]
            movie_entry["imdb_rating"] = final_movie.get("imdb user rating")
            
            # Box office data (check multiple fields)
            box_office = final_movie.get("opening weekend")
            if not box_office or box_office == "NULL":
                box_office = final_movie.get("budget")  # Fallback to budget
            movie_entry["box_office"] = box_office if box_office != "NULL" else None
            
            # Cast data
            cast_str = final_movie.get("cast", "")
            if cast_str and cast_str != "NULL":
                movie_entry["cast"] = [actor.strip() for actor in cast_str.split(", ")]
            
            with_data += 1
        else:
            without_data += 1
        
        movies.append(movie_entry)
    
    # Sort by movie name
    movies.sort(key=lambda x: x["movie_name"])
    
    # Create final dataset
    dataset = {
        "metadata": {
            "total_movies": len(movies),
            "movies_with_imdb_data": with_data,
            "movies_without_data": without_data,
            "source": "Scenes folder + final.json",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "movies": movies
    }
    
    # Save to file
    with OUTPUT_JSON.open('w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    
    # Print summary
    print(f"\nDataset created: {OUTPUT_JSON}")
    print(f"Total movies: {len(movies)}")
    print(f"Movies with IMDb data: {with_data}")
    print(f"Movies without data: {without_data}")
    
    # Show sample entries
    print("\nSample entries:")
    for i, movie in enumerate(movies[:3]):
        print(f"\n{i+1}. {movie['movie_name']}")
        print(f"   IMDb Rating: {movie['imdb_rating']}")
        print(f"   Box Office: {movie['box_office']}")
        print(f"   Cast: {', '.join(movie['cast'][:3]) + ('...' if len(movie['cast']) > 3 else '')}")

if __name__ == "__main__":
    import time
    main()
