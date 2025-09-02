#!/usr/bin/env python3
import json
import re
import requests
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(r"A:\vs _codes\Tagzilla_cts\be\Dataset")
SCENES_DIR = ROOT / "Scenes"
OUTPUT_JSON = ROOT / "imdb_movie_dataset.json"

def extract_movie_info_from_filename(filename: str) -> Optional[Dict[str, str]]:
    """Extract movie title and IMDb ID from scene filename."""
    # Pattern: "Movie Title_1234567.json"
    match = re.match(r"^(.+)_(\d{7})\.json$", filename)
    if not match:
        return None
    
    title = match.group(1).strip()
    imdb_id = match.group(2)
    return {
        "title": title,
        "imdb_id": imdb_id,
        "imdb_url": f"https://www.imdb.com/title/tt{imdb_id}/"
    }

def get_imdb_data_omdb(imdb_id: str, api_key: str = None) -> Dict:
    """Get movie data from OMDb API (requires API key)."""
    if not api_key:
        return {}
    
    try:
        url = f"http://www.omdbapi.com/?i=tt{imdb_id}&apikey={api_key}"
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            if data.get('Response') == 'True':
                return {
                    "imdb_rating": data.get('imdbRating'),
                    "cast": data.get('Actors', '').split(', ') if data.get('Actors') else [],
                    "box_office": data.get('BoxOffice'),
                    "genre": data.get('Genre'),
                    "director": data.get('Director'),
                    "year": data.get('Year'),
                    "plot": data.get('Plot'),
                    "runtime": data.get('Runtime'),
                    "metascore": data.get('Metascore')
                }
    except Exception as e:
        print(f"Error fetching OMDb data for {imdb_id}: {e}")
    return {}

def scrape_imdb_basic_info(imdb_id: str) -> Dict:
    """Basic web scraping approach (fallback method)."""
    # Note: This is a simplified approach and may not work reliably
    # due to IMDb's anti-scraping measures
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        url = f"https://www.imdb.com/title/tt{imdb_id}/"
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code == 200:
            content = response.text
            
            # Extract rating (very basic regex)
            rating_match = re.search(r'"ratingValue":"([0-9.]+)"', content)
            rating = rating_match.group(1) if rating_match else None
            
            return {
                "imdb_rating": rating,
                "cast": [],  # Would need more complex parsing
                "box_office": None,  # Would need more complex parsing
                "scraping_note": "Basic scraping - limited data"
            }
    except Exception as e:
        print(f"Error scraping IMDb for {imdb_id}: {e}")
    
    return {}

def create_movie_dataset(use_omdb: bool = False, omdb_api_key: str = None):
    """Create comprehensive movie dataset from Scenes folder."""
    
    print("Scanning Scenes folder...")
    scene_files = list(SCENES_DIR.glob("*.json"))
    print(f"Found {len(scene_files)} scene files")
    
    movies_data = []
    processed = 0
    skipped = 0
    
    for scene_file in scene_files:
        movie_info = extract_movie_info_from_filename(scene_file.name)
        if not movie_info:
            skipped += 1
            continue
        
        print(f"Processing: {movie_info['title']} (tt{movie_info['imdb_id']})")
        
        # Base movie data
        movie_data = {
            "title": movie_info["title"],
            "imdb_id": movie_info["imdb_id"],
            "imdb_url": movie_info["imdb_url"],
            "scene_file": scene_file.name
        }
        
        # Try to get additional IMDb data
        if use_omdb and omdb_api_key:
            imdb_data = get_imdb_data_omdb(movie_info["imdb_id"], omdb_api_key)
            movie_data.update(imdb_data)
            time.sleep(0.1)  # Rate limiting
        else:
            # Fallback to basic info (mostly just structure)
            movie_data.update({
                "imdb_rating": None,
                "cast": [],
                "box_office": None,
                "genre": None,
                "director": None,
                "year": None,
                "plot": None,
                "runtime": None,
                "metascore": None,
                "note": "No API key provided - only basic structure created"
            })
        
        movies_data.append(movie_data)
        processed += 1
        
        # Progress indicator
        if processed % 50 == 0:
            print(f"Processed {processed} movies...")
    
    # Sort by title
    movies_data.sort(key=lambda x: x['title'])
    
    # Create final dataset
    dataset = {
        "metadata": {
            "total_movies": len(movies_data),
            "source": "Scenes folder + IMDb data",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "Dataset created from scene filenames with IMDb information"
        },
        "movies": movies_data
    }
    
    # Save to file
    with OUTPUT_JSON.open('w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    
    print(f"\nDataset created: {OUTPUT_JSON}")
    print(f"Total movies processed: {processed}")
    print(f"Files skipped: {skipped}")
    
    return dataset

def create_sample_with_existing_data():
    """Create dataset using data we already have from final.json and scenes."""
    print("Creating dataset with existing data...")
    
    # Load existing final.json data
    final_json_path = ROOT / "final.json"
    existing_data = {}
    
    if final_json_path.exists():
        with final_json_path.open('r', encoding='utf-8') as f:
            final_data = json.load(f)
            for movie in final_data:
                imdb_id = f"{int(movie['imdbid']):07d}"  # Pad to 7 digits
                existing_data[imdb_id] = movie
    
    # Process scene files
    scene_files = list(SCENES_DIR.glob("*.json"))
    movies_data = []
    
    for scene_file in scene_files:
        movie_info = extract_movie_info_from_filename(scene_file.name)
        if not movie_info:
            continue
        
        imdb_id = movie_info["imdb_id"]
        
        # Base data from filename
        movie_data = {
            "title": movie_info["title"],
            "imdb_id": imdb_id,
            "imdb_url": movie_info["imdb_url"],
            "scene_file": scene_file.name
        }
        
        # Add data from final.json if available
        if imdb_id in existing_data:
            final_movie = existing_data[imdb_id]
            movie_data.update({
                "imdb_rating": final_movie.get("imdb user rating"),
                "metascore": final_movie.get("metascore"),
                "year": final_movie.get("year"),
                "cast": final_movie.get("cast", "").split(", ") if final_movie.get("cast") else [],
                "directors": final_movie.get("directors"),
                "writers": final_movie.get("writers"),
                "producers": final_movie.get("producers"),
                "genres": final_movie.get("genres"),
                "plot": final_movie.get("plot"),
                "budget": final_movie.get("budget"),
                "opening_weekend": final_movie.get("opening weekend"),
                "countries": final_movie.get("countries"),
                "awards": final_movie.get("awards"),
                "movie_id": final_movie.get("movie_id")
            })
        else:
            # Default structure when no final.json data available
            movie_data.update({
                "imdb_rating": None,
                "cast": [],
                "box_office": None,
                "note": "Data not found in existing final.json"
            })
        
        movies_data.append(movie_data)
    
    # Sort by title
    movies_data.sort(key=lambda x: x['title'])
    
    # Create dataset
    dataset = {
        "metadata": {
            "total_movies": len(movies_data),
            "source": "Scenes folder + final.json existing data",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "movies_with_data": len([m for m in movies_data if m.get("imdb_rating")]),
            "movies_without_data": len([m for m in movies_data if not m.get("imdb_rating")])
        },
        "movies": movies_data
    }
    
    # Save dataset
    with OUTPUT_JSON.open('w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    
    print(f"\nDataset created: {OUTPUT_JSON}")
    print(f"Total movies: {len(movies_data)}")
    print(f"Movies with IMDb data: {dataset['metadata']['movies_with_data']}")
    print(f"Movies without data: {dataset['metadata']['movies_without_data']}")
    
    return dataset

if __name__ == "__main__":
    print("IMDb Movie Dataset Creator")
    print("=" * 50)
    
    # For now, create dataset with existing data
    # To use OMDb API, you would need to get an API key from http://www.omdbapi.com/
    print("Creating dataset with existing data from final.json...")
    create_sample_with_existing_data()
    
    print("\nNote: To get fresh IMDb data, you can:")
    print("1. Get an OMDb API key from http://www.omdbapi.com/")
    print("2. Modify this script to use the API key")
    print("3. Or implement other IMDb data sources")
