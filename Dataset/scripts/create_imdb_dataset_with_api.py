#!/usr/bin/env python3
"""
Enhanced IMDb Movie Dataset Creator with API Integration

This script creates a comprehensive movie dataset by:
1. Extracting movie information from Scenes folder filenames
2. Using existing data from final.json
3. Optionally fetching fresh data from OMDb API (requires free API key)

To get an OMDb API key (free): http://www.omdbapi.com/

Usage:
    python create_imdb_dataset_with_api.py                    # Use existing data
    python create_imdb_dataset_with_api.py --api-key YOUR_KEY # Fetch fresh data
"""

import json
import re
import requests
import time
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(r"A:\vs _codes\Tagzilla_cts\be\Dataset")
SCENES_DIR = ROOT / "Scenes"
OUTPUT_JSON = ROOT / "imdb_movie_dataset.json"

class IMDbDataFetcher:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Movie Dataset Creator 1.0'
        })
    
    def fetch_omdb_data(self, imdb_id: str) -> Dict:
        """Fetch movie data from OMDb API."""
        if not self.api_key:
            return {}
        
        try:
            url = "http://www.omdbapi.com/"
            params = {
                'i': f'tt{imdb_id}',
                'apikey': self.api_key,
                'plot': 'full'
            }
            
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            if data.get('Response') == 'True':
                return self._parse_omdb_response(data)
            else:
                print(f"OMDb API error for {imdb_id}: {data.get('Error', 'Unknown error')}")
                return {}
                
        except Exception as e:
            print(f"Error fetching OMDb data for {imdb_id}: {e}")
            return {}
    
    def _parse_omdb_response(self, data: Dict) -> Dict:
        """Parse OMDb API response into our dataset format."""
        return {
            "imdb_rating": data.get('imdbRating') if data.get('imdbRating') != 'N/A' else None,
            "metascore": data.get('Metascore') if data.get('Metascore') != 'N/A' else None,
            "year": data.get('Year'),
            "cast": [actor.strip() for actor in data.get('Actors', '').split(',') if actor.strip()] if data.get('Actors') != 'N/A' else [],
            "directors": data.get('Director') if data.get('Director') != 'N/A' else None,
            "writers": data.get('Writer') if data.get('Writer') != 'N/A' else None,
            "genres": data.get('Genre') if data.get('Genre') != 'N/A' else None,
            "plot": data.get('Plot') if data.get('Plot') != 'N/A' else None,
            "runtime": data.get('Runtime') if data.get('Runtime') != 'N/A' else None,
            "box_office": data.get('BoxOffice') if data.get('BoxOffice') != 'N/A' else None,
            "production": data.get('Production') if data.get('Production') != 'N/A' else None,
            "country": data.get('Country') if data.get('Country') != 'N/A' else None,
            "language": data.get('Language') if data.get('Language') != 'N/A' else None,
            "awards": data.get('Awards') if data.get('Awards') != 'N/A' else None,
            "poster_url": data.get('Poster') if data.get('Poster') not in ['N/A', None] else None,
            "rated": data.get('Rated') if data.get('Rated') != 'N/A' else None,
            "released": data.get('Released') if data.get('Released') != 'N/A' else None,
            "imdb_votes": data.get('imdbVotes') if data.get('imdbVotes') != 'N/A' else None,
            "data_source": "OMDb API"
        }

def extract_movie_info_from_filename(filename: str) -> Optional[Dict[str, str]]:
    """Extract movie title and IMDb ID from scene filename."""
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

def load_existing_data(final_json_path: Path) -> Dict[str, Dict]:
    """Load existing movie data from final.json."""
    existing_data = {}
    
    if final_json_path.exists():
        try:
            with final_json_path.open('r', encoding='utf-8') as f:
                final_data = json.load(f)
                for movie in final_data:
                    if movie.get('imdbid'):
                        imdb_id = f"{int(movie['imdbid']):07d}"
                        existing_data[imdb_id] = movie
                        
        except Exception as e:
            print(f"Error loading final.json: {e}")
    
    return existing_data

def create_movie_entry(movie_info: Dict, existing_data: Dict, fetcher: Optional[IMDbDataFetcher] = None) -> Dict:
    """Create a movie entry with all available data."""
    imdb_id = movie_info["imdb_id"]
    
    # Base data from filename
    movie_data = {
        "title": movie_info["title"],
        "imdb_id": imdb_id,
        "imdb_url": movie_info["imdb_url"],
        "scene_file": f"{movie_info['title']}_{imdb_id}.json"
    }
    
    # Add existing data from final.json if available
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
            "movie_id": final_movie.get("movie_id"),
            "data_source": "final.json"
        })
    
    # Fetch fresh data from OMDb API if available and requested
    if fetcher and fetcher.api_key:
        try:
            fresh_data = fetcher.fetch_omdb_data(imdb_id)
            if fresh_data:
                # Update with fresh data (override existing where available)
                movie_data.update(fresh_data)
                movie_data["data_source"] = "OMDb API (fresh)"
            time.sleep(0.1)  # Rate limiting
        except Exception as e:
            print(f"Error fetching data for {movie_info['title']}: {e}")
    
    # Set defaults for missing data
    for field in ["imdb_rating", "cast", "box_office"]:
        if field not in movie_data:
            movie_data[field] = [] if field == "cast" else None
    
    return movie_data

def create_dataset_parallel(use_api: bool = False, api_key: str = None, max_workers: int = 5):
    """Create dataset with optional parallel API fetching."""
    print("IMDb Movie Dataset Creator (Enhanced)")
    print("=" * 50)
    
    # Initialize fetcher
    fetcher = IMDbDataFetcher(api_key) if use_api else None
    
    # Load existing data
    print("Loading existing data from final.json...")
    existing_data = load_existing_data(ROOT / "final.json")
    print(f"Loaded data for {len(existing_data)} movies from final.json")
    
    # Get scene files
    print("Scanning Scenes folder...")
    scene_files = list(SCENES_DIR.glob("*.json"))
    print(f"Found {len(scene_files)} scene files")
    
    # Extract movie info
    movie_infos = []
    for scene_file in scene_files:
        movie_info = extract_movie_info_from_filename(scene_file.name)
        if movie_info:
            movie_infos.append(movie_info)
    
    print(f"Processing {len(movie_infos)} movies...")
    
    # Process movies
    movies_data = []
    if use_api and api_key and max_workers > 1:
        # Parallel processing for API calls
        print(f"Using {max_workers} threads for API calls...")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_info = {
                executor.submit(create_movie_entry, info, existing_data, fetcher): info 
                for info in movie_infos
            }
            
            completed = 0
            for future in as_completed(future_to_info):
                movie_data = future.result()
                movies_data.append(movie_data)
                completed += 1
                
                if completed % 50 == 0:
                    print(f"Processed {completed}/{len(movie_infos)} movies...")
    else:
        # Sequential processing
        for i, movie_info in enumerate(movie_infos, 1):
            movie_data = create_movie_entry(movie_info, existing_data, fetcher)
            movies_data.append(movie_data)
            
            if i % 50 == 0:
                print(f"Processed {i}/{len(movie_infos)} movies...")
    
    # Sort by title
    movies_data.sort(key=lambda x: x['title'])
    
    # Create statistics
    stats = {
        "total_movies": len(movies_data),
        "with_imdb_rating": len([m for m in movies_data if m.get("imdb_rating")]),
        "with_cast_data": len([m for m in movies_data if m.get("cast") and len(m["cast"]) > 0]),
        "with_box_office": len([m for m in movies_data if m.get("box_office")]),
        "data_sources": {}
    }
    
    # Count data sources
    for movie in movies_data:
        source = movie.get("data_source", "unknown")
        stats["data_sources"][source] = stats["data_sources"].get(source, 0) + 1
    
    # Create final dataset
    dataset = {
        "metadata": {
            **stats,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source_description": "Movies extracted from Scenes folder with IMDb data",
            "api_used": bool(use_api and api_key),
            "note": "Comprehensive movie dataset with ratings, cast, and box office data"
        },
        "movies": movies_data
    }
    
    # Save dataset
    with OUTPUT_JSON.open('w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    
    # Print summary
    print(f"\n" + "=" * 50)
    print(f"Dataset created: {OUTPUT_JSON}")
    print(f"Total movies: {stats['total_movies']}")
    print(f"Movies with IMDb ratings: {stats['with_imdb_rating']}")
    print(f"Movies with cast data: {stats['with_cast_data']}")
    print(f"Movies with box office data: {stats['with_box_office']}")
    print(f"Data sources: {dict(stats['data_sources'])}")
    
    return dataset

def main():
    parser = argparse.ArgumentParser(description="Create IMDb movie dataset from Scenes folder")
    parser.add_argument("--api-key", help="OMDb API key for fetching fresh data")
    parser.add_argument("--max-workers", type=int, default=5, help="Number of threads for API calls")
    parser.add_argument("--no-existing", action="store_true", help="Don't use existing final.json data")
    
    args = parser.parse_args()
    
    if args.api_key:
        print("Using OMDb API to fetch fresh IMDb data...")
        create_dataset_parallel(use_api=True, api_key=args.api_key, max_workers=args.max_workers)
    else:
        print("Using existing data from final.json...")
        create_dataset_parallel(use_api=False)
        print("\nTo fetch fresh data from IMDb, get a free API key from: http://www.omdbapi.com/")

if __name__ == "__main__":
    main()
