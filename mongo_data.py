from typing import List, Optional, Dict, Any, Tuple
from pymongo import MongoClient
from pymongo.collection import Collection

MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "movie_database"


def _extract_character_and_text(text: str) -> Dict[str, str]:
    """Extract character name and dialogue from text.
    
    Handles various formats:
    - 'CHARACTER: dialogue text'
    - '(continuing) dialogue text' 
    - Pure narrative text
    """
    if not text:
        return {"character": "NARRATOR", "text": ""}
    
    text = text.strip()
    
    # Check for character name pattern (UPPERCASE followed by colon)
    if ":" in text:
        parts = text.split(":", 1)
        potential_character = parts[0].strip()
        
        # Check if it looks like a character name (mostly uppercase, short)
        if (potential_character.isupper() and 
            len(potential_character) <= 20 and 
            not potential_character.startswith("(")):
            return {
                "character": potential_character,
                "text": parts[1].strip()
            }
    
    # Check for continuation pattern
    if text.startswith("(continuing)"):
        return {
            "character": "CONTINUED",
            "text": text
        }
    
    # Check for action/narrative (usually contains character names in description)
    if any(word in text.lower() for word in ["walks", "looks", "says", "enters", "exits", "stands"]):
        return {
            "character": "ACTION",
            "text": text
        }
    
    # Default to narrator for unstructured text
    return {
        "character": "NARRATOR", 
        "text": text
    }


def _get_db():
    client = MongoClient(MONGO_URI)
    return client, client[DB_NAME]


def get_movie_data(movie_id: str) -> Dict[str, Any]:
    client, db = _get_db()

    # Fetch screenplay (one per movie_id)
    screenplay = db.screenplays.find_one({"movie_id": movie_id})

    # Fetch metadata (one per movie_id since now metadata is a collection)
    metadata = db.output.find_one({"movie_id": movie_id})

    client.close()

    return {
        "screenplay": screenplay,
        "metadata": metadata
    }


def _build_filters(genre: Optional[str], year: Optional[str]) -> Dict[str, Any]:
    filters: Dict[str, Any] = {}
    if genre and genre.lower() not in ["all", "all genres"]:
        # Handle arrays and strings: use $in for arrays or exact match for strings.
        filters["$or"] = [
            {"genres": genre},
            {"genres": {"$in": [genre]}}
        ]
    if year and year.lower() not in ["all", "all years"]:
        if year.isdigit():
            filters["year"] = int(year)
        else:
            # Decades
            if year == "2020s":
                filters["year"] = {"$gte": 2020}
            elif year == "2010s":
                filters["year"] = {"$gte": 2010, "$lt": 2020}
            elif year == "2000s":
                filters["year"] = {"$gte": 2000, "$lt": 2010}
            elif year == "1990s":
                filters["year"] = {"$gte": 1990, "$lt": 2000}
    return filters


def _build_sort(sort: Optional[str]) -> List[Tuple[str, int]]:
    sort = (sort or "rating").lower()
    if sort == "rating":
        return [("imdb_rating", -1)]
    if sort == "year":
        return [("year", -1)]
    if sort == "title":
        return [("title", 1)]
    return [("imdb_rating", -1)]


def get_all_movies(
    page: int = 1,
    size: int = 20,
    genre: Optional[str] = None,
    year: Optional[str] = None,
    sort: Optional[str] = "rating",
) -> Dict[str, Any]:
    """Fetch paginated list of movies from MongoDB output collection.

    Returns a dict compatible with the frontend expectation used in /api/movies
    { movies: [...], total, page, size, total_pages }
    """
    client, db = _get_db()
    try:
        filters = _build_filters(genre, year)
        sort_spec = _build_sort(sort)
        skip = (page - 1) * size

        projection = {
            "_id": 0,
            "movie_id": 1,
            "title": 1,
            "year": 1,
            "imdb_rating": 1,
            "genres": 1,
            "directors": 1,
            "cast": 1,
            "imdb_id": 1,
            "plot": 1,
        }

        total = db.output.count_documents(filters if filters else {})
        cursor = (
            db.output.find(filters if filters else {}, projection)
            .sort(sort_spec)
            .skip(skip)
            .limit(size)
        )

        movies = []
        for doc in cursor:
            genres = doc.get("genres", [])
            if isinstance(genres, str):
                genres = [genres]
            cast = doc.get("cast", [])
            if isinstance(cast, str):
                cast = [cast]
            movies.append({
                "id": doc.get("movie_id") or str(doc.get("_id")),
                "title": doc.get("title", "Unknown Title"),
                "year": doc.get("year", "N/A"),
                "rating": doc.get("imdb_rating", 0),
                "genre": genres,
                "director": doc.get("directors", "Unknown Director"),
                "cast": cast,
                "imdb_id": doc.get("imdb_id", ""),
                "description": doc.get("plot", "No description available"),
                "poster": "https://images.pexels.com/photos/7991579/pexels-photo-7991579.jpeg?auto=compress&cs=tinysrgb&w=300&h=450&fit=crop",
            })

        return {
            "movies": movies,
            "total": total,
            "page": page,
            "size": size,
            "total_pages": (total + size - 1) // size,
        }
    finally:
        client.close()


def get_movie_detail_by_id(movie_id: str) -> Optional[Dict[str, Any]]:
    """Fetch a single movie detail combining metadata and a small parsed screenplay.
    The return structure matches the frontend expectation at /api/movies/{id}
    """
    client, db = _get_db()
    try:
        meta = db.output.find_one({"movie_id": movie_id}) or db.output.find_one({"_id": movie_id})
        if not meta:
            return None
        screenplay = db.screenplays.find_one({"movie_id": movie_id}) or {}
        scenes_raw = screenplay.get("scenes", []) or []
        # Return ALL scenes and dialogues for proper frontend pagination
        scenes: List[Dict[str, Any]] = []
        if scenes_raw:
            # Process ALL scenes, but split large dialogue lists into chunks
            for scene_data in scenes_raw:
                if "dialogues" in scene_data:
                    dialogue_list = scene_data["dialogues"]
                    
                    # If a scene has too many dialogues, split it into multiple "scenes" for pagination
                    max_dialogues_per_scene = 50  # Reasonable limit per scene view
                    
                    if len(dialogue_list) <= max_dialogues_per_scene:
                        # Normal scene - add all dialogues
                        scenes.append({
                            "location": scene_data.get("location", "Unknown"),
                            "time": scene_data.get("time", "Unknown"),
                            "dialogue": [
                                _extract_character_and_text(d.get("text", ""))
                                for d in dialogue_list if isinstance(d, dict)
                            ]
                        })
                    else:
                        # Large scene - split into chunks
                        for i in range(0, len(dialogue_list), max_dialogues_per_scene):
                            chunk = dialogue_list[i:i + max_dialogues_per_scene]
                            part_num = i//max_dialogues_per_scene + 1
                            scenes.append({
                                "location": f"{scene_data.get('location', 'Unknown')} (Part {part_num})",
                                "time": scene_data.get("time", "Unknown"),
                                "dialogue": [
                                    _extract_character_and_text(d.get("text", ""))
                                    for d in chunk if isinstance(d, dict)
                                ]
                            })

        genres = meta.get("genres", [])
        if isinstance(genres, str):
            genres = [genres]
        cast = meta.get("cast", [])
        if isinstance(cast, str):
            cast = [cast]

        # Character simple counts from sample
        characters: Dict[str, Any] = {}
        for scene in scenes:
            for d in scene.get("dialogue", []):
                c = d.get("character") or "UNKNOWN"
                characters.setdefault(c, {"name": c, "lines": 0})
                characters[c]["lines"] += 1
        character_list = sorted(list(characters.values()), key=lambda x: x["lines"], reverse=True)

        return {
            "id": meta.get("movie_id") or str(meta.get("_id")),
            "title": meta.get("title", "Unknown Title"),
            "year": meta.get("year", "N/A"),
            "rating": meta.get("imdb_rating", 0),
            "genre": genres,
            "director": meta.get("directors", "Unknown Director"),
            "writers": meta.get("writers", "Unknown Writer"),
            "cast": cast,
            "imdb_id": meta.get("imdb_id", ""),
            "description": meta.get("plot", "No description available"),
            "scenes": scenes,
            "total_scenes": len(scenes),
            "characters": character_list,
            "keywords": meta.get("keywords", []),
        }
    finally:
        client.close()


def get_movie_stats() -> Dict[str, Any]:
    """Get database statistics from MongoDB"""
    client, db = _get_db()
    try:
        total_movies = db.output.estimated_document_count()
        pipeline = [
            {"$group": {
                "_id": None, 
                "avg_rating": {"$avg": "$imdb_rating"}, 
                "award_winners": {"$sum": {"$cond": [{"$gte": ["$imdb_rating", 8.0]}, 1, 0]}}
            }}
        ]
        agg = list(db.output.aggregate(pipeline))
        avg_rating = 0
        award_winners = 0
        if agg:
            avg_rating = agg[0].get("avg_rating") or 0
            award_winners = agg[0].get("award_winners") or 0
        
        return {
            "total_movies": total_movies,
            "average_rating": round(avg_rating, 1) if avg_rating else 0,
            "award_winners": int(award_winners),
            "ai_accuracy": 95
        }
    finally:
        client.close()


def search_movies_mongo(query: str, size: int = 10) -> Dict[str, Any]:
    """Search movies in MongoDB using regex"""
    client, db = _get_db()
    try:
        regex = {"$regex": query, "$options": "i"}
        filters = {"$or": [
            {"title": regex},
            {"directors": regex},
            {"cast": regex},
            {"plot": regex}
        ]}
        projection = {
            "_id": 0,
            "movie_id": 1,
            "title": 1,
            "year": 1,
            "imdb_rating": 1,
            "genres": 1,
            "directors": 1,
            "cast": 1,
            "imdb_id": 1,
            "plot": 1,
        }
        cursor = db.output.find(filters, projection).limit(size)
        results: List[Dict[str, Any]] = []
        for doc in cursor:
            genres = doc.get("genres", [])
            if isinstance(genres, str):
                genres = [genres]
            cast = doc.get("cast", [])
            if isinstance(cast, str):
                cast = [cast]
            results.append({
                "id": doc.get("movie_id") or str(doc.get("_id")),
                "title": doc.get("title", "Unknown Title"),
                "year": doc.get("year", "N/A"),
                "rating": doc.get("imdb_rating", 0),
                "genre": genres,
                "director": doc.get("directors", "Unknown Director"),
                "cast": cast,
                "imdb_id": doc.get("imdb_id", ""),
                "description": doc.get("plot", "No description available"),
                "score": 1,
                "poster": "https://images.pexels.com/photos/7991579/pexels-photo-7991579.jpeg?auto=compress&cs=tinysrgb&w=300&h=450&fit=crop",
            })
        total = db.output.count_documents(filters)
        return {"results": results, "total": total}
    finally:
        client.close()
