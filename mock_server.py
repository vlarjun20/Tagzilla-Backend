from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uvicorn

app = FastAPI(title="Tagzilla Movie API", description="AI-powered movie analysis API", version="1.0.0")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class SearchRequest(BaseModel):
    query: str
    type: str = "dialogue"
    size: int = 10

# Mock movie data
MOCK_MOVIES = [
    {
        "id": "1",
        "title": "The Shawshank Redemption",
        "year": 1994,
        "rating": 9.3,
        "genre": ["Drama"],
        "director": "Frank Darabont",
        "cast": ["Tim Robbins", "Morgan Freeman"],
        "imdb_id": "tt0111161",
        "description": "A thief who steals corporate secrets through the use of dream-sharing technology is given the inverse task of planting an idea into the mind of a C.E.O.",
        "poster": "https://images.pexels.com/photos/7991579/pexels-photo-7991579.jpeg?auto=compress&cs=tinysrgb&w=300&h=450&fit=crop",
        "scenes": [
            {
                "dialogue": [
                    {"character": "COBB", "text": "Dreams, they feel real while we're in them, right?"},
                    {"character": "ARTHUR", "text": "That's because time passes so much slower in dreams."},
                    {"character": "ARIADNE", "text": "But whose subconscious are we going into exactly?"},
                    {"character": "COBB", "text": "We're going into Fischer's mind. The question is are you prepared for this?"},
                ]
            }
        ],
        "total_scenes": 24,
        "characters": [
            {"name": "Cobb", "lines": 234},
            {"name": "Arthur", "lines": 189},
            {"name": "Ariadne", "lines": 156},
        ],
        "keywords": ["dream", "reality", "time", "limbo"],
        "writers": "Christopher Nolan"
    },
    {
        "id": "2", 
        "title": "The Godfather",
        "year": 1972,
        "rating": 9.2,
        "genre": ["Crime", "Drama"],
        "director": "Francis Ford Coppola",
        "cast": ["Marlon Brando", "Al Pacino"],
        "imdb_id": "tt0068646",
        "description": "The aging patriarch of an organized crime dynasty transfers control of his clandestine empire to his reluctant son.",
        "poster": "https://images.pexels.com/photos/8263297/pexels-photo-8263297.jpeg?auto=compress&cs=tinysrgb&w=300&h=450&fit=crop",
        "scenes": [
            {
                "dialogue": [
                    {"character": "DON CORLEONE", "text": "I'm gonna make him an offer he can't refuse."},
                    {"character": "MICHAEL", "text": "It's not personal, Sonny. It's strictly business."},
                ]
            }
        ],
        "total_scenes": 18,
        "characters": [
            {"name": "Don Corleone", "lines": 189},
            {"name": "Michael", "lines": 167},
            {"name": "Sonny", "lines": 134},
        ],
        "keywords": ["family", "business", "respect", "honor"],
        "writers": "Mario Puzo, Francis Ford Coppola"
    },
    {
        "id": "3",
        "title": "Interstellar", 
        "year": 2014,
        "rating": 8.6,
        "genre": ["Sci-Fi", "Drama"],
        "director": "Christopher Nolan",
        "cast": ["Matthew McConaughey", "Anne Hathaway"],
        "imdb_id": "tt0816692",
        "description": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.",
        "poster": "https://images.pexels.com/photos/8263297/pexels-photo-8263297.jpeg?auto=compress&cs=tinysrgb&w=300&h=450&fit=crop",
        "scenes": [
            {
                "dialogue": [
                    {"character": "COOPER", "text": "We used to look up at the sky and wonder at our place in the stars."},
                    {"character": "BRAND", "text": "Love is the one thing that transcends time and space."},
                ]
            }
        ],
        "total_scenes": 31,
        "characters": [
            {"name": "Cooper", "lines": 298},
            {"name": "Brand", "lines": 156},
            {"name": "TARS", "lines": 89},
        ],
        "keywords": ["space", "time", "love", "survival"],
        "writers": "Jonathan Nolan, Christopher Nolan"
    },
    {
        "id": "4",
        "title": "Inception",
        "year": 2010, 
        "rating": 8.8,
        "genre": ["Sci-Fi", "Thriller"],
        "director": "Christopher Nolan",
        "cast": ["Leonardo DiCaprio", "Marion Cotillard"],
        "imdb_id": "tt1375666",
        "description": "A thief who steals corporate secrets through the use of dream-sharing technology is given the inverse task.",
        "poster": "https://images.pexels.com/photos/8263297/pexels-photo-8263297.jpeg?auto=compress&cs=tinysrgb&w=300&h=450&fit=crop",
        "scenes": [
            {
                "dialogue": [
                    {"character": "COBB", "text": "Dreams, they feel real while we're in them, right?"},
                    {"character": "ARTHUR", "text": "That's because time passes so much slower in dreams."},
                ]
            }
        ],
        "total_scenes": 29,
        "characters": [
            {"name": "Cobb", "lines": 267},
            {"name": "Arthur", "lines": 145},
            {"name": "Ariadne", "lines": 123},
        ],
        "keywords": ["dream", "reality", "inception", "limbo"],
        "writers": "Christopher Nolan"
    }
]

@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "Tagzilla Movie API", "docs": "/docs"}

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "opensearch": "mock_mode"}

@app.get("/api/movies")
async def get_all_movies(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    genre: Optional[str] = Query(None),
    year: Optional[str] = Query(None),
    sort: str = Query("rating")
):
    """Get all movies with pagination and filtering"""
    try:
        # Filter movies
        filtered_movies = MOCK_MOVIES.copy()
        
        if genre and genre.lower() not in ['all', 'all genres']:
            filtered_movies = [m for m in filtered_movies if genre in m["genre"]]
        
        if year and year.lower() not in ['all', 'all years']:
            if year.isdigit():
                filtered_movies = [m for m in filtered_movies if m["year"] == int(year)]
            else:
                # Handle decade filters
                if year == '2020s':
                    filtered_movies = [m for m in filtered_movies if m["year"] >= 2020]
                elif year == '2010s':
                    filtered_movies = [m for m in filtered_movies if 2010 <= m["year"] < 2020]
                elif year == '2000s':
                    filtered_movies = [m for m in filtered_movies if 2000 <= m["year"] < 2010]
                elif year == '1990s':
                    filtered_movies = [m for m in filtered_movies if 1990 <= m["year"] < 2000]
        
        # Sort movies
        if sort.lower() == 'rating':
            filtered_movies.sort(key=lambda x: x["rating"], reverse=True)
        elif sort.lower() == 'year':
            filtered_movies.sort(key=lambda x: x["year"], reverse=True)
        elif sort.lower() == 'title':
            filtered_movies.sort(key=lambda x: x["title"])
        
        # Paginate
        start_idx = (page - 1) * size
        end_idx = start_idx + size
        paginated_movies = filtered_movies[start_idx:end_idx]
        
        return {
            "movies": paginated_movies,
            "total": len(filtered_movies),
            "page": page,
            "size": size,
            "total_pages": (len(filtered_movies) + size - 1) // size
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/movies/{movie_id}")
async def get_movie_detail(movie_id: str):
    """Get detailed movie information including screenplay"""
    try:
        movie = next((m for m in MOCK_MOVIES if m["id"] == movie_id), None)
        
        if not movie:
            raise HTTPException(status_code=404, detail="Movie not found")
        
        return movie
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/search")
async def search_movies(search_request: SearchRequest):
    """Search movies by dialogue or other criteria"""
    try:
        query = search_request.query.lower()
        search_type = search_request.type
        size = search_request.size
        
        if not query:
            raise HTTPException(status_code=400, detail="Query is required")
        
        # Simple search in mock data
        results = []
        for movie in MOCK_MOVIES:
            # Search in title, director, cast, description
            searchable_text = f"{movie['title']} {movie['director']} {' '.join(movie['cast'])} {movie['description']}".lower()
            
            if query in searchable_text:
                results.append({
                    **movie,
                    "score": 1.0  # Mock score
                })
        
        return {
            "results": results[:size],
            "total": len(results)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stats")
async def get_stats():
    """Get database statistics"""
    try:
        total_movies = len(MOCK_MOVIES)
        avg_rating = sum(m["rating"] for m in MOCK_MOVIES) / len(MOCK_MOVIES)
        award_winners = len([m for m in MOCK_MOVIES if m["rating"] >= 8.0])
        
        return {
            "total_movies": total_movies,
            "average_rating": round(avg_rating, 1),
            "award_winners": award_winners,
            "ai_accuracy": 95
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/movies/{movie_id}/download")
async def download_script(movie_id: str):
    """Download movie script"""
    try:
        movie = next((m for m in MOCK_MOVIES if m["id"] == movie_id), None)
        
        if not movie:
            raise HTTPException(status_code=404, detail="Movie not found")
        
        # Create mock screenplay content
        screenplay_content = f"Title: {movie['title']}\nYear: {movie['year']}\nDirector: {movie['director']}\n\n"
        
        if movie.get("scenes"):
            for scene_idx, scene in enumerate(movie["scenes"], 1):
                screenplay_content += f"SCENE {scene_idx}\n\n"
                for dialogue in scene["dialogue"]:
                    screenplay_content += f"{dialogue['character']}: {dialogue['text']}\n\n"
        
        return {
            "filename": f"{movie['title'].replace(' ', '_')}_script.txt",
            "content": screenplay_content
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    print("🚀 Starting Tagzilla FastAPI Mock Server...")
    print("📊 Using mock movie data for demonstration")
    print("🌐 API will be available at http://localhost:8001")
    print("📖 API documentation at http://localhost:8001/docs")
    
    uvicorn.run("mock_server:app", host="0.0.0.0", port=8001, reload=True)
