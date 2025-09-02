from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uvicorn
import tempfile
import os
import json
import time

# Our Mongo helpers
from mongo_data import get_all_movies, get_movie_detail_by_id, get_movie_stats, search_movies_mongo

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

class ScriptAnalysisRequest(BaseModel):
    script_text: str
    movie_title: Optional[str] = "Untitled Script"

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Simple health response since Mongo is accessed per-request
        return {"status": "healthy", "database": "mongodb"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")

@app.get("/api/movies")
async def api_get_all_movies(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    genre: Optional[str] = Query(None),
    year: Optional[str] = Query(None),
    sort: str = Query("rating")
):
    """Get all movies with pagination and filtering from MongoDB"""
    try:
        return get_all_movies(page=page, size=size, genre=genre, year=year, sort=sort)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/movies/{movie_id}")
async def get_movie_detail(movie_id: str):
    """Get detailed movie information including screenplay from MongoDB"""
    try:
        detail = get_movie_detail_by_id(movie_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Movie not found")
        return detail
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/search")
async def search_movies(search_request: SearchRequest):
    """Search movies using MongoDB"""
    try:
        query = (search_request.query or "").strip()
        size = search_request.size or 10
        if not query:
            raise HTTPException(status_code=400, detail="Query is required")
        
        return search_movies_mongo(query, size)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stats")
async def get_stats():
    """Get database statistics from MongoDB"""
    try:
        return get_movie_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/movies/{movie_id}/download")
async def download_script(movie_id: str):
    """Download movie script from MongoDB"""
    try:
        from pymongo import MongoClient
        client = MongoClient("mongodb://localhost:27017/")
        db = client["movie_database"]
        
        meta = db.output.find_one({"movie_id": movie_id}) or db.output.find_one({"_id": movie_id})
        screenplay = db.screenplays.find_one({"movie_id": movie_id}) or {}
        
        title = meta.get("title", "Unknown Movie") if meta else "Unknown Movie"
        
        # Extract screenplay content
        screenplay_content = "No screenplay available"
        scenes = screenplay.get("scenes", []) if screenplay else []
        if scenes:
            lines = []
            for scene in scenes[:5]:  # First 5 scenes only
                dialogues = scene.get("dialogues", [])
                for dialogue in dialogues:
                    character = dialogue.get("speaker", "")
                    text = dialogue.get("text", "")
                    if character and text:
                        lines.append(f"{character}: {text}")
            screenplay_content = "\n".join(lines) if lines else "No screenplay available"
        
        script_content = f"Title: {title}\n\n{screenplay_content}"
        client.close()
        
        return {
            "filename": f"{title.replace(' ', '_')}_script.txt",
            "content": script_content
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/analyze-script")
async def analyze_script(request: ScriptAnalysisRequest):
    """Analyze script text using the enhanced RAG system"""
    try:
        if not request.script_text.strip():
            raise HTTPException(status_code=400, detail="Script text is required")
        
        # Import and use the enhanced analyzer
        from rag import enhanced_analyze_movie_script
        
        start_time = time.time()
        
        # Run the enhanced analysis
        results = enhanced_analyze_movie_script(
            script_text=request.script_text,
            movie_title=request.movie_title or "Untitled Script"
        )
        
        processing_time = time.time() - start_time
        
        # Transform and format response for frontend
        imdb_data = results.get("imdb_prediction", {})
        genre_data = results.get("genre_classification", {})
        ad_data = results.get("ad_suggestions", {})
        award_data = results.get("award_potential", {})
        similar_data = results.get("similar_movies", {})
        
        # Transform IMDb prediction
        imdb_prediction = {
            "rating": str(imdb_data.get("rating", "N/A")).replace("/10", ""),
            "confidence": imdb_data.get("confidence", "0%").replace("%", ""),
            "range": {
                "min": imdb_data.get("range", [0, 0])[0] if isinstance(imdb_data.get("range"), (list, tuple)) else imdb_data.get("predicted_range", "0 - 0").split(" - ")[0],
                "max": imdb_data.get("range", [0, 0])[1] if isinstance(imdb_data.get("range"), (list, tuple)) else imdb_data.get("predicted_range", "0 - 0").split(" - ")[1]
            },
            "reasoning": imdb_data.get("reasoning", "")
        }
        
        # Transform genre classification
        genre_classification = {
            "primary": genre_data.get("primary_genre", "Unknown"),
            "confidence": genre_data.get("primary_confidence", "0%").replace("% confidence", "").replace("%", ""),
            "alternatives": genre_data.get("alternative_classifications", []),
            "reasoning": genre_data.get("primary_reasoning", "")
        }
        
        # Transform ad suggestions
        ad_suggestions = {
            "total_ads_found": ad_data.get("total_ads_suggested", 0),
            "keywords_detected": len(set().union(*[ad.get("matched_keywords", []) for ad in ad_data.get("suggested_ads", [])])),
            "suggested_ads": ad_data.get("suggested_ads", [])
        }
        
        # Transform award potential
        award_potential = {
            "likelihood": award_data.get("overall", "Unknown"),
            "confidence": award_data.get("confidence", "0%").replace("% confidence", "").replace("%", ""),
            "categories": [
                {
                    "category": cat,
                    "probability": details.get("probability", 0) if isinstance(details, dict) else details
                }
                for cat, details in award_data.get("category_breakdown", {}).items()
            ]
        }
        
        # Transform similar movies
        similar_movies = similar_data.get("movies", [])
        
        response = {
            "movie_title": request.movie_title or "Untitled Script",
            "processing_time": processing_time,
            "analysis_method": results.get("analysis_method", "Enhanced AI Analysis"),
            "imdb_prediction": imdb_prediction,
            "genre_classification": genre_classification,
            "ad_suggestions": ad_suggestions,
            "award_potential": award_potential,
            "similar_movies": similar_movies,
            "script_metadata": {
                "length": len(request.script_text),
                "lines": len(request.script_text.split('\n')),
                "words": len(request.script_text.split())
            }
        }
        
        return response
        
    except Exception as e:
        print(f"Script analysis error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.post("/api/upload-script")
async def upload_script(file: UploadFile = File(...)):
    """Upload and analyze a script file"""
    try:
        # Validate file type
        if not file.filename or not file.filename.endswith('.txt'):
            raise HTTPException(status_code=400, detail="Only .txt files are supported")
        
        # Read file content
        content = await file.read()
        script_text = content.decode('utf-8')
        
        if not script_text.strip():
            raise HTTPException(status_code=400, detail="Script file is empty")
        
        # Extract movie title from filename (remove .txt extension)
        movie_title = file.filename.replace('.txt', '').replace('_', ' ').title()
        
        # Import and use the enhanced analyzer
        from rag import enhanced_analyze_movie_script
        
        start_time = time.time()
        
        # Run the enhanced analysis
        results = enhanced_analyze_movie_script(
            script_text=script_text,
            movie_title=movie_title
        )
        
        processing_time = time.time() - start_time
        
        # Transform and format response for frontend
        imdb_data = results.get("imdb_prediction", {})
        genre_data = results.get("genre_classification", {})
        ad_data = results.get("ad_suggestions", {})
        award_data = results.get("award_potential", {})
        similar_data = results.get("similar_movies", {})
        
        # Transform IMDb prediction
        imdb_prediction = {
            "rating": str(imdb_data.get("rating", "N/A")).replace("/10", ""),
            "confidence": imdb_data.get("confidence", "0%").replace("%", ""),
            "range": {
                "min": imdb_data.get("range", [0, 0])[0] if isinstance(imdb_data.get("range"), (list, tuple)) else imdb_data.get("predicted_range", "0 - 0").split(" - ")[0],
                "max": imdb_data.get("range", [0, 0])[1] if isinstance(imdb_data.get("range"), (list, tuple)) else imdb_data.get("predicted_range", "0 - 0").split(" - ")[1]
            },
            "reasoning": imdb_data.get("reasoning", "")
        }
        
        # Transform genre classification
        genre_classification = {
            "primary": genre_data.get("primary_genre", "Unknown"),
            "confidence": genre_data.get("primary_confidence", "0%").replace("% confidence", "").replace("%", ""),
            "alternatives": genre_data.get("alternative_classifications", []),
            "reasoning": genre_data.get("primary_reasoning", "")
        }
        
        # Transform ad suggestions
        ad_suggestions = {
            "total_ads_found": ad_data.get("total_ads_suggested", 0),
            "keywords_detected": len(set().union(*[ad.get("matched_keywords", []) for ad in ad_data.get("suggested_ads", [])])),
            "suggested_ads": ad_data.get("suggested_ads", [])
        }
        
        # Transform award potential
        award_potential = {
            "likelihood": award_data.get("overall", "Unknown"),
            "confidence": award_data.get("confidence", "0%").replace("% confidence", "").replace("%", ""),
            "categories": [
                {
                    "category": cat,
                    "probability": details.get("probability", 0) if isinstance(details, dict) else details
                }
                for cat, details in award_data.get("category_breakdown", {}).items()
            ]
        }
        
        # Transform similar movies
        similar_movies = similar_data.get("movies", [])
        
        response = {
            "movie_title": movie_title,
            "processing_time": processing_time,
            "analysis_method": results.get("analysis_method", "Enhanced AI Analysis"),
            "imdb_prediction": imdb_prediction,
            "genre_classification": genre_classification,
            "ad_suggestions": ad_suggestions,
            "award_potential": award_potential,
            "similar_movies": similar_movies,
            "script_metadata": {
                "filename": file.filename,
                "file_size": len(content),
                "length": len(script_text),
                "lines": len(script_text.split('\n')),
                "words": len(script_text.split())
            }
        }
        
        return response
        
    except Exception as e:
        print(f"File upload analysis error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"File analysis failed: {str(e)}")

# Sentiment Dashboard Endpoints
@app.get("/api/sentiment/movies")
async def get_sentiment_movies(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100)
):
    """Get movies with sentiment analysis data"""
    try:
        from pymongo import MongoClient
        client = MongoClient("mongodb://localhost:27017/")
        db = client["movie_database"]
        
        skip = (page - 1) * size
        
        # Get movies with basic info
        movies_cursor = db.output.find(
            {},
            {"movie_id": 1, "title": 1, "_id": 0}
        ).skip(skip).limit(size)
        
        sentiment_movies = []
        
        for movie in movies_cursor:
            movie_id = movie.get("movie_id")
            title = movie.get("title", "Unknown")
            
            # Get screenplay for sentiment analysis
            screenplay = db.screenplays.find_one({"movie_id": movie_id})
            
            if screenplay and screenplay.get("scenes"):
                # Analyze sentiments from dialogues
                sentiment_counts = {
                    "happy": 0, "sad": 0, "love": 0, "anger": 0, 
                    "fear": 0, "surprise": 0, "neutral": 0
                }
                total_dialogues = 0
                keywords = {
                    "happy": [], "sad": [], "love": [], "anger": [],
                    "fear": [], "surprise": [], "neutral": []
                }
                
                for scene in screenplay.get("scenes", []):
                    for dialogue in scene.get("dialogues", []):
                        text = dialogue.get("text", "")
                        if text:
                            total_dialogues += 1
                            # Simple sentiment analysis based on keywords
                            sentiment = analyze_dialogue_sentiment(text)
                            sentiment_counts[sentiment] += 1
                            
                            # Extract keywords
                            keyword = extract_sentiment_keyword(text, sentiment)
                            if keyword:
                                keywords[sentiment].append(keyword)
                
                if total_dialogues > 0:
                    # Convert counts to percentages
                    sentiments = {}
                    for sentiment, count in sentiment_counts.items():
                        sentiments[sentiment] = round((count / total_dialogues) * 100, 1)
                    
                    # Create simplified keywords structure
                    simplified_keywords = {}
                    for sentiment, words in keywords.items():
                        if words:
                            simplified_keywords[sentiment] = list(set(words[:5]))  # Top 5 unique keywords
                        else:
                            simplified_keywords[sentiment] = []
                    
                    sentiment_movies.append({
                        "id": movie_id,
                        "title": title,
                        "totalDialogues": total_dialogues,
                        "sentiments": sentiments,
                        "keywords": simplified_keywords
                    })
        
        client.close()
        
        # Get total count for pagination
        client = MongoClient("mongodb://localhost:27017/")
        db = client["movie_database"]
        total = db.output.count_documents({})
        client.close()
        
        return {
            "movies": sentiment_movies,
            "total": total,
            "page": page,
            "size": size,
            "total_pages": (total + size - 1) // size
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching sentiment movies: {str(e)}")

@app.get("/api/sentiment/stats")
async def get_sentiment_stats():
    """Get overall sentiment statistics"""
    try:
        from pymongo import MongoClient
        client = MongoClient("mongodb://localhost:27017/")
        db = client["movie_database"]
        
        total_movies = db.output.count_documents({})
        
        # Calculate total dialogues and love dialogues from all movies
        total_dialogues = 0
        love_dialogues = 0
        
        # Sample calculation - you might want to cache this
        sample_movies = list(db.screenplays.find({}).limit(10))
        
        for movie in sample_movies:
            for scene in movie.get("scenes", []):
                for dialogue in scene.get("dialogues", []):
                    text = dialogue.get("text", "")
                    if text:
                        total_dialogues += 1
                        if contains_love_keywords(text):
                            love_dialogues += 1
        
        # Extrapolate for all movies
        if len(sample_movies) > 0:
            avg_dialogues_per_movie = total_dialogues / min(10, total_movies)
            total_dialogues = int(avg_dialogues_per_movie * total_movies)
            love_dialogues = int((love_dialogues / total_dialogues) * total_dialogues)
        
        client.close()
        
        return {
            "totalMovies": total_movies,
            "totalDialogues": total_dialogues,
            "sentimentCategories": 7,
            "loveDialogues": love_dialogues
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching sentiment stats: {str(e)}")

@app.get("/api/sentiment/movies/{movie_id}")
async def get_movie_sentiment_detail(movie_id: str):
    """Get detailed sentiment analysis for a specific movie"""
    try:
        from pymongo import MongoClient
        client = MongoClient("mongodb://localhost:27017/")
        db = client["movie_database"]
        
        # Get movie metadata
        movie_meta = db.output.find_one({"movie_id": movie_id})
        if not movie_meta:
            client.close()
            raise HTTPException(status_code=404, detail="Movie not found")
        
        # Get screenplay
        screenplay = db.screenplays.find_one({"movie_id": movie_id})
        if not screenplay:
            client.close()
            raise HTTPException(status_code=404, detail="Screenplay not found")
        
        # Analyze sentiments with dialogue examples
        sentiment_counts = {
            "happy": 0, "sad": 0, "love": 0, "anger": 0, 
            "fear": 0, "surprise": 0, "neutral": 0
        }
        total_dialogues = 0
        keyword_examples = {
            "happy": {}, "sad": {}, "love": {}, "anger": {},
            "fear": {}, "surprise": {}, "neutral": {}
        }
        
        for scene in screenplay.get("scenes", []):
            for dialogue in scene.get("dialogues", []):
                text = dialogue.get("text", "")
                speaker = dialogue.get("speaker", "UNKNOWN")
                if text:
                    total_dialogues += 1
                    sentiment = analyze_dialogue_sentiment(text)
                    sentiment_counts[sentiment] += 1
                    
                    # Extract keyword with example
                    keyword = extract_sentiment_keyword(text, sentiment)
                    if keyword:
                        if keyword not in keyword_examples[sentiment]:
                            keyword_examples[sentiment][keyword] = []
                        
                        if len(keyword_examples[sentiment][keyword]) < 3:  # Max 3 examples per keyword
                            keyword_examples[sentiment][keyword].append({
                                "speaker": speaker,
                                "text": text[:150] + "..." if len(text) > 150 else text,
                                "keyword": keyword
                            })
        
        # Convert to percentages
        sentiments = {}
        for sentiment, count in sentiment_counts.items():
            sentiments[sentiment] = round((count / total_dialogues) * 100, 1) if total_dialogues > 0 else 0
        
        client.close()
        
        return {
            "id": movie_id,
            "title": movie_meta.get("title", "Unknown"),
            "totalDialogues": total_dialogues,
            "sentiments": sentiments,
            "keywords": keyword_examples
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching movie sentiment detail: {str(e)}")

def analyze_dialogue_sentiment(text: str) -> str:
    """Simple keyword-based sentiment analysis"""
    text_lower = text.lower()
    
    # Define keyword patterns for each sentiment
    sentiment_keywords = {
        "happy": ["happy", "joy", "smile", "laugh", "great", "wonderful", "amazing", "love", "good", "best"],
        "sad": ["sad", "cry", "tears", "bad", "terrible", "awful", "hurt", "pain", "sorry", "lost"],
        "love": ["love", "kiss", "heart", "darling", "dear", "honey", "sweetheart", "romantic", "marry", "forever"],
        "anger": ["angry", "mad", "hate", "kill", "fight", "rage", "furious", "disgusted", "annoyed", "damn"],
        "fear": ["afraid", "scared", "fear", "terrified", "worried", "nervous", "panic", "danger", "threat", "death"],
        "surprise": ["wow", "oh", "amazing", "incredible", "unbelievable", "suddenly", "unexpected", "shock", "astonished", "moment"]
    }
    
    sentiment_scores = {}
    for sentiment, keywords in sentiment_keywords.items():
        score = sum(1 for keyword in keywords if keyword in text_lower)
        if score > 0:
            sentiment_scores[sentiment] = score
    
    if sentiment_scores:
        return max(sentiment_scores.items(), key=lambda x: x[1])[0]
    else:
        return "neutral"

def extract_sentiment_keyword(text: str, sentiment: str) -> str:
    """Extract a relevant keyword for the given sentiment from text"""
    text_lower = text.lower()
    
    sentiment_keywords = {
        "happy": ["happy", "joy", "smile", "laugh", "great", "wonderful", "amazing", "good", "best"],
        "sad": ["sad", "cry", "tears", "bad", "terrible", "awful", "hurt", "pain", "sorry"],
        "love": ["love", "kiss", "heart", "darling", "dear", "honey", "sweetheart", "romantic"],
        "anger": ["angry", "mad", "hate", "kill", "fight", "rage", "furious", "disgusted"],
        "fear": ["afraid", "scared", "fear", "terrified", "worried", "nervous", "panic", "danger"],
        "surprise": ["wow", "oh", "amazing", "incredible", "suddenly", "unexpected", "shock", "moment"]
    }
    
    keywords = sentiment_keywords.get(sentiment, [])
    for keyword in keywords:
        if keyword in text_lower:
            return keyword
    
    return None

def contains_love_keywords(text: str) -> bool:
    """Check if text contains love-related keywords"""
    love_keywords = ["love", "kiss", "heart", "darling", "dear", "honey", "romantic", "marry"]
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in love_keywords)

# Add a root endpoint
@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "Tagzilla Movie API", "docs": "/docs"}

if __name__ == '__main__':
    # Run with uvicorn (no reload to support direct module execution)
    uvicorn.run(app, host="127.0.0.1", port=8001)
