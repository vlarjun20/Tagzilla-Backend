from pymongo import MongoClient

def debug_movie_ids():
    client = MongoClient("mongodb://localhost:27017/")
    db = client["movie_database"]
    
    print("=== CHECKING MOVIE ID MATCHING ===")
    
    # Get a few movies from output collection
    movies = list(db.output.find({}, {"movie_id": 1, "title": 1}).limit(3))
    print("Sample movies from output:")
    for movie in movies:
        print(f"  ID: {movie['movie_id']}, Title: {movie['title']}")
    
    # Check screenplays collection
    screenplay_ids = list(db.screenplays.find({}, {"movie_id": 1}).limit(3))
    print("\nSample movie_ids from screenplays:")
    for screenplay in screenplay_ids:
        print(f"  ID: {screenplay['movie_id']}")
    
    # Test specific movie
    test_movie_id = movies[0]["movie_id"]
    print(f"\nTesting movie_id: {test_movie_id}")
    
    screenplay = db.screenplays.find_one({"movie_id": test_movie_id})
    print("Screenplay found:", bool(screenplay))
    
    if screenplay:
        scenes = screenplay.get("scenes", [])
        print(f"Number of scenes: {len(scenes)}")
        if scenes:
            first_scene = scenes[0]
            print("First scene keys:", list(first_scene.keys()))
            dialogues = first_scene.get("dialogues", [])
            print(f"Number of dialogues in first scene: {len(dialogues)}")
            if dialogues:
                print("First dialogue:", dialogues[0])
    
    client.close()

if __name__ == "__main__":
    debug_movie_ids()
