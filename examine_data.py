from pymongo import MongoClient
import json

def examine_data():
    client = MongoClient("mongodb://localhost:27017/")
    db = client["movie_database"]
    
    print("=== EXAMINING OUTPUT COLLECTION ===")
    sample_output = db.output.find_one()
    if sample_output:
        print("Keys in output document:")
        for key in sample_output.keys():
            print(f"  {key}")
        
        print("\nSample output document:")
        # Print first few fields to see structure
        for key, value in list(sample_output.items())[:10]:
            if isinstance(value, (dict, list)):
                print(f"{key}: {type(value).__name__} with {len(value) if hasattr(value, '__len__') else '?'} items")
            else:
                print(f"{key}: {str(value)[:100]}")
    
    print("\n=== EXAMINING SCREENPLAYS COLLECTION ===")
    sample_screenplay = db.screenplays.find_one()
    if sample_screenplay:
        print("Keys in screenplay document:")
        for key in sample_screenplay.keys():
            print(f"  {key}")
        
        print("\nSample screenplay structure:")
        if "scenes" in sample_screenplay:
            scenes = sample_screenplay["scenes"]
            print(f"Number of scenes: {len(scenes) if isinstance(scenes, list) else 'Not a list'}")
            if scenes and isinstance(scenes, list):
                first_scene = scenes[0]
                print("First scene keys:", list(first_scene.keys()) if isinstance(first_scene, dict) else "Not a dict")
                if "dialogue" in first_scene:
                    dialogue = first_scene["dialogue"]
                    print(f"Dialogue type: {type(dialogue)}")
                    if isinstance(dialogue, list) and dialogue:
                        print("First dialogue item:", dialogue[0])
    
    # Check director field variations
    print("\n=== CHECKING DIRECTOR FIELD ===")
    director_variations = db.output.find({}, {"director": 1, "directors": 1, "directed_by": 1, "_id": 0}).limit(5)
    for doc in director_variations:
        print("Director fields:", doc)
    
    client.close()

if __name__ == "__main__":
    examine_data()
