from pymongo import MongoClient

def check_dialogue_structure():
    client = MongoClient("mongodb://localhost:27017/")
    db = client["movie_database"]
    
    screenplay = db.screenplays.find_one()
    if screenplay and "scenes" in screenplay:
        scene = screenplay["scenes"][0]
        print("Scene keys:", list(scene.keys()))
        
        if "dialogues" in scene:
            dialogues = scene["dialogues"]
            print("Dialogues type:", type(dialogues))
            print("Dialogues length:", len(dialogues) if hasattr(dialogues, '__len__') else 'N/A')
            
            if dialogues:
                print("First dialogue item:", dialogues[0])
                if len(dialogues) > 1:
                    print("Second dialogue item:", dialogues[1])
    
    client.close()

if __name__ == "__main__":
    check_dialogue_structure()
