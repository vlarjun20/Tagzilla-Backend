import os
import json

# Input folder with original scene JSON files
input_folder = r"A:\vs _codes\Tagzilla_cts\be\Dataset\Scenes"

# Output folder where updated files will be saved
output_folder = os.path.join(input_folder, "converted")

# Create the output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# List all JSON files and sort alphabetically
json_files = [f for f in os.listdir(input_folder) if f.endswith(".json")]
json_files.sort()

# Assign sequential movie IDs and save in new folder
for idx, filename in enumerate(json_files, start=1):
    movie_id = f"MOV{idx:03d}"  # e.g., MOV001, MOV002, ...

    file_path = os.path.join(input_folder, filename)
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"❌ Error reading {filename}: {e}")
        continue

    # Update movie_id
    data["movie_id"] = movie_id

    # Save updated file in the new folder
    out_path = os.path.join(output_folder, filename)
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        print(f"✅ {filename} → movie_id={movie_id}")
    except Exception as e:
        print(f"❌ Error writing {filename}: {e}")
