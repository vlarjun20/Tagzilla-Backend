from transformers import pipeline
import os, json

# Load sentiment pipeline once
sentiment_analyzer = pipeline("sentiment-analysis", model="nlptown/bert-base-multilingual-uncased-sentiment",device=0)

def analyze_sentiment_local(text):
    result = sentiment_analyzer(text[:512])[0]  # trim if text too long
    label = result['label'].lower()
    if "positive" in label:
        return "positive"
    elif "negative" in label:
        return "negative"
    else:
        return "neutral"

def process_file(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "dialogues" in data:
        for dialogue in data["dialogues"]:
            if dialogue.get("text"):
                dialogue["sentiment"] = analyze_sentiment_local(dialogue["text"])

    with open(output_path, "w", encoding="utf-8") as f:  
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    input_folder = "normalized_output"
    output_folder = "sentiment_output"
    os.makedirs(output_folder, exist_ok=True)

    for file in os.listdir(input_folder):
        if file.endswith(".json"):
            input_path = os.path.join(input_folder, file)
            output_path = os.path.join(output_folder, file)
            print(f"Processing {file} ...")
            process_file(input_path, output_path)

    print("✅ Sentiment tagging completed!")


if __name__ == "__main__":
    main()
