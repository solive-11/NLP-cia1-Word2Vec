import requests
import re
import os

# List of Wikipedia article titles related to Artificial Intelligence
AI_TOPICS = [
    "Artificial intelligence",
    "Machine learning",
    "Deep learning",
    "Natural language processing",
    "Neural network",
    "Artificial neural network",
    "Computer vision",
    "Reinforcement learning",
    "Large language model",
    "Generative artificial intelligence",
    "Data science",
    "Pattern recognition",
    "Intelligent agent",
    "Knowledge representation and reasoning",
    "Supervised learning",
    "Unsupervised learning",
    "Transformer (machine learning model)",
    "Expert system",
    "Speech recognition",
    "Robotics",
    "Heuristic (computer science)",
    "Generative pre-trained transformer",
    "Chatbot",
    "Machine translation",
    "Information retrieval",
    "Data mining",
    "Support vector machine",
    "Decision tree",
    "Random forest",
    "Gradient boosting",
    "Statistical classification",
    "Cluster analysis",
    "Sentiment analysis",
    "Ethics of artificial intelligence",
    "Turing test"
]

def fetch_wikipedia_text(title):
    print(f"Fetching: {title}...")
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": True,
        "titles": title,
        "format": "json"
    }
    headers = {
        "User-Agent": "NLPAcademicStudyBot/1.0 (academic.nlp.project@example.com)"
    }
    try:
        response = requests.get(url, params=params, headers=headers, timeout=15)
        response.raise_for_status()
        data = response.json()
        pages = data.get("query", {}).get("pages", {})
        for page_id, page_data in pages.items():
            if "extract" in page_data:
                return page_data["extract"]
    except Exception as e:
        print(f"Failed to fetch {title}: {e}")
    return ""

def clean_text(text):
    # Remove section headers like == See also == or === History ===
    text = re.sub(r'==+ [^=]+ ==+', '', text)
    # Remove excessive blank lines
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    return '\n'.join(lines)

def build_corpus(output_path):
    all_text = []
    for topic in AI_TOPICS:
        text = fetch_wikipedia_text(topic)
        if text:
            cleaned = clean_text(text)
            all_text.append(cleaned)
            print(f"-> Appended {len(cleaned.split())} words from '{topic}'")
    
    full_corpus = "\n\n".join(all_text)
    word_count = len(full_corpus.split())
    # Estimate sentences by counting sentence-ending punctuation (., !, ?) followed by space or newline
    sentence_count = len(re.split(r'[.!?]+(?=\s|$)', full_corpus))
    
    print(f"\nCorpus Build Complete!")
    print(f"Total Words: {word_count}")
    print(f"Estimated Sentences: {sentence_count}")
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_corpus)
    print(f"Saved corpus to {output_path}")
    return word_count, sentence_count

if __name__ == "__main__":
    out_dir = r"e:\Ora\BKs\NLP\CIA-1"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "ai_corpus.txt")
    build_corpus(out_path)
