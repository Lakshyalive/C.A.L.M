"""Evaluate sample-only top-1 accuracy and separation from the runner-up."""
from pathlib import Path

from scripts.config import DB_DIR, EMBED_MODEL
from scripts.sample import passages
from scripts.prompt_builder import relevant

CASES = [
    ("I have three deadlines and too much work.", 0),
    ("I moved recently and feel lonely.", 1),
    ("My conversation with a friend ended badly.", 2),
    ("I want to celebrate a small success.", 3),
]


def evaluate(db):
    rows = passages()
    if sorted(db.get(limit=5)["documents"]) != sorted(rows):
        raise ValueError("Expected only the original four sample passages")
    positive, negative = [], []
    for query, index in CASES:
        results = db.similarity_search_with_score(query, k=2)
        if len(results) != 2 or results[0][0].page_content != rows[index]:
            raise AssertionError(f"Wrong or missing first result for {query}")
        if not relevant(*results[0]) or relevant(*results[1]):
            raise AssertionError(f"Sample threshold failed for {query}")
        positive.append(results[0][1])
        negative.append(results[1][1])
        print(query, "→", rows[index][:55], "…", round(positive[-1], 3))
    print(f"4/4 first matches. Largest match {max(positive):.3f}, nearest runner-up {min(negative):.3f}")


if __name__ == "__main__":
    if not (Path(DB_DIR) / "chroma.sqlite3").exists():
        raise SystemExit("Run python -m scripts.build_database first")
    from langchain_chroma import Chroma
    from langchain_ollama import OllamaEmbeddings

    evaluate(Chroma(collection_name="therapy_knowledge", persist_directory=DB_DIR,
                    embedding_function=OllamaEmbeddings(model=EMBED_MODEL)))
