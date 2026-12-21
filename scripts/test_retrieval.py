"""
test_retrieval.py
Quick test to verify your vector database retrieval works correctly.
"""

from pathlib import Path

if not Path("therapy_db/chroma.sqlite3").exists():
    raise SystemExit("Run python -m scripts.build_database first")

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

embeddings  = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(
    persist_directory  = "./therapy_db",
    embedding_function = embeddings,
    collection_name    = "therapy_knowledge"
)

test_queries = [
    "I have three deadlines and too much work.",
    "I moved recently and feel lonely.",
    "I want to celebrate a small success.",
]

print("\nRETRIEVAL TEST\n" + "="*50)

for query in test_queries:
    print(f"\nQUERY: {query}")
    results = vectorstore.similarity_search_with_score(query, k=2)
    if not results:
        raise SystemExit("No results. Check your index.")
    for doc, score in results:
        print(f"  [{doc.metadata['framework']}] {doc.metadata['author']}")
        print(f"  Score: {score:.3f}")
        print(f"  Preview: {doc.page_content[:120]}...")
