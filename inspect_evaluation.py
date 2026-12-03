
import chromadb
from sentence_transformers import SentenceTransformer

from evaluation_questions import evaluation_questions

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="alice_book")

model = SentenceTransformer("all-MiniLM-L6-v2")

for question in evaluation_questions:

    question_embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=10
    )

    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70)

    for i in range(len(results["documents"][0])):

        print(f"\nResult {i + 1}")
        print("Chunk ID:", results["ids"][0][i])
        print("Page:", results["metadatas"][0][i]["page"])
        print("Distance:", round(results["distances"][0][i], 4))
        print("Text:")
        print(results["documents"][0][i])
