
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from relevance_dataset import relevance_dataset

# STEP 1: Connect to ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="alice_book")

# STEP 2: Load models
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

total_precision = 0
total_recall = 0

# STEP 3: Evaluate every question
for question, relevant_chunks in relevance_dataset.items():

    # Retrieve initial Top-10 using semantic search
    question_embedding = embedding_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=20
    )

    documents = results["documents"][0]
    ids = results["ids"][0]

    # Rerank the retrieved chunks
    pairs = [[question, document] for document in documents]
    scores = reranker.predict(pairs)

    ranked_results = sorted(
        zip(scores, ids),
        key=lambda item: item[0],
        reverse=True
    )

    # Select final Top-3
    final_top3 = [
        chunk_id for score, chunk_id in ranked_results[:3]
    ]

    # Calculate metrics
    hits = len(set(final_top3) & set(relevant_chunks))

    precision = hits / 3
    recall = hits / len(relevant_chunks)

    total_precision += precision
    total_recall += recall

    print("\nQuestion:", question)
    print("Final Top-3:", final_top3)
    print("Relevant chunks:", relevant_chunks)
    print(f"Precision@3: {precision:.2f}")
    print(f"Recall@3: {recall:.2f}")

# STEP 4: Average metrics
total_questions = len(relevance_dataset)

print("\n===== RERANKING EVALUATION =====")
print(f"Average Precision@3: {total_precision / total_questions:.2f}")
print(f"Average Recall@3: {total_recall / total_questions:.2f}")
