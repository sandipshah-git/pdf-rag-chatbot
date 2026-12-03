
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from relevance_dataset import relevance_dataset

# STEP 1: Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="alice_book")

# STEP 2: Load models
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Counters
retrieval_failures = 0
reranking_failures = 0
successful_cases = 0

# STEP 3: Analyze every question
for question, gold_chunks in relevance_dataset.items():

    # Initial Semantic Search: Top-20
    embedding = embedding_model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[embedding],
        n_results=20
    )

    documents = results["documents"][0]
    ids = results["ids"][0]

    # Check relevant chunks in initial candidates
    candidate_hits = set(ids) & set(gold_chunks)

    # Cross-Encoder reranking
    pairs = [[question, doc] for doc in documents]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(scores, ids),
        key=lambda x: x[0],
        reverse=True
    )

    # Final Top-3
    final_top3 = [chunk_id for score, chunk_id in ranked[:3]]

    final_hits = set(final_top3) & set(gold_chunks)

    # STEP 4: Classify failure
    if len(candidate_hits) == 0:
        status = "RETRIEVAL FAILURE"
        retrieval_failures += 1

    elif len(final_hits) == 0:
        status = "RERANKING FAILURE"
        reranking_failures += 1

    else:
        status = "SUCCESS"
        successful_cases += 1

    # STEP 5: Display results
    print("\n" + "=" * 65)
    print("QUESTION:", question)
    print("EXPECTED CHUNKS:", gold_chunks)
    print("CANDIDATES WITH GOLD:", sorted(candidate_hits))
    print("FINAL TOP-3:", final_top3)
    print("FINAL GOLD MATCHES:", sorted(final_hits))
    print("STATUS:", status)

# STEP 6: Final report
total = len(relevance_dataset)

print("\n" + "=" * 65)
print("===== FAILURE ANALYSIS REPORT =====")

print(f"Total Questions: {total}")
print(f"Retrieval Failures: {retrieval_failures}")
print(f"Reranking Failures: {reranking_failures}")
print(f"Successful Cases: {successful_cases}")

print("\n===== PERCENTAGES =====")
print(f"Retrieval Failure: {retrieval_failures / total * 100:.1f}%")
print(f"Reranking Failure: {reranking_failures / total * 100:.1f}%")
print(f"Success Rate: {successful_cases / total * 100:.1f}%")
