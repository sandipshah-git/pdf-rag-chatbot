
import re
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# STEP 1: Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="alice_book")

# STEP 2: Load all documents and their IDs
data = collection.get(
    include=["documents", "metadatas"]
)

chunk_ids = data["ids"]
documents = data["documents"]
metadatas = data["metadatas"]

print("Total chunks loaded:", len(documents))

# STEP 3: Tokenize documents for BM25
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

tokenized_documents = [
    tokenize(document) for document in documents
]

# STEP 4: Create BM25 index
bm25 = BM25Okapi(tokenized_documents)

# STEP 5: Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")



# STEP 6: Weighted Hybrid Search function
def hybrid_search(question, top_k=3, candidate_k=10):

    # A. Semantic Search
    question_embedding = embedding_model.encode(question).tolist()

    semantic_results = collection.query(
        query_embeddings=[question_embedding],
        n_results=candidate_k
    )

    semantic_ids = semantic_results["ids"][0]

    # B. Keyword Search using BM25
    tokenized_question = tokenize(question)
    bm25_scores = bm25.get_scores(tokenized_question)

    top_bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:candidate_k]

    keyword_ids = [
        chunk_ids[i] for i in top_bm25_indices
    ]

    # C. Weighted Reciprocal Rank Fusion
    rrf_scores = {}
    rrf_constant = 60

    semantic_weight = 0.7
    keyword_weight = 0.3

    # Semantic contribution
    for rank, chunk_id in enumerate(semantic_ids):
        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + semantic_weight / (rrf_constant + rank + 1)
        )

    # Keyword contribution
    for rank, chunk_id in enumerate(keyword_ids):
        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + keyword_weight / (rrf_constant + rank + 1)
        )

    # D. Get final Top-K results
    ranked_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )[:top_k]

    # E. Return chunk details
    document_map = dict(zip(chunk_ids, documents))
    metadata_map = dict(zip(chunk_ids, metadatas))

    results = []

    for chunk_id in ranked_ids:
        results.append({
            "chunk_id": chunk_id,
            "text": document_map[chunk_id],
            "metadata": metadata_map[chunk_id],
            "rrf_score": rrf_scores[chunk_id]
        })

    return results



# STEP 7: Test Hybrid Search
question = "Why did Alice follow the White Rabbit?"

results = hybrid_search(question)

print("\n===== HYBRID SEARCH RESULTS =====")

for result in results:
    print("\nChunk ID:", result["chunk_id"])
    print("RRF Score:", round(result["rrf_score"], 5))
    print("Text:", result["text"][:300])
