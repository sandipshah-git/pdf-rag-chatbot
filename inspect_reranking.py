
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from relevance_dataset import relevance_dataset

# Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="alice_book")

# Load models
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Select Q10
question = "What happened when Alice fell down the rabbit hole?"
gold_chunks = relevance_dataset[question]

print("QUESTION:", question)
print("EXPECTED CHUNKS:", gold_chunks)

# Initial Semantic Search: Top-10
embedding = embedding_model.encode(question).tolist()

results = collection.query(
    query_embeddings=[embedding],
    n_results=20
)

documents = results["documents"][0]
ids = results["ids"][0]

# Cross-Encoder scoring
pairs = [[question, doc] for doc in documents]
scores = reranker.predict(pairs)

# Display both original and reranked positions
ranked = sorted(
    zip(scores, ids, documents),
    key=lambda x: x[0],
    reverse=True
)

print("\n===== INITIAL SEMANTIC TOP-10 =====")

for i, (chunk_id, document) in enumerate(zip(ids, documents), 1):
    marker = " <-- GOLD" if chunk_id in gold_chunks else ""
    print(f"\nOriginal Rank: {i} | {chunk_id}{marker}")
    print(document[:250].replace("\n", " "))

print("\n===== CROSS-ENCODER RANKING =====")

for i, (score, chunk_id, document) in enumerate(ranked, 1):
    marker = " <-- GOLD" if chunk_id in gold_chunks else ""
    print(f"\nNew Rank: {i} | Score: {score:.4f} | {chunk_id}{marker}")


print("\n===== DIRECT GOLD CHUNK TEST =====")

gold_documents = collection.get(
    ids=gold_chunks,
    include=["documents"]
)["documents"]

gold_pairs = [
    [question, document]
    for document in gold_documents
]

gold_scores = reranker.predict(gold_pairs)

for chunk_id, score, document in zip(
    gold_chunks, gold_scores, gold_documents
):
    print(f"\nGold Chunk: {chunk_id}")
    print(f"Cross-Encoder Score: {score:.4f}")
    print(document[:400].replace("\n", " "))

    print("\n===== TOP 4 CHUNKS CONTENT INSPECTION =====")

top_ids = [
    "page_3_recursive_2",
    "page_2_recursive_2",
    "page_3_recursive_1",
    "page_16_recursive_1"
]

top_documents = collection.get(
    ids=top_ids,
    include=["documents"]
)

for chunk_id, document in zip(
    top_documents["ids"],
    top_documents["documents"]
):
    print("\n" + "=" * 70)
    print("CHUNK:", chunk_id)
    print("=" * 70)
    print(document)
