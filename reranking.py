
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

# STEP 1: Load ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="alice_book")

# STEP 2: Load models
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# STEP 3: User question
question = "What happened when Alice fell down the rabbit hole?"

# STEP 4: Retrieve initial Top-10 chunks
question_embedding = embedding_model.encode(question).tolist()

results = collection.query(
    query_embeddings=[question_embedding],
    n_results=20
)

documents = results["documents"][0]
metadatas = results["metadatas"][0]
ids = results["ids"][0]

# STEP 5: Prepare question-chunk pairs
pairs = [[question, document] for document in documents]

# STEP 6: Calculate relevance scores
scores = reranker.predict(pairs)

# STEP 7: Sort chunks by reranker score
ranked_results = sorted(
    zip(scores, ids, documents, metadatas),
    key=lambda item: item[0],
    reverse=True
)

# STEP 8: Display final Top-3
print("\n===== RERANKED RESULTS =====")

for rank, (score, chunk_id, document, metadata) in enumerate(
    ranked_results[:3], start=1
):
    print(f"\nRank: {rank}")
    print(f"Chunk ID: {chunk_id}")
    print(f"Reranker Score: {score:.4f}")
    print(f"Page: {metadata.get('page')}")
    print(f"Text: {document[:300]}...")
