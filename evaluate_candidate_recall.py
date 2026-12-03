
import chromadb
from sentence_transformers import SentenceTransformer
from relevance_dataset import relevance_dataset

# STEP 1: Connect to ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="alice_book")

# STEP 2: Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

total_candidate_recall = 0

# STEP 3: Evaluate every question
for question, relevant_chunks in relevance_dataset.items():

    question_embedding = embedding_model.encode(question).tolist()

    # Retrieve initial Top-20
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=20
    )

    retrieved_ids = results["ids"][0]

    # Find relevant chunks in retrieved Top-20
    hits = len(set(retrieved_ids) & set(relevant_chunks))

    candidate_recall = hits / len(relevant_chunks)

    total_candidate_recall += candidate_recall

    print("\nQuestion:", question)
    print("Relevant chunks:", len(relevant_chunks))
    print("Relevant chunks retrieved:", hits)
    print(f"Candidate Recall@20: {candidate_recall:.2f}")

# STEP 4: Average Candidate Recall
total_questions = len(relevance_dataset)

average_recall = total_candidate_recall / total_questions

print("\n===== CANDIDATE RECALL EVALUATION =====")
print(f"Average Candidate Recall@20: {average_recall:.2f}")
