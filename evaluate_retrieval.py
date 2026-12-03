
import chromadb
from sentence_transformers import SentenceTransformer
from relevance_dataset import relevance_dataset

# Connect to existing ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="alice_book")

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

k = 3

total_precision = 0
total_recall = 0

print("\n===== RETRIEVAL EVALUATION =====")

for question, relevant_ids in relevance_dataset.items():

    # Convert question into embedding
    question_embedding = model.encode(question).tolist()

    # Retrieve Top-K chunks
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=k
    )

    retrieved_ids = results["ids"][0]

    # Calculate relevant retrieved chunks
    relevant_retrieved = set(retrieved_ids) & set(relevant_ids)

    # Calculate Precision@K
    precision = len(relevant_retrieved) / k

    # Calculate Recall@K
    recall = len(relevant_retrieved) / len(relevant_ids)

    total_precision += precision
    total_recall += recall

    print("\nQuestion:", question)
    print("Retrieved:", retrieved_ids)
    print("Relevant:", relevant_ids)
    print("Relevant Retrieved:", list(relevant_retrieved))
    print(f"Precision@{k}: {precision:.2f}")
    print(f"Recall@{k}: {recall:.2f}")

# Calculate average scores
number_of_questions = len(relevance_dataset)

average_precision = total_precision / number_of_questions
average_recall = total_recall / number_of_questions

print("\n===== FINAL RESULTS =====")
print(f"Average Precision@{k}: {average_precision:.2f}")
print(f"Average Recall@{k}: {average_recall:.2f}")
