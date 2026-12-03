
from hybrid_search import hybrid_search
from relevance_dataset import relevance_dataset

k = 3

total_precision = 0
total_recall = 0

print("\n===== HYBRID SEARCH EVALUATION =====")

for question, relevant_ids in relevance_dataset.items():

    # Retrieve Top-3 using Hybrid Search
    results = hybrid_search(question, top_k=k)

    retrieved_ids = [
        result["chunk_id"] for result in results
    ]

    # Find relevant retrieved chunks
    relevant_retrieved = (
        set(retrieved_ids) & set(relevant_ids)
    )

    # Calculate metrics
    precision = len(relevant_retrieved) / k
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

print("\n===== FINAL HYBRID RESULTS =====")
print(f"Average Precision@{k}: {average_precision:.2f}")
print(f"Average Recall@{k}: {average_recall:.2f}")
