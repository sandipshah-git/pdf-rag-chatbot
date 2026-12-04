
import json
import os
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from relevance_dataset import relevance_dataset
from answer_evaluator import evaluate_answer

# STEP 1: API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing!")

# STEP 2: Connect to Gemini
gemini_client = genai.Client(api_key=api_key)

# STEP 3: Connect to ChromaDB
chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_collection(
    name="alice_book"
)

# STEP 4: Load embedding model
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# STEP 5: Store evaluation results
evaluation_results = []

# STEP 6: Evaluate all questions
for question in relevance_dataset:

    print("\n" + "=" * 60)
    print("QUESTION:", question)

    question_embedding = embedding_model.encode(
        question
    ).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=3
    )

    # Prepare context
    context_parts = []

    for i in range(len(results["documents"][0])):

        document = results["documents"][0][i]
        metadata = results["metadatas"][0][i]

        context_parts.append(
            f"Source: {metadata['source']}, "
            f"Page: {metadata['page']}\n{document}"
        )

    context = "\n\n".join(context_parts)

    # Build prompt
    prompt = f"""
Answer the question using only the PDF context.

Rules:
1. Do not invent information.
2. If context is insufficient, say so.
3. Give a clear and concise answer.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    # Generate answer
    response = gemini_client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt,
        timeout=50
    )

    answer = response.output_text

    print("\nGENERATED ANSWER:")
    print(answer)

    # Evaluate generated answer
    evaluation = evaluate_answer(
        question,
        context,
        answer
    )

    print("\nEVALUATION:")
    print(evaluation)

    # Display retrieved chunks
    print("\nRETRIEVED CHUNKS:")

    retrieved_ids = results["ids"][0]

    for chunk_id in retrieved_ids:
        print("-", chunk_id)

    # Save result in list
    evaluation_results.append({
        "question": question,
        "answer": answer,
        "evaluation": evaluation,
        "retrieved_chunks": retrieved_ids
    })

# STEP 7: Save report as JSON
with open(
    "answer_evaluation_report.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        evaluation_results,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nEVALUATION GENERATION COMPLETED!")
print("Report saved: answer_evaluation_report.json")
