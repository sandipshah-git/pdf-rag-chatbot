
import os
from google import genai

# Step 1: Check API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found!")

# Step 2: Initialize Gemini
client = genai.Client(api_key=api_key)

# Step 3: Evaluation function
def evaluate_answer(question, context, answer):

    
    prompt = f"""
You are an expert RAG evaluator.

Evaluate the generated answer using ONLY the provided context.

QUESTION:
{question}

CONTEXT:
{context}

GENERATED ANSWER:
{answer}

Evaluate these four dimensions separately:

1. FAITHFULNESS:
Are the factual claims supported by the context?
Return: Yes / Partially / No

2. ANSWER RELEVANCE:
Does the answer address the user's question?
Return: Yes / Partially / No

3. COMPLETENESS:
Does the answer include all important information available
in the context that is needed to answer the question?
Return: Yes / Partially / No

4. CONTEXT SUFFICIENCY:
Does the retrieved context contain enough information
to answer the question?
Return: Sufficient / Insufficient

Also provide a brief explanation for each dimension.

Do not assume information that is missing from the context.
Do not use outside knowledge.

Return results in this format:

FAITHFULNESS:
ANSWER RELEVANCE:
COMPLETENESS:
CONTEXT SUFFICIENCY:
REASON:
"""


    response = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt,
        timeout=50
    )

    return response.output_text

