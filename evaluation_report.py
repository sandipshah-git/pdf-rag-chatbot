
import json
from collections import Counter

# Load evaluation report
with open(
    "answer_evaluation_report.json",
    "r",
    encoding="utf-8"
) as file:
    results = json.load(file)

# Counters
faithfulness = Counter()
relevance = Counter()
completeness = Counter()
context_sufficiency = Counter()

# Process results
for item in results:

    evaluation = item["evaluation"]

    for line in evaluation.splitlines():

        if line.startswith("FAITHFULNESS:"):
            faithfulness[line.split(":", 1)[1].strip()] += 1

        elif line.startswith("ANSWER RELEVANCE:"):
            relevance[line.split(":", 1)[1].strip()] += 1

        elif line.startswith("COMPLETENESS:"):
            completeness[line.split(":", 1)[1].strip()] += 1

        elif line.startswith("CONTEXT SUFFICIENCY:"):
            context_sufficiency[line.split(":", 1)[1].strip()] += 1

# Display report
print("\n" + "=" * 50)
print("       RAG ANSWER EVALUATION REPORT")
print("=" * 50)

print("\nTotal Questions:", len(results))

print("\nFAITHFULNESS:")
for label in ["Yes", "Partially", "No"]:
    print(f"{label}: {faithfulness[label]}")

print("\nANSWER RELEVANCE:")
for label in ["Yes", "Partially", "No"]:      
    print(f"{label}: {relevance[label]}")

print("\nCOMPLETENESS:")
for label in ["Yes", "Partially", "No"]:
    print(f"{label}: {completeness[label]}")

print("\nCONTEXT SUFFICIENCY:")
for label in ["Sufficient", "Insufficient"]:
    print(f"{label}: {context_sufficiency[label]}")

print("\n" + "=" * 50)
print("EVALUATION REPORT COMPLETED!")
