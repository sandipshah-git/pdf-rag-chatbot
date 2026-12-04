
from answer_evaluator import evaluate_answer

# Common question and context
question = "What did Alice find on the glass table?"

context = """
Alice looked at the glass table.
There was nothing on it except a tiny golden key.
"""

# Three test cases
test_cases = [
    {
        "name": "TEST 1: Correct Answer",
        "answer": "Alice found a tiny golden key on the glass table."
    },
    {
        "name": "TEST 2: Partially Correct Answer",
        "answer": "Alice found something on the glass table."
    },
    {
        "name": "TEST 3: Fabricated Answer",
        "answer": "Alice found a silver ring on the glass table."
    }
]

# Run all tests
for test in test_cases:

    print("\n" + "=" * 60)
    print(test["name"])
    print("=" * 60)

    print("\nQUESTION:")
    print(question)

    print("\nGENERATED ANSWER:")
    print(test["answer"])

    evaluation = evaluate_answer(
        question,
        context,
        test["answer"]
    )

    print("\nEVALUATOR RESULT:")
    print(evaluation)

print("\n" + "=" * 60)
print("ALL EVALUATOR TESTS COMPLETED!")
