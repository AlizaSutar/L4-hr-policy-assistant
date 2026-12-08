"""Small demo: type a question, see the answer and the section."""
from assistant import answer

while True:
    question = input("\nQuestion (press Enter to quit): ").strip()
    if not question:
        break
    result = answer(question)
    print("Section:", result["section"])
    print("Answer :", result["answer"])