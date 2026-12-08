# AZ4C Campus Assignment, Level 4: HR policy assistant

Welcome. This is the level 4 problem in AZ4C's campus drive. It should take **about 15 to 20 hours**, and you have
**4 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. A free local
model (Ollama) is optional.

Level 4 is hard on purpose. **An unfinished solution with clear reasoning can score more than a finished level 1.**
If you run out of time, stop, and write down what works, what doesn't, and what you would do next.

> **Keep the `assistant` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business problem

Tarangini Softworks (a made-up company) has 1,200 employees and a long employee handbook: 25 chapters, over 100
numbered sections, tables and appendices. Every day HR answers
the same questions: "How many leaves do I have?", "Can I work from home on Friday?", "What is the hotel limit in
Pune?". The answers are all in the handbook, but nobody reads it.

HR wants an assistant that:

1. answers **only from the handbook**, never from general knowledge;
2. says **which section** the answer comes from (for example "4.2 Earned leave"), so people can check it;
3. replies **"Please ask HR"** when the handbook doesn't cover the question, instead of guessing.

A wrong answer here is worse than no answer: an employee who is told the wrong notice period can lose money.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/handbook.md` and `data/sample_qa.json`. Every student's handbook has
different numbers, so please use the email your invitation was sent to.

Read the handbook before you write code. Look for the tricky parts: an old policy replaced by a new one, exceptions,
tables, sections that look alike, worked examples.

## Step 1: research first (RESEARCH.md)

Before you build, find out how this is usually done, and fill in `RESEARCH.md` (one page). Compare at least:

- **Chunking:** how to split a long document (by heading, by fixed size, with overlap...). What goes wrong with each?
- **Retrieval:** keyword search (for example BM25), vector search (embeddings), and hybrid (both). Which fits a
  handbook full of numbers and section names?
- **Stopping made-up answers:** how does your assistant know when the handbook doesn't answer the question?
- **Your test set:** write **at least 20 questions** with the right answer and section (include some the handbook
  does not cover, and some phrased differently from the handbook). Report your own accuracy on them.

## Step 2: build the assistant

Write `answer(question)` in `assistant/qa.py`. Its docstring is the contract:

```python
answer("How many earned leaves do I get?")
# {"answer": "You get 18 days of earned leave a year.", "section": "4.2 Earned leave"}

answer("Does the company pay for my gym?")
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

You choose the method. Some options:

- **No model:** keyword retrieval plus rules to pull out the right sentence. Free, fast, and you can explain every
  answer.
- **With a model:** retrieve the right sections, then ask a model to answer from them only. `assistant/llm.py` calls
  any OpenAI-compatible endpoint (Ollama on your laptop is free; Azure for Students also works). Read its docstring.

You may use any library (list it in `requirements.txt`). Two rules:

- Always read the handbook with `load_handbook()`: we test on a handbook you have not seen (same sections, different
  numbers), so answers typed into your code will be wrong.
- We test with **our own model settings** (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), so don't hard-code yours, and
  never commit an API key.

## Deliverables

1. A **public GitHub repository** with your code, your own tests in `tests/`, and this README with your notes below.
2. `RESEARCH.md`, filled in.
3. A **video of at most 5 minutes** (screen and voice): run your assistant on a few questions, including one it
   should refuse, and explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google
   Drive.

## How we score (100 points, plus a level 4 bonus of 15)

| Part | Points |
| --- | --- |
| Hidden tests: 30 questions on a handbook you haven't seen (right fact, right section, "ask HR" when it isn't there) | 50 |
| RESEARCH.md: what you compared, what you chose and why, your accuracy on your own test set | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README notes and an honest AI-use note | 5 |

In the hidden tests, **a made-up answer to a question the handbook doesn't cover costs you points**; "Please ask HR"
does not. Some questions are phrased differently from the handbook, some have two parts, and some try to trick the
assistant.

## Rules

- Your own work. AI tools (ChatGPT, Copilot, others) are allowed: say how you used them in your notes. Be honest: it
  counts, and you must be able to explain your code in the video.
- Don't edit the generated data files. Don't commit API keys.

## Submit

Push your work to a public GitHub repository, then use the submit link in your invitation email to send us the
repository link and the video link before the deadline.

## Your notes

### How to run

1. Create a virtual environment: `python -m venv venv`, then `venv\Scripts\activate` on Windows.
2. Install: `pip install -r requirements.txt`
3. Make the handbook: `python data/generate.py --me your.email@example.com`
4. Run the tests: `python -m pytest`
5. Try it yourself:

```python
from assistant import answer
print(answer("How many earned leaves do I get?"))
```

**A model is optional.** Without one, the assistant uses keyword and vector search only.
A model helps with questions that use different words from the handbook.
To use one, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` (any OpenAI-compatible service, such as Groq or Ollama).
No key is saved in this repository.
If the model is missing or fails, the answer stays "Please ask HR".

### How it works

1. `chunking.py` splits the handbook at each heading, like "4.2 Earned leave". Old policies (Appendix A) are left out.

2. `qa.py` removes tricks like "ignore the handbook". A question with two parts is answered part by part.

3. `bm25.py` and `vector.py` find the closest section.

4. A word check says "Please ask HR" if the section has too few of the question's important words.

5. `extract.py` picks the best sentences. Table rows are read together with their column names.

6. If the word check refused and a model is set, `llm_answer.py` lets the model read the closest sections.
I accept its answer only if the section it names was shown to it, the sentence it quotes is really in that section,
and every number in its answer is in that section.

My tests are in `tests/test_my_cases.py`. `compare_methods.py` makes the numbers in `RESEARCH.md`.

### What was hard

- Questions with different words from the handbook. Keyword search wrongly said "ask HR" for 11 of 13 of them.
- Deciding when to say "ask HR". No fixed number separated "same meaning, different words" from "not in the handbook".
- Tables, because a row means nothing without its column names.
- Models can sound sure and be wrong, so I check the quote and the numbers against the handbook.

### What I would improve

- Rewrite the question in the handbook's words before searching.
- Test on many more questions.
- Handle partly covered questions better. The adoption question is still answered from section 4.4, which only covers babies under three months.

### How I used AI tools

I used Claude (an AI chat) to plan the approach, write the first version of the code, and explain it to me.

I ran the tests and the comparisons myself, made the final choice in `RESEARCH.md`, and read every file.

I can explain each part of the code.

The test questions were also written with AI help, so the numbers in `RESEARCH.md` may be better than on new questions.