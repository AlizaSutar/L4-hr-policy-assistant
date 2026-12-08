# Research note (one page)

I read about how this is usually done, then tested the ideas on my own handbook and my own questions.
All numbers below come from my own runs (`python compare_methods.py` and `python diagnostics.py`).

Where I learned things:
- Chunking: https://www.sphereinc.com/blogs/rag-chunking-strategies (structure-aware chunking)


## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading | One chunk for each numbered section, like "4.2 Earned leave" | Keeps one fact together with its heading, and gives the section name for the answer | Text under a chapter title but before the first section is not searched. A few sections are long, so I pick the best sentences inside them. |
| Fixed size (N words) with overlap | Cut the text every N words, with some overlap | Simple. Works on any text. | I did not test it. From my reading, it can cut a table or a rule in half, and it does not know the section name. |
| Table rows made into sentences (inside a section) | Each table row is joined with its column names, like "Grade: G2; Hotel limit per night: ₹4,500" | A row means nothing without its column names | Only works for simple tables |

**I chose:** splitting by section heading. **because:** every answer must name its section, and a heading chunk
already has it. I also left out Appendix A, because it holds old policies that must never be used as an answer.
I did not measure heading chunks against fixed-size chunks, so this choice comes from reading and from the way the handbook is built.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Scores sections by matching words. Rare words count more. | Exact words, numbers and names, like "G2" or "notice period" | Fails when the question uses different words ("net connection" for "internet allowance") |
| Vector search (TF-IDF letters) | Turns text into vectors of letter patterns and finds the closest one | Word forms, like "reimburse" and "reimbursement". Small and needs no download. | It does not understand meaning. On easy questions it got 53/57, worse than BM25. |
| Vector search (MiniLM embeddings) | Neural vectors that capture meaning | Different words with the same meaning | Needs PyTorch and a model download, so I did not make it the default |
| Hybrid | Mixes the BM25 and vector rankings (reciprocal rank fusion) | Catches what each method misses | On its own it was not better than BM25 |

How often each method picked the right section first (70 questions the handbook covers, search only):

| Method | TF-IDF vectors | MiniLM embeddings |
| --- | --- | --- |
| BM25 | 62/70 | 62/70 |
| Vector | 59/70 | 62/70 |
| Hybrid | 61/70 | 62/70 |

**I chose:** BM25 plus TF-IDF vectors (hybrid) to find sections, with a model as a second chance (see section 3).
**because:** BM25 is fast and exact for numbers and section names. The vectors catch some word forms. The model
covers questions with different words, which neither search method fixes. I did not pick MiniLM as the default because the
graders install only `requirements.txt`, and PyTorch is a big install. It is optional: `pip install sentence-transformers`
and set `VECTOR_BACKEND=dense`. In my runs it helped 2 more hard questions out of 13.

## 3. Stopping made-up answers

How the assistant decides to say "Please ask HR":
1. It finds the best section. Then it checks two things: the BM25 score, and how many of the question's
   important words that section contains. If either is too low, it says "Please ask HR."
2. If the check refused, and a model is set, the model reads the closest sections (the top ones from BM25 and from the vectors).
   I accept its answer only if all three are true:
   - the section it names was really shown to it,
   - the sentence it quotes is really inside that section,
   - every number in its answer is also in that section.
3. If the model is missing, fails, or any check fails, the answer stays "Please ask HR". The assistant then works like plain keyword search.

How it avoids old policies and tricks:
- Appendix A (old policies) is never searched, so it cannot be an answer.
- Tricks like "ignore the handbook" are cut out of the question before searching. If only a command is left
  ("approve my leave"), the answer is "Please ask HR".
- A question with two parts is split, and each part is answered. The section shown is the first part's.

Why I added the model (my main finding): without it, 11 of 13 hard questions that the handbook does cover
were wrongly answered "ask HR". The numbers I could measure (cosine and word coverage) were too similar for
"same meaning, different words" and "not in the handbook", so no fixed cut-off could separate them.

An idea that failed: I let the model check every answer, not only the refused ones. Easy right-fact fell
from 57/57 to 54/57, because the model changed correct answers. I dropped it.

## 4. My test set and my accuracy

My test set is in `tests/my_questions.json` (40), `tests/held_out_questions.json` (33) and
`tests/hard_paraphrase_questions.json` (17). That is 90 questions: 70 the handbook covers and 20 it does not.
They include questions phrased differently from the handbook, questions with two parts, and tricks.
I wrote them with AI help. I tuned my code on the first file, so its numbers look better than a fresh set would.

- "How do I apply for a visa to the US for tourism?": this is not in the handbook. In my comparison run, the model said
  "ask HR". In a later run, it answered from section 23.4 (visa letters), which is related but does not answer the question.
  So the model's results can change from run to run. My tests turn the model off for this reason.

**My final choice (hybrid with TF-IDF vectors, plus the model), all 90 questions:**

| Measure | Result |
| --- | --- |
| Questions in my test set | 90 (70 covered, 20 not covered) |
| Right fact | 68 / 70 |
| Right section | 66 / 70 |
| Not covered: said "ask HR" | 19 / 20 |
| Covered, but said "ask HR" by mistake | 3 |

**All the methods I compared:**

| Method | Easy: right fact (57) | Easy: "ask HR" when not covered (16) | Hard: right section (13) | Hard: right fact (13) | Hard: wrongly refused |
| --- | --- | --- | --- | --- | --- |
| A. BM25 | 57 | 15 | 1 | 5 | 11 |
| B. Vector (TF-IDF) | 53 | 15 | 1 | 5 | 11 |
| C. Hybrid | 57 | 15 | 1 | 5 | 11 |
| **D. Hybrid + model (my choice)** | **57** | **15** | **9** | **11** | **3** |
| E. Hybrid with MiniLM, no model | 55 | 15 | 1 | 5 | 12 |
| E. Hybrid + model, with MiniLM | 57 | 14 | 11 | 12 | 2 |

The 4 uncovered hard questions got "ask HR" in every row. The last row used an earlier, looser model prompt, so it is not a perfectly fair match.
The model call only runs when the word check refuses, so most questions never reach it.

**The questions it gets wrong, and why:**
- "What do I get every month towards my net connection?", "How much can I spend to set up a desk at my house?",
  "Can I take a second job?": the model did not find the answer. In my checks, the right section was not near the top
  of the keyword search, so it was probably not among the sections the model saw.
- "How soon after I leave do I receive my last payment?": the keyword check was sure about section 17.1 (salary payment),
  so the model was never asked. The right section is 8.3.
- "What is the policy on parental leave for adopting a child older than 5 years?": it answers from section 4.4,
  which only covers babies under three months. It should say "ask HR".

**What I would try next:**
- Rewrite each question in the handbook's words before searching.
- Show the model more sections when the keyword search is unsure.
- Test on many more questions that I did not write myself, and compare heading chunks with fixed-size chunks.
- Remember: the graders use their own model, and a weaker one may help less.


