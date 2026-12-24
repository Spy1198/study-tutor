# Study tutor

Ask a question about your course PDFs and get a short answer that cites the file and page it came from. If the answer is not in the PDFs, it is meant to say "Not in your notes."

![The app answering a question about diodes, with the lecture and page it used](screenshot.png)

I built this with Claude Code's help.

## What it does

- Reads lecture PDFs, and reports the pages it cannot read.
- Finds the pages that best match a question.
- Asks a language model on Groq to answer from those pages only.
- Has a small web page to ask questions, see the sources, and take a fill-in-the-blank quiz on one file.

The PDFs are my university's lecture slides, so they are not in this repo. To use it, add your own.

## How it works

1. **Read** (`read_notes.py`). Takes the text of each page, removes footers and page numbers, and cuts it into chunks of up to 150 words. A chunk never crosses a page, so the page number is exact.
2. **Search** (`search.py`). There are three methods:
   - *Keyword*: BM25, implemented from scratch without a search library. It rewards chunks that share rare words with the question.
   - *Embedding*: a small model (`all-MiniLM-L6-v2`, runs on a CPU) turns text into vectors, and cosine similarity compares them.
   - *Combined*: reciprocal rank fusion, which adds up the two rankings.
3. **Answer** (`answer.py`). Sends the best five chunks to `openai/gpt-oss-120b` on Groq as numbered sources. The model cites a number, and the code turns it into a file and page, so the model cannot make up a file name. An answer with no citation is replaced by "Not in your notes."
4. **Search again** (also `answer.py`). If the first search looks weak, the model can rewrite the question and search again, at most two times. This is the "agentic" part. It is off by default, because it made no difference when I measured it.
5. **Measure** (`evaluate.py`). Runs the questions in `questions.json` and writes `results.md`.
6. **Web page** (`app.py`) and **quiz** (`quiz.py`). The quiz hides a topic word in a sentence from the chosen file. It uses no language model.

## Results

The 30 questions were drafted with Claude Code. I then checked each one against the page it names, and reworded one that its slide did not fully support.

30 questions, 25 of them answerable. Checked by hand: 30 of 30.

| Search | Right page first | Right page in top 5 |
|---|---|---|
| keyword | 14/25 (56%) | 18/25 (72%) |
| embedding | 16/25 (64%) | 24/25 (96%) |
| combined | 15/25 (60%) | 21/25 (84%) |

| Answers | No rewriting | With rewriting |
|---|---|---|
| refused correctly | 5/5 (100%) | 5/5 (100%) |
| refused wrongly | 1/25 (4%) | 1/25 (4%) |
| right page in top 5 | 24/25 (96%) | 24/25 (96%) |
| cited the right page | 23/25 (92%) | 23/25 (92%) |

- **Search by meaning alone did best**, better than the combined search, so it is the default. The questions avoid the wording of the slides on purpose, which makes keyword search look worse than it would with exact terms.
- **It refused all 5 questions that are not in the notes**, and wrongly refused 1 of the other 25. That one asked why main memory has to be "topped up". The slide calls it "refresh".
- **Rewriting weak searches changed nothing**, because the right page was already in the top 5 for 24 of 25 questions. It only cost extra calls, so I left it off.

"Cited the right page" does not mean the whole answer is right. The script does not check the wording of the answers.

### Pages it could not read

"No text" means the page is a picture or has almost no words. "Garbled text" means the PDF has a broken font: it looks fine on screen, but the text inside is scrambled.

| File | Pages | No text | Garbled text | Readable |
|---|---|---|---|---|
| AI and ML in Biology Set up Module-III.pdf | 33 | 0 | 0 | 33 |
| Applications of AI.pdf | 5 | 3 | 0 | 2 |
| Bioinformatics for AI Engineers.pdf | 43 | 14 | 0 | 29 |
| Biology for Engineers- Intro-1.pdf | 7 | 0 | 0 | 7 |
| Biomolecules-Proteins-Carbs.pdf | 20 | 1 | 0 | 19 |
| Characteristics-Organisation of Organisms 15th Sept.pdf | 15 | 2 | 0 | 13 |
| Genome Modul-II Lecture-2.pdf | 9 | 0 | 9 | 0 |
| Genome Modul-II lecture-1.pdf | 28 | 10 | 15 | 3 |
| Genome Sequencing.pdf | 6 | 0 | 0 | 6 |
| Lec 7,8.pdf | 11 | 3 | 0 | 8 |
| Lecture 5,6.pdf | 50 | 9 | 0 | 41 |
| Lecture _12_13.pdf | 21 | 1 | 0 | 20 |
| Lecture_1.pdf | 17 | 1 | 0 | 16 |
| Lecture_14.pdf | 11 | 11 | 0 | 0 |
| Lecture_15_16.pdf | 18 | 18 | 0 | 0 |
| Lecture_17.pdf | 8 | 8 | 0 | 0 |
| Lecture_18_19.pdf | 8 | 8 | 0 | 0 |
| Lecture_2,3,4.pdf | 46 | 6 | 0 | 40 |
| Lecture_20_21.pdf | 13 | 13 | 0 | 0 |
| Lecture_22_Memory_Fundamentals_RAM_ROM.pdf | 6 | 0 | 0 | 6 |
| Lecure-2 Special Topics Module-III AI-ML Applied in Biology Mechanisms.pdf | 38 | 0 | 0 | 38 |
| Module_2_Lecture_9_10.pdf | 24 | 0 | 0 | 24 |
| Module_2_logic_Gates.pdf | 5 | 5 | 0 | 0 |
| Nuceleic Acids- DNA RNA.pdf | 19 | 8 | 0 | 11 |
| Prakaryotes vs Eukaryotes 18th Sept.pdf | 7 | 3 | 0 | 4 |
| biomolecules.pdf | 58 | 38 | 1 | 19 |
| lecture 1.pdf | 45 | 26 | 0 | 19 |
| **Total** | 571 | 188 | 25 | 358 |

## Limits

- There is no OCR, so scanned pages cannot be searched. Some files are missing completely (see the table).
- The check for garbled text is a simple rule about vowels. The pages counted as readable in `Genome Modul-II lecture-1.pdf` are in fact garbled too, but have too few words for the rule to notice.
- Text inside diagrams is missed, and many formulas come out broken.
- The test set is small, so a difference of one or two questions means little.
- Each question has one correct page. If another page also has the answer, finding that one counts as a miss.
- The search method was chosen on the same questions that are reported here.
- A citation shows where the model says a fact came from. The code does not check that the page supports it, and sometimes it does not fully. Asked why DRAM needs refresh, it said the charge in the capacitor leaks away and cited a slide. That is true, but the slide only says that DRAM uses a capacitor and needs refresh.
- PDF text is marked as content and the model is told not to follow instructions in it. That lowers the risk but does not remove it.
- The question and the matching pages are sent to Groq, if you use a key.

## How to run it

You need [uv](https://docs.astral.sh/uv/). The first run downloads the embedding model.

```bash
git clone https://github.com/Spy1198/study-tutor.git
cd study-tutor
uv sync
mkdir -p notes                   # then copy your PDFs into notes/
uv run read_notes.py             # which pages can be read
uv run search.py                 # build the index
uv run streamlit run app.py      # open the web page
```

For written answers, make a free key at [console.groq.com](https://console.groq.com) and put it in a file named `.env`:

```
GROQ_API_KEY=your_key_here
```

Without a key, the tutor shows the best matching pages instead of an answer. The quiz works either way.

```bash
uv run answer.py "What does a Zener diode do?"
uv run evaluate.py               # measure again (needs my PDFs)
uv run pytest                    # needs no key, model or PDFs
```

The free Groq plan is limited, so the program waits 20 seconds between calls and saves every reply in `cache/`. If the daily limit stops an evaluation, run it again later and it continues from there.
