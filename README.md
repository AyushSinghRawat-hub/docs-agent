# docs-agent

Ask questions about your own PDF, PowerPoint and Word files and get answers with the file and page they come from.
Everything runs on your computer, without an API key:
[Docling](https://github.com/docling-project/docling) reads the files,
[smolagents](https://github.com/huggingface/smolagents) runs the agent, and
[Ollama](https://ollama.com) runs the language models.

```
$ uv run python -m docs_agent.agent "How many milk drinks can the B-200 make in an hour?"
The B-200 can make 41 milk drinks in an hour [S2].

Sources:
  [S2] coffee-machine-datasheet.pdf, page 2
```

## Setup

You need about 5 GB of disk space for the models. 16 GB of memory is enough.

1. Install [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com), and start Ollama.
2. Get the models: `ollama pull qwen2.5:7b` and `ollama pull nomic-embed-text`.
3. Give the chat model room for more text: `ollama create docs-agent-qwen -f Modelfile`.
4. Install the packages: `uv sync`.
5. Check that everything works: `uv run python -m docs_agent.check_setup`.

## Try it with the sample documents

The folder `samples/` has a datasheet, a handbook and a slide deck of an invented company.

```
export DOCS_AGENT_DOCUMENTS=samples
uv run python -m docs_agent.reading
uv run python -m docs_agent.agent "What is the full-day allowance for a trip to Italy?"
```

## Use your own documents

Put your files into `documents/`, which Git ignores. Without `DOCS_AGENT_DOCUMENTS`, that folder is used. Run
`uv run python -m docs_agent.reading` again whenever you change your files.

`uv run python -m docs_agent.search "your question"` shows only what the search finds, without the agent.

## How it works

1. **Read** (`reading.py`, `layout.py`): Docling returns the content of each file. It is split into pieces of at
   most 1,200 characters that remember their page, slide or heading. In PDF files, the light mode of Docling
   returns only words and positions, so the code rebuilds table rows from them and puts the column header next to
   each value.
2. **Search** (`search.py`, `keywords.py`): `nomic-embed-text` turns pieces and questions into vectors. The four
   pieces closest in meaning and the two best keyword matches are returned.
3. **Answer** (`agent.py`): `qwen2.5:7b` decides which tool to call: `search_documents`, `read_page` or
   `list_documents`. Its answer must cite source numbers.
4. **Check** (`agent.py`): an answer is shown only if the model has really seen the cited texts and if every number
   and name in the answer occurs in them. Otherwise the model must correct it. If that fails, the answer is
   "I can't find this in your documents."

`models.py` also sends the tool history to the model in its native format. smolagents 1.26 writes it as plain text
that starts with "Observation:", which is one of its own stop sequences. `qwen2.5:7b` copied that word, so its
replies ended up empty.

## Test results

`DOCS_AGENT_DOCUMENTS=samples uv run python -m docs_agent.evaluate samples/questions.json`

| Sample questions | Right, with the right source |
| --- | --- |
| Answer is in the documents | 13 of 14 |
| Answer is not in the documents | 4 of 4 |

The questions were fixed before the first run, which got all 18 right. The table shows the run with the current
code. The missed question ("Can I clean the machine with vinegar?") was right again in three repeats: the answers of
the model vary a little, even at temperature 0.

This is a small test on three short documents, so expect more mistakes with long or complicated files. On 15
questions about three real documents, which are not in this repository, 14 were right. The miss was a detail in a
list of notes that the agent didn't find.

The unit tests need no models: `uv run pytest`.

## Known limits

- Scanned PDFs have no stored text, so they give no pieces.
- Word files have no fixed pages, so answers name a heading instead.
- On PDF pages with two columns, text from both columns can end up on the same line.
- Drawings and charts become loose labels and numbers.
- The check compares single words and numbers. It can't notice a wrong conclusion or a value from the wrong row.
- An answer takes about 10 to 60 seconds on a laptop with 16 GB of memory.

## License

[MIT](LICENSE)
