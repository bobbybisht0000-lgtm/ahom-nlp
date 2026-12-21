# NLP for Ahom Script

Assignment: *NLP for Ahom Script (100 marks)*. This repository contains a 141-sentence Ahom corpus with a citation for
every sentence, a Jupyter notebook that runs all seven tasks, and a short report.

| Part | Task | Where |
|---|---|---|
| — | Corpus of ≥ 100 sentences with sources | `corpus/ahom_corpus.tsv`, `corpus/README.md` |
| (a) | Tokenization: sentence / token / vocabulary counts | notebook §(a) |
| (b) | Stemming vs lemmatization | notebook §(b) |
| (c) | Unigram, bigram, trigram models + perplexity | notebook §(c) |
| (d) | HMM POS tagging + Viterbi on unseen sentences | notebook §(d) |
| (e) | CFG + parse trees for 10 sentences | notebook §(e), `figures/e_parse_trees.png` |
| (f) | Word senses and relations for 20 words | notebook §(f), `figures/f_relations.png` |
| (g) | Word2Vec CBOW vs Skip-gram, nearest words for 10 words | notebook §(g) |
| — | Short report | `report/REPORT.pdf` (source `report/REPORT.md`) |

## Run
```bash
pip install -r requirements.txt
python scripts/build_corpus.py      # rebuild corpus TSV/JSON (optional)
python scripts/pos_tags.py          # rebuild POS tags (optional)
jupyter notebook notebooks/ahom_nlp.ipynb
```
The notebook is saved with its outputs. `notebooks/ahom_nlp.py` is the same notebook in plain-Python (jupytext) form.
Everything runs on a CPU in under a minute.

## Layout
```
corpus/      ahom_corpus.tsv/.json, ahom_pos.tsv, README.md (sources and conventions)
scripts/     build_corpus.py, pos_tags.py, ahom_script.py (romanization -> Ahom Unicode)
notebooks/   ahom_nlp.ipynb (+ .py)
figures/     plots written by the notebook
report/      REPORT.md, REPORT.pdf
```

## Data sources
Sentences come from Grierson (1902, 1904) and Terwiel (1989), read from the scans in the
[Tai-Ahom repository](https://github.com/hkgogoi/Tai-Ahom). Full citations are in `corpus/README.md` and in each row
of the corpus. Terwiel (1989) is CC BY-NC 3.0; Grierson's works are in the public domain.
