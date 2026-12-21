# Ahom corpus

`ahom_corpus.tsv` (also `.json`): 141 sentences, one per row.

| column | meaning |
|---|---|
| id | AH001–AH141 |
| source | G1902, G1904 or T1989 (see below) |
| location | page / line / verse in the source |
| section | text within the source |
| register | `neo` = sentences composed in 1899 by G. C. Barua (Terwiel 1989: "Neo-Ahom"); `manuscript` = lines from authentic Ahom manuscripts |
| romanized | transcription (normalised, see below) |
| english | English meaning, based on the source's word-for-word gloss / free translation |
| ahom_script | machine-generated Ahom Unicode rendering (approximate) |
| citation | full reference with location |
| access | link to the scanned PDF in the Tai-Ahom repository |

`ahom_pos.tsv`: gold POS tags (UD UPOS + `CLF`), one token per line, sentences separated by blank lines.

## Sources
* **G1902**: Grierson, G. A. (1902). Notes on Ahom. *Zeitschrift der Deutschen Morgenländischen Gesellschaft* 56: 1–59.
  Read from `documents/notes-on-ahom-grierson-1902.pdf` in https://github.com/hkgogoi/Tai-Ahom
* **G1904**: Grierson, G. A. (1904). An Ahom cosmogony, with a translation and a vocabulary of the Ahom language.
  *Journal of the Royal Asiatic Society* 1904: 181–232. Read from `documents/ahom-cosmogony-grierson-1904.pdf`.
* **T1989**: Terwiel, B. J. (1989). Neo-Ahom and the parable of the prodigal son. *Bijdragen tot de Taal-, Land- en
  Volkenkunde* 145(1): 125–145 (CC BY-NC 3.0). Read from `documents/neo-ahom-prodigal-son-terwiel-1989.pdf`.

## Transcription conventions
* Transcribed by hand from scanned pages. The OCR of these scans is unreliable, so every line was checked against the
  interlinear gloss.
* Lower case; the source's ü (often printed "ii" in the scans) is written `ü`; syllables of a compound are joined with `-`
  as in the source.
* Where Grierson (1904) gives a variant in brackets, e.g. `phau (phrau)`, the bracketed fuller form is used.
* Personal names and loanwords (`dhoniram`, `kashmir`, `pulish`, `kachari`) are kept as in the source.

Rebuild with `python scripts/build_corpus.py && python scripts/pos_tags.py`.
