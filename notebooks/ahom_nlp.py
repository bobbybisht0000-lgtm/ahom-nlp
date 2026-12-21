# %% [markdown]
# # NLP for Ahom (Tai-Ahom) — corpus, tokenization, morphology, n-grams, HMM tagging, parsing, semantics, Word2Vec
#
# **Assignment:** NLP for Ahom Script (100 marks).
# **Corpus:** `corpus/ahom_corpus.tsv` — 141 Ahom sentences, each with source, page/line, English meaning and an automatically
# generated Ahom-script rendering. All sentences were transcribed by hand from publications mirrored in the
# [Tai-Ahom repository](https://github.com/hkgogoi/Tai-Ahom) (`documents/` folder):
#
# | Code | Publication | Sentences |
# |---|---|---|
# | G1902 | Grierson (1902) *Notes on Ahom*, ZDMG 56 — sentence list, Prodigal Son, court statement, 1837 cosmogony | 107 |
# | G1904 | Grierson (1904) *An Ahom cosmogony*, JRAS — verses 1–30 | 30 |
# | T1989 | Terwiel (1989) *Neo-Ahom and the parable of the prodigal son*, BKI 145 | 4 |
#
# The notebook runs top to bottom with `pip install -r requirements.txt`. Figures are written to `figures/`.

# %%
import json, re, math, random, collections, itertools, pathlib, sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

ROOT = pathlib.Path.cwd()
if not (ROOT / "corpus").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "scripts"))
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
random.seed(42); np.random.seed(42)

corpus = pd.read_csv(ROOT / "corpus/ahom_corpus.tsv", sep="\t")
pd.set_option("display.max_colwidth", 80)
corpus[["id", "source", "location", "romanized", "english"]].head(8)

# %%
print(corpus.groupby(["source", "section"]).size().to_string())
print()
print(corpus.groupby("register").size().to_string())
print("\nExample with machine-rendered Ahom script:")
r = corpus.iloc[107]
print(r.romanized, "\n", r.ahom_script, "\n", r.english, "\n", r.citation)

# %% [markdown]
# ### A note on the data
# Ahom stopped being spoken by about 1800, so every text we have is written. Two very different kinds of Ahom are in the corpus,
# and the `register` column keeps them apart:
#
# * **manuscript** (56 sentences) — lines from genuine Ahom manuscripts (the two cosmogonies, and lines Terwiel quotes).
# * **neo** (85 sentences) — the sentence list, the Prodigal Son and the court statement that G. C. Barua *composed* in 1899
#   for Grierson. Terwiel (1989) shows these follow Assamese/English word order, so they are "Neo-Ahom".
#
# The sources are romanized. The `ahom_script` column is produced by `scripts/ahom_script.py` (rule-based, approximate) so that
# the Unicode Ahom block (U+11700–U+1174F) can be processed too.

# %% [markdown]
# ## (a) Tokenization — sentence, token and vocabulary counts

# %%
def word_tokens(text):
    """Word-level tokenizer: whitespace, keeping hyphenated compounds (Grierson's word units)."""
    return re.findall(r"[a-zäöü]+(?:-[a-zäöü]+)*", text.lower())

def syllable_tokens(text):
    """Syllable-level tokenizer: Ahom is monosyllabic, so split compounds on '-'."""
    return [s for w in word_tokens(text) for s in w.split("-")]

AHOM = re.compile(r"[\U00011700-\U0001174F]+")
KILLER = "\U0001172B"
def ahom_syllables(text):
    """Segment Ahom-script text into orthographic syllables: a syllable starts at a consonant/vowel-carrier
    that is not followed by the killer sign (a killed consonant is a syllable coda)."""
    out = []
    for word in AHOM.findall(text):
        cur = ""
        for i, ch in enumerate(word):
            cp = ord(ch)
            is_cons = 0x11700 <= cp <= 0x1171A
            next_killer = i + 1 < len(word) and word[i + 1] == KILLER
            if is_cons and not next_killer and cur:
                out.append(cur); cur = ""
            cur += ch
        if cur: out.append(cur)
    return out

def sentence_split(text):
    """Sentence splitter for running text: the Ahom script marks sections with U+1173C-U+1173E;
    romanized transcriptions use . ? ! ; """
    return [s.strip() for s in re.split(r"[.?!;\U0001173C\U0001173D\U0001173E]+", text) if s.strip()]

corpus["words"] = corpus.romanized.map(word_tokens)
corpus["sylls"] = corpus.romanized.map(syllable_tokens)
corpus["ahom_sylls"] = corpus.ahom_script.map(ahom_syllables)

demo = "pin nang yim müw ran ko teu pha pai mi din. pai mi lüp din müng süa teu."
print("sentence_split demo:", sentence_split(demo))
print("ahom syllables:", ahom_syllables(corpus.ahom_script[0]), "<-", corpus.romanized[0])

def stats(tok_lists):
    toks = [t for s in tok_lists for t in s]
    c = collections.Counter(toks)
    return dict(tokens=len(toks), vocabulary=len(c), hapax=sum(1 for v in c.values() if v == 1),
                TTR=round(len(c) / len(toks), 3), mean_len=round(len(toks) / len(tok_lists), 2))

tok_table = pd.DataFrame({
    "words (romanized)": stats(corpus.words),
    "syllables (romanized)": stats(corpus.sylls),
    "syllables (Ahom script)": stats(corpus.ahom_sylls),
}).T
tok_table.insert(0, "sentences", len(corpus))
tok_table

# %%
by_reg = pd.DataFrame({reg: stats(g.words) for reg, g in corpus.groupby("register")}).T
print("Word-level statistics by register\n", by_reg)
print("\nUnicode check — characters in the Ahom column:",
      sum(len(AHOM.findall(s)) for s in corpus.ahom_script), "Ahom-script words,",
      sum(len(''.join(AHOM.findall(s))) for s in corpus.ahom_script), "code points")

wc = collections.Counter(t for s in corpus.words for t in s)
sc = collections.Counter(t for s in corpus.sylls for t in s)
print("\nTop 15 words:", wc.most_common(15))
print("Top 15 syllables:", sc.most_common(15))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for c, lab in [(wc, "words"), (sc, "syllables")]:
    f = sorted(c.values(), reverse=True)
    ax[0].loglog(range(1, len(f) + 1), f, marker=".", ls="", label=lab)
ax[0].set(xlabel="rank", ylabel="frequency", title="Zipf plot"); ax[0].legend()
top = wc.most_common(15)
ax[1].barh([w for w, _ in top][::-1], [n for _, n in top][::-1], color="#4C72B0")
ax[1].set(title="15 most frequent words", xlabel="count")
plt.tight_layout(); plt.savefig(FIG / "a_frequency.png", dpi=130); plt.show()

# %% [markdown]
# **Discussion.** Ahom has no spaces between syllables in the script and no inflection, so "word" is a choice. Grierson joins
# syllables of a compound with hyphens (`luk-man` son, `rai-dai` lose). Splitting on hyphens gives the syllable level, which is
# the natural unit of the script: the syllable vocabulary is less than half the word vocabulary and far fewer types are hapax,
# which matters for every statistical model below. The Ahom-script syllable count equals the romanized syllable count
# (apart from two loanwords) — a check that the converter and the killer-based segmenter agree.

# %% [markdown]
# ## (b) Stemming and lemmatization

# %%
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
porter, snow = PorterStemmer(), SnowballStemmer("english")
probe = ["shing", "sheng", "ring", "khring", "kun-phring", "nam-ni", "rai-dai-jau", "pai-ka-jau", "hit-khün-jau-o",
         "kau-ko", "luk-man-ko", "tak-ip-tak-ak-jau", "kup-kup", "mak-mo-mang"]
pd.DataFrame({"word": probe, "Porter": [porter.stem(w) for w in probe],
              "Snowball": [snow.stem(w) for w in probe]})

# %% [markdown]
# English stemmers look for English suffixes (*-ing, -s, -ed, -ness*). On Ahom they do almost nothing, and when they act
# they do damage: *kun-phring* 'multitude of people' loses its syllable *-ing* and becomes **kun-phr**, which is not an Ahom
# word. Short words such as *ring* 'thousand' or *shing* 'two' survive only because Porter's measure condition requires a longer
# stem. None of the grammatical particles (`-jau`, `-koi`, `-ko`) is recognised. English stemmers therefore do not apply to Ahom.
#
# Ahom has no inflection, but Grierson attached grammatical *particles* to the preceding word with a hyphen:
# `-ko` (topic/subject), `-jau` (completed), `-koi` (perfect), `-o` (sentence-final), `-ka` (go-did), `-shi` (imperative),
# `-mai` (by/of). A **rule-based Ahom stemmer** can strip these. A **lemmatizer** instead uses a dictionary plus the POS tag,
# so it only strips aspect from verbs and also merges spelling variants of the same word (tones are not written, and 19th-century
# spellings vary: `baw/bau`, `kaw/kau`, `phrau/phraü`, `tün-lun/tün-lün`).

# %%
PARTICLES = ["jau-o", "jau-shi", "jau", "koi", "ko", "o", "ka", "shi", "mai", "dai", "ia"]
def ahom_stem(word):
    """Rule-only stemmer: repeatedly strip trailing grammatical particles (no dictionary, no POS)."""
    changed = True
    while changed and "-" in word:
        changed = False
        for p in PARTICLES:
            if word.endswith("-" + p) and len(word) > len(p) + 1:
                word = word[: -(len(p) + 1)]; changed = True; break
    return word

VARIANTS = {"baw": "bau", "kaw": "kau", "phrau": "phraü", "tün-lun": "tün-lün", "shüw": "shü", "yim": "jim",
            "nungtang": "nung-tang", "an-nan": "a-nan", "teu": "taü", "müw": "mü"}
VERB_ASPECT = ["jau-o", "jau-shi", "jau", "koi", "o", "ka", "shi", "na"]
def ahom_lemma(word, pos):
    """POS-aware dictionary lemmatizer."""
    w = word
    if w.endswith("-ko"):                       # topic marker on nouns/pronouns
        w = w[:-3]
    if pos == "VERB" and "-" in w:
        changed = True
        while changed and "-" in w:
            changed = False
            for p in VERB_ASPECT:
                if w.endswith("-" + p) and w[: -(len(p) + 1)] not in {"", "ka", "ha"}:
                    w = w[: -(len(p) + 1)]; changed = True; break
    if w.endswith("-mai") and pos in {"PRON", "ADP"}:
        w = w[:-4]
    return VARIANTS.get(w, w)

# gold POS tags
def read_pos(path):
    sents, cur, sid = {}, [], None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("# id = "): sid = line[7:]
        elif line and line[0].isdigit():
            _, w, t = line.split("\t"); cur.append((w, t))
        elif not line and cur:
            sents[sid] = cur; cur = []
    if cur: sents[sid] = cur
    return sents
POS = read_pos(ROOT / "corpus/ahom_pos.tsv")
tagged = [POS[i] for i in corpus.id]

pairs = [(w, t) for s in tagged for w, t in s]
stems = [ahom_stem(w) for w, _ in pairs]
lemmas = [ahom_lemma(w, t) for w, t in pairs]
words = [w for w, _ in pairs]
cmp = pd.DataFrame({"tokens": [len(words)] * 3,
                    "types": [len(set(words)), len(set(stems)), len(set(lemmas))]},
                   index=["surface words", "Ahom stemmer", "Ahom lemmatizer"])
cmp["reduction %"] = (100 * (1 - cmp.types / cmp.types.iloc[0])).round(1)
cmp

# %%
diff = sorted({(w, t, ahom_stem(w), ahom_lemma(w, t)) for w, t in pairs if ahom_stem(w) != w or ahom_lemma(w, t) != w})
table_b = pd.DataFrame(diff, columns=["word", "POS", "stem", "lemma"])
table_b["agree"] = table_b.stem == table_b.lemma
print(f"{len(table_b)} word types changed by at least one method; stemmer and lemmatizer disagree on "
      f"{(~table_b.agree).sum()}")
table_b[~table_b.agree].head(25)

# %% [markdown]
# **Comparison.** Both reduce the vocabulary by a similar amount (table above), but for different reasons. The stemmer
# over-stems: it treats every `-dai` as a particle, so `rai-dai` 'lose' becomes `rai`, `aü-dai` 'take' becomes `aü` and `shi-dai`
# 'destroyed' becomes `shi`; and it strips `-o` from `kham-o`, where it is part of a question. It also under-stems, because it cannot
# see that `baw`/`bau`, `kaw-ko`/`kau-ko` or `phrau`/`phraü` are the same word. The lemmatizer only strips aspect from words tagged
# VERB, keeps lexical compounds such as `rai-dai`, and merges variant spellings from its dictionary — so its reduction is slightly
# larger *and* its output consists of real Ahom words.
#
# **Where neither applies to Ahom:**
# 1. *No inflection.* Ahom (like Thai or Lao) is isolating: nouns have no case/number endings, verbs no tense/person endings.
#    Tense, aspect and plurality are separate words (`jau`, `koi`, `khau`). "Stemming" only undoes an editorial hyphenation choice.
# 2. *Compounds are not affixation.* `luk-man` 'son', `nam-khrum` 'well' (water-pit), `mak-mo-mang` 'mango' are lexical
#    compounds; cutting them changes the meaning, so they must stay whole.
# 3. *Reduplication* (`kup-kup`, `klüm-klüm`, `khan-khan`) is expressive, not inflectional — no rule should reduce it.
# 4. *Tones are not written*, so one spelling = several lemmas (`pha` sky/God, `kau` I/spider, `khau` rice/they/enter/in).
#    A lemmatizer cannot choose the lemma from spelling alone; it needs POS or sense context (see part f).

# %% [markdown]
# ## (c) N-gram language models and perplexity

# %%
class NGramLM:
    """n-gram LM with add-k smoothing; order 1..3. <s> padding, </s> end, <unk> for OOV."""
    def __init__(self, n, k=1.0):
        self.n, self.k = n, k
    def fit(self, sents, min_count=1):
        c = collections.Counter(t for s in sents for t in s)
        self.vocab = {t for t, v in c.items() if v >= min_count} | {"</s>", "<unk>"}
        self.counts = collections.Counter(); self.ctx = collections.Counter()
        for s in sents:
            seq = ["<s>"] * (self.n - 1) + [self.map(t) for t in s] + ["</s>"]
            for i in range(self.n - 1, len(seq)):
                h = tuple(seq[i - self.n + 1:i]); self.counts[h + (seq[i],)] += 1; self.ctx[h] += 1
        return self
    def map(self, t): return t if t in self.vocab else "<unk>"
    def prob(self, h, w):
        V = len(self.vocab)
        return (self.counts[h + (w,)] + self.k) / (self.ctx[h] + self.k * V)
    def logprob_sentence(self, s):
        seq = ["<s>"] * (self.n - 1) + [self.map(t) for t in s] + ["</s>"]
        return sum(math.log2(self.prob(tuple(seq[i - self.n + 1:i]), seq[i])) for i in range(self.n - 1, len(seq))), len(seq) - self.n + 1
    def perplexity(self, sents):
        lp = n = 0
        for s in sents:
            a, b = self.logprob_sentence(s); lp += a; n += b
        return 2 ** (-lp / n)

class InterpLM:
    """Jelinek-Mercer interpolation of add-k unigram, bigram and trigram models."""
    def __init__(self, lambdas=(0.2, 0.5, 0.3), k=0.1):
        self.l, self.k = lambdas, k
    def fit(self, sents, min_count=1):
        self.m = [NGramLM(n, self.k).fit(sents, min_count) for n in (1, 2, 3)]; return self
    def perplexity(self, sents):
        lp = n = 0
        for s in sents:
            seq = ["<s>", "<s>"] + [self.m[0].map(t) for t in s] + ["</s>"]
            for i in range(2, len(seq)):
                p = (self.l[0] * self.m[0].prob((), seq[i]) + self.l[1] * self.m[1].prob((seq[i - 1],), seq[i])
                     + self.l[2] * self.m[2].prob((seq[i - 2], seq[i - 1]), seq[i]))
                lp += math.log2(p); n += 1
        return 2 ** (-lp / n)

def kfold(items, k=5, seed=42):
    idx = list(range(len(items))); random.Random(seed).shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    for f in folds:
        test = set(f)
        yield [items[i] for i in idx if i not in test], [items[i] for i in f]

def evaluate_lms(sents, label):
    rows = collections.defaultdict(list)
    for train, test in kfold(sents):
        for n in (1, 2, 3):
            for k in (1.0, 0.1, 0.01):
                rows[(f"{n}-gram", f"add-{k}")].append(NGramLM(n, k).fit(train, min_count=1).perplexity(test))
        rows[("interpolated 1+2+3", "add-0.1")].append(InterpLM().fit(train).perplexity(test))
    df = pd.DataFrame({key: [np.mean(v), np.std(v)] for key, v in rows.items()}, index=["PP mean", "PP sd"]).T.round(1)
    df.index.names = ["model", "smoothing"]; df.columns = pd.MultiIndex.from_product([[label], df.columns])
    return df

word_sents = list(corpus.words); syl_sents = list(corpus.sylls)
pp = pd.concat([evaluate_lms(word_sents, "word tokens"), evaluate_lms(syl_sents, "syllable tokens")], axis=1)
pp

# %%
fig, ax = plt.subplots(figsize=(7, 3.6))
for lab, sents in [("word", word_sents), ("syllable", syl_sents)]:
    vals = [pp.loc[(f"{n}-gram", "add-0.01"), (f"{lab} tokens", "PP mean")] for n in (1, 2, 3)]
    ax.plot([1, 2, 3], vals, marker="o", label=f"{lab} tokens, add-0.01")
    ax.axhline(pp.loc[("interpolated 1+2+3", "add-0.1"), (f"{lab} tokens", "PP mean")], ls=":",
               color=ax.lines[-1].get_color(), label=f"{lab}, interpolated")
ax.set(xticks=[1, 2, 3], xlabel="n", ylabel="test perplexity (5-fold mean)", title="Perplexity by n-gram order")
ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(FIG / "c_perplexity.png", dpi=130); plt.show()

# training-set perplexity shows overfitting
full = {n: NGramLM(n, 0.01).fit(syl_sents) for n in (1, 2, 3)}
print("Training-set perplexity (syllables, add-0.01):", {n: round(m.perplexity(syl_sents), 1) for n, m in full.items()})

def generate(model, max_len=12, seed=0):
    rng = random.Random(seed); h = ["<s>"] * (model.n - 1); out = []
    vocab = sorted(model.vocab - {"<unk>"})
    for _ in range(max_len):
        ps = np.array([model.prob(tuple(h[-(model.n - 1):]) if model.n > 1 else (), w) for w in vocab]); ps /= ps.sum()
        w = rng.choices(vocab, ps)[0]
        if w == "</s>": break
        out.append(w); h.append(w)
    return " ".join(out)
for n in (1, 2, 3):
    print(f"{n}-gram sample:", generate(NGramLM(n, 0.001).fit(syl_sents), seed=3))

# %% [markdown]
# **Discussion.** Perplexity is measured with 5-fold cross-validation (train on 4/5 of the sentences, test on the rest).
# With add-1 smoothing, higher orders are *worse* (225 → 280 → 318 for words): the vocabulary is large compared with 141
# sentences, so add-1 gives most of the probability mass to unseen bigrams and trigrams. With a smaller k (0.1) the bigram
# beats the best unigram (214 vs 225), because it captures fixed sequences such as `pai mi` 'not be', `khrang ling`
# 'goods-cattle' and `hit-mün hit-khün` 'make merry'. The trigram is still worse than the bigram: almost every trigram in a test
# fold is unseen. Interpolating unigram, bigram and trigram is best (179), because it backs off to lower orders when the
# trigram has no evidence. Syllable models have much lower perplexity (92) — a smaller vocabulary and fewer unknown tokens —
# but the two numbers are per-token over different units, so they are not directly comparable. Training-set perplexity
# (trigram 4.8) is far below test perplexity: the trigram has memorised its training sentences, the classic sign of too little data.

# %% [markdown]
# ## (d) HMM POS tagging with Viterbi decoding

# %%
tag_counts = collections.Counter(t for s in tagged for _, t in s)
print("Tagset and counts:", dict(tag_counts.most_common()))

SUFFIX_TAG = [("-jau-o", "VERB"), ("-jau", "VERB"), ("-koi", "VERB"), ("-ka", "VERB"), ("-shi", "VERB"),
              ("-ko", "PRON"), ("-mai", "ADP"), ("-nai", "ADV"), ("-lüng", "CLF")]

class HMMTagger:
    def __init__(self, alpha=0.1, use_suffix=True):
        self.alpha, self.use_suffix = alpha, use_suffix
    def fit(self, sents):
        self.tags = sorted({t for s in sents for _, t in s})
        T = len(self.tags); self.ti = {t: i for i, t in enumerate(self.tags)}
        trans = np.full((T + 1, T + 1), self.alpha)           # index T = start/end
        emit = collections.defaultdict(lambda: np.zeros(T))
        wc = collections.Counter(w for s in sents for w, _ in s)
        hapax = np.full(T, self.alpha)
        for s in sents:
            prev = T
            for w, t in s:
                j = self.ti[t]; trans[prev, j] += 1; emit[w][j] += 1; prev = j
                if wc[w] == 1: hapax[j] += 1
            trans[prev, T] += 1
        self.A = np.log(trans / trans.sum(1, keepdims=True))
        tag_tot = np.array([sum(e[j] for e in emit.values()) for j in range(T)])
        self.emit = {w: np.log((e + 1e-12) / tag_tot) for w, e in emit.items()}
        self.unk = np.log(hapax / hapax.sum()) + np.log(hapax / tag_tot)  # P(unk|t) ~ hapax share of t
        return self
    def emission(self, w):
        if w in self.emit: return self.emit[w]
        e = self.unk.copy()
        if self.use_suffix:
            for suf, t in SUFFIX_TAG:
                if w.endswith(suf): e[self.ti[t]] += 3.0; break
        return e
    def viterbi(self, words, return_trellis=False):
        T = len(self.tags); n = len(words)
        V = np.full((n, T), -np.inf); B = np.zeros((n, T), int)
        V[0] = self.A[T, :T] + self.emission(words[0])
        for i in range(1, n):
            scores = V[i - 1][:, None] + self.A[:T, :T]
            B[i] = scores.argmax(0); V[i] = scores.max(0) + self.emission(words[i])
        last = (V[-1] + self.A[:T, T]).argmax()
        path = [last]
        for i in range(n - 1, 0, -1): path.append(B[i, path[-1]])
        tags = [self.tags[j] for j in reversed(path)]
        return (tags, V) if return_trellis else tags

class MostFrequentTag:
    def fit(self, sents):
        c = collections.defaultdict(collections.Counter)
        for s in sents:
            for w, t in s: c[w][t] += 1
        self.m = {w: v.most_common(1)[0][0] for w, v in c.items()}; return self
    def viterbi(self, words): return [self.m.get(w, "NOUN") for w in words]

def evaluate(tagger, train, test):
    tagger.fit(train); known = {w for s in train for w, _ in s}
    res = []
    for s in test:
        ws = [w for w, _ in s]; pred = tagger.viterbi(ws)
        res += [(w, g, p, w in known) for (w, g), p in zip(s, pred)]
    df = pd.DataFrame(res, columns=["word", "gold", "pred", "known"])
    return df

models = {"most-frequent-tag baseline": lambda: MostFrequentTag(),
          "HMM (hapax unknown model)": lambda: HMMTagger(use_suffix=False),
          "HMM + particle-suffix feature": lambda: HMMTagger(use_suffix=True)}
rows = []
for name, mk in models.items():
    accs = []
    for train, test in kfold(tagged):
        d = evaluate(mk(), train, test)
        accs.append([(d.gold == d.pred).mean(), (d[d.known].gold == d[d.known].pred).mean(),
                     (d[~d.known].gold == d[~d.known].pred).mean(), (~d.known).mean()])
    a = np.array(accs).mean(0)
    rows.append([name, *np.round(100 * a, 1)])
hmm_table = pd.DataFrame(rows, columns=["tagger", "accuracy %", "known-word acc %", "unseen-word acc %", "OOV rate %"])
hmm_table

# %%
# One fixed split for detailed analysis: train on 80 %, decode 20 % unseen sentences
idx = list(range(len(tagged))); random.Random(7).shuffle(idx)
cut = int(0.8 * len(idx)); tr = [tagged[i] for i in idx[:cut]]; te_idx = idx[cut:]; te = [tagged[i] for i in te_idx]
hmm = HMMTagger().fit(tr)
d = evaluate(HMMTagger(), tr, te)
print(f"Held-out split: {len(tr)} train / {len(te)} test sentences, {len(d)} test tokens, "
      f"accuracy {100*(d.gold==d.pred).mean():.1f} %")
labels = sorted(tag_counts)
cm = pd.crosstab(pd.Categorical(d.gold, labels), pd.Categorical(d.pred, labels), dropna=False)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.imshow(cm.values, cmap="Blues"); ax.set_xticks(range(len(labels)), labels, rotation=90); ax.set_yticks(range(len(labels)), labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        if cm.values[i, j]: ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=7,
                                    color="white" if cm.values[i, j] > cm.values.max() / 2 else "black")
ax.set(xlabel="predicted", ylabel="gold", title="HMM confusion matrix (held-out sentences)")
plt.tight_layout(); plt.savefig(FIG / "d_confusion.png", dpi=130); plt.show()
print("Most frequent errors:\n", d[d.gold != d.pred].groupby(["gold", "pred"]).size().sort_values(ascending=False).head(8))

# %%
# Viterbi on unseen sentences, with a trellis for the first one
for i in te_idx[:5]:
    ws = [w for w, _ in tagged[i]]
    pred = hmm.viterbi(ws)
    print(corpus.id[i], "|", corpus.english[i])
    print("   ", "  ".join(f"{w}/{p}{'' if p == g else '(gold ' + g + ')'}" for w, p, (_, g) in zip(ws, pred, tagged[i])))
ws = [w for w, _ in tagged[te_idx[0]]]
_, V = hmm.viterbi(ws, return_trellis=True)
trellis = pd.DataFrame(V.T, index=hmm.tags, columns=ws).round(1)
trellis.replace(-np.inf, np.nan)

# %% [markdown]
# **Discussion.** Viterbi finds the most probable tag sequence using transition probabilities P(tag | previous tag) and
# emission probabilities P(word | tag). Over 5-fold cross-validation the HMM reaches about 80 % accuracy against 75 % for the
# most-frequent-tag baseline. On words seen in training both are around 90 %; the difference is almost entirely on **unseen
# words** (about 23 % of test tokens), where the baseline can only guess NOUN (27 % correct) while the HMM uses the tag context
# (44–45 % correct). Modelling unknown words by the tag distribution of hapax words, plus a particle-suffix feature (`-jau`, `-koi`
# → VERB, `-ko` → PRON), gives the best result. The commonest error is NOUN→VERB on unseen words, followed by proper names
# (`dhoniram`) tagged as verbs: VERB is the most likely tag for an unknown word after a pronoun. The remaining confusions are
# linguistically real — Ahom words often work as both noun and verb, and prepositions such as `khau` 'enter → into' come from verbs.

# %% [markdown]
# ## (e) Syntax: a context-free grammar and parse trees for 10 sentences

# %%
import nltk
GRAMMAR = r"""
S     -> NP VP | VP | CCONJ S | NP WHQ | NEG NP
WHQ   -> DET PART
NEG   -> PART PART
NP    -> PRON | NOUN | PROPN | PRON NOUN | DET NOUN | NOUN NOUN | ADJ NOUN | DET NOUN NP | NP NOUN | NOUN NOUN ADJ
VP    -> VERB | VERB NP | VERB NP NP | VERB PP | VERB PP PP | VERB NP PP | VERB NP PART PP | VP ASP | VP CCONJ VP
PP    -> ADP NP
ASP   -> PART
"""
chosen = ["maü chü ka-shang o", "man pa-ü khau-ling nü doi", "haü man ia tra", "tet nam shi luk nam-khrum",
          "ja an phük ma nang khau rün", "kau po man luk tang khan koi", "man-ko phu phan jau",
          "poi man-ko khün cham pai-ka-ma ti po-man jau", "pai mi lüp-din müng shü taü", "khen klang rau nang phrüng"]
lex = collections.defaultdict(set)
for s in chosen:
    sid = corpus.id[corpus.romanized == s].iloc[0]
    for w, t in POS[sid]: lex[t].add(w)
lex_rules = "\n".join(f"{t} -> " + " | ".join(f"'{w}'" for w in sorted(ws)) for t, ws in sorted(lex.items()))
grammar = nltk.CFG.fromstring(GRAMMAR + lex_rules)
parser = nltk.ChartParser(grammar)
print(f"Grammar: {len(grammar.productions())} productions ({len(GRAMMAR.strip().splitlines())} phrasal rule lines)")

def draw_tree(tree, ax, title):
    """Draw an nltk.Tree with matplotlib (leaf-spaced layout)."""
    pos, leaves = {}, [0]
    def layout(t, depth, path):
        if isinstance(t, str):
            x = leaves[0]; leaves[0] += 1; pos[path] = (x, -depth, t, True); return x
        xs = [layout(c, depth + 1, path + (i,)) for i, c in enumerate(t)]
        x = sum(xs) / len(xs); pos[path] = (x, -depth, t.label(), False); return x
    layout(tree, 0, ())
    for p, (x, y, lab, leaf) in pos.items():
        if p:
            px, py, *_ = pos[p[:-1]]; ax.plot([px, x], [py, y], color="#888", lw=0.8, zorder=1)
    for p, (x, y, lab, leaf) in pos.items():
        ax.text(x, y, lab, ha="center", va="center", fontsize=8 if leaf else 8.5, zorder=2,
                style="italic" if leaf else "normal", fontweight="normal" if leaf else "bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="#fff8e7" if leaf else "#e8eef7", ec="none"))
    ax.set_title(title, fontsize=9); ax.axis("off")
    ax.set_xlim(-0.7, leaves[0] - 0.3); ax.set_ylim(min(v[1] for v in pos.values()) - 0.6, 0.6)

fig, axes = plt.subplots(5, 2, figsize=(14, 22))
summary = []
for ax, s in zip(axes.flat, chosen):
    trees = list(parser.parse(s.split()))
    row = corpus[corpus.romanized == s].iloc[0]
    summary.append([row.id, s, row.english, len(trees)])
    if trees:
        draw_tree(trees[0], ax, f"{row.id}: {row.english}")
        print(f"{row.id}  ({len(trees)} parse{'s' if len(trees) > 1 else ''})  {trees[0]}")
plt.tight_layout(); plt.savefig(FIG / "e_parse_trees.png", dpi=120); plt.show()
pd.DataFrame(summary, columns=["id", "sentence", "English", "number of parses"])

# %%
# Coverage of the grammar on the whole corpus (using gold POS tags as preterminals)
tag_grammar = nltk.CFG.fromstring(GRAMMAR + "\n".join(f"{t} -> '{t}'" for t in tag_counts))
tag_parser = nltk.ChartParser(tag_grammar)
cov = collections.Counter()
for sid, s in POS.items():
    reg = corpus.register[corpus.id == sid].iloc[0]
    ok = next(tag_parser.parse([t for _, t in s]), None) is not None
    cov[(reg, ok)] += 1
for reg in ("neo", "manuscript"):
    tot = cov[(reg, True)] + cov[(reg, False)]
    print(f"{reg:10s}: grammar parses {cov[(reg, True)]}/{tot} sentences ({100*cov[(reg, True)]/tot:.0f} %)")

# %% [markdown]
# **Discussion.** The 79-production grammar (7 phrasal rule groups plus the lexicon) parses all 10 chosen sentences. Ahom
# is SVO with head-first phrases: prepositions precede their noun (`nü doi` 'on hill', `khau rün` 'in house'), demonstratives
# precede the noun (`ja an` 'this saddle') and aspect particles close the verb phrase (`jau`, `koi`). Negation is a pre-verbal
# particle pair (`pai mi` 'not exist'). Questions keep statement order and add a question word and a final particle
# (`maü chü ka-shang o` 'your name what ?'). Three sentences get two parses, e.g. in
# `poi man-ko khün cham pai-ka-ma ti po-man jau` the final `jau` can attach to the second verb only or to both coordinated
# verbs — the classic attachment ambiguity. The same rules cover only 12–13 % of the whole corpus: longer sentences use clause
# chaining, serial verbs and relative clauses, and manuscript verse often puts the subject last. A small hand-written CFG
# describes the chosen sentences well but does not scale; a treebank and a probabilistic grammar would be the next step.

# %% [markdown]
# ## (f) Semantics: word senses and relations for 20 words

# %%
SENSES = {  # word: [(sense, how identified in the corpus)]  — senses from Grierson's glosses and vocabulary (1902, 1904)
    "pha": [("sky, heaven", "teu pha / taü pha 'under the sky'"), ("God, Pha", "pha-ko subject of creation verbs; pin pha 'became God'"), ("robe", "aü ma pha 'bring the robe'")],
    "kau": [("I, me", "subject/object pronoun"), ("spider", "jaü kau 'spider's thread'")],
    "khau": [("they", "khau ba-ka 'they said'"), ("into, in", "khau rün 'in the house'"), ("rice", "kin khau 'eat rice'"), ("enter", "khau rün ju 'come into the house'")],
    "ma": [("come", "ma-jau 'came'"), ("horse", "phük ma 'white horse'"), ("not", "kau ma han 'I did not see'")],
    "man": [("he, she, it", "man-ko subject"), ("his/her (possessor)", "man luk 'his son'"), ("Brahma", "man kham 'golden Brahma' (Grierson's reading)")],
    "nang": [("sit, be", "pai nang hit 'no one sat'"), ("younger sibling", "shang pi nang 'two brothers'; nang shaü 'sister'"), ("like (comparison)", "nang phrüng 'like a honeycomb'")],
    "luk": [("son, child", "luk ngi 'younger son'"), ("from", "luk phraü 'from whom'"), ("liquid (liquor)", "luk lau 'spirit'")],
    "tang": [("all", "tang khrang ling 'all the goods'"), ("with", "tang khan 'with a cudgel'"), ("belly", "klang tang 'within the belly'"), ("road", "ü tang ni 'far on the road'")],
    "dai": [("get, obtain", "dai cham 'is found'"), ("possess, have", "dai-man-jau 'had'"), ("can (modal)", "nang mi dai 'could not be found'")],
    "pin": [("be, become", "pin pha 'became God'"), ("world", "ti pin 'in the world'")],
    "ban": [("day", "tang ban tang khün 'day and night'"), ("village", "müng-ban 'country-village'")],
    "kham": [("word, speech", "lat kham 'say a word'"), ("gold", "man kham 'golden Brahma'"), ("evening", "kham tuk-ka 'evening fell'")],
    "lak": [("steal", "pai-ka lak 'went to steal'"), ("shine", "lak ju 'remain shining'"), ("transform", "lak pin pha 'transform into God'")],
    "ling": [("one", "phü-lüng 'male-one'"), ("cattle (in khrang ling 'goods-cattle')", "khrang ling 'property'")],
    "müng": [("country, land, world", "müng ran 'the land was confused'")],
    "rün": [("house", "khau rün 'in the house'")],
    "po": [("father", "po kau 'my father'"), ("strike", "kau po man luk 'I beat his son'")],
    "ju": [("live, dwell", "po kau ju 'my father lives'"), ("remain, stay", "ju shau rau 'remained in the air'")],
    "lau": [("speak", "lat-kham lau 'speak a word'"), ("liquor", "luk lau 'liquor'")],
    "khün": [("night", "tang khün 'all night'"), ("arise", "khün cham 'arose and'"), ("more (comparative)", "khün shung 'taller'")],
}
toks_all = [(sid, i, w, t) for sid, s in POS.items() for i, (w, t) in enumerate(s)]
def kwic(word, n=3, width=3):
    out = []
    for sid, s in POS.items():
        ws = [w for w, _ in s]
        for i, w in enumerate(ws):
            if w == word:
                out.append(f"{' '.join(ws[max(0,i-width):i]):>28} [{w}] {' '.join(ws[i+1:i+1+width])}")
    return out[:n]
rows = []
for w, senses in SENSES.items():
    freq = sum(1 for *_, x, _ in toks_all if x == w)
    pos_dist = collections.Counter(t for *_, x, t in toks_all if x == w)
    rows.append([w, freq, len(senses), "; ".join(s for s, _ in senses), dict(pos_dist)])
sense_table = pd.DataFrame(rows, columns=["word", "freq", "senses", "glosses", "POS in corpus"])
sense_table

# %%
for w in ["pha", "khau", "tang", "kham"]:
    print(f"--- {w}:", " | ".join(s for s, _ in SENSES[w]))
    for line in kwic(w, 4): print("   ", line)

# %%
RELATIONS = [  # (word1, relation, word2, evidence)
    ("pha", "homonymy", "pha (God)", "same spelling, different words: sky vs God (Grierson 1904, note to v.1)"),
    ("kau", "homonymy", "kau (spider)", "pronoun vs noun; tone unmarked in script"),
    ("khau", "polysemy/grammaticalization", "khau (into)", "verb 'enter' → preposition 'into'"),
    ("tang", "polysemy/grammaticalization", "tang (with)", "'all' and 'with' are function uses"),
    ("ban", "antonymy", "khün", "day ↔ night: tang ban tang khün"),
    ("ngi", "antonymy", "phi-ai", "younger ↔ elder son"),
    ("pi", "antonymy", "nang", "elder sibling ↔ younger sibling"),
    ("bau", "synonymy", "mi / pai", "negators: bau 'not', pai mi 'not exist'"),
    ("bau", "variant spelling", "baw", "same word, 1902 vs 1904 spelling"),
    ("müng", "synonymy", "din", "country/land ↔ earth"),
    ("hu-me", "hyponymy (is-a)", "hu", "cow-female is a kind of cow"),
    ("kun-mi", "hyponymy (is-a)", "kun", "woman (person-female) is a kind of person"),
    ("kha-lik", "hyponymy (is-a)", "kun", "servant is a person"),
    ("luk-man", "hyponymy (is-a)", "luk", "son is a kind of child"),
    ("po", "converse", "luk", "father ↔ son (relational antonyms)"),
    ("kho", "meronymy (part-of)", "ing", "neck is part of the body"),
    ("mü", "meronymy (part-of)", "ing", "hand is part of the body"),
    ("tin", "meronymy (part-of)", "ing", "foot is part of the body"),
    ("niu", "meronymy (part-of)", "mü", "finger is part of the hand"),
    ("rün", "meronymy (part-of)", "müng-ban", "house is part of a village"),
    ("khrang", "co-hyponymy / binomial", "ling", "khrang ling 'goods-cattle' = property"),
    ("kin", "co-hyponymy / binomial", "klin", "eat + drink: kin klin"),
    ("hit-mün", "synonymy (parallelism)", "hit-khün", "make merry + play — Tai elaborate expression"),
]
rel = pd.DataFrame(RELATIONS, columns=["word", "relation", "related word", "evidence"])
rel

# %%
import networkx as nx
G = nx.Graph()
for a, r_, b, _ in RELATIONS: G.add_edge(a, b, rel=r_.split()[0].split("/")[0])
colors = {"homonymy": "#C44E52", "polysemy": "#DD8452", "antonymy": "#4C72B0", "synonymy": "#55A868",
          "variant": "#8C8C8C", "hyponymy": "#8172B3", "meronymy": "#937860", "converse": "#4C72B0", "co-hyponymy": "#DA8BC3"}
fig, ax = plt.subplots(figsize=(12, 8))
# lay out each connected group of words separately, then place the groups on a grid
p, comps = {}, sorted(nx.connected_components(G), key=len, reverse=True)
cols = 4
for i, comp in enumerate(comps):
    sub = G.subgraph(comp)
    sp = nx.kamada_kawai_layout(sub) if len(comp) > 2 else {u: (j - 0.5, 0) for j, u in enumerate(comp)}
    ox, oy = (i % cols) * 3.0, -(i // cols) * 2.6
    for u, (x, y) in sp.items(): p[u] = (ox + 1.25 * x, oy + 1.0 * y)
nx.draw_networkx_nodes(G, p, node_color="#eef2f8", node_size=1000, ax=ax)
nx.draw_networkx_labels(G, p, font_size=7.5, ax=ax)
for rname, col in colors.items():
    es = [(u, v) for u, v, dd in G.edges(data=True) if dd["rel"] == rname]
    nx.draw_networkx_edges(G, p, edgelist=es, edge_color=col, width=2.5, ax=ax, label=rname, node_size=1000)
ax.legend(fontsize=8, loc="lower right"); ax.set_title("Lexical relations among Ahom words in the corpus"); ax.axis("off")
plt.tight_layout(); plt.savefig(FIG / "f_relations.png", dpi=130); plt.show()

# %% [markdown]
# **Discussion.** Because the Ahom script does not mark tone, many short words are written the same way: of the 20 words,
# 18 have two or more senses in this small corpus. The senses are separated by *context* — the neighbouring words and POS — which
# is exactly what a word-sense-disambiguation system would learn. Several cases are grammaticalization rather than chance
# homonymy (`khau` 'enter' → 'into', `tang` 'all/with', `dai` 'get' → 'can'), a typical Tai pattern. Ahom also builds meaning
# with **binomials** (`khrang ling` 'property', `kin klin` 'eat-drink', `hit-mün hit-khün` 'make merry'): pairs of
# co-hyponyms or near-synonyms used together, which gives the lexicon a strongly paired structure.

# %% [markdown]
# ## (g) Word2Vec: CBOW vs Skip-gram

# %%
from gensim.models import Word2Vec
w2v_sents = [[ahom_lemma(w, t) for w, t in s] for s in tagged]
lemma_freq = collections.Counter(w for s in w2v_sents for w in s)
params = dict(vector_size=50, window=3, min_count=2, epochs=400, workers=1, negative=5, sample=0)
cbow = Word2Vec(w2v_sents, sg=0, seed=1, **params)
skip = Word2Vec(w2v_sents, sg=1, seed=1, **params)
print("vocabulary (min_count=2):", len(cbow.wv))

lemma_tags = collections.defaultdict(collections.Counter)
for s in tagged:
    for w, t in s: lemma_tags[ahom_lemma(w, t)][t] += 1
# 10 most frequent content lemmas (majority tag NOUN, VERB or PRON)
targets = [w for w, _ in lemma_freq.most_common()
           if lemma_tags[w].most_common(1)[0][0] in {"NOUN", "VERB", "PRON"} and w in cbow.wv][:10]
print("target words:", targets)
rows = []
for w in targets:
    nc = [x for x, _ in cbow.wv.most_similar(w, topn=5)]
    ns = [x for x, _ in skip.wv.most_similar(w, topn=5)]
    rows.append([w, lemma_freq[w], ", ".join(nc), ", ".join(ns), len(set(nc) & set(ns))])
nn = pd.DataFrame(rows, columns=["word", "freq", "CBOW nearest 5", "Skip-gram nearest 5", "overlap"])
nn

# %%
# Stability: how much do the neighbours change with the random seed?
def stability(sg):
    runs = [Word2Vec(w2v_sents, sg=sg, seed=s, **params) for s in range(5)]
    out = []
    for w in targets:
        sets = [set(x for x, _ in m.wv.most_similar(w, topn=5)) for m in runs]
        out.append(np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]))
    return np.mean(out)
stab = {"CBOW": stability(0), "Skip-gram": stability(1)}
print("Mean Jaccard overlap of top-5 neighbours across 5 seeds:", {k: round(v, 2) for k, v in stab.items()})

# Intrinsic check against the lexical relations from part (f)
pairs_eval = [(a, b) for a, _, b, _ in RELATIONS if a in cbow.wv and b in cbow.wv]
rand_pairs = [tuple(random.Random(i).sample(list(cbow.wv.index_to_key), 2)) for i in range(200)]
for name, m in [("CBOW", cbow), ("Skip-gram", skip)]:
    rs = np.mean([m.wv.similarity(a, b) for a, b in pairs_eval]); rr = np.mean([m.wv.similarity(a, b) for a, b in rand_pairs])
    print(f"{name:9s}: mean cosine of related pairs {rs:.3f} vs random pairs {rr:.3f}  ({len(pairs_eval)} pairs)")

# %%
from sklearn.decomposition import PCA
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
show = [w for w, _ in lemma_freq.most_common(45) if w in cbow.wv]
for ax, (name, m) in zip(axes, [("CBOW", cbow), ("Skip-gram", skip)]):
    xy = PCA(2, random_state=0).fit_transform(np.array([m.wv[w] for w in show]))
    ax.scatter(xy[:, 0], xy[:, 1], s=12, color=["#C44E52" if w in targets else "#4C72B0" for w in show])
    for (x, y), w in zip(xy, show): ax.annotate(w, (x, y), fontsize=7.5, xytext=(2, 2), textcoords="offset points")
    ax.set_title(f"{name} embeddings (PCA, 45 most frequent lemmas; red = 10 target words)")
plt.tight_layout(); plt.savefig(FIG / "g_word2vec_pca.png", dpi=130); plt.show()

# %% [markdown]
# **Discussion.** CBOW predicts a word from the average of its context; Skip-gram predicts each context word from the target.
# On ~1,100 tokens both mainly learn *which text and which position* a word comes from. Skip-gram gives the more interpretable
# neighbours: for `müng` 'country' it returns `din` 'earth', `lüp-din` 'island-land', `taü` 'below' — a synonym and words
# from the same creation passages — and for `pha` 'sky/God' it returns creation vocabulary (`lüp-müng`, `lüp-din`). CBOW
# averages contexts, so frequent function words (`ba-an`, `poi`, `bau`) appear in many of its neighbour lists. The two models
# rarely agree (0–2 shared neighbours out of 5). On the related pairs from part (f), both give higher cosine similarity than
# for random pairs; Skip-gram's absolute similarities are higher for all pairs, so its *gap* (0.45 vs 0.27) is smaller than
# CBOW's (0.26 vs 0.02). Neighbour lists also change with the random seed (Jaccard ≈ 0.7 across 5 seeds), so on 141 sentences
# a single list should be read as a tendency, not a fact. Training on the syllable level, or on a much larger corpus from the
# Ahom Manuscripts Project, would make the embeddings far more reliable.

# %% [markdown]
# ## Summary
# | Part | Main result |
# |---|---|
# | (a) | 141 sentences; word vs syllable tokenization changes vocabulary size and hapax rate a lot |
# | (b) | English stemmers do not apply; an Ahom particle stemmer over-stems; a POS-aware lemmatizer is safer |
# | (c) | Interpolated 1+2+3-gram has the lowest perplexity (179 words / 92 syllables); add-1 makes higher orders worse |
# | (d) | HMM + Viterbi ≈ 81 % vs 75 % baseline (5-fold); errors concentrate on unseen words (23 % of tokens) |
# | (e) | A small CFG parses all 10 chosen sentences (3 ambiguous) but only 12–13 % of the whole corpus |
# | (f) | Most short words are homographs; senses separated by context; binomials are a key lexical relation |
# | (g) | Skip-gram gives more meaningful neighbours than CBOW; both are unstable on so little data |
