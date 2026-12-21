"""Gold POS tags for the corpus (written to corpus/ahom_pos.conllu-like TSV).

Tags were assigned by hand from the interlinear glosses in the sources, using a
lexicon of default tags plus context rules for the ambiguous (homographic)
words. Tagset: Universal Dependencies UPOS plus CLF for Tai classifiers.

NOUN PROPN PRON VERB ADJ ADV ADP NUM DET CCONJ SCONJ PART CLF
"""
import json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

L = {}
def tag(t, words):
    for w in words.split():
        L[w] = t

tag("NOUN", """an-na au-chau ban ban-tuk bang bang-shaü ba-chu-müng chau chaw chi-rap-chap-khap-bai chu
 din doi hu hu-me hung ing jaü kat-kem kha-lik kha-lik-bau kha-nüng khak-khai kham khau-kham-kula khau-ling
 khau-mün khrai khrang khring khrung khüp kip-khau klüm-klüm kun kun-mi kun-phring kun-rik-tai lak-ka lang
 lik-kha lum lup lüp lüp-din lüp-müng luk-man luk-pi-ai mai mak-mo-mang mü müng müng-ban müw na-din na-kip
 nam nam-khrum nam-la-la nam-tang-lüng nang-man nang-nüng nang-shaü nau-chau ngau niu niw pak pe-nga-lüng
 pha phak-lüng phan phan-kham phi-ai phri phri-dau phri-mi phrüng phun phu phük pi plan pün rau röp rün sheng
 shai shang shun sho-kham süa taü tin tra tun tüng tüw mui jin-kun ai kachari pulish shü-mü jim-müw tamma
 chöp töng lai-chan kup-kup kang-to na-kan-mü mün-ta""")
tag("PROPN", "kashmir dhoniram maloti khun-thiw-kham pha-tüw-chüng-ko")
tag("PRON", """kau kau-ko kaw-ko maü maü-ko man man-ko rau-ko phraü phrau pan-ku luk-ko luk-man-ko po-man-ko pha-ko
 kau-mai""")
tag("VERB", """aü aü-dai aü-kin aü-ma aü-rap-dai-nang ak aw-ak ba ba-jau ba-ka ba-man-jau bai bai-shi dai dai-jau
 dai-man-jau dai-oi-ia dip-di-jau dip-di-koi dit han han-dai han-di han-jau haü haü-aü-dai haü-dai haü-kin-klin
 haü-oi-kin-klin hit hit-boi-o hit-khün hit-khün-jau-o hit-mün hup-bai ja-koi jak jan-shi jang-haü-dai jau
 jau-koi jau-o ju ju-koi ka-jau khan-jau khan-shü khat-bai-shi khat-jau kho kho-koi-jau khün khün-di-koi kin
 kin-jau-o klin kling ko koi-jau lak lak-koi lap lat lat-kham lau-ka lik lu-koi ma ma-jau ma-khau ma-lüng
 ma-thüng ma-thüng-cham ma-ü-koi nung-tang nungtang pa-kan pa-ü pai pai-ka pai-ka-jau pai-ka-ma pai-ka-na
 pai-nai-shi pan pan-kan phit phrai phrai-jau-shi phrai-ka pin pin-dai pin-jau pin-koi po po-shi rai-dai
 rai-dai-jau rak-kan ran-koi-jau rang rang-hai-ka rap rik rik-ma ro ru rung shaü-heng-jau-o sheu shi-dai shup
 tai-jau tai-shi tai-shi-jau tak tak-ba tak-ip-tak-ak-jau tak-lu tak-pang te-jau tet tham-kham-ro thüm-tang
 tuk-ka tün chum-kan-jau chüm chüm-doi kü-kan-ta nang-ü khau-chau-du plang ngin jin ji ha kap-küp phe
 ran-ko kham-ma-lau ma-lau-kin""")
tag("ADJ", """di ngam noi phük shung shen ni ran ram ngi nai-di thün shai-ni khan-khan kin-ba-di dip
 ün-chaü-plang""")
tag("ADV", """chang-nai mü-nai ti-nai tam-nai ka-nai to-lak chang-tak tün-lun tün-lün lun-lang ka-lang khan
 kü-mü kü-ban kü-mü-kü-ban khün tet-cham shi-ko te""")
tag("ADP", "luk-tam nü nüw ti klang khau tang doi doi-kan kan-pa bai-lang tam ka-taü phang")
tag("NUM", "shang shing sip ship-pet ring koi ling lüng shang-kun pi-lüng phi-khrung-klang")
tag("CLF", "phü-lüng phi-lüng nang-lüng tu")
tag("DET", "ja ia iu it a-nan an-nan nan tang-ka tang-lai lai ka-shang ki ki-cham ki-shai tang ü")
tag("CCONJ", "cham poi poi-an ba-an")
tag("SCONJ", "shang-ba phraü-nai chü-chang-nai chut-chang-nai pü-nang-nai tü-ba khan-ma-cham pi")
tag("PART", "bau bau-mi baw mi o i a ai pai chang nang jau shi kham-o na pin-nang")

tag("NOUN", "ba-ban chü kan mu mün phra po-man shak shaü choi kum yim")
tag("VERB", "ü-koi bak kat khau-ü-koi khen thau tüm ka")
tag("ADJ", "khak-khan nam-ni phü shüw shü")
tag("ADV", "chiu nai ün shau kham-to")
tag("ADP", "müng-mai ling-mai teu")
tag("DET", "pan-ki")

ADP_NEXT = {"rün", "shun", "mü", "kachari", "nü"}


def tag_sentence(sid, toks):
    out = []
    for i, w in enumerate(toks):
        prev = toks[i - 1] if i else ""
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        t = L.get(w)
        # ---- context rules for homographs (from the interlinear glosses)
        if w == "khau":
            if nxt in ADP_NEXT or prev in {"tin"} or (nxt == "" and prev == "tin"):
                t = "ADP"
            elif prev in {"dai", "kin"} or nxt in {"kin"}:
                t = "NOUN"            # khau 'rice'
            elif nxt in {"tra", "lau"}:
                t = "DET"             # khau 'those/these'
            elif nxt == "rün" and prev in {"rik-ma"}:
                t = "VERB"
            elif nxt == "" and prev == "tin":
                t = "ADP"
            else:
                t = "PRON"            # khau 'they'
            if prev == "rik-ma":
                t = "VERB"            # 'enter'
        elif w == "pai":
            t = "VERB" if nxt not in {"mi", "nang"} else "PART"   # pai 'go' vs pai mi 'not be'
            if nxt == "nang" and sid in {"AH065", "AH063"}:
                t = "PART"
        elif w == "nang":
            if prev in {"pi", "shaü"} or nxt == "shaü" or prev == "it":
                t = "NOUN"            # younger sibling
            elif nxt == "mi" or prev in {"pai"}:
                t = "VERB"            # be / sit
            elif nxt in {"phrüng"}:
                t = "ADP"             # 'like'
            elif prev in {"ja", "an", "ma"}:
                t = "VERB"
            else:
                t = "VERB"
        elif w == "ma":
            t = "NOUN" if prev in {"ja", "phük"} or nxt in {"ki"} else "VERB"
            if prev == "kau" and nxt == "han":
                t = "PART"            # 'not' (court case l. 14)
        elif w == "mi":
            t = "PART" if prev in {"pai", "nang", "baw", "bau"} else ("NOUN" if prev == "aü" else "PART")
            if prev == "ju" or prev == "ro":
                t = "NOUN" if prev == "ju" else "VERB"
        elif w == "kau":
            t = "NOUN" if prev == "jaü" else "PRON"          # spider vs I
        elif w == "luk":
            t = "ADP" if nxt in {"phraü", "kat-kem", "nam-khrum", "man"} and prev not in {"po", "it"} else "NOUN"
            if prev == "po" or nxt == "ngi" or prev in {"it"}:
                t = "NOUN"
            if nxt == "lau":
                t = "NOUN"            # luk lau 'liquid spirit'
        elif w == "lau":
            t = "NOUN" if prev == "luk" else "VERB"
            if prev == "khau":
                t = "NOUN"
        elif w == "kham":
            t = "NOUN" if prev in {"lat", "man", "maü", "tang-lai"} or nxt in {"tuk-ka"} else "NOUN"
            if prev == "ju":
                t = "NOUN"
        elif w == "pha":
            t = "NOUN"
        elif w == "dai":
            t = "VERB"
        elif w == "pin":
            t = "VERB"
        elif w == "ling":
            t = "NOUN" if prev == "khrang" else "NUM"
        elif w == "tang":
            if nxt in {"ban", "khün", "phun", "lum", "khrang", "kun", "lüng"}:
                t = "DET"             # 'all'
            elif prev in {"klang"}:
                t = "NOUN"            # belly
            elif prev == "ü":
                t = "NOUN"            # road
            else:
                t = "ADP"             # with
        elif w == "an":
            t = "NOUN" if prev in {"ja", "iu"} else ("ADJ" if nxt == "pe-nga-lüng" else "NOUN")
        elif w == "ti":
            t = "NOUN" if nxt in {"pün", "pin"} else "ADP"
        elif w == "ban":
            t = "NOUN"
        elif w == "ü":
            t = "VERB"                # 'be / is'
            if nxt == "tang":
                t = "NOUN"            # road
            if nxt == "phi-lüng":
                t = "VERB"
        elif w == "ba":
            t = "VERB"
            if prev == "na" or nxt == "lak":
                t = "NOUN"
        elif w == "shang":
            t = "NUM" if nxt in {"pi", "pha"} and prev in {"klang", "lüng"} else "NOUN"
            if prev in {"klang"} or nxt == "pi":
                t = "NUM"
            if nxt in {"ba", "poi"}:
                t = "NOUN" if nxt == "ba" else "SCONJ"
            if prev == "lüng" or prev == "di" or nxt == "kau":
                t = "SCONJ" if nxt == "kau" else "NOUN"
        elif w == "pi":
            t = "NOUN" if prev in {"ship-pet", "ka-shang"} or nxt in {"mü"} else ("NOUN" if prev == "shang" else "SCONJ")
            if nxt == "nang":
                t = "NOUN"
        elif w == "khan":
            t = "NOUN" if prev in {"tang", "a-nan", "pak"} else "ADV"
            if nxt == "to":
                t = "ADV"
        elif w == "to":
            t = "ADV"
        elif w == "lak":
            t = "VERB"
        elif w == "phan":
            t = "NOUN"
        elif w == "chang":
            t = "VERB" if prev in {"hit"} else "PART"
        elif w == "jau":
            t = "PART"
            if prev in {"nang", "ü", "ni", "pha-ko"} and sid != "AH052":
                t = "VERB" if prev == "pha-ko" else "PART"
        elif w == "koi":
            t = "NUM" if nxt == "ling" else "PART"   # koi 'only' (verse 19) vs perfect marker
            if prev in {"lak"}:
                t = "VERB"
        elif w == "khün":
            t = "VERB" if nxt in {"cham"} else ("NOUN" if prev == "tang" else "ADV")
        elif w == "chaü":
            t = "NOUN"
        elif w == "ju":
            t = "VERB"
        elif w == "lüng":
            t = "NUM"
        elif w == "phraü":
            t = "PRON" if nxt not in {"khrang", "na-kip", "kun-phring"} else "DET"
        elif w == "lik":
            t = "VERB"
        elif w == "na":
            t = "ADJ"
        elif w == "doi":
            t = "NOUN" if prev == "nü" else "ADP"      # 'hill' vs 'with'
        elif w == "phu":
            t = "VERB" if nxt == "phan" else "NOUN"    # 'float (in poverty)' vs 'male'
        elif w == "ai":
            t = "PART" if prev in {"po", "luk"} else "NOUN"
        elif w == "süa":
            t = "NOUN" if nxt == "tak" else "VERB"
        elif w == "taü":
            t = "ADP" if nxt == "pha" else "NOUN"
        elif w == "po":
            t = "VERB" if (prev == "kau" and nxt == "man") else "NOUN"
        elif w in {"ak"}:
            t = "VERB"
        if t is None:
            raise KeyError(f"{sid}: no tag for {w!r}")
        out.append(t)
    return out


def main():
    rows = json.load(open(ROOT / "corpus/ahom_corpus.json", encoding="utf-8"))
    lines = []
    for r in rows:
        toks = r["romanized"].split()
        tags = tag_sentence(r["id"], toks)
        lines.append(f"# id = {r['id']}\n# text = {r['romanized']}\n# english = {r['english']}")
        for i, (w, t) in enumerate(zip(toks, tags), 1):
            lines.append(f"{i}\t{w}\t{t}")
        lines.append("")
    (ROOT / "corpus/ahom_pos.tsv").write_text("\n".join(lines), encoding="utf-8")
    print("tagged", len(rows), "sentences")


if __name__ == "__main__":
    main()
