"""Build the Ahom corpus (corpus/ahom_corpus.tsv) from hand-transcribed sentences.

Every sentence was transcribed by hand from a scanned publication that is
mirrored in the Tai-Ahom repository (https://github.com/hkgogoi/Tai-Ahom,
folder documents/). The romanization follows the source, normalised as
described in corpus/README.md (u-umlaut written as "ü", parenthetical variant
spellings resolved, everything lower-case, syllables of a compound joined by "-").

Run:  python scripts/build_corpus.py
"""
import csv, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ahom_script import to_ahom  # noqa: E402

SOURCES = {
    "G1902": dict(
        cite="Grierson, G. A. (1902). Notes on Ahom. Zeitschrift der Deutschen "
             "Morgenländischen Gesellschaft 56: 1-59.",
        file="documents/notes-on-ahom-grierson-1902.pdf",
    ),
    "G1904": dict(
        cite="Grierson, G. A. (1904). An Ahom cosmogony, with a translation and a "
             "vocabulary of the Ahom language. Journal of the Royal Asiatic Society "
             "1904: 181-232.",
        file="documents/ahom-cosmogony-grierson-1904.pdf",
    ),
    "T1989": dict(
        cite="Terwiel, B. J. (1989). Neo-Ahom and the parable of the prodigal son. "
             "Bijdragen tot de Taal-, Land- en Volkenkunde 145(1): 125-145.",
        file="documents/neo-ahom-prodigal-son-terwiel-1989.pdf",
    ),
}
REPO = "https://github.com/hkgogoi/Tai-Ahom/blob/main/"

# (source, location, text-section, register, romanized, english)
# register: "neo"   = sentences composed in 1899 by G.C. Barua (Terwiel 1989 calls this Neo-Ahom)
#           "manuscript" = lines from authentic Ahom manuscripts
S = []
def add(src, loc, section, register, rom, eng):
    S.append((src, loc, section, register, rom.strip(), eng.strip()))

# ---------------------------------------------------------------- Grierson 1902, sentence list 220-241 (pp. 27-28)
sec = "Short sentences 220-241"
for n, rom, eng in [
    (220, "maü chü ka-shang o", "What is your name?"),
    (221, "ja ma ki thau a", "How old is this horse?"),
    (222, "ti-nai luk-tam kashmir ki-shai i", "How far is it from here to Kashmir?"),
    (223, "po maü rün ki-cham luk-man ü-koi", "How many sons are there in your father's house?"),
    (224, "mü-nai kau phrai shai-ni jau-koi", "I have walked a long way today."),
    (225, "luk-man kau au-chau aü mi nang-shaü man", "The son of my uncle is married to his sister."),
    (226, "ja an phük ma nang khau rün", "The saddle of the white horse is in the house."),
    (227, "iu an bai-shi nü lang man", "Put the saddle upon his back."),
    (228, "kau po man luk tang khan koi", "I have beaten his son with a cudgel."),
    (229, "man pa-ü khau-ling nü doi", "He is grazing cattle on the top of the hill."),
    (230, "man nang-ü nü ma-lüng ka-taü a-nan tun", "He is sitting on a horse under that tree."),
    (231, "man nang-man khün shung a luk man nang-nüng", "His brother is taller than his sister."),
    (232, "a-nan khan tra shing tak poi phi-khrung-klang ü", "The price of that is two rupees and a half."),
    (233, "po kau ju khau a-nan rün noi", "My father lives in that small house."),
    (234, "haü man ia tra", "Give this rupee to him."),
    (235, "aü khau tra luk-tam man", "Take those rupees from him."),
    (236, "man po-shi cham khat-bai-shi tang shai", "Beat him and bind him with ropes."),
    (237, "tet nam shi luk nam-khrum", "Draw water from the well."),
    (238, "pai ün kau-mai", "Walk before me."),
    (239, "lik-kha phraü ma lang maü", "Whose boy comes behind you?"),
    (240, "luk phraü maü khan-shü a-nan aü", "From whom did you buy that?"),
    (241, "luk kat-kem ling ban cham", "From a shopkeeper of the village."),
]:
    add("G1902", f"p. 27-28, no. {n}", sec, "neo", rom, eng)

# ---------------------------------------------------------------- Grierson 1902, Specimen I (Parable of the Prodigal Son, Luke 15:11-32), pp. 28-33
sec = "Specimen I: Parable of the Prodigal Son"
for ln, rom, eng in [
    ("1", "kun phü-lüng luk-man shang-kun dai-man-jau", "A certain man had two sons."),
    ("1-3", "poi luk ngi lat kham po-man po ai dai khrang ling jan-shi haü-aü-dai pan maü klang shang pi nang",
     "And the younger son said to his father: father, divide the goods between the two brothers and give me my share."),
    ("3-4", "poi po-man pan-kan tang-lai khrang ling klang shang pi nang jau",
     "And the father divided all the goods between the two brothers."),
    ("4-6", "poi ka-lang bau ban nai nam-ni luk ngi tang khrang ling aü-dai pai-ka pün müng jau khau-ü-koi",
     "Not many days later the younger son took all the goods and went into a far country."),
    ("6-7", "man-ko luk lau aü-kin cham kun-mi bang doi-kan pa-kan tang khrang ling rai-dai jau",
     "There he drank liquor, kept company with harlots and lost all his goods."),
    ("8-9", "phraü-nai man-ko tang khrang ling tak-lu tak-pang kin-jau-o",
     "When he had spent all his goods,"),
    ("9", "tet cham haü müng-ban tak-ip-tak-ak-jau", "a famine arose in that country."),
    ("10", "man-ko phu phan jau", "He fell into want."),
    ("10-11", "poi lun-lang man-ko pai-ka cham chüm-doi kun phü-lüng haü müng-mai",
     "Then he went and joined a man of that country."),
    ("11-12", "haü kun phü phan-kham haü man mu lik phraü na-kip khau haü-oi-kin-klin",
     "That man sent him into his fields to feed pigs."),
    ("12-14", "man chang ün-chaü-plang shang-ba man-ko thüm-tang kip-khau pan-ki mu haü-kin-klin",
     "He would gladly have filled his belly with the husks that the pigs ate."),
    ("14", "phraü bau jang-haü-dai", "And no one gave him anything."),
    ("14-16", "poi phraü-nai man-ko dip-di-jau man ba kau po-man rün kha-lik kha-nüng phraü kun-phring dai khau kin klin cham hup-bai cham",
     "When he came to himself he said: how many servants in my father's house have food to eat and to spare."),
    ("17", "poi kau-ko tai-shi dit klang tang", "And I am dying of hunger."),
    ("17-18", "ti ka-nai kau-ko khün cham ti po kau pai-ka-na", "Now I will arise and go to my father."),
    ("18-19", "kau lat-kham lau man cham po ai kau-ko phit pha nü ro cham maü an-na cham",
     "I will say to him: father, I have sinned against heaven and before you."),
    ("19-20", "poi kau-ko bau-mi jak ba luk-man maü", "I am no longer worthy to be called your son."),
    ("20-21", "maü-ko kau aü-rap-dai-nang cham maü kha-lik bai cham doi",
     "Take me on as one of your servants."),
    ("21-22", "poi man-ko khün cham pai-ka-ma ti po-man jau", "And he arose and came to his father."),
    ("22-23", "tü-ba phraü-nai man-ko ü tang ni jau man po-man man han-jau cham",
     "But while he was still far down the road, his father saw him."),
    ("23-24", "rak-kan chüm khan pai mü kat kho chum-kan-jau",
     "He felt compassion, ran quickly, embraced his neck and kissed him."),
    ("24-25", "poi luk-man-ko man ba po ai kau-ko phit pha nü ro cham maü an-na",
     "And the son said to him: father, I have sinned against heaven and before you."),
    ("25-26", "poi-an kau-ko jak bau-mi ba maü luk-man", "And I am no longer worthy to be called your son."),
    ("26-27", "poi po-man khau-kham-kula phan-kham haü aü ma pha kin-ba-di nung-tang pha khring bai man cham",
     "But the father ordered the servants: bring the best robe and put it on his body."),
    ("27-28", "poi nung-tang niu chi-rap-chap-khap-bai poi nung-tang khüp tin khau",
     "Put a ring on his finger and shoes on his feet."),
    ("28-29", "poi ma rau kin klin cham hit-mün hit-khün", "And come, let us eat and drink and make merry."),
    ("29-30", "chut-chang-nai it luk-man tai-shi-jau ba-an poi dip-di-koi",
     "For this son of mine was dead and is alive again."),
    ("30-31", "man cham rai-dai chang-nai dai cham", "He was lost and now is found."),
    ("31-32", "ba-an khau tang-lai hit-mün hit-khün-jau-o", "And they all began to make merry."),
    ("33", "ti-nai phi-ai luk-man na-din shaü ü-koi", "Now the elder son was in the field."),
    ("34-35", "ba-an man-ko pak ma ma-thüng phang rün man-ko hung ngin hit-mün hit-khün ka cham",
     "As he came back and drew near the house, he heard the sound of merry-making and dancing."),
    ("35-37", "poi-an man-ko rik phü-lüng kha-lik-bau tham-kham-ro ka-shang khau-mün bak kham-o",
     "And he called one of the servants and asked what the merry-making meant."),
    ("38", "ba-an man-ko ba-man-jau maü nang-man ma-ü-koi", "And he said to him: your brother has come."),
    ("38-39", "maü po-man haü phak-lüng khau jau chü-chang-nai man-ko man dai khün-di-koi",
     "Your father has given them a feast, because he has got him back safe and well."),
    ("39-40", "ba-an man-ko thün chaü dit man-ko rün bau ma-khau",
     "But he was very angry and would not go into the house."),
    ("40-42", "chü-chang-nai po-man-ko rün ak ma luk-pi-ai rang rik-ma khau rün ju",
     "So his father came out of the house and called the eldest son: come inside."),
    ("42", "ba-an man-ko lat-kham lau po-man phan jak", "And he answered his father in great sorrow."),
    ("43", "ka-shang pi mü mün nai kau-ko maü hit-boi-o", "For how many years have I served you."),
    ("43-44", "phan maü kau-ko kham-ma-lau bau lu-koi", "I never disobeyed your order."),
    ("44-46", "to-lak maü-ko kau ma-lau-kin bau haü an pe-nga-lüng pü-nang-nai kau-ko pin hit-mün hit-khün doi cham kau kun-rik-tai",
     "Yet you never gave me a young goat so that I could make merry with my friends."),
    ("47-49", "tü-ba khan-ma-cham it luk maü ma-thüng-cham pan-ku luk-ko rai-dai maü tang-lai kham khrang ling kin klin doi bang-shaü maü-ko man haü-dai phak-lüng jau-o",
     "But as soon as this son of yours came, who wasted all your gold and goods with harlots, you gave him a feast."),
    ("49-51", "ba-an man-ko man ba-jau luk ai maü-ko kau doi kü-mü-kü-ban ja-koi",
     "And he said to him: son, you are with me every day."),
    ("51", "poi-an kau tang-lai khrang ling khau maü-ko dai cham koi", "And all my goods are yours too."),
    ("52-53", "man han-dai di jau pü-nang-nai rau-ko hit-mün hit-khün ü chaü koi",
     "It was right that we should make merry and be glad."),
    ("53-54", "chü-chang-nai it nang maü tai-jau poi dip-di-koi ba-an rai-dai-jau poi-an nai dai-jau",
     "For this brother of yours was dead and is alive again; he was lost and is now found."),
]:
    add("G1902", f"Specimen I, line {ln} (pp. 28-33)", sec, "neo", rom, eng)

# ---------------------------------------------------------------- Grierson 1902, Specimen II (court statement), pp. 33-35
sec = "Specimen II: Statement in a criminal court"
for ln, rom, eng in [
    ("1", "ia sho-kham nam ü-koi", "This complaint is false."),
    ("1-2", "kau bau pai-ka lak phraü khrang ling-mai man rün", "I did not go to steal anything at his house."),
    ("2", "sho-kham khau lau ü", "These are the facts."),
    ("3-4", "kau rai-dai kau hu-me pan-ku kau khan-jau luk-tam dhoniram ün pi-lüng jau",
     "I lost my cow, which I had bought from Dhaniram a year ago."),
    ("4-6", "hu cham shi-ko kau-mai khün bai cham shaü-heng-jau-o phrai man kau chau rün kü-mü kü-ban",
     "The cow, though carefully watched by me, used to go to her former owner's house every day."),
    ("6-7", "kau cham dai-jau pai aü-ma hu-me kü-mü nam", "I had to go and fetch the cow many times."),
    ("7-9", "ba-ban dhoniram kau-ko pai-ka ti man rün han cham shang-ba kau hu-me tet chang pai-ka-jau",
     "On the day Dhaniram speaks of, I went to his house to see whether my cow had gone there."),
    ("9", "a-nan bai-lang ban-tuk pin-jau", "That was after sunset."),
    ("9-11", "kau phrai-ka khau shun man na-kan-mü han-di shang kau hu-me tet cham phrai-jau-shi",
     "I went into his compound as usual to see whether my cow was straying there."),
    ("11-13", "chiu pin-koi mü-nai man shaü nang-nüng chü maloti nang-lüng ship-pet pi ma khau shun ka-jau tang nam-tang-lüng khau mü",
     "Just then his sister Malati, a girl of eighteen, came into the compound with a water-pot in her hand."),
    ("13", "tam-nai cham kham tuk-ka", "By then evening had fallen."),
    ("13-14", "maloti han-jau kau pai-nai-shi man kan-pa shi-ko kau ma han man jau",
     "Malati saw me going towards her, though I had not seen her."),
    ("14-15", "man shaü kü-kan-ta cham rang-hai-ka shang-ba man ba-ka kau ü phi-lüng koi",
     "The girl was frightened and screamed as if I were a ghost."),
    ("15-16", "khau dhoniram tang kun ak ma cham kau khat-jau", "Dhaniram and all the people came out and seized me."),
    ("16-17", "khau ba-ka kau tet chang ma-jau han nang shaü", "They said I had come there to see the girl."),
    ("17", "a-nan lat-kham dhoniram lau-ka pulish", "That is the story Dhaniram told the police."),
    ("17-18", "tü-ba man nang shaü ai lap chang man ba khau kachari kau pai-ka lak mak-mo-mang man",
     "But to hide his sister's shame he says in court that I went to steal his mangoes."),
    ("18", "cham maloti kau han-jau ün tun nü", "And that Malati first saw me up the tree."),
]:
    add("G1902", f"Specimen II, line {ln} (pp. 33-35)", sec, "neo", rom, eng)

# ---------------------------------------------------------------- Grierson 1902, Specimen III (cosmogony of 1837), pp. 35-37
sec = "Specimen III: An Ahom cosmogony (1837 extract)"
for ln, rom, eng in [
    (1, "pin-nang shü-mü ran-ko taü pha pai mi din", "Thus it was in the beginning time; below the sky there was no earth."),
    (2, "pai mi lüp-din müng shü taü", "There was no island-land or country below."),
    (3, "lai-chan kup-kup mai tüm müng te-jau", "Trees filled the country in many layers."),
    (4, "tang-ka khrung pha phraü pai mi nang hit chau", "All was frost; over the sky no lord sat."),
    (5, "khak-khai thün jin-kun", "Everywhere the jungle was still and quiet."),
    (6, "kang-to ai mui dai-oi-ia te-jau", "The forests fed on gathered vapour and frost."),
    (7, "kham-to jaü kau lak pin pha", "By his word alone, like a spider's thread, he became God."),
    (8, "na ring ba-chu-müng ti pün te-jau", "In the world was a country a thousand fathoms thick."),
    (9, "tün-lün ju mi poi ji ban", "After that he rested for a time and again for days."),
    (10, "pha-ko tak-ba ro mi khrai", "God knew and considered, and said: let Brahma be."),
    (11, "bau ro phri-dau phan man haü pin-dai", "I know not what deity gave him the order."),
    (12, "khen klang rau nang phrüng", "He remained in the middle of the air like a honeycomb."),
    (13, "pi nan tang-ka müng ram", "Therefore the whole country was confused."),
    (14, "phraü pai nang hit chang", "No umbrella-bearing king was seated."),
    (15, "kham-to jaü kau lak pin pha", "By his word alone, like a spider's thread, he became God."),
    (16, "kan phra phük rang müng", "A mass of white rock upholds the land."),
    (17, "lai lüp ti pin te-jau", "There are many islands in the world."),
    (18, "kham-to man poi jin pin pha", "Again by his word alone God became a pattern."),
    (19, "ring lup man kham koi ling pin man khrai", "One golden Brahma became a thousand gilded Brahmas."),
    (20, "pha pin phe nai din", "He became God and now pervades the earth."),
    (21, "klüm-klüm ak sheng ngau", "Bright rays of light come out from him."),
    (22, "khen klang rau nang phrüng", "He remained in the middle of the air like a honeycomb."),
]:
    add("G1902", f"Specimen III, line {ln} (pp. 35-37)", sec, "manuscript", rom, eng)

# ---------------------------------------------------------------- Grierson 1904, The Great Creation, verses 1-30 (pp. 188-199)
sec = "The Great Creation, verses 1-30"
for v, rom, eng in [
    (1, "pin nang jim-müw ran-ko taü pha pai mi di", "Thus it was in the beginning time; the foundation below and the heaven did not exist."),
    (2, "pai mi lüp-din müng shüw taü", "No island or level country existed below."),
    (3, "phrau baw sheu rang müng tüw ju", "No animal remained to hold up the country."),
    (4, "kang-to nam-la-la rap ju-koi", "Only the ocean surrounded everything."),
    (5, "ba-an khrung nüw pai mi pha", "And the highest part of heaven did not exist above."),
    (6, "phrau baw kap-küp pha ngam müng cham koi", "No one took possession of the lovely heaven and the country."),
    (7, "tang-ka khak-khan bai shi plan te-jau", "All was still and verily full of void."),
    (8, "müw ran tang ban tang khün nang mi ru", "Time was confused; day and night were not known."),
    (9, "phrau baw rung tang lüng shang pha", "Nothing gave light except the one illuminating Pha."),
    (10, "lak ju lak koi shang", "He remained, giving extraordinary light."),
    (11, "müng ran tang ban tang khün nang mi ru", "The country was confused; day and night were not known."),
    (12, "lum plan tang phun tang lum nang mi dai", "All was void; neither rain nor air could be found."),
    (13, "lum phun dai cham pha khau khau ju chau ing te-jau", "Air, rain and heaven all dwelt in the body of Chau."),
    (14, "khan to pha-ko ju shau rau", "Only the solitary Pha remained in the air."),
    (15, "ju tam klang rau lak-koi kho-koi-jau", "He remained in the middle of the air and shone and glittered."),
    (16, "man-ko nang mi pak khan sheng", "He spoke no word with a mouth."),
    (17, "baw ru kling chu müw nang ran-koi-jau", "He had no head, took no name, had no hand, and was confused."),
    (18, "tün-lun pha-ko jau poi tün", "After that Pha took shape."),
    (19, "mün-ta nang mi han ngam müng", "He opened his eyes and did not see the beautiful country."),
    (20, "tang-ka taü pha nang mi shak mi sheng te-jau", "All lands and heaven were not in their places."),
    (21, "khrung pha lüp-müng bai shi-dai", "The highest heaven, the islands and all places were destroyed."),
    (22, "baw mi phri baw mi phri-mi shang shak kun koi-jau", "There were no demigods, no female demigods, no spirits and no crowds of men."),
    (23, "shang ba kaw-ko lak ju kho baw di", "Shang said: it is not proper that I remain shining alone."),
    (24, "phrau baw kau ju pha shak phu cham koi", "There is no one, no male, to remain with me in heaven."),
    (25, "shang poi kaw-ko lak ju choi chaw pha", "If I, the supernatural power, remain like a thief,"),
    (26, "phrau baw lau hung rang ing te-jau", "then no one will speak the fame of my body."),
    (27, "khan to pha-tüw-chüng-ko shup kum khau-chau-du", "Alone, Pha-tuw-chung thought within himself, drooping his mouth."),
    (28, "plang shen kham ju tüng koi-jau", "He considered this most important subject within himself."),
    (29, "pha-ko tak ba ko lüp-müng shen khrung dai-jau", "Pha said: I will create the islands, the country and the highest heaven."),
    (30, "chang-tak pha-ko nau-chau khun-thiw-kham aw-ak", "Then Pha took Khun-thiw-kham out of his breast."),
]:
    add("G1904", f"verse {v} (pp. 188-199)", sec, "manuscript", rom, eng)

# ---------------------------------------------------------------- Terwiel 1989: authentic manuscript lines with his readings
sec = "Authentic manuscript lines quoted by Terwiel"
for loc, rom, eng in [
    ("p. 126, line 1 (1837 extract, Terwiel's reading)", "pin nang yim müw ran ko teu pha pai mi din",
     "Thus at the beginning of time, under the sky there was no earth."),
    ("p. 126, line 2 (1837 extract, Terwiel's reading)", "pai mi lüp din müng süa teu",
     "There was no land or country spread out below."),
    ("p. 135, note 13 (folk story)", "süa tak nam pün khan-khan", "When the tiger dipped water, it was spilt quickly."),
    ("p. 135, note 15 (coronation manuscript)", "nungtang tin sip niw röp chöp töng tamma",
     "Wear golden, brilliant rings on all ten toes."),
]:
    add("T1989", loc, sec, "manuscript", rom, eng)


def main():
    out = ROOT / "corpus"
    rows = []
    for i, (src, loc, section, reg, rom, eng) in enumerate(S, 1):
        rows.append(dict(
            id=f"AH{i:03d}", source=src, location=loc, section=section, register=reg,
            romanized=rom, english=eng, ahom_script=to_ahom(rom),
            citation=SOURCES[src]["cite"] + f" {loc}.",
            access=REPO + SOURCES[src]["file"],
        ))
    with open(out / "ahom_corpus.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader(); w.writerows(rows)
    json.dump(rows, open(out / "ahom_corpus.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"wrote {len(rows)} sentences")


if __name__ == "__main__":
    main()
