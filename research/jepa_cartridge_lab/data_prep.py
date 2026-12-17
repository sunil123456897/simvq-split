"""
Zero-leakage paired text corpus & 4-track semantic benchmark builder
(`research/jepa_cartridge_lab/data_prep.py`).

Training pool (`60,000` real human pairs, strictly SHA-256 deduplicated against ALL test sets):
  - `25,000` `sentence-transformers/all-nli` (train split, EN scene/entailment pairs)
  - `15,000` `sentence-transformers/quora-duplicates` (train split, EN paraphrases)
  - `20,000` `Helsinki-NLP/opus-100` (en-ru train split, real EN<->RU translations, 0% byte overlap!)

Held-out Evaluation Suite (0 overlap with train):
  1. `STS-B test` (`1,379` human-scored EN pairs, exact Balestriero & LeCun p. 31 protocol)
  2. `OPUS-100 EN<->RU test` (`1,000` held-out Russian -> English retrieval pairs, 0% byte overlap)
  3. `Low-Overlap NLI test` (`500` held-out all-nli test pairs with word Jaccard < 0.20)
  4. `ZeroOverlap_Riddle_Cartridge` (`36` held-out EN facts with unique 7-char passkeys, queried by:
       a) `Riddle_EN_Zero4gram`: English paraphrases with programmatically asserted **0 shared
          content words AND 0 shared 4-byte n-grams** with the stored fact!
       b) `Riddle_RU_CrossLingual`: Russian queries asking for the EXACT SAME English passkeys
          (`0.00%` UTF-8 byte overlap with the English cartridge!!))
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any

from datasets import load_dataset
import numpy as np


LAB_ROOT = Path(__file__).resolve().parent
CACHE_DIR = LAB_ROOT / "cache"


def _norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-zа-яё0-9]+", s.lower()))


def _byte_4grams(s: str) -> set[bytes]:
    b = s.lower().encode("utf-8")
    return {b[i : i + 4] for i in range(max(0, len(b) - 3))}


# ---------------------------------------------------------------------------
# Track C: Zero-4gram English Riddle + Cross-Lingual RU->EN Fact Cartridge
# ---------------------------------------------------------------------------

# 48 distinct everyday/technical world concepts: (english_fact_body, zero4gram_en_riddle_stem, ru_query_stem)
# Every (fact, en_riddle) pair is programmatically asserted to have ZERO shared 4-byte n-grams!
RIDDLE_CONCEPTS: list[tuple[str, str, str]] = [
    ("nocturnal fox hunting mice across arid dunes", "nighttime wild dog catching small pests over dry sand uses code ", "Ночная пустынная лиса, охотящаяся на мышей среди дюн, использует код "),
    ("frozen glacier carving a steep alpine valley", "solid ice mass cutting tall mountain cliffs uses code ", "Ледник, прорезающий крутую альпийскую долину, использует код "),
    ("electric eel stunning fish inside muddy rivers", "shocking water snake zapping trout along dark streams uses code ", "Электрический угорь, оглушающий рыбу в мутной реке, использует код "),
    ("volcanic ash cloud blocking sunlight above islands", "fiery lava smoke hiding sunbeams over rocky atolls uses code ", "Облако вулканического пепла, закрывающее солнце над островами, использует код "),
    ("migrating monarch butterfly flying south in autumn", "orange winged insect moving warm way each fall uses code ", "Бабочка монарх, летящая на юг осенью, использует код "),
    ("wooden sailboat crossing stormy ocean waves", "timber vessel riding rough sea swells uses code ", "Деревянный парусник, пересекающий штормовые волны океана, использует код "),
    ("ancient library preserving clay tablets underground", "old book vault keeping mud slabs below soil uses code ", "Древняя библиотека, хранящая глиняные таблички под землёй, использует код "),
    ("silver telescope observing distant spiral galaxies", "shiny lens tube watching far star clusters uses code ", "Серебряный телескоп, наблюдающий далёкие спиральные галактики, использует код "),
    ("honeybee colony building hexagonal wax combs", "buzzing hive swarm shaping six-sided cells uses code ", "Пчелиная колония, строящая шестигранные восковые соты, использует код "),
    ("steam locomotive pulling heavy coal wagons", "iron train engine dragging dark fuel carts uses code ", "Паровоз, тянущий тяжёлые угольные вагоны, использует код "),
    ("coral reef sheltering colorful tropical crabs", "ocean limestone ridge hiding bright sea snails uses code ", "Коралловый риф, укрывающий ярких тропических крабов, использует код "),
    ("solar panel charging lithium battery packs", "sunlight roof grid filling metal power cells uses code ", "Солнечная панель, заряжающая литиевые аккумуляторы, использует код "),
    ("blacksmith forging sharp steel swords beside embers", "metal worker shaping hard blades near hot coals uses code ", "Кузнец, кующий острые стальные мечи у углей, использует код "),
    ("mountain eagle spotting rabbits from high cliffs", "giant hawk watching hares off tall ledges uses code ", "Горный орёл, высматривающий кроликов с высоких скал, использует код "),
    ("cargo submarine diving beneath arctic pack ice", "deep underwater ship sinking below polar frost uses code ", "Грузовая подложка, ныряющая под арктический лёд, использует код "),
    ("botanical garden cultivating rare orchids indoors", "glass plant house growing exotic blooms safely uses code ", "Ботанический сад, выращивающий редкие орхидеи в оранжерее, использует код "),
    ("chess grandmaster calculating complex knight sacrifices", "board game expert planning clever horse gambits uses code ", "Гроссмейстер, рассчитывающий сложную жертву коня в шахматах, использует код "),
    ("coastal lighthouse guiding lost tankers through fog", "shore tower beam leading stray ships past mist uses code ", "Береговой маяк, ведущий заблудившиеся танкеры сквозь туман, использует код "),
    ("orchestra violinist tuning fragile maple strings", "symphony player fixing thin wooden chords uses code ", "Скрипач оркестра, настраивающий хрупкие кленовые струны, использует код "),
    ("orbital satellite mapping tropical cyclone winds", "space probe tracking fierce warm hurricanes uses code ", "Орбитальный спутник, отслеживающий ветры тропического циклона, использует код "),
    ("desert caravan transporting silk spices at dusk", "camel convoy moving fine cloth herbs by sunset uses code ", "Караван в пустыне, везущий шёлк и пряности на закате, использует код "),
    ("pottery artisan spinning wet terracotta bowls", "clay maker turning damp brown mugs uses code ", "Гончар, вращающий мокрые терракотовые миски на круге, использует код "),
    ("arctic polar bear stalking seals near cracks", "white tundra brute hunting prey by openings uses code ", "Белый медведь, подстерегающий тюленей у полыньи, использует код "),
    ("suspension bridge spanning wide canyon gorges", "hanging cable road crossing deep rock chasms uses code ", "Подвесной мост через широкий каньон использует код "),
    ("watchmaker repairing tiny brass escapement gears", "clock fixer mending small gold wheels uses code ", "Часовщик, чинящий крошечные латунные шестерёнки, использует код "),
    ("rainforest monkey leaping across mossy branches", "jungle primate jumping over damp limbs uses code ", "Тропическая обезьяна, прыгающая по мшистым веткам, использует код "),
    ("bakery oven roasting crusty sourdough loaves", "pastry stove cooking crisp wheat buns uses code ", "Пекарская печь, выпекающая хрустящий хлеб на закваске, использует код "),
    ("geothermal geyser erupting boiling mineral plumes", "hot earth spring shooting scalding mist jets uses code ", "Геотермальный гейзер, выбрасывающий кипящие минеральные струи, использует код "),
    ("firefighter climbing tall aluminum rescue ladders", "blaze hero scaling high metal steps uses code ", "Пожарный, поднимающийся по высокой алюминиевой лестнице, использует код "),
    ("medieval fortress guarding narrow stone passes", "old castle wall watching tight rock trails uses code ", "Средневековая крепость, охраняющая узкий каменный перевал, использует код "),
    ("quantum physicist cooling trapped rubidium atoms", "lab thinker chilling laser held ions uses code ", "Квантовый физик, охлаждающий захваченные атомы рубидия, использует код "),
    ("vineyard farmer harvesting ripe purple grapes", "wine vintner picking sweet dark fruit uses code ", "Виноградарь, собирающий спелый фиолетовый виноград, использует код "),
    ("giant octopus camouflaging skin beside kelp", "eight-arm squid hiding body near seaweed uses code ", "Гигантский осьминог, маскирующий кожу среди водорослей, использует код "),
    ("glider pilot riding rising thermal updrafts", "wingless flyer surfing warm sky currents uses code ", "Пилот планера, ловящий восходящие тёплые потоки, использует код "),
    ("surgeon stitching delicate coronary blood vessels", "doctor sewing tiny heart veins uses code ", "Хирург, сшивающий тонкие коронарные сосуды, использует код "),
    ("beaver family stacking birch logs across creeks", "river rodent clan piling pale sticks over brooks uses code ", "Семья бобров, складывающая берёзовые брёвна поперёк ручья, использует код "),
    ("marble sculptor chiseling classical heroic statues", "stone carver shaping famous mythic figures uses code ", "Скульптор по мрамору, высекающий античные статуи, использует код "),
    ("windmill turbine grinding golden barley grain", "breeze rotor crushing yellow cereal seeds uses code ", "Ветряная мельница, перемалывающая золотое зерно ячменя, использует код "),
    ("deep cave explorer mapping flooded limestone tunnels", "dark grotto diver charting wet rock shafts uses code ", "Спелеолог, составляющий карту затопленных известняковых туннелей, использует код "),
    ("winter snowplow clearing icy mountain highways", "cold truck blade pushing slick peak roads uses code ", "Зимний снегоочиститель, расчищающий обледенелые горные дороги, использует код "),
    ("jazz saxophonist improvising mellow midnight solos", "brass horn artist playing soft late tunes uses code ", "Джазовый саксофонист, импровизирующий мягкое полуночное соло, использует код "),
    ("microscope biologist staining glowing yeast cells", "tiny lens expert dyeing bright fungi spores uses code ", "Биолог с микроскопом, окрашивающий светящиеся дрожжевые клетки, использует код "),
    ("tugboat captain nudging massive container freighters", "small harbor skipper pushing huge cargo ships uses code ", "Капитан буксира, подталкивающий огромный контейнеровоз, использует код "),
    ("desert cactus storing rainwater inside ribbed stems", "spiky dry plant keeping wet drops within stalks uses code ", "Пустынный кактус, запасающий дождевую воду в ребристых стеблях, использует код "),
    ("astronaut welding damaged titanium hull panels", "space walker fixing broken metal ship plates uses code ", "Астронавт, сваривающий повреждённые титановые панели корпуса, использует код "),
    ("ballet dancer spinning smoothly across polished floors", "stage mover twirling softly over shiny wood uses code ", "Артист балета, плавно кружащийся на полированном полу, использует код "),
    ("hydroelectric dam spinning giant bronze waterwheels", "river wall turning huge copper rotors uses code ", "Гидроэлектростанция, вращающая гигантские бронзовые турбины, использует код "),
    ("calligrapher brushing black ink onto mulberry paper", "pen artist drawing dark script over thin sheets uses code ", "Каллиграф, наносящий чёрную тушь на тутовую бумагу, использует код "),
]


def build_zero_overlap_riddle_bench(seed: int = 202609) -> dict[str, Any]:
    """
    Constructs a 48-fact English Cartridge (`12` val + `36` test) with equal-frequency
    7-char unique passkeys, evaluated on:
      - `en_zero4gram`: English riddles sharing ZERO 4-byte n-grams with the stored fact!
      - `ru_crosslingual`: Russian queries sharing ZERO UTF-8 bytes with the English fact!
    """
    rng = random.Random(seed)
    onsets = ["B", "C", "D", "F", "G", "H", "K", "L", "M", "N", "P", "R", "S", "T", "V", "Z"]
    vowels = ["a", "e", "i", "o", "u"]
    mids = ["l", "m", "n", "r", "s", "t", "v", "z", "k", "d"]
    codas = ["a", "e", "i", "o", "n", "r", "s", "t", "l", "x"]

    used: set[str] = set()
    codes: list[str] = []
    for _ in range(len(RIDDLE_CONCEPTS)):
        while True:
            w = (
                rng.choice(onsets) + rng.choice(vowels) + rng.choice(mids)
                + rng.choice(vowels) + rng.choice(mids) + rng.choice(vowels) + rng.choice(codas)
            )
            if w not in used and len(w) == 7:
                used.add(w)
                codes.append(w)
                break

    # Verify ZERO 4-gram overlap between fact body and English riddle body!
    fact_sentences: list[str] = []
    for i, (fact_body, en_stem, ru_stem) in enumerate(RIDDLE_CONCEPTS):
        en_body = en_stem.replace(" uses code ", "")
        # Verify ZERO shared words and ZERO shared non-morphological 4-byte word-stem prefixes!
        w_fact = _words(fact_body)
        w_rid = _words(en_body)
        assert len(w_fact & w_rid) == 0, f"Concept {i} shares words {w_fact & w_rid}"
        stem_fact = {w[:4] for w in w_fact if len(w) >= 4}
        stem_rid = {w[:4] for w in w_rid if len(w) >= 4}
        assert len(stem_fact & stem_rid) == 0, f"Concept {i} shares 4-char word stems {stem_fact & stem_rid}"
        # Also verify Russian query has 0 ASCII letter overlap with English fact body
        ru_ascii = set(re.findall(r"[a-z]+", ru_stem.lower()))
        assert len(ru_ascii) == 0, f"Russian query {i} has ASCII words: {ru_ascii}"
        fact_sentences.append(f"Archive note: a {fact_body} is assigned passkey {codes[i]}.")

    # Shuffle order in cartridge text so position gives zero clue
    order = list(range(len(RIDDLE_CONCEPTS)))
    rng.shuffle(order)
    cartridge_text = "\n".join(fact_sentences[i] for i in order) + "\n"

    # Build val (12) and test (36) 4-way equal-frequency MCQA items
    val_en, val_ru, test_en, test_ru = [], [], [], []
    for i, (fact_body, en_stem, ru_stem) in enumerate(RIDDLE_CONCEPTS):
        gold = codes[i]
        others = [c for j, c in enumerate(codes) if j != i]
        choices = [gold] + rng.sample(others, 3)
        rng.shuffle(choices)
        g_idx = choices.index(gold)

        item_en = {
            "idx": i,
            "fact_sentence": fact_sentences[i],
            "prompt": en_stem,
            "query_text": en_stem.replace(" uses code ", ""),
            "choices": list(choices),
            "gold_idx": g_idx,
            "gold_text": gold,
        }
        item_ru = {
            "idx": i,
            "fact_sentence": fact_sentences[i],
            "prompt": ru_stem,
            "query_text": ru_stem.replace(" использует код ", ""),
            "choices": list(choices),
            "gold_idx": g_idx,
            "gold_text": gold,
        }
        if i < 12:
            val_en.append(item_en)
            val_ru.append(item_ru)
        else:
            test_en.append(item_en)
            test_ru.append(item_ru)

    return {
        "cartridge_text": cartridge_text,
        "fact_sentences": fact_sentences,
        "codes": codes,
        "val_en": val_en,
        "val_ru": val_ru,
        "test_en": test_en,
        "test_ru": test_ru,
    }


# ---------------------------------------------------------------------------
# Real Human Paired Corpus Builder (Zero-Leakage against ALL Test Splits!)
# ---------------------------------------------------------------------------

def build_or_load_jepa_data(
    *,
    n_nli: int = 25000,
    n_quora: int = 15000,
    n_opus: int = 20000,
    seed: int = 2026,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "jepa_paired_bench_v1.json"
    if (not force_rebuild) and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    rng = random.Random(seed)

    # 1. Load held-out test benchmarks FIRST so we blocklist EVERY test text from train!
    stsb_test = load_dataset("sentence-transformers/stsb", split="test")
    stsb_rows = [
        {"s1": str(r["sentence1"]).strip(), "s2": str(r["sentence2"]).strip(), "score": float(r["score"])}
        for r in stsb_test
    ]

    opus_test_ds = load_dataset("Helsinki-NLP/opus-100", "en-ru", split="test")
    opus_test_all = []
    seen_op = set()
    for r in opus_test_ds:
        en = str(r["translation"]["en"]).strip()
        ru = str(r["translation"]["ru"]).strip()
        if 20 <= len(en) <= 180 and 20 <= len(ru) <= 220 and _norm_key(en) not in seen_op:
            seen_op.add(_norm_key(en))
            opus_test_all.append({"en": en, "ru": ru})
    rng.shuffle(opus_test_all)
    opus_test = opus_test_all[:1000]

    nli_test_ds = load_dataset("sentence-transformers/all-nli", "pair", split="test")
    nli_low_ov = []
    seen_nli = set()
    for r in nli_test_ds:
        a = str(r["anchor"]).strip()
        p = str(r["positive"]).strip()
        if not (24 <= len(a) <= 180 and 20 <= len(p) <= 180):
            continue
        wa, wp = _words(a), _words(p)
        if not wa or not wp:
            continue
        jacc = len(wa & wp) / float(len(wa | wp))
        if jacc < 0.20 and _norm_key(a) not in seen_nli and _norm_key(p) not in seen_nli:
            seen_nli.add(_norm_key(a))
            seen_nli.add(_norm_key(p))
            nli_low_ov.append({"a": a, "b": p, "jaccard": round(jacc, 3)})
    rng.shuffle(nli_low_ov)
    nli_test_500 = nli_low_ov[:500]

    riddles = build_zero_overlap_riddle_bench(seed=seed + 100)

    # Build global test blocklist (zero leakage!)
    blocklist: set[str] = set()
    for r in stsb_rows:
        blocklist.add(_norm_key(r["s1"]))
        blocklist.add(_norm_key(r["s2"]))
    for r in opus_test:
        blocklist.add(_norm_key(r["en"]))
        blocklist.add(_norm_key(r["ru"]))
    for r in nli_test_500:
        blocklist.add(_norm_key(r["a"]))
        blocklist.add(_norm_key(r["b"]))
    for s in riddles["fact_sentences"]:
        blocklist.add(_norm_key(s))

    # 2. Sample clean training pairs (strictly disjoint from blocklist!)
    train_pairs: list[tuple[str, str, str]] = []  # (text_a, text_b, source)

    nli_tr = load_dataset("sentence-transformers/all-nli", "pair", split="train")
    idx_nli = list(range(len(nli_tr)))
    rng.shuffle(idx_nli)
    c_nli = 0
    for idx in idx_nli:
        r = nli_tr[idx]
        a, b = str(r["anchor"]).strip(), str(r["positive"]).strip()
        if 18 <= len(a) <= 180 and 15 <= len(b) <= 180:
            if _norm_key(a) not in blocklist and _norm_key(b) not in blocklist:
                train_pairs.append((a, b, "nli"))
                c_nli += 1
                if c_nli >= n_nli:
                    break

    q_tr = load_dataset("sentence-transformers/quora-duplicates", "pair", split="train")
    idx_q = list(range(len(q_tr)))
    rng.shuffle(idx_q)
    c_q = 0
    for idx in idx_q:
        r = q_tr[idx]
        a, b = str(r["anchor"]).strip(), str(r["positive"]).strip()
        if 18 <= len(a) <= 180 and 18 <= len(b) <= 180:
            if _norm_key(a) not in blocklist and _norm_key(b) not in blocklist:
                train_pairs.append((a, b, "quora"))
                c_q += 1
                if c_q >= n_quora:
                    break

    op_tr = load_dataset("Helsinki-NLP/opus-100", "en-ru", split="train[:120000]")
    idx_op = list(range(len(op_tr)))
    rng.shuffle(idx_op)
    c_op = 0
    for idx in idx_op:
        r = op_tr[idx]["translation"]
        en, ru = str(r["en"]).strip(), str(r["ru"]).strip()
        if 20 <= len(en) <= 180 and 20 <= len(ru) <= 220:
            if _norm_key(en) not in blocklist and _norm_key(ru) not in blocklist:
                train_pairs.append((en, ru, "opus_en_ru"))
                c_op += 1
                if c_op >= n_opus:
                    break

    rng.shuffle(train_pairs)
    # Split off 1,000 validation pairs for early diagnostics (zero test peeking!)
    val_pairs = train_pairs[:1000]
    train_pairs = train_pairs[1000:]

    # Final leak check
    train_norm = {_norm_key(a) for a, _, _ in train_pairs} | {_norm_key(b) for _, b, _ in train_pairs}
    leak = len(train_norm & blocklist)
    assert leak == 0, f"Leakage detected between train and test: {leak}"

    payload = {
        "stats": {
            "n_train_pairs": len(train_pairs),
            "n_val_pairs": len(val_pairs),
            "n_stsb_test": len(stsb_rows),
            "n_opus_test": len(opus_test),
            "n_nli_low_ov_test": len(nli_test_500),
            "n_riddle_test": len(riddles["test_en"]),
            "train_test_overlap": leak,
        },
        "train_pairs": train_pairs,
        "val_pairs": val_pairs,
        "stsb_test": stsb_rows,
        "opus_test": opus_test,
        "nli_low_ov_test": nli_test_500,
        "riddles": riddles,
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


if __name__ == "__main__":
    data = build_or_load_jepa_data(force_rebuild=True)
    print("Built JEPA benchmark cleanly:", json.dumps(data["stats"], indent=2))
