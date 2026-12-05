"""Merge and clean all slang datasets into a RAG index file + glossary.

Usage: python3 -I build_rag_data.py <uploads_dir> <out_dir>
"""
import sys, re, glob, unicodedata, json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

U, OUT = sys.argv[1], sys.argv[2]
log = {}

files = sorted(glob.glob(f"{U}/*final_dataset.csv") + glob.glob(f"{U}/*created_dataset.csv")
               + glob.glob(f"{U}/*slang_dataset_v*.csv"))
df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
log["raw_rows"] = len(df)
log["raw_by_source"] = df.source.value_counts().to_dict()

# 1. Unicode normalisation (keep emoji in slang side: they are realistic input)
REPL = {"’": "'", "‘": "'", "“": '"', "”": '"', "‑": "-",
        "–": "-", " ": " ", " ": " "}
def norm(s):
    for a, b in REPL.items():
        s = s.replace(a, b)
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()
for c in ["slang_sentence", "standard_english"]:
    df[c] = df[c].map(norm)
# strip emoji from the standard side only
emoji = re.compile(r"[\U0001F000-\U0001FAFF☀-➿️]")
df["standard_english"] = df.standard_english.str.replace(emoji, "", regex=True).str.replace(r"\s+([.,!?])", r"\1", regex=True).str.strip()

# 2. Drop rows containing non-Latin script (e.g. Hangul garbage)
bad = df.slang_sentence.str.contains(r"[ㄱ-힝Ѐ-ӿ一-鿿]") | \
      df.standard_english.str.contains(r"[ㄱ-힝Ѐ-ӿ一-鿿]")
log["dropped_non_latin"] = df[bad][["slang_sentence", "source"]].to_dict("records")
df = df[~bad]

# 3. Manual fixes found during review
FIX = {
    "Don't forget the fanum tax when you grab fries off my plate.":
        "Do not forget that I get to take some of your food in return when you grab fries off my plate.",
    "He's been mewing on camera every time someone walks past his desk.":
        "He has been pressing his tongue to the roof of his mouth on camera to accentuate his jawline whenever someone walks past his desk.",
    "I'm lowkey obsessed with these noise-canceling headphones.":
        "I am kind of obsessed with these noise-canceling headphones.",
    "I'm lagging so bad I'm teleporting back to spawn every five seconds.":
        "My connection is lagging so badly that my character keeps jumping back to the starting area every five seconds.",
    "hmu when u land so i know u made it safe":
        "Contact me when you land so I know you arrived safely.",
    "Fam, we still have three chapters to read before tomorrow's discussion.":
        "Friends, we still have three chapters to read before tomorrow's discussion.",
    "That accessory is a little boujee for a casual grocery run, don't you think?":
        "That accessory is a bit fancy and luxurious for a casual grocery trip, don't you think?",
}
n_fix = 0
for k, v in FIX.items():
    m = df.slang_sentence == k
    n_fix += m.sum()
    df.loc[m, "standard_english"] = v
log["manual_fixes"] = int(n_fix)

# 4. Remove leftover "Bro" at the start of the standard sentence
before = df.standard_english.str.match(r"^Bro\b").sum()
df["standard_english"] = (df.standard_english
    .str.replace(r"^Bro's\b", "His", regex=True)
    .str.replace(r"^Bro,\s*(\w)", lambda m: m.group(1).upper(), regex=True)
    .str.replace(r"^Bro (\w+ing)\b", r"His \1", regex=True)
    .str.replace(r"^Bro\b", "He", regex=True))
log["bro_fixed"] = int(before)

# 5. Split dictionary-style rows (term -> definition) into a glossary
words = df.slang_sentence.str.split().str.len()
is_def = (words <= 4) & ~df.slang_sentence.str.contains(r"[.!?]$")
gloss = df[is_def].rename(columns={"slang_sentence": "term", "standard_english": "meaning"})
df = df[~is_def]
log["moved_to_glossary"] = len(gloss)

# 6. Near-duplicate removal inside the low-quality 1k source (TF-IDF on target side)
k = df[df.source == "genz-slang-pairs-1k"]
X = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(k.standard_english)
S = cosine_similarity(X)
keep, dropped = [], set()
for i in range(len(k)):
    if i in dropped:
        continue
    keep.append(i)
    for j in range(i + 1, len(k)):
        if S[i, j] >= 0.6:
            dropped.add(j)
log["1k_near_dups_removed"] = len(dropped)
df = pd.concat([df[df.source != "genz-slang-pairs-1k"], k.iloc[keep]])

# 7. Exact dedupe after normalisation
key = df.slang_sentence.str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True)
log["dedup_removed"] = int(key.duplicated().sum())
df = df[~key.duplicated()]

# 8. Category column
CAT = {"synthetic-everyday-v2": "everyday", "synthetic-gaming-v3": "gaming",
       "synthetic-social-v4": "social_media", "synthetic-work-campus-v5": "campus_work",
       "synthetic-shorthand-v6": "texting_shorthand", "synthetic-new-expressions-v7": "new_expressions"}
df["category"] = df.source.map(CAT).fillna("general")
df = df.reset_index(drop=True)
df.insert(0, "id", [f"s{i:05d}" for i in range(len(df))])
gloss = gloss.reset_index(drop=True)
gloss.insert(0, "id", [f"g{i:04d}" for i in range(len(gloss))])

df[["id", "slang_sentence", "standard_english", "category", "source"]].to_csv(f"{OUT}/rag_index.csv", index=False)
gloss[["id", "term", "meaning", "source"]].to_csv(f"{OUT}/glossary.csv", index=False)

log["final_rows"] = len(df)
log["final_by_source"] = df.source.value_counts().to_dict()
log["final_by_category"] = df.category.value_counts().to_dict()
json.dump(log, open(f"{OUT}/cleaning_log.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in log.items() if k != "dropped_non_latin"}, indent=2))
print("non-latin dropped:", len(log["dropped_non_latin"]))
