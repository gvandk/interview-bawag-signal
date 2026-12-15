"""Turn passages + embeddings into data.js for index.html.

Run:    python build.py
Needs:  chunks.csv and embeddings_bge-small.npy (here or in clean_run/)
Writes: data.js (used by the page) and topics.txt (to help you name topics)
Change topics: edit the TOPICS list below.
"""
import hashlib
import json
import warnings
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.manifold import MDS

warnings.filterwarnings("ignore", category=FutureWarning)
MIN_PASSAGES = 2      # a speech "contains" a topic if it has at least this many passages of it
MIN_SHARED = 5        # a link needs at least this many speeches with both topics
MAX_LINKS = 20        # links kept per year, so the network stays readable
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
HEADER = re.compile(rf"^\s*(?:Speech|Keynote|SPEECH)\b.{{0,500}}?\b\d{{1,2}} (?:{MONTHS}) (?:19|20)\d\d\s*")

OUT = Path("app")

def find(name):
    for p in (OUT / name, Path(name), Path("clean_run") / name):
        if p.exists():
            return p
    raise SystemExit(f"Cannot find {name}")

chunks = pd.read_csv(find("chunks.csv"))
emb = np.load(find("embeddings_bge-small.npy"))
assert len(chunks) == len(emb), "chunks.csv and the embeddings come from different runs"
chunks["year"] = pd.to_datetime(chunks["date"]).dt.year
chunks["text"] = chunks["text"].astype(str).str.replace(HEADER, "", regex=True)

# 0. Speeches often open by repeating the title, byline and greetings. Strip these and
#    re-embed only the passages that changed.
ROLE = r"(?:Vice-President|President|Member of the (?:Executive )?Board)(?: of the)? (?:ECB|European Central Bank)"
DATE = rf"\b\d{{1,2}} (?:{MONTHS}),? (?:19|20)\d\d"
KIND = r"(?:Speech|SPEECH|Remarks|remarks|Statement|statement|Hearing|Introductory|Keynote|Lecture|Contribution|Address|Intervention)"
OPENING_PATTERNS = [
    rf"^(?=.{{0,200}}?\b{KIND}\b).{{0,600}}?\b(?:by|By)\b.{{0,400}}?{DATE}",      # byline ending in a date
    rf"^.{{0,400}}?\b(?:by|By)\s+(?:[A-Z][\w.\-]+\s+){{1,3}}[A-Z][\w\-]+,\s*(?:the\s+)?{ROLE}(?:\s*,?\s*[^.!?]{{0,200}}?{DATE})?",  # byline with a role
    r"^.{0,500}?\bLadies and [Gg]entlemen\s*[,:!.]",
    r"^(?:\s*Dear [^,.!]{1,80}[,!])+",
    r"^(?:Introductory (?:remarks|statement)|Opening remarks|Reflections|Introduction)\s+(?=[A-Z])",
]
COURTESY = re.compile(r"(?i)\b(thank you|i would like to thank|pleasure|honou?r to|delighted|glad to|happy to be|"
                      r"welcome you|kind invitation|for inviting me)\b")


def strip_opening(text, title):
    words = str(title).split()
    if words:   # the title repeated at the very start
        text = re.sub(r"^\W*" + r"\s+".join(map(re.escape, words)) + r"\W*", "", text, flags=re.I)
    for pattern in OPENING_PATTERNS:
        text = re.sub(pattern, "", text).lstrip(" ,.:;-–")
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(s for i, s in enumerate(sentences) if i > 5 or not COURTESY.search(s))


chunks["opening"] = ~chunks["speech_id"].duplicated()
original = pd.read_csv(find("chunks.csv"))["text"].astype(str)
for i in chunks.index[chunks.opening]:
    chunks.at[i, "text"] = strip_opening(chunks.at[i, "text"], chunks.at[i, "title"])
changed = chunks.index[(chunks["text"] != original) & (chunks["text"].str.len() > 0)]
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
if len(changed):
    texts = chunks.loc[changed, "text"].tolist()
    key = hashlib.md5("".join(texts).encode()).hexdigest()[:8]
    cache = Path(f"openings_{key}.npy")
    if not cache.exists():
        print(f"Re-embedding {len(texts)} cleaned passages...")
        np.save(cache, model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True))
    emb[changed] = np.load(cache)

# 1. Topics: each passage goes to the description it is closest to in meaning
print("Matching passages to topics...")
TOPICS = [   # (group, name, description). Edit freely and run again.
    ("Monetary policy", "Inflation", "inflation, rising consumer prices and price stability"),
    ("Monetary policy", "Interest rates", "decisions to raise or lower the key ECB interest rates"),
    ("Monetary policy", "Asset purchases", "quantitative easing, asset purchase programmes and negative interest rates"),
    ("Monetary policy", "Communication", "central bank communication, forward guidance, independence and accountability"),
    ("Crises", "Financial crisis", "the 2008 global financial crisis, subprime losses and market turmoil"),
    ("Crises", "Sovereign debt crisis", "the sovereign debt crisis in Greece and other euro area countries"),
    ("Crises", "Pandemic", "the COVID-19 pandemic, lockdowns and the emergency response"),
    ("Crises", "Energy and war", "the energy price shock and Russia's war against Ukraine"),
    ("Banks and markets", "Banking supervision", "supervision of banks, capital requirements and non-performing loans"),
    ("Banks and markets", "Financial stability", "systemic risk and macroprudential policy"),
    ("Banks and markets", "Capital markets", "financial market integration and the capital markets union"),
    ("Banks and markets", "Payment systems", "payment and settlement infrastructure, retail payments, SEPA and TARGET2"),
    ("Economy", "Growth and jobs", "economic growth, productivity, structural reforms, unemployment and wages"),
    ("Economy", "Government budgets", "fiscal policy, budget deficits, public debt and the Stability and Growth Pact"),
    ("The euro and the world", "Euro launch and enlargement", "introducing the euro and new countries joining the euro area"),
    ("The euro and the world", "Global role of the euro", "the international role of the euro as a reserve and global currency"),
    ("The euro and the world", "Trade and global economy", "international trade, tariffs, globalisation and exchange rates"),
    ("New themes", "Climate change", "climate change, carbon emissions and the green transition"),
    ("New themes", "Digital euro", "a digital euro issued as central bank digital currency"),
    ("New themes", "Crypto", "crypto-assets, bitcoin and stablecoins"),
    ("New themes", "Artificial intelligence", "artificial intelligence and its effect on the economy"),
    ("New themes", "Cyber risk", "cyber attacks and cyber security in finance"),
    (None, "greetings", "thank you for inviting me, it is a pleasure to be here at this conference"),
]
MIN_SIMILARITY = 0.63   # meaning must be this close AND a key term must appear
KEYWORDS = {   # case is ignored, except inside (?-i:...)
    "Inflation": r"inflation\w*|price stability|consumer prices|HICP",
    "Interest rates": r"interest rates?|policy rates?|key ECB rates|rate (?:hike|cut|increase)s?",
    "Asset purchases": r"asset purchases?|purchase programmes?|quantitative easing|negative (?:interest )?rates?|TLTROs?|(?-i:PEPP|APP)",
    "Communication": r"communicat\w+|forward guidance|accountability|independence|transparency",
    "Financial crisis": r"financial crisis|global crisis|subprime|Lehman|market turmoil",
    "Sovereign debt crisis": r"sovereign debt|debt crisis|sovereign bonds?|Greece|Greek|programme countr\w+",
    "Pandemic": r"pandemic|COVID(?:-19)?|coronavirus|lockdowns?",
    "Energy and war": r"energy (?:prices?|shock|crisis|inflation|supply)|Ukraine|Russia\w*",
    "Banking supervision": r"supervis\w+|capital requirements?|Basel|non-performing|SSM",
    "Financial stability": r"financial stability|systemic risks?|macroprudential",
    "Capital markets": r"financial integration|capital markets? union|market integration",
    "Payment systems": r"payments?|SEPA|TARGET2|settlement",
    "Growth and jobs": r"economic growth|productivity|competitiveness|structural reforms?|unemployment|employment|labour markets?|wages?",
    "Government budgets": r"fiscal|public debt|budget\w*|Stability and Growth Pact|deficits?",
    "Trade and global economy": r"(?<!post-)trade(?![- ]offs?)|tariffs?|globalisation|exchange rates?",
    "Global role of the euro": r"international role of the euro|reserve currenc\w+|(?:international|global) (?:role|currenc\w+)",
    "Euro launch and enlargement": r"enlargement|accession|changeover|euro banknotes|adopt\w* the euro|launch of the euro",
    "Climate change": r"climate[- ](?:change|related|risks?|polic\w+)|global warming|carbon|emissions|green transition|net[- ]zero|Paris Agreement",
    "Digital euro": r"digital euro|central bank digital|(?-i:CBDCs?)",
    "Crypto": r"crypto[- ]?(?:assets?|currenc\w+)|crypto|bitcoins?|stablecoins?",
    "Artificial intelligence": r"artificial intelligence|machine learning|generative AI|(?-i:AI)",
    "Cyber risk": r"cyber\w*(?:[- ](?:attacks?|risks?|security|incidents?|threats?|resilience))?",
}

queries = model.encode(["Represent this sentence for searching relevant passages: " + d for _, _, d in TOPICS],
                       normalize_embeddings=True)
similarity = emb @ queries.T
patterns = {t: re.compile(rf"\b(?:{KEYWORDS[name]})\b", re.I)
            for t, (group, name, _) in enumerate(TOPICS) if group}
allowed = np.ones(similarity.shape, dtype=bool)
for t, pattern in patterns.items():
    allowed[:, t] = chunks["text"].str.contains(pattern).values
scores = np.where(allowed, similarity, -1)
best_topic = scores.argmax(axis=1)
chunks["fit"] = scores.max(axis=1)
hidden = np.array([g is None for g, _, _ in TOPICS])
chunks["topic"] = np.where((chunks["fit"] >= MIN_SIMILARITY) & ~hidden[best_topic], best_topic, -1)
N_TOPICS = len(TOPICS)
labels = [name for _, name, _ in TOPICS]
groups = list(dict.fromkeys(g for g, _, _ in TOPICS if g))
shown = [t for t in range(N_TOPICS) if not hidden[t] and (chunks.topic == t).sum() >= 20]
print(f"{(chunks.topic >= 0).mean():.0%} of passages matched a topic")

# 2. Check file: typical and borderline passages for every topic
centres = np.zeros((N_TOPICS, emb.shape[1]))
for t in shown:
    centres[t] = emb[(chunks.topic == t).values].mean(axis=0)
    centres[t] /= np.linalg.norm(centres[t])
with open(OUT / "topics.txt", "w", encoding="utf-8") as f:
    for t in shown:
        group = chunks[chunks.topic == t]
        f.write(f"\n=== {labels[t]}  ({len(group)} passages)\n")
        for kind, rows in (("typical", group.nlargest(3, "fit")), ("borderline", group.nsmallest(3, "fit"))):
            for r in rows.itertuples():
                f.write(f"  {kind} {r.fit:.2f}: {r.text[:250]}\n")

# 3. Map positions (similar topics close together) and colour families
xy = MDS(n_components=2, metric="precomputed", init="random", n_init=4, random_state=0).fit_transform(
    np.sqrt(np.clip(2 - 2 * centres[shown] @ centres[shown].T, 0, None)))
xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
for _ in range(200):   # push overlapping bubbles apart
    for a, b in combinations(range(len(shown)), 2):
        d = xy[a] - xy[b]
        dist = np.linalg.norm(d) + 1e-9
        if dist < 0.14:
            step = d / dist * (0.14 - dist) / 2
            xy[a] += step
            xy[b] -= step
xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))

# 4. Share of each year's passages per topic
years = sorted(int(y) for y in chunks.year.unique())
table = pd.crosstab(chunks.year, chunks.topic).reindex(index=years, columns=range(N_TOPICS), fill_value=0)
share = table.div(chunks.year.value_counts().reindex(years), axis=0)

passages = {}
def keep(i):
    r = chunks.loc[i]
    passages[int(i)] = [str(r.date)[:10], str(r.speakers), str(r.title), r.text]
    return int(i)

evidence = {f"{t}-{y}": [keep(i) for i in g[~g.opening].nlargest(3, "fit").index]
            for (t, y), g in chunks.groupby(["topic", "year"]) if t in shown}
speakers = {f"{t}-{y}": Counter(g["speakers"].dropna()).most_common(3)
            for (t, y), g in chunks.groupby(["topic", "year"]) if t in shown}

# 5. Connections: which topics appear together in the same speech (3-year window)
print("Connecting topics...")
per_speech = chunks.groupby(["speech_id", "topic"]).size()
contains = per_speech[per_speech >= MIN_PASSAGES].reset_index()
contains = contains[contains.topic.isin(shown)]
speech_topics = contains.groupby("speech_id")["topic"].apply(set)
speech_year = chunks.groupby("speech_id")["year"].first()
speech_date = pd.to_datetime(chunks.groupby("speech_id")["date"].first())
ranked = chunks.sort_values(["opening", "fit"], ascending=[True, False])
best = ranked.drop_duplicates(["speech_id", "topic"]).reset_index()
best = dict(zip(zip(best.speech_id, best.topic), best["index"]))

links = {}
for year in years:
    ids = [s for s in speech_year[(speech_year - year).abs() <= 1].index]
    n = len(ids)
    have, both = Counter(), {}
    for s in ids:
        topics = sorted(speech_topics.get(s, set()))
        have.update(topics)
        for pair in combinations(topics, 2):
            both.setdefault(pair, []).append(s)
    found = []
    for (a, b), s in both.items():
        if len(s) < MIN_SHARED:
            continue
        pa, pb, pab = have[a] / n, have[b] / n, len(s) / n
        spread = np.sqrt(pa * (1 - pa) * pb * (1 - pb))
        phi = (pab - pa * pb) / spread if spread else 0   # correlation between the two topics
        if phi > 0.05:
            found.append((phi, a, b, s))
    found.sort(reverse=True, key=lambda x: x[0])
    links[year] = []
    for phi, a, b, s in found[:MAX_LINKS]:
        ordered = sorted(s, key=lambda sid: speech_date[sid], reverse=True)
        examples = [[keep(best[(i, a)]), keep(best[(i, b)])] for i in ordered]
        links[year].append({"a": int(a), "b": int(b), "w": round(float(phi), 3), "n": len(s), "ex": examples})

# 6. Speakers: each one's topics compared with colleagues in the same years
print("Comparing speakers...")
solo = chunks[chunks.speakers.notna() & ~chunks.speakers.astype(str).str.contains(",")]
speech_count = solo.groupby("speakers")["speech_id"].nunique()
people, said = [], {}
for name in speech_count[speech_count >= 20].sort_values(ascending=False).index:
    mine = solo[solo.speakers == name]
    weights = mine.year.value_counts()
    others = solo[solo.speakers != name]
    values = {}
    for t in shown:
        theirs = (others.topic == t).groupby(others.year).mean().reindex(weights.index).fillna(0)
        usual = float((theirs * weights).sum() / weights.sum())
        values[t] = [round(float((mine.topic == t).mean()), 4), round(usual, 4)]
        top = mine[(mine.topic == t) & ~mine.opening].nlargest(3, "fit").index
        said[f"{name}|{t}"] = [keep(i) for i in top]
    people.append({"name": name, "speeches": int(speech_count[name]), "from": int(mine.year.min()),
                   "to": int(mine.year.max()), "topics": values})

# 7. Highlighting: key terms and the most relevant sentence in each shown passage
print("Finding the most relevant sentence in each shown passage...")
chunks["pos"] = chunks.groupby("speech_id").cumcount()
all_hits = {
    t: sorted({m.group(0) for text in chunks.loc[allowed[:, t], "text"] for m in patterns[t].finditer(text)})
    for t in shown
}
split = {i: re.split(r"(?<=[.!?])\s+", p[3]) for i, p in passages.items()}
sentences = [s for i in passages for s in split[i]]
print(f"Encoding {len(sentences):,} sentences from {len(passages):,} passages...")
cache = Path(f"sentences_{hashlib.md5(''.join(sentences).encode()).hexdigest()[:8]}.npy")
if not cache.exists():
    np.save(cache, model.encode(sentences, batch_size=32, normalize_embeddings=True, show_progress_bar=True))
vectors, start = np.load(cache), 0
for i, p in passages.items():
    t, n = int(chunks.at[i, "topic"]), len(split[i])
    closest = split[i][int((vectors[start:start + n] @ queries[t]).argmax())]
    start += n
    hits = sorted({m.group(0) for m in patterns[t].finditer(p[3])})
    sid = int(chunks.at[i, "speech_id"])
    p += [sid, t, closest, hits, int(chunks.at[i, "pos"])]

# 8. One small file per speech, loaded only when someone opens it
(OUT / "speeches").mkdir(parents=True, exist_ok=True)
needed = {p[4] for p in passages.values()}
for sid, group in chunks[chunks.speech_id.isin(needed)].groupby("speech_id"):
    (OUT / "speeches" / f"{sid}.js").write_text(
        f"window.SPEECHES[{sid}] = {json.dumps(group['text'].fillna('').tolist())};", encoding="utf-8")

data = {
    "years": years,
    "groups": groups, "people": people, "said": said,
    "topics": [{"id": t, "name": labels[t], "about": TOPICS[t][2], "x": round(float(xy[i, 0]), 4),
                "y": round(float(xy[i, 1]), 4), "family": groups.index(TOPICS[t][0]),
                "hits": all_hits[t], "share": [round(float(v), 5) for v in share[t]]} for i, t in enumerate(shown)],
    "passages": passages, "evidence": evidence, "speakers": speakers, "links": links,
}
(OUT / "data.js").write_text("window.DATA = " + json.dumps(data) + ";", encoding="utf-8")
print(f"Done: {len(shown)} topics, data.js is {(OUT / 'data.js').stat().st_size / 1e6:.1f} MB. Now open app/index.html")
