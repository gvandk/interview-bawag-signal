"""Filter all_ECB_speeches.csv to English speeches and clean boilerplate into clean.csv.

Run:    python preprocess.py
Needs:  all_ECB_speeches.csv (pipe-delimited ECB speeches export)
Writes: clean.csv (matches the output of data_exploration.ipynb)
"""
import argparse
import re
from collections import Counter

import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect

DEFAULT_INPUT = "all_ECB_speeches.csv"
DEFAULT_OUTPUT = "clean.csv"

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
PREAMBLE = re.compile(
    rf"^\s*(?:SPEECH|KEYNOTE SPEECH)\b.{{0,500}}?\b\d{{1,2}} (?:{MONTHS}) (?:19|20)\d\d",
    re.S,
)
HEADING = re.compile(
    r"(^\s*|[.!?]\s+)(?:CONCLUSIONS?|Conclusions?|INTRODUCTION|Introduction|Concluding [Rr]emarks)\s+(?=[A-Z])"
)
# A short unpunctuated line after a sentence, followed by a paragraph gap (2+ spaces)
SUBHEADING = re.compile(r"(?<=[.!?])\s+([A-Z][^.!?]{2,90}?[^.!?:;,\s])\s{2,}(?=[A-Z])")
THANKS = re.compile(r"Thank you(?: very much)?(?: for your (?:kind )?attention)?\s*[.!]")
# Start of an untitled reference list: "Eurostat (2026)," or "Lagarde, C. (2019),"
REF_ENTRY = re.compile(
    r"(?<=[.!?])\s+(?:[A-Z][\w’'\-]+,\s(?:[A-Z]\.[\s\-]?)+|(?:Eurostat|European Commission|ECB|European Central Bank|IMF|OECD|BIS)\s)"
    r"[^.()]{0,60}\((?:19|20)\d\d[a-z]?\),"
)
MARKERS = [
    r"\((?:19|20)\d\d[a-z]?\)",
    r"\bpp?\.\s?\d",
    r"\bVol\.",
    r"\bWorking Paper\b",
    r"\bJournal of\b",
    r"\bNo\.\s?\d",
]
SENTENCE_SPLIT = re.compile(
    r"(?<=[.!?])(?<!\b[A-Z]\.)(?<!\bpp\.)(?<!\bVol\.)(?<!\bNo\.)(?<!\bal\.)\s+"
)


def detect_lang(text: str) -> str:
    if not isinstance(text, str) or len(text.strip()) < 50:
        return "unknown"
    try:
        # Skip the first 200 chars to avoid titles/greetings in another language
        sample = text[200:1200] if len(text) > 400 else text
        return detect(sample)
    except LangDetectException:
        return "unknown"


def is_reference(sentence: str) -> bool:
    if re.match(r"\s*(?:\d{1,3}[.)]?\s+)?(?:See\b.*(?:19|20)\d\d|Ibid|Cf\.)", sentence):
        return True
    return sum(bool(re.search(m, sentence)) for m in MARKERS) >= 2


def looks_like_footnotes(tail: str) -> bool:
    if re.search(r"\b[A-Z][a-z]+: [A-Z]", tail[:600]):   # "Draghi: Just one thing" is Q&A
        return False
    return bool(re.match(r"\s*(?:\[?\d+\]|ANNEX|Annex|References|See\b)", tail))


def clean(text: str, counts: Counter) -> str:
    def drop(reason: str, piece: str) -> None:
        if piece.strip():
            counts[reason] += 1

    match = PREAMBLE.match(text)
    if match:
        drop("header", match.group())
        text = text[match.end():]

    for m in THANKS.finditer(text):
        if m.end() > 0.6 * len(text) and looks_like_footnotes(text[m.end():]):
            drop("after thank-you", text[m.end():])
            text = text[:m.end()]
            break

    starts = [m.start() for m in re.finditer(r"\b(?:References|Bibliography|REFERENCES)\b(?=\s+[A-Z])", text)]
    starts += [m.start() for m in REF_ENTRY.finditer(text)]
    starts = [s for s in starts if s > 0.7 * len(text)]
    if starts:
        drop("reference list", text[min(starts):])
        text = text[:min(starts)]

    for m in SUBHEADING.finditer(text):
        drop("subheading", m.group(1))
    text = SUBHEADING.sub(" ", text)
    text = HEADING.sub(r"\1", text)
    text = re.sub(r"\[\d+\]|https?://\S+|www\.\S+", "", text)

    kept = []
    for s in SENTENCE_SPLIT.split(text):
        if is_reference(s):
            drop("citation", s)
        else:
            kept.append(s)
    return re.sub(r"\s+", " ", " ".join(kept)).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter and clean ECB speeches CSV.")
    parser.add_argument("-i", "--input", default=DEFAULT_INPUT, help="Raw ECB speeches CSV")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help="Cleaned output CSV")
    args = parser.parse_args()

    df = pd.read_csv(
        args.input,
        sep="|",
        encoding="utf-8-sig",
        parse_dates=["date"],
    )
    print(f"Loaded {len(df):,} rows from {args.input}")

    df = df.dropna(subset=["contents"]).copy()
    print(f"After dropping empty contents: {len(df):,}")

    # Deterministic language detection matching data_exploration.ipynb
    DetectorFactory.seed = 0
    df["lang"] = df["contents"].apply(detect_lang)
    print("\nDetected languages:")
    print(df["lang"].value_counts().to_string())

    df = df[df["lang"] == "en"].copy()

    counts: Counter = Counter()
    before = df["contents"].str.len().sum()
    df["contents"] = [clean(str(t), counts) for t in df["contents"]]
    after = df["contents"].str.len().sum()

    df.to_csv(args.output, index=False, encoding="utf-8")
    print(f"\nWrote {len(df):,} speeches to {args.output} (removed {1 - after / before:.1%} of the text)")
    print("Removed pieces by reason:")
    for reason, n in counts.most_common():
        print(f"  {reason:<16} {n:,}")


if __name__ == "__main__":
    main()
