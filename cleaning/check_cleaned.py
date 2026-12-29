"""Checks on data/cleaned: v1.0 -> v2.0 is reproduced, then v3.0 is compared with v2.0."""
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

import clean_said_hat as C

OUT = Path(__file__).resolve().parent.parent / "data" / "cleaned"
REPO, SOURCE = (OUT / "SOURCE_REVISION.txt").read_text().strip().split(" @ ")
REV = "v2.0"  # the published stage the cleaning rules are checked against
FILES = [f"data/{d}/{s}.parquet" for d in ("news", "wikipedia", "social_media") for s in ("train", "validation", "test")]

old = pd.concat([pd.read_parquet(hf_hub_download(REPO, f, repo_type="dataset", revision=REV)) for f in FILES], ignore_index=True)
new = pd.concat([pd.read_parquet(OUT / f) for f in FILES], ignore_index=True)
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(("PASS" if ok else "FAIL"), name, detail)


first = pd.concat([pd.read_parquet(hf_hub_download(REPO, f, repo_type="dataset", revision=SOURCE)) for f in FILES], ignore_index=True)
step1 = first.text.where(first.domain != "social_media", first.text.map(C.remove_punctuation))
check("removing social media punctuation from v1.0 gives v2.0 exactly",
      (first.text_id == old.text_id).all() and (step1 == old.text).all())
check("same rows, same order", len(old) == len(new) and (old.text_id == new.text_id).all(), f"{len(new)}")
check("same column types", (old.dtypes == new.dtypes).all())
same = [c for c in old.columns if c not in ("text", "word_count")]
check("all other columns unchanged", old[same].equals(new[same]))
check("word_count matches text", (new.text.str.split().map(len) == new.word_count.astype(int)).all())
check("no empty text", new.text.str.strip().ne("").all())
sm, news, wiki = (new.domain == d for d in ("social_media", "news", "wikipedia"))
human, changed = new.generator.astype(str) == "human", old.text != new.text
check("no ZWJ in social media", not new[sm].text.str.contains("\u200d").any())
nows = lambda s: s.str.replace(r"\s+", "", regex=True)
log = pd.read_csv(OUT / "changes.csv")
trimmed = new.text_id.isin(log.text_id[log.rules.str.contains("ending")])
check("social media differs only by ZWJ and spacing",
      (nows(old[sm].text.str.replace("\u200d", "")) == nows(new[sm].text)).all())
check("no line breaks, non-breaking or double spaces", not new.text.str.contains("[\n\r\xa0]|  ", regex=True).any())
check("ZWJ count untouched in untrimmed wiki AI",
      (old[wiki & ~human & ~trimmed].text.str.count("\u200d") == new[wiki & ~human & ~trimmed].text.str.count("\u200d")).all())
check("AI wikipedia: only spacing changed, or the end cut",
      all(a.startswith(b) for a, b in zip(nows(old[wiki & ~human].text), nows(new[wiki & ~human].text))))
check("news: only spacing changed, or start/end text removed",
      all(b in a for a, b in zip(nows(old[news].text), nows(new[news].text))))
stop = r"""[.?!]["'\u201d\u2019)\]]*$"""
check("trimmed rows end in a full sentence", new[trimmed].text.str.contains(stop, regex=True).all())
def before_trim(r):
    t = C.clean_news(r.text_id, r.text) if r.domain == "news" else r.text
    if r.domain == "wikipedia" and r.generator == "human":
        t = C.clean_wiki(t)
    return C.fix_punct(t)


check("trimming alone never removed more than half the words",
      all(2 * len(new.text[i].split()) >= len(before_trim(old.loc[i]).split()) for i in new.index[trimmed]))
untouched = ~changed
check("unchanged rows are identical", old[untouched].text.equals(new[untouched].text))
punct = lambda s: s.str.count(r"[^\s][ \xa0]+[.,]")

def sinhala(t, drop_lines=True):
    """Sinhala words a reader would see: ignores file and category lines and hidden link targets."""
    if not drop_lines:
        return Counter(re.findall("[\u0d80-\u0dff]{2,}", t.replace("\u200d", "")))
    t = re.sub(r"(?i)(ගොනුව|ප්\u200d?රවර්ගය|රූපය|category)\s*:[^\n]*", " ", t)
    t = re.sub(r"(?im)^[^\n./:]{0,60}\.(?:jpe?g|png|svg|gif)[ \t]*$", " ", t)  # bare file names
    t = re.sub(r"\[+[^\[\]|\n]*\|(?=[^\[\]\n]*\]\])", " ", t)
    return Counter(re.findall("[\u0d80-\u0dff]{2,}", t.replace("\u200d", "")))


rows = new.index[wiki & human & changed & ~trimmed]
source = old.text.copy()
i5073 = old.text_id == "wikipedia_human_5073"
source[i5073] = source[i5073].str.replace("'''ආගම", " ආගම")
marked = {i: C.clean_wiki(source[i]) for i in rows}
lost = [new.text_id[i] for i in rows if sinhala(source[i]) - sinhala(marked[i])]
check("human wikipedia: markup removal loses no Sinhala words outside file/category lines", not lost, str(lost[:8]))
altered = [new.text_id[i] for i in rows
           if sinhala(marked[i], drop_lines=False) != sinhala(new.text[i], drop_lines=False)]
check("human wikipedia: later steps keep every Sinhala word", not altered, str(altered[:8]))

ratio = new.word_count.astype(int) / old.word_count.astype(int)
floor = new.domain.map({"news": 40, "wikipedia": 100, "social_media": 15})
low = new[(new.word_count.astype(int) < floor) & (old.word_count.astype(int) >= floor)]
print("\nchanged rows:", new[changed].groupby(["domain", human[changed].map({True: "human", False: "AI"})]).size().to_dict())
print("rows newly under the length floor:", len(low), list(low.text_id)[:20])
print("rows that lost over 15% of words:", int((ratio < 0.85).sum()), list(new[ratio < 0.85].text_id)[:20])
print("space-before-punctuation rows, human before/after:",
      int((punct(old[human].text) > 0).sum()), int((punct(new[human].text) > 0).sum()))
left = {"leading bracket (news)": (news, r"^\s*[\(\[]"), "thumb": (wiki & human, r"(?i)\bthumb"),
        "table marks": (wiki & human, r"\{\||\|\}|(?m)^\s*\|-"), "[[ ]] {{ }}": (wiki & human, r"\[\[|\]\]|\{\{|\}\}"),
        "file names": (wiki & human, r"(?i)\.(?:jpe?g|svg|gif)\b"), "photo credit": (news, "ඡායාරූප -|ඡායාරූප –")}
for n, (mask, p) in left.items():
    p = "(?m)" + p.replace("(?m)", "") if "(?m)" in p else p
    hit = new[mask & new.text.str.contains(p, regex=True)]
    print(f"left over, {n}: {len(hit)} {list(hit.text_id)[:5]}")
print(f"\n{sum(results)}/{len(results)} checks passed")
