"""Build Sinhala-HAT v3.0 from v1.0 (the data as generated). Uploads nothing.

Step 1, v1.0 -> v2.0: remove every punctuation and symbol character from social media
text, both classes, and collapse all whitespace to single spaces.
Step 2, v2.0 -> v3.0: the rules below.

Rules (column `text`, then `word_count` for changed rows), the same for human and AI
unless stated:
  social_media  remove zero-width joiners
  news          remove author and photo credits
  wikipedia     remove leftover MediaWiki markup, HUMAN texts only
  news, wiki    no space before . , ; : ! ? and a space after them before Sinhala;
                cut an unfinished ending back to the last full sentence
                (left alone if that would remove more than half the text)
  all domains   line breaks, non-breaking spaces and runs of spaces/tabs -> one space
Latin words, digits and text length are deliberately left as written.

Outputs: data/cleaned/data/<domain>/<split>.parquet, data/cleaned/changes.csv,
data/cleaned/SOURCE_REVISION.txt
"""
import difflib
import re
import unicodedata
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "said-sinhala-ai-dataset/said-hat"
OUT = Path(__file__).resolve().parent.parent / "data" / "cleaned"

# ---------- news credits ----------
LEADING = re.compile(r"^\s*[\(\[]([^\)\]\n]{0,120})[\)\]][ \t\xa0]*")
NOT_A_CREDIT = ("දෙවන යාවත්කාලීන", "සංස්කාරක සටහන")  # "second update", "editor's note"
PHOTO_TAIL = re.compile(r"[ \t\xa0]*[\(\[]\s*(?:ඡායාරූප|Photos? by)[^\)\]\n]*[\)\]]\s*$")

PHOTO_LINE = re.compile(r"^[\(\[]?\s*(?:ඡායාරූප|Photos? by)")
# a credit stuck after the final sentence: ". [name /] photo - name" to the end of the text
INLINE_CREDIT = re.compile(r"([.?!”])[ \t\xa0]*(?:[^.\n]{0,40}/\s*)?(?:සටහන\s+(?:සහ\s+)?)?ඡායාරූප[ය]?\s*[-–:][^.\n]{0,80}$")
# captions or several credits chained after the last sentence (checked by eye)
CHAINED_CREDIT_IDS = {"news_human_82866", "news_human_124124", "news_gemini-2.5-pro_mode_b_356111"}
SENTENCE_END = (".", "?", "!", "”", '"', "…", ":")

# Last lines of 8 words or fewer that are NOT signatures (read by eye). Other short
# last lines that do not end in "." are treated as signatures.
NOT_SIGNATURE_IDS = {
    "news_human_273927", "news_human_296263", "news_human_379944", "news_human_473391",
    "news_human_475987", "news_human_476555", "news_human_476903", "news_human_482429",
    "news_human_483143", "news_human_483796", "news_human_485606",
    "news_deepseek-v3_mode_b_200827", "news_deepseek-v3_mode_b_475987",
    # lists of signatories or a statement's sign-off, not article bylines
    "news_human_485937", "news_human_478321", "news_human_413628", "news_gemini-2.5-pro_mode_b_413628",
}
SIGNATURE_WITH_STOP_IDS = {"news_deepseek-v3_mode_b_295341"}


def clean_news(text_id, text):
    while (m := LEADING.match(text)) and not m.group(1).strip().startswith(NOT_A_CREDIT):
        text = text[m.end():].lstrip()
    lines = text.rstrip().split("\n")
    signature_taken = False
    while len(lines) > 1:
        last = lines[-1].strip()
        if not last:
            lines.pop()
            continue
        if len(last.split()) > 8 or text_id in NOT_SIGNATURE_IDS:
            break
        photo = bool(PHOTO_LINE.match(last))
        if not photo:
            # at most one signature, so lists and verse above it survive
            if signature_taken or (last.endswith(SENTENCE_END) and text_id not in SIGNATURE_WITH_STOP_IDS):
                break
            signature_taken = True
        lines.pop()
    text = "\n".join(lines)
    while PHOTO_TAIL.search(text):
        text = PHOTO_TAIL.sub("", text)
    if text_id in CHAINED_CREDIT_IDS:
        text = re.sub(r"(?s)([.?!])[ \t\xa0]*ඡායාරූප[ය]?\s*[-–:].*$", r"\1", text)
    return INLINE_CREDIT.sub(r"\1", text)


# ---------- wikipedia markup ----------
CELL_ATTR = re.compile(r'\b(?:style|colspan|rowspan|align|valign|class|bgcolor|width|scope)\s*=\s*(?:"[^"\n]*"|[^\s|!]+)\s*\|?')
IMG = r"(?:jpe?g|png|svg|gif)"


def strip_tables(text):
    """Drop table syntax, keep the words in the cells."""
    out, depth = [], 0
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith(("{|", "|}", "|-")):
            depth = depth + 1 if s.startswith("{|") else max(0, depth - 1) if s.startswith("|}") else depth
            rest = CELL_ATTR.sub(" ", s[2:])
            rest = re.sub(r"\{\||\|\}|\|-|\|\||!!|\|", " ", rest).strip(" -")
            if rest:
                out.append(rest)
            continue
        in_cell = s.startswith("|") and s.count("|") != 2 or s.startswith("||")
        if in_cell or (depth and s.startswith(("|", "!"))):
            s = CELL_ATTR.sub(" ", s.lstrip("|!+ "))
            s = re.sub(r"^[a-z_0-9]+\s*=\s*", "", s)  # infobox "key ="
            line = re.sub(r"\|\||!!|\|", " ", s)
        out.append(line)
    return "\n".join(out)


def clean_wiki(text):
    text = re.sub(r"\[+([^\[\]|\n]*)\|([^\[\]\n]*)\]\]", r"\2", text)  # [[target|label]]
    text = re.sub(r"(?i)(?:ගොනුව|File|Image|රූපය)\s*:[^\n|\]]*?\." + IMG + r"(?:\." + IMG + r")?\u200e?", " ", text)
    text = re.sub(r"(?i)(?:\b(?:center|right|left)\|)?\bframeless\|\d+(?:x\d+)?px", " ", text)
    text = re.sub(r"(?i)\bthumb(?:nail)?\b\|?", " ", text)
    # lines made only of image sizes, e.g. "100px 100pX100px"
    text = re.sub(r"(?im)^[ \t\xa0|]*(?:\d{2,4}(?:px)?(?:x\d{2,4})?px[ \t\xa0|]*)+$", "", text)
    text = strip_tables(text)
    # a line that is only an image file name
    text = re.sub(r"(?im)^[^\n./:]{0,60}\." + IMG + r"[ \t]*$", "", text)
    text = re.sub(r"\{\{\s*(?:Infobox[^\n|}]*|Lang-xx)?|\}\}", " ", text)
    text = re.sub(r"\[\[|\]\]", "", text)
    text = re.sub(r"(?im)^[ \t]*(?:category|ප්\u200d?රවර්ගය)\s*:.*$", "", text)
    text = re.sub(r"__[A-Z]+__", "", text)
    text = re.sub(r"(?i)</?(?:center|div|li|ref|blockquote|span)\b[^>\n]*>", " ", text)
    # heading marks, but not "==>" in code
    text = re.sub(r"(?m)^([ \t]*)={2,}(?!>)[ \t]*", r"\1", text)
    text = re.sub(r"(?m)[ \t]*={2,}[ \t]*$", "", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"(?<![A-Za-z0-9_])\[\d{1,3}\]", "", text)  # footnote marks, not years or a[0]
    return text


# ---------- punctuation and endings ----------
SENTENCE_STOP = re.compile(r"""[.?!]+["'”’)\]]*(?=\s|$)""")


def fix_punct(text):
    text = re.sub(r"(?<=\S)[ \t\xa0]+([.,;:!?]+)(?=\s|$|[\u0d80-\u0dff])", r"\1", text)
    return re.sub(r"(?<=[^\s.,;:!?])([.,;:!?]+)(?=[\u0d80-\u0dff])", r"\1 ", text)


def trim_ending(text):
    stops = list(SENTENCE_STOP.finditer(text.rstrip()))
    if not stops:
        return text
    kept = text[:stops[-1].end()]
    return kept if 2 * len(kept.split()) >= len(text.split()) else text


def clean_spaces(text):
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s*[\r\n]\s*", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def remove_punctuation(text):
    """v1.0 -> v2.0, social media only: drop punctuation (P*) and symbols (S*)."""
    kept = "".join(c for c in text if unicodedata.category(c)[0] not in "PS")
    return " ".join(kept.split())


def clean(row):
    text, rules = row.text, []
    steps = []
    if row.domain == "social_media":
        steps.append(("punctuation", remove_punctuation))
        steps.append(("zwj", lambda t: t.replace("\u200d", "")))
    if row.domain == "news":
        steps.append(("credit", lambda t: clean_news(row.text_id, t)))
    if row.domain == "wikipedia" and str(row.generator) == "human":
        if row.text_id == "wikipedia_human_5073":  # bold marks were the only gap between two words
            steps.append(("markup", lambda t: t.replace("\'\'\'ආගම", " ආගම")))
        steps.append(("markup", clean_wiki))
    if row.domain != "social_media":
        steps.append(("punct", fix_punct))
        steps.append(("ending", trim_ending))
    steps.append(("spaces", clean_spaces))
    for name, fn in steps:
        new = fn(text)
        if new != text:
            rules.append(name)
            text = new
    return text, "+".join(rules)


def removed_bits(before, after):
    """Non-whitespace words that the cleaning took out or altered, for review."""
    a, b = before.split(), after.split()
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return " ‖ ".join(f"{' '.join(a[i:j])} → {' '.join(b[k:m])}" for op, i, j, k, m in ops if op != "equal")


def main():
    revision = "v1.0"
    log = []
    for domain in ("news", "wikipedia", "social_media"):
        for split in ("train", "validation", "test"):
            rel = f"data/{domain}/{split}.parquet"
            df = pd.read_parquet(hf_hub_download(REPO, rel, repo_type="dataset", revision=revision))
            old_text = df.text.copy()
            results = [clean(r) for r in df.itertuples()]
            df["text"] = [t for t, _ in results]
            changed = df.text != old_text
            counts = df.loc[changed, "text"].str.split().map(len)
            df.loc[changed, "word_count"] = counts.astype(df.word_count.dtype)
            for i in df.index[changed]:
                log.append(dict(text_id=df.text_id[i], domain=domain, split=split,
                                generator=df.generator[i], rules=results[i][1],
                                removed=removed_bits(old_text[i], df.text[i]),
                                before=old_text[i], after=df.text[i]))
            (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(OUT / rel, index=False)
    pd.DataFrame(log).to_csv(OUT / "changes.csv", index=False)
    (OUT / "SOURCE_REVISION.txt").write_text(f"{REPO} @ {revision}\n")
    print("source revision", revision, "| rows changed", len(log))


if __name__ == "__main__":
    main()
