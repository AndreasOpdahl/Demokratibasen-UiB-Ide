import re, json, os


HERE = os.path.dirname(os.path.abspath(__file__))       # cleaning/
PROJECT_ROOT = os.path.dirname(HERE)                    # prosjektrot/

INPUT_PATH  = os.path.join(PROJECT_ROOT, "baseline", "baseline_case_documents.jsonl")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "baseline", "baseline_case_documents_cleaned.jsonl")
OUT_REMOVED = os.path.join(PROJECT_ROOT, "baseline", "baseline_case_documents_cleaned_discarded.jsonl")

# ------------------------------------------------------------
#  REGLER
# ------------------------------------------------------------
HEAD_TOKENS = (
    # topp-meta
    "arkiv", "arkivsaksnr", "arkivsaksnummer", "arkivkode",
    "arkivsak", "arkivsak-dok", "journalpost", "journalnr",
    "saksnr", "sakstype", "saksid", "saksbehandler", "saksbehandlere",
    "saksgang", "møtesaksnr", "møtesak", "møtedato",
    "utvalg", "formannskapet", "kommunestyret",
    "vedlegg", "vedtakskompetanse", "publisert",
    "saksframlegg", "saksfremlegg", "saksprotokoll",
    "dokumentet er godkjent",
    # slutt-/kontakt-meta
    "org\\.nr", "organisasjonsnummer", "postadresse", "besøksadresse",
    "telefon", "telefaks", "e-post", "epost", "bankkonto", "kontonr",
    "lenke", "reference", "attachments?"
)
escaped = "|".join(re.escape(tok) for tok in HEAD_TOKENS)
HEAD_PAT = re.compile(rf"(?i)^\s*(?:{escaped})\b")

SIGN_PAT = re.compile(
    r"(?i)^\s*[–\-—]{0,3}\s*[\wÆØÅæøå.\- ]+\b"
    r"(kommunedirektør|rådmann|ordfører|direktør|kommunalsjef"
    r"|rådgiver|fagleder|enhetsleder|avdelingsleder|seksjonsleder"
    r"|prosjektleder|utvalgsleder)\b"
)

TRIGGER_PAT = re.compile(r"(?i)\b\d*\s*hva saken gjelder\b")

SPLIT_SENT  = re.compile(r"(?<=[.!?])\s+")
MULTISPACE  = re.compile(r"\s+")

# ------------------------------------------------------------
#  RENS & LOGG
# ------------------------------------------------------------
def clean_and_log(text: str):
    kept, removed = [], []

    for sent in SPLIT_SENT.split(text):
        s = sent.strip()
        if not s:
            continue

        # --- topp/bunn-meta ---
        if HEAD_PAT.match(s):
            removed.append(sent)
            continue

        # --- signatur (ev. redder innhold etter «Hva saken gjelder») ---
        if SIGN_PAT.match(s):
            m = TRIGGER_PAT.search(s)
            if m:                       # behold alt fra triggeren og utover
                kept.append(s[m.start():].strip())
                removed.append(s[:m.start()].strip())
            else:
                removed.append(sent)
            continue

        # --- ellers behold ---
        kept.append(sent)

    cleaned = " ".join(kept).strip()
    cleaned = MULTISPACE.sub(" ", cleaned)
    return cleaned, removed

# ------------------------------------------------------------
#  PRE-PROSESSERING
# ------------------------------------------------------------
def preprocess(inp, out_clean, out_removed):
    with open(inp, encoding="utf-8") as fin, \
         open(out_clean,  "w", encoding="utf-8") as fout_c, \
         open(out_removed,"w", encoding="utf-8") as fout_r:

        for ln in fin:
            doc = json.loads(ln)
            cleaned, gone = clean_and_log(doc.get("tekst", ""))

            doc["tekst_cleaned"] = cleaned
            fout_c.write(json.dumps(doc, ensure_ascii=False) + "\n")

            if gone:
                fout_r.write(json.dumps(
                    {"dokument_id": doc.get("dokument_id"),
                     "removed": gone},
                    ensure_ascii=False) + "\n")

# ------------------------------------------------------------
if __name__ == "__main__":
    preprocess(INPUT_PATH, OUTPUT_PATH, OUT_REMOVED)