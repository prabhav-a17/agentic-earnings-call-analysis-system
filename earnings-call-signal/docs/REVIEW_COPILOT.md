# Earnings Call Review Copilot: run guide

The Review Copilot answers one question for every analyst question on an earnings call: **did
management give the analyst what was asked?** Each exchange gets a verdict (Answered, Partial
or Deflected), a one-line reason, and evidence quotes that are checked word for word against
the transcript. It also compares each executive with their own earlier calls and shows which
topics analysts kept pressing. It makes no prediction about returns.

Everything runs on one computer. The language model is open source (Qwen3) and runs locally
through [Ollama](https://ollama.com), so there is no API key, no cost, and transcripts never
leave the machine.

## One-time setup (macOS)

```bash
# 1. The model (about 5 GB)
#    Install Ollama from https://ollama.com/download and open it once, then:
ollama pull qwen3:8b

# 2. The code
cd earnings-call-signal
python3 -m venv .venv && source .venv/bin/activate     # Python 3.11+
pip install -e ".[api,test]"
```

## Build the library and run the app

```bash
python scripts/fetch_review_transcripts.py      # 7 NVIDIA FactSet transcripts -> data/raw/transcripts/
python scripts/build_market_context.py          # optional; needs the local WRDS price export
python scripts/build_review_library.py          # Qwen3 judges every exchange; resumable
python scripts/run_review_app.py                # open http://127.0.0.1:8000/review
```

`build_review_library.py` caches every exchange as soon as it is scored, so an interrupted run
picks up where it stopped. Useful options: `--llm none` (keyword rules only, a few seconds),
`--only <call_id>` (score one call, reuse cached results for the rest), `--limit 3` (smoke test),
`--model qwen3:14b` (a larger model if the computer has the memory), `--think` (slower, lets
Qwen3 reason first).

## The evaluation

1. `python scripts/export_labeling_sheet.py` writes `data/outputs/labeling/label_practice.html`
   (10 items) and `label_gold.html` (60 items). The gold set is drawn evenly from the low, middle
   and high thirds of the keyword-rules evasion score, with a fixed seed.
2. Label the practice items together and discuss disagreements. Then each rater labels the gold
   set alone and clicks **Download my labels**. Put the CSVs (`labels_gold_<name>.csv`) in
   `data/outputs/labeling/`.
3. After the library is built: `python scripts/score_labeling.py` (add `--consistency` to
   re-score the gold exchanges and measure stability). It writes `agreement.json`, which the
   app shows under **How this works**, and `agreement.md`, a table for the slides.

Targets fixed before labeling: human Fleiss kappa of 0.6 or more; model accuracy against the
majority label of 75% or more, with weighted kappa at least the average human's agreement with
the other raters; the model ahead of the keyword rules. Report the real numbers even if they miss.

## How a verdict is made

| Verdict | Rule |
| --- | --- |
| Answered | Gives the specific thing asked: a number, a direction, a timeline, or a named reason |
| Partial | Answers some parts but not others, or gives a direction where a specific was asked |
| Deflected | Doesn't give what was asked: refuses, defers, changes the subject, or answers a different question |

The model lists the sub-questions and judges each; the exchange is Answered only if every part
is, Deflected only if every part is, otherwise Partial. Deflection types: `policy_refusal`,
`deferral`, `pivot`, `generic`, `non_numeric`, `different_question`.

Guardrails: temperature 0 and a JSON schema passed in Ollama's `format` field; every quote is
located in the transcript (typography and whitespace ignored), with one corrective retry; if the
model is unavailable or returns invalid JSON twice, the keyword rules from
`agents/linguistic.py` judge the exchange and the app marks it **Rules**. "What changed" and
"Analyst pressure" only ever use the current call and earlier calls.

## Data rules

Transcript PDFs (FactSet, reproduction restricted), cached reviews, labeling pages and labels
(they contain transcript text), and WRDS-derived files stay in the ignored `data/raw/`,
`data/processed/` and `data/outputs/` folders. Git holds code, tests, the synthetic fixtures and
`configs/review_library.json` (URLs and metadata only). The app binds to 127.0.0.1.

## Code map

| Path | Role |
| --- | --- |
| `src/earnings_signal/review/pairing.py` | Transcript turns to exchanges; FactSet titles and analyst firms |
| `src/earnings_signal/providers/ollama.py` | Local Ollama client (standard library only) |
| `src/earnings_signal/review/evasiveness.py` | Rubric prompt, schema, quote check, retry, rules fallback |
| `src/earnings_signal/review/quotes.py` | Finds a quote in the answer and its character offsets |
| `src/earnings_signal/review/topics.py` | Keyword topic tags |
| `src/earnings_signal/review/deviation.py` | Per-executive metrics against earlier calls |
| `src/earnings_signal/review/pressure.py`, `market.py` | Topic pressure grid; descriptive market move |
| `src/earnings_signal/review/report.py`, `library.py`, `schema.py` | Assembly, caching, the `CallReview` contract |
| `src/earnings_signal/review/labeling.py` | Sampling, labeling page, Fleiss kappa and friends |
| `src/earnings_signal/api/review_routes.py`, `review_app.py`, `static/review.*` | API and front end |
