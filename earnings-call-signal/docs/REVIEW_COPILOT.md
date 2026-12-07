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

## Run everything (no human steps)

Start the model server in its own Terminal tab and leave it open, then run the whole pipeline:

```bash
ollama serve                      # tab 1, leave running
python scripts/run_all.py         # tab 2: transcripts -> scoring -> evaluation -> app
```

`run_all.py` downloads the transcripts, scores every exchange with Qwen3 (downloading the model if
needed), runs the automated evaluation (about an hour of machine time, unattended), and opens the
app at http://127.0.0.1:8000/review. Every model call is cached, so stopping and re-running
resumes where it left off. The steps can also be run one at a time:

```bash
python scripts/fetch_review_transcripts.py      # 7 NVIDIA transcripts -> data/raw/transcripts/
python scripts/build_market_context.py          # optional; needs the local WRDS price export
python scripts/build_review_library.py          # Qwen3 judges every exchange; resumable
python scripts/run_evaluation.py                # automated evaluation; resumable
python scripts/run_review_app.py                # http://127.0.0.1:8000/review
```

Useful options for `build_review_library.py`: `--llm none` (keyword rules only, a few seconds),
`--only <call_id>`, `--limit 3` (smoke test), `--model qwen3:14b`, `--think` (slower).

## The web app

`python scripts/run_review_app.py` serves the app at **http://127.0.0.1:8000/app**: a React front
end (Vite, Tailwind CSS, Motion, TanStack Query) with the library, each call's review and the
Scorecard. The built files are committed under `src/earnings_signal/api/static/app/`, so running
it needs only Python. The original single-file view is still at `/review`.

To change the front end (needs Node 20+):

```bash
cd frontend
npm install
npm run dev        # http://127.0.0.1:5173/app/ with live reload; API calls go to :8000
npm run build      # rewrites src/earnings_signal/api/static/app/; commit the result
```

Motion uses only `transform` and `opacity`, and honours the operating system's reduce-motion
setting (scroll-linked effects off, numbers shown at their final value).

## The evaluation (automated, no human labels)

`run_evaluation.py` measures four things and writes `data/outputs/evaluation/evaluation.json`
(shown in the app under **How this works**) and `evaluation.md` (a table for slides):

1. **Do independent judges agree?** Qwen3 8B plus two open-source models from other families
   (Llama 3.1 8B from Meta and Gemma 3 12B from Google) judge every exchange with the same rubric.
   Fleiss kappa across the three, the share where all agree, and each judge against the other two
   where they agree. The keyword rules are scored against the judges' consensus as a baseline.
2. **Placebo test.** Each analyst question is paired with an answer from an unrelated exchange on
   a different call (preferring unrelated topics; fixed seed). A judge that reads the answer
   should rarely call these Answered; the result is reported next to the same shares for the real
   pairs.
3. **Stability.** Qwen3 re-judges every exchange at temperature 0.7 with a different seed; the
   share of unchanged verdicts is reported.
4. **Evidence.** The share of the model's quotes found word for word in the transcript.

Model agreement is not human agreement: it shows the judgment is reproducible across model
families with the same rubric, not that it matches what an analyst would say. The earlier
human voice-uncertainty study (Krippendorff alpha 0.21) is shown for context only.

Optional human check: `export_labeling_sheet.py` and `score_labeling.py` still support blind
human labels if raters are available.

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
