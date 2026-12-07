# Callroom

Check whether executives actually answered analysts' questions on an earnings call, and how each answer compared with the way that executive usually sounds and talks.

## Description

Callroom is a web app that runs on your own computer, built as our AI for Finance course project. You type a ticker and get one page per earnings call. Each analyst question gets a verdict (answered, partly answered or deflected) with the quote it rests on, checked word for word against the transcript. Each answer also gets 23 voice and wording measures, such as pace, pauses, pitch, hedging and numbers given, compared with the same executive's answers on earlier calls. The page also shows the guidance change from the call before, the quarter's results from SEC filings, and the stock's move after the earnings release next to the S&P 500's.

For a company nobody has analyzed yet, the Analyze button runs the project's agents. One finds the company's recent calls on public earnings-call podcast feeds and transcribes them with Whisper. Another finds where the Q&A starts and tags who is talking, and then the same judge and measures run on every answer. On those podcast calls, a speaker is named for certain only when a name is said on the call ("I'll turn it over to Colette"). Otherwise the page shows a marked best guess or "Management", and anyone can click the name to say who it really is.

Everything runs locally on open models through Ollama: Qwen3 8B judges the answers and Llama 3.1 8B writes the one-line notes. There are no paid APIs and no simulated data. Callroom describes calls; it doesn't predict returns.

The code is in [`earnings-call-signal/`](earnings-call-signal/). Its [README](earnings-call-signal/README.md) documents every part of the project in detail, including the research pipeline, the evaluation and the API.

## Getting Started

### Dependencies

* macOS or Linux, Python 3.11 or newer, and Git.
* [Ollama](https://ollama.com) with these models:
    * `qwen3:8b` (about 5 GB): judges every answer. Without it, answers are judged by keyword rules and the page says so.
    * `llama3.1:8b` (about 5 GB): writes the one-line notes. Without it, the page uses template sentences.
    * `gemma3:12b` (about 8 GB): only for the full evaluation (the third judge model).
* OpenAI's Whisper `base` model (about 140 MB), only for analyzing new companies. A script below downloads it. You don't need to install ffmpeg yourself; it comes with the `imageio-ffmpeg` Python package.
* Disk space for recordings: analyzing a company keeps its call audio, about 0.5 GB for four calls.
* Node.js 20 or newer, only if you change the front end. The built page is already in the repository.

### Installing

* Clone the repository and install the Python package with the extras the app needs:

```
git clone https://github.com/prabhav-a17/agentic-earnings-call-analysis-system.git
cd agentic-earnings-call-analysis-system/earnings-call-signal
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[api,research,transcription,test]"
```

* Download the models (once):

```
ollama pull qwen3:8b
ollama pull llama3.1:8b
python scripts/download_whisper_model.py
```

* Tell SEC EDGAR who is asking for filings (it refuses anonymous requests). Add this to your shell profile or run it in each new terminal:

```
export SEC_USER_AGENT="Your Name you@example.com"
```

* Licensed data never goes into Git. The NVIDIA transcripts are downloaded by a script (next section). The WRDS price export, the team's audio database, `data-all.sav` and the voice-annotation key files are shared privately; put them where `earnings-call-signal/README.md` says. Everything under `data/raw/`, `data/processed/` and `data/outputs/` stays on your computer.

### Executing program

* Start Ollama in its own terminal (the Ollama Mac app does this for you while it's open):

```
ollama serve
```

* Build the NVIDIA transcript library and open the app. This downloads NVIDIA's seven call transcripts (May 2025 to November 2026), judges every exchange and opens http://127.0.0.1:8000/app. The first run takes a while; everything is cached, so you can stop and rerun it.

```
cd agentic-earnings-call-analysis-system/earnings-call-signal
source .venv/bin/activate
python scripts/run_all.py --skip-evaluation
```

* Leave out `--skip-evaluation` to also run the automated evaluation: two more judge models, a placebo test and a stability rerun (needs `gemma3:12b`).

* After that, start the app with:

```
python scripts/run_review_app.py
```

* Then open http://127.0.0.1:8000/app.

* To cover another company, search its ticker on the home page and press Analyze. A new company takes about 30 to 40 minutes the first time, mostly downloading and transcribing; after that its page opens instantly. The same steps from the terminal, for Microsoft:

```
python scripts/source_earnings_calls.py MSFT:Microsoft --max-calls 4 --transcribe-all
python scripts/label_qa_speakers.py --ticker MSFT --all-calls
python scripts/build_sourced_briefs.py --ticker MSFT
```

* Optional: write the notes ahead of time so pages open faster.

```
python scripts/warm_brief_notes.py NVDA --all-calls
```

* To name a speaker on a podcast call, click "Who is this?" next to the name on any answer, then pick a person, type a name or choose "Not sure". Labels are saved in `data/processed/brief_speakers/` and count as certain names.

* Run the tests (no network or models needed):

```
python -m pytest -q
```

* Check the podcast path against NVIDIA's published transcripts. This needs NVIDIA's podcast calls sourced and labeled first, with the first two commands above.

```
python scripts/validate_sourced_calls.py --ticker NVDA
```

* After changing the front end, rebuild it:

```
cd frontend
npm install
npm run build
```

## Help

* The page says answers were judged by keyword rules: Ollama wasn't running or `qwen3:8b` wasn't downloaded. Start `ollama serve` and run the same command again; answers the model already judged are reused.
* The page looks old after pulling an update: reload it with Cmd+Shift+R (Ctrl+Shift+R on Linux).
* Port 8000 is in use: `python scripts/run_review_app.py --port 8001`.
* No SEC figures: set `SEC_USER_AGENT` as above. When SEC can't be reached, the last saved figures are used and it tries again after 15 minutes.
* Analyze finds no calls: the company has no public earnings-call podcast feed. Upload the call's transcript on its page instead.
* A speaker is wrong or shows "Management": click "Who is this?" on that answer. Analyzing the company again uses your labels to improve the voice guesses.
* Every script lists its options:

```
python scripts/<script name>.py --help
```

## Authors

* Kavin Uppal
* Prabhav ([prabhav-a17](https://github.com/prabhav-a17))
* Rahil Bhamani
* Ansh Chirag Shah

Questions: open an issue on the [GitHub repository](https://github.com/prabhav-a17/agentic-earnings-call-analysis-system/issues).

## Version History

* 1.0 (December 7, 2026)
    * Callroom final version: Analyze any company from its public podcast calls, speakers named for certain, as a best guess or as "Management" (with labels on the page), quarter labels and figures from SEC filings, and the stock move timed from the earnings release
* 0.3 (November 30, 2026)
    * Review Copilot web app, automated evaluation with three judge models, placebo and stability tests, first Callroom page
* 0.2 (November 29-30, 2026)
    * Q&A labeling agent, voice ratings from three raters, market data and call timing
* 0.1 (November 28, 2026)
    * Initial release: sourcing agent, transcription, audio and language features

## License

No license has been chosen yet, so the code is all rights reserved by the authors. Earnings-call transcripts, recordings, WRDS data and the voice-rating training data keep their owners' terms and are not covered by this repository.

## Acknowledgments

* Open models: [Qwen3](https://ollama.com/library/qwen3), [Llama 3.1](https://ollama.com/library/llama3.1) and [Gemma 3](https://ollama.com/library/gemma3) through [Ollama](https://ollama.com), and [OpenAI Whisper](https://github.com/openai/whisper)
* Data: [SEC EDGAR](https://www.sec.gov/edgar) filings and XBRL figures, Yahoo Finance daily closes (Stooq as a fallback), the Apple Podcasts directory and companies' public earnings-call replay feeds, and NVIDIA's investor relations transcripts
* Much of the code was written with Claude Code (Anthropic) under the team's direction; those commits are marked as co-authored
* README format: [DomPizzie's README template](https://gist.github.com/DomPizzie/7a5ff55ffa9081f2de27c315f5018afc)
