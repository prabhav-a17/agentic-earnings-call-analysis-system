# Earnings Call Signal

To install and run Callroom, the final version of this project, start with the [README at the repository root](../README.md). This file documents every part of the project in detail.

An evidence-supported, company-level earnings-call research system. **The processing, exploratory feature, historical-baseline, sourcing, review, and validation scaffolding exists; the combined research signal is not yet validated against future company performance.** The project tests whether repeatable changes in earnings-call language and voice contain useful out-of-sample information about future returns. It supports human analysts; it is not a lie detector or an autonomous investment system. No API keys or paid services are required for the local pipeline.

## Earnings Call Review Copilot (the demo product)

Pick or upload an earnings call and see, for every analyst question, whether management answered it, with a quote checked against the transcript, plus how each executive departed from their own earlier calls and which topics analysts kept pressing. It runs entirely on one computer with an open-source model (Qwen3 through Ollama, no API key) and falls back to the keyword rules when the model is not running. It makes no prediction about returns.

```bash
ollama serve                    # in its own tab; install Ollama from ollama.com
python scripts/run_all.py       # transcripts -> scoring -> evaluation -> app at http://127.0.0.1:8000/app
```

The evaluation needs no human labels: three open-source models from different families judge every exchange (agreement), a placebo test pairs questions with unrelated answers, and a sampling re-run checks stability. The full guide is in [docs/REVIEW_COPILOT.md](docs/REVIEW_COPILOT.md).

## Technology stack

| Component | Choice | Purpose |
| --- | --- | --- |
| Language and packaging | Python 3.11+, `pyproject.toml` | Reproducible local package and scripts |
| Input contracts | Pydantic | Validate configuration, source metadata, speaker turns, confidence, and timestamps |
| Persistence and schema changes | SQLAlchemy 2, SQLite, Alembic | Local records for source lineage, features, evidence, runs, signals, and reviews; versioned migrations track schema updates, with portable types for later PostgreSQL use |
| Configuration | YAML plus environment overrides | Replaceable weights, thresholds, providers, models, and paths without hard-coded secrets |
| Tests | pytest | Local, deterministic checks without API keys |
| PDF extraction | pypdf | Read text from a locally supplied earnings-call transcript PDF |
| Audio processing | NumPy, SciPy, matplotlib, ffmpeg | Conversion, quality checks, waveform and spectrogram plots; ffmpeg binary comes from `imageio-ffmpeg` |
| Transcription | Whisper base | Local timestamped speech-to-text; model download is explicit |
| Later research analysis | pandas, scikit-learn | Feature processing and time-based validation; optional extras |
| Later acoustic features and diarization | librosa, Parselmouth, pyannote.audio | Optional speech features and speaker model |
| Local review and annotation UI | FastAPI | Inspect signals, record human reviews, and prepare anonymous voice-rating batches |

SQLite is the default. `docker-compose.yml` offers a PostgreSQL development service under an optional profile; nothing starts automatically.

## Local setup and Phase 6 usage

From this directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/initialize_db.py
python scripts/run_pipeline.py
python scripts/run_pipeline.py --manifest configs/nvda_local_manifest.json --process-audio
python scripts/download_whisper_model.py
python scripts/run_pipeline.py --manifest configs/nvda_local_manifest.json --whisper
python scripts/extract_features.py --manifest configs/nvda_local_manifest.json
python scripts/calculate_baselines.py --call-id nvda-fy2027q3-20261117
python scripts/import_podscan_history.py                 # discovery and size estimate
python scripts/import_podscan_history.py --download      # all older MP3s; about 940 MB today
python scripts/import_podscan_transcripts.py --fetch-missing
python scripts/calculate_baselines.py --call-id nvda-fy2027q3-20261117 --retrospective
python scripts/process_podscan_history.py --transcribe
python scripts/generate_signal.py --call-id nvda-fy2027q3-20261117 --retrospective
python scripts/validate_signals.py
python scripts/run_dashboard.py         # open http://127.0.0.1:8000
```

### PM Callroom view

Start the same local dashboard and open `http://127.0.0.1:8000/callroom`. The Callroom view enriches the bundled NVIDIA Q3 review with transcript turns and aligned audio features from the local SQLite database. It shows cited management takeaways and inline transcript/audio evidence, SEC-reported financial facts with comparable-period changes, all stored Q&A pairs, and per-answer dropdown comparisons against that named executive's earlier management Q&A turns. Audio answer clips play through the local review endpoint when a standardized recording is available. The page also reports processing coverage, recorded runtime/cost, and workflow gaps; it does not display a composite or buy/sell signal.

Historical voice comparisons match transcript speaker names and include only earlier Q&A answers, not prepared remarks. Voice identity is not independently verified, and a baseline is omitted for a feature if no aligned prior observations exist. Treat these as descriptive comparisons for analyst review, not evidence of uncertainty, deception, or future returns. The SEC facts are the bundled dated snapshot; WRDS prices remain an optional manual CSV import.

`requirements.txt` installs the local package, dashboard, research tools, and tests. Whisper and pyannote remain optional: install with `python -m pip install -e '.[transcription]'` or `python -m pip install -e '.[diarization]'` when those local model adapters are needed. Model weights are separate and are not downloaded by package installation.

`initialize_db.py` upgrades a fresh database through checked-in Alembic migrations. For an older unversioned database, make a backup first. The script refuses to stamp automatically; `python scripts/initialize_db.py --stamp-existing` accepts only exact known column layouts: the checked-in initial schema (then upgrades it to head) or the current schema. This adoption check does not compare every database constraint or column type, so preserve the backup and inspect the schema before using it. New schema changes should be added as Alembic revisions and applied with `python scripts/initialize_db.py`.

The default `run_pipeline.py` imports the synthetic fixture. With the supplied NVIDIA PDF and MP3 in their current locations, `--process-audio` converts the real recording to 16-kHz mono PCM, checks duration/silence/clipping, and writes whole-call plots. `--whisper` also transcribes it using `data/models/base.pt`. The model download is about 139 MB; it is **not** part of tests or normal fixture import. To validate a short run first, add `--whisper-seconds 30`. Expected real-call output includes:

```json
{
  "phase": "audio_pipeline",
  "ticker": "NVDA",
  "quarter": "FY2027Q3",
  "transcript_segments": 33,
  "analyst_questions": 8,
  "management_answers": 10,
  "audio_status": "ok",
  "transcription_segments": 463,
  "transcription_scope": "full_call",
  "signal_status": "not_generated"
}
```

`initialize_db.py` creates the 19 tables at `data/processed/earnings_signal.db`. Imports are idempotent by call and content hash. A changed transcript is rejected rather than overwriting an earlier import. The synthetic audio is a tone, **not speech**; it validates file handling but cannot support transcription, speaker identification, or acoustic conclusions. The synthetic transcript is fictional and manually timestamped. No research conclusion should be drawn from it.

### Supplied real call

`configs/nvda_local_manifest.json` describes NVIDIA's November 17, 2026 Q3 FY27 call. Its PDF is at `data/raw/NVDA-3Q27-Earnings-Transcript.pdf`; its MP3 is at the repository root under the provided hash-like filename. These files were supplied by the user and are deliberately ignored by Git. The PDF is also available from [NVIDIA's investor-hosted transcript](https://s201.q4cdn.com/141608511/files/content_files/NVDA-3Q27-Earnings-Transcript.pdf). The MP3 filename matches the redirected Q3 media path linked by Podscan's RSS feed; the original source manifest retains its collection metadata. Its source and usage notes travel into `DataSource` rows.

The PDF states restrictions on reproduction and redistribution, so its full text and the MP3 remain local. PDF text extraction preserves the extracted original in the local database and strips repeated page headers and footers for speaker-turn parsing. The PDF has **no audio timestamps**. The supplied MP3 decodes to 2,918.221 seconds of mono 16-kHz audio with an RMS of 0.103 and a 20-ms-window silence fraction of 0.316 under the configured threshold. Whisper base produced 463 timestamped segments on this machine. The first 30 seconds match the PDF opening, and Phase 4 maps 32 labeled turns to Whisper time windows by word overlap. Voice-based speaker verification is still unavailable. One final Whisper segment ends beyond the audio duration; timestamp validation flags it and it must not be used as timed evidence.

The normalized WAV, plots, preview/full Whisper JSON, and timestamp-validation JSON are under ignored `data/processed/` and `data/outputs/`. The original MP3 and PDF are unchanged. Transcription confidence and speaker-identification confidence remain unavailable; neither is inferred from the presence of a transcript label.

### Phase 4 feature output

`extract_features.py` stores the complete structured local-rule assessments in `data/processed/<call_id>_linguistic_assessments_v1.json`, a text/audio alignment record in `data/processed/<call_id>_text_audio_alignment_v1.json`, and a readable feature summary in `data/outputs/<call_id>_phase4_features_v4.json`. All are local and ignored by Git. On the supplied NVIDIA call it produced 9 linked Q&A assessments, 45 linguistic values, 463 Whisper-segment acoustic measurements, and 32 high-coverage labeled speaker turns with acoustic measurements. The final labeled turn is withheld from aligned acoustic measurement because its matched Whisper timestamp ends beyond the audio duration. Twelve exact text evidence spans were verified; another twelve refer only to the aligned answer-turn time window, not a precise phrase time. The cautious contradiction rule emitted no flags on this call.

The default linguistic agent returns structured assessments from transparent local rules. An optional local Ollama provider can instead use Qwen to assess directness, evasiveness, hedging, topic avoidance, and exact answer evidence. The LLM output is schema-validated, and every evidence quote must be an exact substring of the management answer before it is stored. The model's self-reported confidence is not calibrated. Neither provider assesses deception or investment value. Contradiction detection remains a separate cautious heuristic.

### Optional local Qwen analysis

Install and start [Ollama](https://ollama.com/), and make sure the model is available locally (`ollama pull qwen3.5:9b`). No API key is used. Edit `configs/signal_config.yaml`:

```yaml
models:
  linguistic: ollama
  linguistic_model: qwen3.5:9b
  ollama_base_url: http://127.0.0.1:11434
  linguistic_timeout_seconds: 180
```

Then run the usual local feature command, for example `python scripts/extract_features.py --manifest configs/nvda_local_manifest.json`. Historical transcript imports also use the configured provider through `scripts/import_podscan_transcripts.py`. With the same provider setting, `scripts/calculate_baselines.py --call-id CALL_ID` compares current linguistic features with prior calls assessed by that same method. Re-import and process the historical calls with Qwen first if you want a Qwen-based baseline. The default remains `local_rules` so a fresh checkout works without Ollama. Ollama failures stop the linguistic step visibly; the code does not silently substitute heuristic scores. LLM assessments and feature rows are versioned separately from local-rule runs, which preserves reproducibility. Use the human-readable output to review each assessment before relying on it.

Acoustic features are computed per timed Whisper segment and again for labeled PDF turns that match Whisper words in order with at least 80% coverage. The reported speaker names come from the PDF labels; no voice model has verified speaker identity. Values include duration, words per minute, speaking rate after measured pauses, pause count/length, long pauses (at least 0.5 seconds), RMS and mean-square energy, and exploratory pitch mean/variance/range from sampled voiced windows. Jitter and shimmer are stored as unavailable because reliable voiced-period tracking has not been implemented. A 0.1-second window below 0.015 RMS counts toward a pause; pauses shorter than 0.2 seconds are excluded. The simple pitch method samples at most 20 short frames per turn and must be validated before it contributes to a signal. Synthetic tone features are marked `synthetic_non_speech`; unknown Whisper speakers are marked `speaker_unaligned`; weak or invalid alignments are marked separately.

### Phase 5 historical baselines

`calculate_baselines.py` computes a per-executive, per-feature mean and sample standard deviation from **one aggregate value per earlier call**. Its z-score is `(current value - historical mean) / historical standard deviation`. The required count and maximum allowable audio-silence change are in `configs/signal_config.yaml`. The default uses earlier calls for the same company, speaker name, and role only when the source was available by the target call date and the speaker identity was verified. The ticker research workflow also has a clearly marked exploratory mode that allows retrospective source files and transcript-name matches; it is useful for descriptive review but is not point-in-time evidence. Only acoustic values with valid text/audio alignment are eligible. Synthetic non-speech data is excluded.

The full result is saved as `data/outputs/<call_id>_baselines_<content-hash>.json` and baseline statistics are recorded in `historical_baselines` under stable, revision-aware IDs. Adding an earlier call creates a new record and preserves the old snapshot. Each output row lists source call IDs and quality flags. Missing current values, fewer than three earlier observations, zero variance, a role change, uncertain speaker identity, and an audio-quality shift are explicit. Historical sources downloaded after the target call are excluded by default; `--retrospective` includes them but marks every resulting comparison as retrospective. `--allow-transcript-name-baseline` permits exploratory matching by transcript speaker name and role when voice identity is not verified. These options can expose descriptive averages and z-scores, but the signal engine continues to block comparisons with unverified identity or retrospective source flags. The default availability check uses recorded RSS publication time for podcast audio when available and local collection time for other sources.

The [Podscan NVIDIA podcast page](https://podscan.fm/podcasts/nvidia-corp-earnings-call-podcast-nvda) links a public Castify RSS feed. `import_podscan_history.py` reads that feed, accepts only exact NVIDIA call titles and media URLs under the expected podcast path, excludes the target Q3 call, and downloads MP3s atomically with a 250 MB per-file cap. The current archive contains **29 older audio entries, 28 distinct fiscal quarters, 940,324,858 bytes**. One FY2024 Q2 quarter has two uploads; the alternate is marked `duplicate_candidate`. One FY2020 Q2 listing has a date inconsistent with its fiscal quarter and is quarantined as `date_anomaly`. One Q4 FY2026 RSS length was stale; its actual 63.9 MB download is retained with `rss_length_mismatch`. These warnings are never treated as feature observations. The download index with hashes and URLs is under ignored `data/processed/`, and source records are in SQLite.

The fetched RSS snapshot is retained locally at `data/raw/podscan/nvda_feed_20261126.xml` for reproducibility. Each episode has a completed `AgentRun` with input/output references; failures are recorded with bounded retries from `processing.max_retries`.

Podscan's public Q2 transcript is still marked as processing, so `import_podscan_transcripts.py` pairs the three newest older audio calls with separately sourced NVIDIA-hosted FactSet corrected PDFs listed in `configs/nvda_history_transcripts.json`. It stores 33, 34, and 45 parsed turns and 50, 45, and 70 linguistic feature values for FY2027 Q2, FY2027 Q1, and FY2026 Q4 respectively. The PDFs have reproduction restrictions and remain local. Pairing is by company and fiscal quarter; a voice-level match to each MP3 has not yet been verified. `process_podscan_history.py --transcribe` locally processed 27 eligible recordings with Whisper and audio checks. Text-aligned turns from named transcripts can be included in the exploratory baseline but remain marked as voice-unverified. The alternate FY2024 Q2 upload and anomalous FY2020 Q2 listing remain excluded from this processing run.

### Phase 6 company signal

`generate_signal.py` records feature values, evidence, and quality warnings. It stores the legacy heuristic composite in a separate `research_score` field with its version, per-call effective feature weights, and configuration fingerprint for offline evaluation; `composite_score` and the released company direction remain unavailable until feature calibration and out-of-sample return evaluation support them. Missing inputs cause the available weights to be renormalized, and validation reports the weight variants and call counts so changing coverage remains visible. The dashboard labels the candidate as experimental. It does not produce trade instructions or an investment decision.

The initial retrospective NVIDIA composite (score -0.049) was superseded after review because it treated generic acoustic deviations as if they had known meaning and combined feature types without validating their relationship to future performance. The current output is **unavailable / needs more evidence**; the legacy composite is retained only as an explicitly unvalidated diagnostic. The current artifact is `data/outputs/nvda-fy2027q3-20261117_signal_c079fff5-b2c.json`. The report warns that source material was collected after the target call. The corrected transcript has no audio timestamps. No directional or predictive conclusion should be drawn from that score.

The database-backed `scripts/generate_signal.py` remains gated because the current features and data do not support a defensible, as-of company-level result. `validate_signals.py --returns-csv ...` separately evaluates each experimental score and configuration version over 30/60/90-day chronological holdouts and horizon embargoes. It never treats the experimental score as a released signal. The research goal is a combined linguistic and acoustic signal; voice uncertainty is one feature family, not the final target.

### Phase 7 validation, review, and dashboard

For a reproducible local batch, the runner enumerates calls chronologically, calculates each call's prior-only baseline, generates the gated signal and Markdown review report, then runs as-of checks. Validation updates the JSON and Markdown artifacts with the final source-availability result. It continues with unrelated calls after an error, but skips later steps for the failed call so an old feature set cannot silently produce a fresh signal. A failed local-input replay withholds all per-call signal generation for that run. Every failed or skipped step is recorded in the run summary:

```bash
python scripts/run_research_pipeline.py
```

Select particular calls with repeated `--call-id` arguments. Add `--returns-csv` only to run offline outcome evaluation after the call artifacts are generated:

```bash
python scripts/run_research_pipeline.py --call-id CALL_A --call-id CALL_B \
  --returns-csv path/to/your_returns.csv --train-fraction 0.7
```

The runner does not enable retrospective sources by default. `--retrospective` is available for exploratory backfills, and those results are explicitly excluded from as-of validation. Its JSON run manifest records call order, source and returns-dataset hashes, the returns manifest and its licensing metadata when available, code/configuration hashes, Git commit/dirty state, dependency versions, child-step outputs, failures, and per-call transcript/segment/linguistic/acoustic feature counts. This distinguishes successful orchestration from actual feature coverage. A dirty-worktree flag means the Git commit alone is insufficient to reproduce the run; the code hash is a fingerprint, so preserve the matching working tree or commit to replay it.

To rebuild stored NVIDIA call features from local inputs first, use:

```bash
python scripts/run_research_pipeline.py --replay-local-inputs
```

This imports only transcript PDFs already present in the local catalog (missing PDFs are skipped; no fetch flag is passed), runs audio checks and the local Whisper checkpoint on stored Podscan audio, persists transcript/acoustic features, and then runs the batch baseline/signal/report/validation steps. It can take a while and reprocesses all stored Podscan audio. The local `data/models/base.pt` checkpoint must already exist. This does not discover or download new source calls.

Audio-only Whisper segments can optionally receive anonymous speaker clusters from a locally available pyannote pipeline. Install the optional dependency and provide an already downloaded pipeline directory:

```bash
pip install -e '.[diarization]'
python scripts/run_research_pipeline.py --replay-local-inputs \
  --diarization-model data/models/pyannote-community-1
```

The folder must contain `config.yaml` and all model files needed for offline inference. The command rejects remote model identifiers and does not download checkpoints or contact a hosted diarization service. pyannote's speaker labels identify voice clusters within a call only: they do not identify a person or distinguish management from analysts. Role and identity stay unknown, and no diarization confidence is reported unless the provider supplies it. Check the [pyannote.audio documentation](https://github.com/pyannote/pyannote-audio) for model terms and local installation guidance. Human speaker verification remains necessary before using these clusters in executive baselines.

`validate_signals.py` compares every stored signal's assessed source-availability time with its signal date and persists the result in `ValidationResult`. For podcast audio, it uses the feed's stored `rss_published_at` timestamp rather than a later local download timestamp; this is an explicit publication-date proxy, not a verified call-end time, and produces a warning. Other sources use their recorded collection timestamps. Corrected transcripts retrieved later remain ineligible. For the NVIDIA backfill, a failure is expected because the user-supplied source material was imported after the target call. The report stores both the assessed availability timestamp and the evidence used for the assessment.

Step-by-step WRDS export, conversion and per-call returns (1-day reaction, 5-day drift, 30/60/90 days, using verified call times) are in [docs/WRDS_PRICE_EXPORT.md](docs/WRDS_PRICE_EXPORT.md). Returns start only after a signal could have existed; the rule is in [docs/TIMING_MODEL.md](docs/TIMING_MODEL.md).

Historical return research is separate and strictly offline. Build its outcome labels from a licensed local daily adjusted-close file with `ticker,date,adjusted_close` columns:

```bash
python scripts/build_returns_dataset.py --prices-csv data/raw/adjusted_prices.csv \
  --benchmark-ticker SPY --output data/processed/forward_returns.csv \
  --source-name "<vendor>" --source-url "<download page>" \
  --licensing-notes "<permitted internal research use>" \
  --source-collected-at "2026-11-28T10:00:00-05:00"
python scripts/validate_signals.py --returns-csv data/processed/forward_returns.csv --train-fraction 0.7
```

The label builder joins active signal IDs to SQLite call dates and tickers. It uses the validated `LocalCSVMarketDataProvider`, which rejects missing columns, duplicate ticker/date rows, invalid/non-finite prices, and does not interpolate missing observations. It starts at the first trading close strictly after the call date, then uses the first available close on or after 30/60/90 calendar days. With a benchmark ticker, it also writes benchmark and excess-return labels. A manifest records the price file hash, source name/URL, licensing notes, collection timestamp, event anchor, horizon definitions, and missing windows. If source name, licensing notes, or collection timestamp are omitted, the manifest marks provenance incomplete and emits a warning; it never infers usage rights. The validator requires `signal_id` and the three raw forward-return columns, and separately evaluates raw and optional benchmark-excess returns using linguistic-only, acoustic-only, and combined features with chronological holdouts and horizon embargoes. Returns never enter live inference. No price dataset is bundled; data access/licensing, event-date quality, and out-of-sample sample size determine whether the resulting study is meaningful.

After reviewing the holdout report, an explicitly research-only model artifact can be fitted on eligible rows:

```bash
python scripts/validate_signals.py --returns-csv path/to/your_returns.csv \
  --train-fraction 0.7 --fit-model-horizon 90 --minimum-model-observations 30
```

That artifact is fit on all eligible observations after the chronological holdout report is calculated. For a call with features available, it can be attached as a separate exploratory prediction:

```bash
python scripts/generate_signal.py --call-id CALL_ID --research-model data/models/forward_return_90d_MODEL.json
```

The result is labeled `research_only_unvalidated_for_live_use`; its predicted return and direction are a research estimate, not the validated company signal or an action recommendation. Do not fit and report performance on the same observations as if they were an independent test.

Render any generated signal JSON into a human-readable Markdown report with the stored feature values, ranked drivers, exact transcript evidence, timestamps, quality warnings, review state, model/configuration identifiers, and optional research-only return estimate:

```bash
python scripts/generate_report.py --input data/outputs/SIGNAL_JSON.json
```

The report is written alongside the JSON with a `.md` extension. It will not replace an existing report unless `--force` is supplied.

Rows are sorted by the stored signal date. Signals with sources assessed as available after the signal date, superseded status, or date anomalies are excluded. RSS publication-date proxies are included with warnings and documented as an approximation of when the recording became available. The later portion is a holdout; a horizon-length embargo removes training labels that overlap the start of the holdout. A fixed ridge model fits stored feature vectors on training rows only and compares linguistic-only, acoustic-only, and combined inputs with a training-mean return baseline and majority-direction baseline. When benchmark excess returns are present, those are evaluated separately from raw returns. Missing values are imputed and features standardized from training data only. The report records sample counts, MAE improvement, directional accuracy, correlations, and limitations. This is a research scaffold, not a validated return predictor. No price dataset is bundled, so no predictive-performance result is claimed. Output is written to ignored `data/outputs/phase7_validation.json`.

`record_review.py` records an append-only review and audit event from the command line, or use the optional local FastAPI dashboard. For example: `python scripts/record_review.py --signal-id <id> --reviewer "Your Name" --decision needs_more_evidence --notes "Need audio-linked excerpts"`. The dashboard shows signal direction/score, raw and standardized feature values, effective weights, evidence excerpts, warnings, validation results, and review history. Its form supports approved, modified, rejected, needs-more-evidence, and insufficient-data decisions. Run it bound to localhost only; this MVP has no user authentication and is intended for a trusted local machine.

#### Upload a call and prepare an annotation batch

The local organizer page captures company, ticker, fiscal quarter, call date, source URL, and licensing/usage notes before it accepts a call recording. It creates linked `Company`, `EarningsCall`, `DataSource`, and `AudioFile` records. An optional PDF, TXT, JSON, VTT, or SRT transcript is parsed into linked `Transcript`, `TranscriptSegment`, `Speaker`, `AnalystQuestion`, and `ManagementAnswer` records; timestamped formats preserve their cue times. It then lets an organizer listen to the recording, mark intervals they believe contain management speech, and export an anonymous reviewer ZIP. It standardizes supported audio (WAV, MP3, M4A, MP4, AAC) to mono 16 kHz WAV. Audio uploads are limited to 250 MB, transcripts to 25 MB, and calls to three hours. Reimporting the same ticker, quarter, and date is rejected as a duplicate. No API key or cloud service is used.

The organizer API limits batches to 50 selected intervals and 100 extracted clips, rejects unsupported, empty, oversized, or unreadable audio, and removes partial files after failed uploads. Reviewer ZIP contents exclude the private key and upload metadata. If ratings are submitted through the local API and later corrected, the latest per-reviewer ratings remain easy to read while prior submissions are retained in the private `ratings.json` history. The app remains a trusted-local-machine prototype; it has no user authentication or access control.

Start the dashboard and open `http://127.0.0.1:8000/prepare`:

```bash
pip install -e '.[api]'
python scripts/run_dashboard.py
```

Upload the call, optionally enter a private organizer label, then play the audio and mark management-only intervals. Use pseudonymous speaker codes (for example, `voice_1`) to group intervals. The tool slices the selected ranges into short clips and downloads a ZIP for reviewers. Reviewers rate vocal delivery offline and return their JSON; use the existing `merge_voice_annotations.py` workflow to combine their responses. The private key linking clips to call, speaker code, and timestamps stays in the local batch directory and is not included in the ZIP.

The interval selection is manual: this page does not identify speakers, transcribe the call, or verify that a selected voice belongs to management. Organizer labels are explicitly marked as unverified. Audio can reveal context even when metadata is removed. Uploads and reviewer batches are stored under ignored `data/processed/` and `data/outputs/` paths. Keep the service on localhost; it has no authentication and is not designed for internet exposure. Obtain appropriate rights to store, clip, and share call audio.

### Supplied SPSS vocal-confidence features

The repository-root `data-all.sav` contains 600 labeled utterance rows and acoustic feature columns, covering 20 speakers in two experiments. It includes six listener rating fields and `avgRating`, which matches their row mean. `train_voice_uncertainty.py` trains a tabular baseline for listener-perceived vocal uncertainty (`6 - avgRating`) using pitch contour, relative energy, speech rate, silence fraction, and voiced fraction. It excludes transcript, prompt, identity, gender, and speaker self-rating features. Validation holds out entire speakers in grouped folds and compares a ridge model and extra-trees model against a training-mean baseline, selecting by grouped out-of-fold MAE. It writes a report and a local model artifact. This is not an end-to-end audio model, and lab elicitation is not the same domain as executive earnings-call speech. Check the source corpus terms before broader or commercial model use.

```bash
pip install -e '.[research]'
python scripts/train_voice_uncertainty.py
```

To collect ratings on aligned management audio, create a small anonymous clip batch and export a shareable, offline ZIP:

```bash
python scripts/create_voice_annotation_batch.py --call-id nvda-fy2027q3-20261117
python scripts/export_voice_annotation_bundle.py --batch-id <batch_id>
```

Send the generated `data/outputs/voice_annotation_<batch_id>.zip` to each reviewer. They extract it, open `annotate.html` offline, rate perceived vocal uncertainty from 1 (very certain) to 5 (very uncertain), and return their downloaded JSON file. The ZIP uses identical anonymous clip IDs for every reviewer and contains no ticker, transcript, date, speaker label, or market data. Once all JSONs are collected, merge them with:

```bash
python scripts/merge_voice_annotations.py --batch-id <batch_id> \\
  --ratings-file /path/to/reviewer1.json --ratings-file /path/to/reviewer2.json
```

The merger checks batch/clip IDs, ratings schema, and rating ranges, then writes per-clip means, spread, and pairwise agreement under the private batch folder. Its report now states whether every clip has at least three usable independent ratings; a successful merge alone does not mean the planned pilot coverage is met. For agreement to be meaningful, send the *same exported ZIP* to every reviewer. Creating a separate batch per reviewer generates unrelated anonymous clip IDs and cannot produce paired agreement or a consensus target. Each new batch records the `vocal_delivery_uncertainty_v1` rubric version; training refuses to combine batches with different rubric versions and marks older unversioned batches as `legacy_unknown`. The private `private_key.json` maps anonymous IDs back to call, turn, and transcript speaker labels; do not share it with raters. This first batch has 18 clips from one call and only three transcript-labeled voices. Audio-to-speaker identity has not been voice-verified and speech content may itself reveal context. Treat the batch as a workflow pilot, not model-training evidence.

### Sourcing agent: earnings-call audio for more companies

`source_earnings_calls.py` finds public podcast feeds that replay a company's own earnings calls, so the project can collect more executives than NVIDIA alone. For each ticker it:

1. **Searches and judges (agent loop).** An LLM gets the goal "find genuine earnings-call replay feeds for <company>" and four tools: `search_podcasts(query)` (the free Apple Podcasts search API, no key), `read_feed(url)`, `accept_feed(url, reasoning, episodes)` and `finish(notes, rejected)`. It chooses its own queries and retries with other wording, capped at 8 tool calls per company. `read_feed` returns the feed description, publisher and the 20 newest episodes (title, date, duration, size, description), and the LLM picks up to `--max-calls` episodes (default 6) with a fiscal quarter and reason for each. It must reject AI-generated summary shows (e.g. "Beta Finch"), news or commentary podcasts, multi-company shows and feeds for other companies. `read_feed` only opens feed URLs that search returned, and feed text is treated as untrusted data.
2. **Validates deterministically.** Code checks every chosen episode: the URL must come from that feed, use HTTPS, and not be listed above 250 MB. Episodes whose date contradicts quarter order are flagged `date_anomaly`. A feed with fewer usable episodes than requested is noted in the summary.
3. **Downloads and checks.** Downloads reuse the Podscan importer's safeguards (`.part` file, atomic rename, 250 MB cap, SHA-256). Each call gets `Company`, `EarningsCall`, `DataSource` (provider `itunes_search_public_rss`, URL, retrieval time, hash, usage notes) and `AudioFile` rows. The existing audio checks (16 kHz mono, duration, silence, clipping) run on every file, and the measured length is checked against 20-150 minutes because many feeds publish no durations. Whisper runs only on each company's newest call unless `--transcribe-all` is given. Its timestamped transcript and per-segment acoustic features are persisted in SQLite; speaker identity remains unknown and linguistic/Q&A features are not inferred from an audio-only transcript.

Without `ANTHROPIC_API_KEY`, the same loop runs on deterministic rules: two fixed queries, then accept a feed only if its title names the company or ticker, at least two recent episodes are titled as quarterly earnings calls, and no summary/news marker words appear. Tests and keyless runs need no key. The model is `models.llm_model` in `configs/signal_config.yaml` (default `claude-haiku-5-5`); set `models.llm: none` to force rules.

```bash
pip install -e '.[llm]'                    # only needed for the LLM path
export ANTHROPIC_API_KEY=...               # optional
python scripts/source_earnings_calls.py --dry-run KO:Coca-Cola JPM:"JPMorgan Chase"
python scripts/source_earnings_calls.py KO:Coca-Cola JPM:"JPMorgan Chase" CAT:Caterpillar \
  JNJ:"Johnson & Johnson" WMT:Walmart CVX:Chevron
```

`--dry-run` prints candidates and decisions and writes nothing. A full run writes `data/outputs/sourcing_summary_<time>.json` with tickers tried, every agent step (tool, input, result summary), feeds found, accepted and rejected feeds with reasons and rule-check evidence, selected episodes, downloads, quality results and `usable_tickers`. Accepted feed snapshots go to `data/raw/sourcing/feeds/` and audio to `data/raw/sourcing/audio/<ticker>/`; all are ignored by Git.

`AgentRun.call_id` must point to a real `EarningsCall`, and no placeholder calls are created. Search, feed-reading and judgement steps for feeds without an imported call are therefore recorded **only in the summary JSON**. Each imported call gets AgentRuns for its feed judgement, every download attempt (including failures and retries, bounded by `processing.max_retries`), the quality check and transcription. Transcription and acoustic-feature storage are attempted separately; if feature extraction fails, the download/transcription remains recorded and the summary exposes the feature error.

Limitations: feed availability varies by company and over time (for example, no genuine Exxon Mobil feed was found, and Delta returned only multi-company or summary shows). The Castify feeds found so far list about the 8 most recent calls and publish no durations or sizes. Fiscal quarters come from episode titles, and publication dates are not verified call times. Rights stay with each publisher: check licensing and usage terms before any use beyond a local research copy. LLM and rule judgements can be wrong, so review the summary before using the audio. Speaker identity is still unverified.

### Q&A speaker-labeling agent: executive answers only

`label_qa_speakers.py` runs on a sourced call's Whisper transcript so annotation clips come only from executives answering questions. For each call it:

1. **Finds the Q&A start.** If the episode description (read from the saved feed snapshot) has a chapter such as `21:15 Q&A: Dara Mohsenian (Morgan Stanley)`, that time is used and confirmed against the nearest operator transition in the transcript (`chapter_marker`). Otherwise the LLM searches the transcript and sets the start with a quote that code checks against the segment (`llm_transcript`). Without a key, a rule takes the first transition after the first two minutes (`rules_transcript`). The method and evidence are stored.
2. **Labels every Q&A segment** as operator, analyst, executive or mixed, naming the executive when identifiable. The LLM works in a capped loop (16 tool calls) with `read_segments`, `search_transcript`, `set_qa_start` (only without chapters), `label_segments` and `finish`. Code rejects labels outside Q&A or with unknown roles, and maps executive names to the description's participant list; an unknown name becomes `unidentified_executive`. If no participants are listed, a self-introduced first name is kept as `Name (unlisted)`. Each label carries the segment's first three words, and labels that do not match their segment are rejected; if the evidence quotes in one labeling call mostly match other segments, the whole call is rejected as an index offset so the model can redo it. Array inputs sent as JSON strings are parsed, and unusable inputs return an error to the model. Segments the LLM leaves unlabeled get rule labels.
3. **Builds executive-answer intervals.** Consecutive executive segments from the same speaker are joined. Investor-relations speakers, segments with operator handoff phrases, segments past the audio end, and the first and last segment of each run (Whisper segments of about 5 seconds often straddle a speaker change; `--edge-segments`) are dropped. One second is trimmed from each end, and intervals shorter than 8 seconds are discarded. Each interval has a pseudonymous `speaker_code`, the private speaker label, confidence (lowest segment), method and `review_status: unverified`.

Without `ANTHROPIC_API_KEY` the rules work turn by turn. Operator phrases start a turn. The analyst speaks until the executive thanks them by name (the name the operator just introduced) or, failing that, until the last nearby question mark. Possible follow-up questions inside an answer are marked `mixed`. Rule labels are always computed, so an LLM run also reports LLM-vs-rules agreement on segment roles. By default, intervals from an LLM-labeled call use only segments that the LLM labeled and both the LLM and the rules call executive (`--allow-disagreement` turns this off); the review file lists intervals with speaker or role disagreements to hand-check first. `--replay` re-validates the LLM tool calls recorded in a call's existing labels file with the current code, without an API call.

```bash
python scripts/label_qa_speakers.py --ticker KO --ticker NEE          # newest transcribed call per ticker
python scripts/label_qa_speakers.py --call-id ko-fy2026q3-20261027 --dry-run
python scripts/create_voice_annotation_batch.py \
  --intervals-file data/processed/ko-fy2026q3-20261027_qa_labels_v1.json \
  --intervals-file data/processed/nee-fy2026q3-20261021_qa_labels_v1.json --clips-per-speaker 6
python scripts/create_voice_annotation_batch.py --call-id nvda-fy2027q3-20261117 --qa-only
```

Outputs are `data/processed/<call_id>_qa_labels_v1.json` (segments, intervals, every tool step, code-computed tool counts, agreement) and a hand-check table `data/outputs/<call_id>_qa_review.md` listing each interval's speaker, times, confidence, and first and last transcript line. Each call gets AgentRuns for Q&A-start detection and labeling; a failed LLM attempt is recorded before the rules run. The `intervals` list matches the `/prepare` batch request (`start_time`, `end_time`, `speaker_code`). Repeated `--intervals-file` arguments build one batch across calls and companies with `--clips-per-speaker` capping each speaker; by default the batch script rebuilds each file's intervals with the agreement filter (`--allow-disagreement` uses the file's intervals as written); call ID, company and label method appear only in the private key. `--qa-only` restricts the existing transcript path (NVIDIA) to `management_answer` segments; without it nothing changes. Labels are not written to `TranscriptSegment`, so they cannot reach executive baselines.

Limitations: labels are unverified until a person checks the review file and listens to clips. Speaker identity comes from text cues, not voices. In a rules-only check of the KO and NEE Q3 2026 calls, 16 of 18 intervals began and ended with executive speech by transcript text; one still ended with an analyst's follow-up and one was attributed to the wrong executive. Rules name few executives (`unidentified_executive` groups several voices), which limits per-speaker clip caps. With `claude-haiku-5-5` on the same calls, role agreement with the rules was 0.62 (KO) and 0.45 (NEE); most disagreements are segments the LLM calls executive and the rules call mixed or analyst, and neither side has been checked against a human labeling. Episode chapters and participant lists are publisher-provided and can be incomplete; the KO chapters omit the last questioner.

### More calls and executive-answer features

Every call in a company's feed (not just the newest) can be downloaded, transcribed and labeled, then reduced to per-call features of executive Q&A answers only:

```bash
python scripts/source_earnings_calls.py KO:Coca-Cola MSFT:Microsoft --max-calls 20 --skip-transcription
python scripts/transcribe_calls.py                     # Whisper base, about 2 min per hour of audio on an M2 Pro CPU
python scripts/label_qa_speakers.py --ticker KO --ticker MSFT --all-calls --skip-existing   # rules only; add --llm to use the API
python scripts/export_answer_features.py --unit company   # -> data/processed/answer_features/answer_features_company.csv
```

`transcribe_calls.py` processes calls without a transcript round-robin, newest first per company, so an interrupted run still leaves recent calls for every company. `label_qa_speakers.py` now uses rules unless `--llm` is passed.

`export_answer_features.py` writes one row per call (`--unit company`, all executive answer speech pooled) or per named executive (`--unit executive`), keyed by `call_id`:
- Voice, after normalizing each interval's gain so re-encoding does not shift levels: `pause_rate` (pauses per minute), `mean_pause_seconds`, `speech_rate` (words per minute of non-pause time), `pitch_mean_hz` (median), `pitch_variability_st` (robust spread in semitones), `energy_variability_db`. Raw loudness and silence fraction are left out.
- Language: `hedges_per_100_words` (fixed list in `features/qa_language.py`), `numeric_questions_unanswered_share` (number-seeking analyst questions whose answer has no number), `question_answer_overlap` (content-word Jaccard).
- Controls: answer seconds and words, call length, silence fraction, audio warning count, label method.

It also writes every question/answer exchange to `data/processed/answer_features/<call_id>_exchanges_<unit>.json` and a readable report to `data/outputs/<call_id>_answer_insights_<unit>.md`, with two rule-based insights and their supporting sentences:
- **Topic shift:** the topics the analyst asked about (from a fixed financial topic list, plus the question's key terms), the share of answer words in sentences touching them, the adjacent topics the rest of the answer covers, and on- and off-topic example sentences. The call-level column is `on_topic_share`.
- **Certainty framing:** each answer sentence is counted as conditional ("may", "if", "subject to", "visibility is limited"), hedged ("I think", "probably"), committed ("we will", "we are confident", "on track"), mixed (conditional and committed) or plain, with the matched phrases and examples. Call-level columns: `conditional_sentence_share`, `hedged_sentence_share`, `committed_sentence_share`.

These describe wording only; they are not a deception or evasion score.

Limitations: Castify feeds list participants for only the newest 1-2 episodes per company, so older calls cannot be attributed to named executives from text; `--unit company` therefore mixes whoever answered. In rules-only mode analyst questions are often missed on calls without participant lists, which leaves the question-based language features sparse; when the rules label the start of an answer as analyst speech, that text ends up in the question. The pitch tracker is a coarse autocorrelation estimate (20 frames per second of audio) and pitch values are approximate. The CSV joins to the volatility study by `call_id`; that study currently reads acoustic features for transcript-aligned management turns from SQLite.

## Architecture and project layout

```text
Providers → ingestion → raw storage → audio/transcript processing
          → feature agents → historical baselines → signal engine
          → evidence and validation → human review
```

`configs/` holds signal settings. `data/fixtures/` contains versioned synthetic inputs; `data/raw/`, `data/processed/`, and `data/outputs/` are local working directories. `src/earnings_signal/` contains configuration, database models, schemas, and module boundaries for later pipeline stages. `tests/` contains unit and integration checks. `scripts/` contains CLI entry points. Empty module directories are intentional extension points.

The 19 database tables are: `Company`, `EarningsCall`, `DataSource`, `AudioFile`, `Transcript`, `TranscriptSegment`, `Speaker`, `AnalystQuestion`, `ManagementAnswer`, `LinguisticFeature`, `AcousticFeature`, `HistoricalBaseline`, `ContradictionFlag`, `Signal`, `EvidenceSpan`, `AgentRun`, `ValidationResult`, `HumanReview`, and `AuditLog`. All have IDs and creation/update timestamps. `stable_id()` generates repeatable UUIDs for source-keyed entities. Source records capture provider, URL, local path, MIME type, collection time, content hash, quality, and usage notes. Foreign keys link calls, sources, segments, evidence, and review history. The schema uses portable SQLAlchemy column types and has an initial SQLite Alembic migration; PostgreSQL migration behavior has not yet been verified.

## Implementation plan and phase gates

Each phase ends with passing tests, a runnable local example, sample output, assumptions, and limitations before moving on.

1. **Foundation — complete:** package, configuration, schema, typed contracts, synthetic fixture, documentation, and tests.
2. **Transcript pipeline — complete:** provider interfaces; local text/JSON/timestamped/PDF import; normalization while preserving original text; prepared/Q&A detection; speaker turns; question/answer links; uncertainty flags; real NVIDIA PDF import.
3. **Audio pipeline — complete:** local WAV/MP3/M4A conversion to 16-kHz mono PCM; duration, silence, RMS, peak, and clipping checks; timestamped clips; waveform, spectrogram, and timestamped speaker-turn plots; mock transcription and local Whisper base adapter. Diarization falls back to transcript labels or unknown.
4. **Features — complete:** structured local-rule Q&A output, cautious inconsistency flags, per-segment and text-aligned speaker acoustic measurements, exact quote verification, quality-aware storage, and timestamp-alignment checks. No quote or timestamp is invented.
5. **Baselines — complete:** prior-call, executive-level feature histories, z-scores, role and quality checks, and explicit insufficient-history flags. Three older NVIDIA PDFs supply retrospective linguistic history; their as-of availability remains unverified.
6. **Signal — research prototype:** a transparent aggregation prototype and report path exist, but the combined language/audio signal has not been validated against future returns. The earlier score is marked superseded; no current direction is supported.
7. **Validation and review — initial implementation complete:** as-of source checks, offline chronological return evaluation, review decisions, audit events, a local signal dashboard, and an organizer UI for uploading calls, optional transcripts, and anonymous audio-rating batches. No return observations are currently available, and the dashboard is local-only without authentication.
8. **Optional integrations:** SEC/EODHD/Yahoo adapters, hosted LLMs, and broader provider support remain open. Local Whisper and optional offline pyannote interfaces exist. Expanding speaker-verified transcript coverage and acoustic feature reliability remain open.

## Planned provider and agent contracts

`TranscriptProvider`, `AudioProvider`, `MarketDataProvider`, and `EarningsCalendarProvider` interfaces exist, with local-file transcript/audio and mock market/calendar implementations. Transcript import records source lineage and segments in a transaction; feature runs write `AgentRun` records with versions, input/output references, times, confidence, and errors. The call workflow moves from downloaded/segmented through quality checked or features extracted, then pending review; human decisions can set approved/rejected, and failed as-of validation is recorded. Provider sourcing has bounded retries. Some individual processing steps still need broader retry and failure-injection coverage. Agents append versioned records rather than overwriting unrelated outputs.

To add a provider, implement the relevant interface, register it by name in configuration, preserve source lineage and licensing notes, and add fixture-based contract tests. To replace the LLM or transcription model, implement the same typed input/output contract, select it in `configs/signal_config.yaml`, and record the model version. Whisper base is implemented as a local optional adapter; an external LLM is scheduled for later phases.

## Signal methodology

The research question is whether deviations in interpretable linguistic and acoustic features from an executive's own historical behavior add information about future company performance. Candidate features include hedging, evasiveness, unanswered questions, potential contradictions, pauses, speaking rate, pitch variation, and vocal energy. Evaluate transcript and audio feature groups both separately and together. Estimate or choose direction and thresholds on development data, then freeze them before chronological out-of-sample evaluation; do not assume uncertainty is always negative. The former composite treated generic acoustic deviation as concerning without evidence and combined feature types without a validated mapping to performance. Missing features, insufficient history, and data-quality problems must remain visible rather than silently contributing zero.

Linguistic features measure hedging, directness, unanswered questions, repetition, deflection, and topic avoidance in Q&A. Contradiction flags identify *potential inconsistencies* between prepared remarks and answers with quotes and timestamps when available. Acoustic features describe rate, pauses, pitch, energy, and reliable voice measures; they are communication patterns, **not proof of deception**. Every quoted evidence span must match stored transcript text and valid offsets. Transcription, speaker identification, acoustic features, and overall signal confidence are reported separately. Confidence represents data and evidence quality, not a guarantee of correctness.

For a feature and executive, the implemented baseline uses only earlier eligible calls: `z = (current - historical_mean) / historical_std`. At least `baseline.minimum_observations` prior call values are required. Zero variance, missing values, role changes, uncertain speaker identity, and audio-quality shifts yield explicit quality flags. The live company-level direction and score remain gated until features are calibrated and evaluated out of sample.

Historical validation is an **offline research module** and the ultimate test of the combined signal. It can join past signals to 30/60/90-day forward returns, use chronological splits with horizon embargoes, compare with training-mean return and majority-direction baselines, and report sample size, correlation and paired-MAE intervals, significance, missingness, and out-of-sample metrics. Confidence intervals and correlation p-values use a reproducible moving-block bootstrap over contiguous event dates; calls on the same date stay together, and the block length scales with the return horizon and observed spacing between event dates. P-values use a centered-bootstrap null approximation. Reports preserve raw p-values and add Benjamini–Hochberg q-values across the tested horizons and feature families for each outcome. The validator withholds bootstrap inference when fewer than three distinct contiguous date blocks can be resampled, rather than returning a degenerate interval or p-value. These procedures approximate time dependence and remain exploratory, especially with few event dates; they do not replace larger, independent validation samples. Optional benchmark-excess returns can be generated from the same local price file and are evaluated separately. Human ratings can help assess whether acoustic features capture perceived vocal uncertainty; they are not a substitute for testing whether the full signal relates to future returns. Future returns must never enter live feature extraction or inference. There is no portfolio sizing, execution, or autonomous investment decision logic.

## Data sources, review, and limitations

The local fixture is fully synthetic. Real transcript and audio sources may have different licenses, access terms, timestamps, and correction policies. The Podscan public-RSS importer records origin, retrieval time, hash, and usage notes; SEC filings, company webcasts, data vendors, and scraped pages are not interchangeable. No paid API is used.

Review decisions are approved, modified, rejected, needs more evidence, and insufficient data. Each decision includes reviewer, time, notes, and an audit event. Reports expose evidence and warnings before a reviewer acts. Source audio and transcripts may contain personal or proprietary information; local files and database should be access controlled, credentials kept in environment variables, and externally sourced records retained only under permitted terms. `.env` and working data are ignored by Git.

To reproduce a historical signal, retain the original source hashes and collection times, call ID, configuration hash, model/code versions, agent runs, evidence spans, and the set of earlier calls used for baselines. Each research-batch manifest records source hashes and collection/publication times, baseline IDs and statistics with their source call IDs, signal IDs and score versions, agent-run references, dependency versions, model hashes when local models are used, and code/configuration hashes. The runner can replay its stored local call inputs, but does not archive source files, a dirty worktree, or an immutable Python environment; preserve those separately for exact historical replay.

## Current limitations

- The Phase 7 validation and local review path is implemented. Historical performance remains unevaluated until a suitable local returns dataset is supplied. The dashboard is a local MVP without authentication; the JSON evidence contains text excerpts, while precise audio-linked evidence is unavailable for the corrected historical PDFs.
- Podscan's RSS MP3 links are publicly downloadable, while its visible Q2 transcript is still processing. Twenty-seven eligible recordings have local Whisper transcripts, but only three earlier calls have participant-labeled transcripts suitable for executive baselines. [Podscan's REST API documentation](https://help.podscan.fm/en/article/using-the-rest-api-to-fetch-podcast-episode-data-5f4wyv/) describes account-gated API access; no API key or paid call is used.
- Alembic migrations cover the SQLAlchemy schema, including the separate experimental-score field. Existing unversioned databases must be backed up and explicitly adopted only after the known-schema check passes; the initial schema is then upgraded to the current revision.
- The synthetic WAV is non-speech. The current retrospective baseline has only three earlier speaker-labeled calls; source collection postdates the target call, voice identity is not verified, and the signal cannot establish predictive power.
- The current NVIDIA signal is unavailable because its feature combination and as-of evidence are not valid for evaluation. The old neutral score is marked superseded in the dashboard and retained for audit only. No out-of-sample return result is available.

## Team handoff: remaining work

This is a working research prototype, not a production scoring system. The goal is to test whether consistent, evidence-supported language and voice features can help distinguish future company performance on unseen calls. Human ratings help check acoustic constructs such as perceived vocal uncertainty; future returns are the separate outcome for evaluating the overall signal. A market move after one call is not a ground-truth label for vocal uncertainty: it can reflect guidance, new information, market conditions, or events unrelated to the call.

### Current state and what teammates can use today

- The source project is in `earnings-call-signal/`. It installs as a Python package and uses SQLite locally. The repository-root `data-all.sav` is user-supplied training data and is deliberately not part of the source-code commit; each teammate must receive it through an approved private channel if they are authorized to use it.
- A single-person local signal/review dashboard is available with `python scripts/run_dashboard.py`. `/` shows stored signals; `/prepare` registers a call, optionally imports a transcript, and prepares blinded audio-rating batches. Run a selected uploaded call through local checks and features with `python scripts/run_research_pipeline.py --call-id CALL_ID --process-calls`; add `--transcribe` to run the already-downloaded local Whisper checkpoint.
- The organizer selects management intervals manually and uses pseudonymous voice codes. This is not automatic transcription, diarization, or verification of speaker identity.
- Reviewer bundles work offline. Every reviewer should receive the same ZIP for a batch and rate clips independently. The organizer receives each exported ratings JSON and merges them with `scripts/merge_voice_annotations.py`.
- The private mapping file in `data/processed/voice_annotation_batches/<batch_id>/private_key.json` must stay with the organizer. It contains the call and timestamp mapping and must not be committed or sent with reviewer bundles.
- Signal generation currently gates the direction and score because the combined features, as-of data, and relationship to future performance have not been validated. The NVIDIA neutral score is superseded; it should not be used as a result or as a training label.

### Recommended work, in priority order

#### 1. Make team annotation reproducible

Use one coordinator to create each batch, distribute the exact same ZIP to all annotators, and collect one JSON per annotator. Store working exports in an access-controlled team folder, not Git. Agree on a short annotation protocol before rating: rate perceived vocal uncertainty from 1 (very certain) through 5 (very uncertain), focus on delivery rather than what the speaker says, mark poor/unratable audio, and avoid trying to identify speakers. Record the annotator code and batch ID. Do not share the private key.

First useful pilot: annotate 30–50 clips from several calls, with at least three independent reviewers per clip. Include multiple executives, Q&A and prepared remarks, clean and difficult audio, and a few repeated clips to measure reviewer consistency. Inspect rating distributions, missingness, audio-quality flags, and pairwise agreement before training. Treat low agreement as a measurement problem to solve, not a reason to average away disagreement. After the organizer receives the exports, merge and evaluate them with:

```bash
python scripts/merge_voice_annotations.py --batch-id batch_<id> \
  --ratings-file reviewer_a.json --ratings-file reviewer_b.json --ratings-file reviewer_c.json
python scripts/train_annotated_voice_uncertainty.py --batch-id batch_<id> --batch-id batch_<another_id>
```

The evaluator reads the local private mapping only to group clips by call, aggregates only clips with at least three good ratings, and extracts audio-only features. It holds out complete calls in grouped folds, weights training calls equally, and compares a ridge model with an equally weighted training-mean baseline. It reports both call-weighted and clip-weighted errors. At least three calls are required to report evaluation; `--fit-final` creates an explicitly research-only model artifact only when at least five calls are present. Do not expose the private key or merge artifacts through a public interface.

#### 2. Improve the organizer and reviewer workflow

The `/prepare` page collects call metadata, creates standard company/call/source/audio database records, optionally parses an uploaded transcript, checks for duplicate calls, and displays a compact waveform. Organizers can drag across the waveform to set interval bounds, edit or remove saved intervals, and use `[` / `]` / `A` keyboard shortcuts to mark times and add intervals. Draft intervals and clip settings save beside the local call; the draft index supports resuming after a page reload. The local batch index shows clip, rating, reviewer, submission, ZIP, and merge status plus inter-rater agreement when merged; it omits the private call and speaker mapping. Saved transcript word-time alignment review remains a future improvement. Accepting a transcript does not verify its identity or alignment with the uploaded audio.

For multi-person teamwork, decide where the coordinator stores source audio, private keys, reviewer ZIPs, and returned ratings. The current app is local-only and has no accounts or shared database; it is not a collaborative web service. Do not expose it to the public internet. If a shared deployment is needed, first add authentication, authorization, encrypted storage, audit trails, retention controls, and a deployment review.

#### 3. Add annotation workflow tests and safeguards

Integration tests cover upload format, size, and duration rejection; corrupted-audio cleanup; interval overlap, range, and exact clip boundaries; clip-count limits; waveform output; reviewer ZIP exclusion of organizer labels, filenames, source paths, URLs, dates, transcript text, and private keys across all archive contents; invalid and duplicate ratings; revision history; and audited speaker identity review with signal invalidation. The offline merge CLI reports ordinal quadratic-weighted kappa, rank correlation, rating distributions, quality counts, and per-clip missingness; tests cover agreement calculation and duplicate submissions. Tests use synthetic audio and temporary directories; real audio metadata and annotator agreement still require human review.

#### 4. Validate component features and acoustic labels

The `train_voice_uncertainty.py` baseline uses hand-computed tabular acoustic features from `data-all.sav` and listener ratings. Its speaker-held-out validation is preferable to a random row split, but the source is lab speech, not earnings calls. Use it only as an initial baseline for the acoustic subproblem. `train_annotated_voice_uncertainty.py` now builds a separate earnings-call clip dataset from merged reviewer ratings and evaluates it with complete calls held out. This does not establish speaker-held-out generalization because the organizer's pseudonymous voice codes are not verified across calls. Continue comparing call-held-out results with simple consensus baselines and assess performance by audio quality and speaking context. Freeze the feature list and split before reviewing the holdout. Separately specify and evaluate transcript features; human voice-uncertainty ratings are not the target for the whole combined system.

Do not use returns to claim that an acoustic model measures perceived vocal uncertainty. Do use returns as the eventual offline outcome for the combined research signal. Define event windows, controls, benchmarks, and statistical tests in advance; prevent leakage; use chronological and call/company-aware splits; and report null or negative findings alongside positive ones.

#### 5. Improve audio/transcript alignment and speaker attribution

Current historical audio mostly has Whisper transcripts without verified participant identities. An optional offline pyannote provider assigns anonymous voice clusters to well-aligned Whisper segments, leaving person and role unknown. The local dashboard lets a reviewer listen to turns, verify a speaker name and role, and correct turn-level transcript/audio boundaries. Timing corrections recalculate that turn's acoustic features, supersede the old feature rows and signals, and record the before/after values and reviewer in the audit log. Audio-only unknown clusters can receive a reviewed role; changing an existing Q&A speaker role requires correcting and reprocessing the transcript first. Identity changes invalidate existing signals; rerun baselines and signal generation afterward. Remaining work includes comparing cluster assignments with transcript speaker labels on manually checked samples and adding word-level alignment review; current human timing review confirms turn windows only. Track transcription confidence, speaker confidence, acoustic-feature quality, and voice-model uncertainty separately. Do not use low-confidence or misaligned segments in executive baselines.

#### 6. Build and evaluate the combined research signal

Define the signal unit (executive turn, Q&A section, prepared remarks, or whole call) and how executive-level features become a company-level score. Start with transparent linguistic-only, acoustic-only, and combined baselines. Test whether the combined signal adds out-of-sample information beyond simple baselines using time-based splits and appropriate controls. Choose direction thresholds on development data, quantify uncertainty and data quality, show transcript/audio evidence, and preserve human review. Do not imply the signal detects lying or guarantees a return.

#### 7. Complete data lineage and research validation

The historical evaluator and batch baseline/signal runner are implemented, and the runner writes a provenance manifest. Newly uploaded calls can run through local audio checks and transcript features before signal generation:

```bash
python scripts/run_research_pipeline.py --call-id CALL_ID --process-calls
python scripts/run_research_pipeline.py --call-id CALL_ID --process-calls --transcribe
```

The second command requires the local `data/models/base.pt` Whisper checkpoint. It does not download a model. For audio-only calls, optional local pyannote diarization is available via `--diarization-model PATH`; clusters remain anonymous and roles unknown. A source transcript is parsed and analyzed for linguistic features even when Whisper is not enabled. `--replay-local-inputs` replays only stored NVIDIA Podscan audio and the local transcript catalog; it does not discover or download new calls and does not cover every provider. No returns CSV is bundled and no predictive result is established. Source licensing and retrieval timestamps still need review for each provider. A code hash fingerprints but does not archive a dirty working tree, so preserve the matching code to replay it. The initial Alembic migration and safe database adoption path now exist; add and test a revision for every later schema change. Keep future returns confined to offline evaluation.

### Suggested ownership split

These workstreams can proceed independently once the team agrees on the annotation protocol:

| Workstream | Deliverable | Depends on |
| --- | --- | --- |
| Annotation operations | Protocol, reviewer roster, first multi-rater batch, agreement report | Organizer UI and shared approved file location |
| UI and upload polish | Metadata, waveform selection, saved drafts, batch history | Existing local FastAPI app |
| Model evaluation | Speaker/call-held-out baselines and error analysis | Merged human ratings and authorized `data-all.sav` access |
| Transcription/diarization | Verified speaker/time segments on a sample of calls | Local call audio and manual validation |
| Research validation | Leakage-safe return dataset and evaluation plan | Stable signal definition and permitted market data |
| Platform readiness | Auth, migrations, storage policy, deployment controls | Product decision to move beyond a trusted local workflow |

### Contribution and handoff checklist

1. From `earnings-call-signal/`, create a virtual environment and install `requirements.txt`. Install the `transcription` or `diarization` extra only if you need those local model adapters.
2. Use a copy of the database and working data for experiments. `data/processed/`, `data/outputs/`, `.env`, source recordings, transcript PDFs, annotation private keys, and model artifacts should remain local or in approved private storage; do not force-add them to Git.
3. Before changing the signal, write down the target label, grouping/split strategy, exclusions, and metrics. Keep experiments reproducible and report negative results.
4. Add focused tests alongside new behavior, then run the suite with `python -m pytest -q` before submitting a PR. Existing fixture tests require no API keys; Whisper model weights and provider integrations are optional.
5. In the PR description, state what changed, commands run, data used, known limitations, and whether the change affects existing stored records. Never claim predictive performance from the current small/retrospective sample.
# Ticker-in research workflow

The local dashboard now includes `/research`, a ticker-in workflow for discovering
public podcast feeds, importing recent call audio, checking/transcribing recordings,
extracting the existing transcript and acoustic features, and leaving reviewable
artifacts. Start it with `python scripts/run_dashboard.py`, then open
`http://127.0.0.1:8000/research`. It is intentionally bound to localhost.

The research page defaults to one call, shows live step output, prevents duplicate
runs for a ticker while one is active, and presents per-feature current values,
historical comparisons, Q&A evidence, and data-quality notes. The ticker workflow
uses clearly labeled retrospective source availability and transcript-name matching
to make descriptive comparisons available when sources were collected after the call
and voice identity is unverified. These are exploratory descriptions; no composite
score or company direction is generated in that workflow.
Local Whisper can take several minutes per long recording on CPU. A run may finish
with partial status when an old database row points to missing audio; that warning
must be resolved before treating call coverage as complete.

Equivalent CLI:

```bash
python scripts/run_ticker_agent.py NVDA --company-name NVIDIA --max-calls 6
```

The run manifest records discovery and processing steps under `data/outputs/`.
Feed discovery is incomplete and may miss calls. Whisper is local and optional;
`--transcribe-all` requires `data/models/base.pt`. The pipeline preserves source
provenance and quality warnings. Claims should be treated as verified only when a
review artifact links them to exact source evidence; a transcript-only quote check
does not establish that an external business claim is true.

## Exploratory audio-feature / volatility study

The study compares call-level management-turn acoustic features already stored in
SQLite with changes in realized volatility. It does not fit a predictive model and
does not generate positive/negative company directions.

First prepare an authorized WRDS daily price export as described in
[`docs/WRDS_PRICE_EXPORT.md`](docs/WRDS_PRICE_EXPORT.md), then run:

```bash
python scripts/run_volatility_research.py \\
  --prices-csv data/raw/prices/wrds_adjusted_prices.csv \\
  --timing-evidence data/reference/call_timing_evidence.csv \\
  --ticker NVDA
```

`--timing-evidence` is optional, but calls requiring end-time/publication evidence
will remain ineligible without it. Outcome windows start at the first market close
strictly after the call's verified public availability plus the configured processing
latency. For each call the script calculates 20-session pre/post standard deviations
of daily log returns and the same measure on company/benchmark price ratios. It then
reports descriptive Spearman associations between management acoustic feature means
and the change in benchmark-residual volatility. Missing prices, ineligible timing,
and missing features remain explicit. By default, fewer than eight complete calls is
marked insufficient for an association summary; even larger samples require
out-of-sample research before any predictive claim.

Outputs are `data/outputs/volatility_research/volatility_research.json` and `.csv`.
The return/volatility labels are offline outcomes only and must never be passed into
live call processing or feature extraction.

## Callroom trader brief (final demo)

One plain-English page per company and call at `http://127.0.0.1:8000/app`. Search any listed
company. Nothing on the page is simulated: a company whose calls haven't been analyzed yet shows its
SEC figures and an **Analyze** button that runs the repo's agents on its real calls (below). On each
analyzed call's page:

- what matters on the call: the guidance change with quotes from both calls, how many questions got a straight answer, the biggest change from the executive's usual, and the questions management didn't answer;
- the three answers to check first (most dodged, biggest move from the executive's usual voice);
- every question with its verdict and checked quote, plus all voice and word measures for the answer, ranked by how far each moved from that executive's earlier answers, each with a one-line note written by a local Llama model;
- each executive on the call against their earlier calls, topics, SEC results, the stock's reaction, and where every part of the page comes from.

```bash
python scripts/refresh_review_reports.py   # once after pulling: recompute executive comparisons from saved reviews
ollama pull llama3.1:8b                     # once: the model that writes the short notes
python scripts/warm_brief_notes.py NVDA     # pre-write the notes for the latest call (add --all-calls for every call)
python scripts/run_review_app.py            # then open http://127.0.0.1:8000/app
```

The notes are checked before they are shown (16 words at most, every number must match the data,
no guesses about feelings, honesty or the stock) and fall back to a template sentence otherwise.
Without Ollama the page still works with template notes.

Voice measures appear wherever a call's recording was measured (for the NVIDIA transcript library:
FY2026 Q4 through FY2027 Q3, with Prabhav's 11 stored measures plus Rahil's three volume-normalized
ones computed from the recording; for podcast-sourced calls: every answer whose recording was found).
Calls without a measured recording show no voice measures. To rebuild NVIDIA's from the call database:

```bash
python scripts/export_brief_voice.py --db /path/to/earnings_signal.db --audio-dir /path/to/data/processed
```

Answer clips play when the standardized recordings (`*_16000hz_mono.wav`) are in `data/processed`
(or set `BRIEF_AUDIO_DIR`). API: `GET /api/brief/companies?q=`, `GET /api/brief/{ticker}?call_id=`,
`GET /api/brief/{ticker}/notes?scope=answer:<exchange_id>|executive:<name>`, `GET /api/brief/audio/{call_id}/{exchange_id}`,
`POST /api/brief/{ticker}/analyze?max_calls=4` and `GET /api/brief/{ticker}/analyze` (progress).
`POST /api/brief/{ticker}/speakers` with `{"call_id", "exchange_id", "turn", "name"}` names the speaker of one
answer turn on a podcast-sourced call (`"name": null` removes the label).

### Analyze any company

The Analyze button (or the same steps by hand) runs, on this computer:

1. **Find** - Rahil's sourcing agent (`scripts/source_earnings_calls.py TICKER:Name --max-calls 4 --transcribe-all`) searches Apple Podcasts for public earnings-call replay feeds, downloads the newest calls and transcribes them with local Whisper;
2. **Label** - the Q&A labeling agent (`scripts/label_qa_speakers.py --ticker TICKER --all-calls`) finds where the Q&A starts and tags operator, analyst and executive lines;
3. **Judge** - `brief.analyze` re-cuts the Q&A at sentence level (Whisper rows ignore speaker changes), takes analyst names and firms from the operator's introductions and the publisher's episode notes, names the executive answering (see "Who is speaking" below), and scores every exchange with the same Qwen judge and quote check as the transcript library;
4. **Measure** - voice measures per answer from the recording (the audio pipeline's acoustic code plus Rahil's measures), history from the company's earlier sourced calls, and the stock's move from daily closing prices.

Before the first run: `pip install -e ".[transcription]"`, `python scripts/download_whisper_model.py`
(or copy `data/models/base.pt`), and `ollama pull qwen3:8b` with `ollama serve` running (without it the
answers are judged by the keyword rules, and the page says so). Set `SEC_USER_AGENT="Your Name you@email"`
so SEC EDGAR accepts the live figure requests. A new company takes roughly 30-40 minutes the first time
(downloading and transcribing three or four hour-long calls); after that its page loads instantly. Results
go to `data/outputs/review/sourced/` and `data/processed/brief_voice/`. When the transcript library already
has a call, the library's version is shown instead of the podcast one.

How well the podcast path matches published transcripts (`python scripts/validate_sourced_calls.py --ticker NVDA`,
five NVIDIA calls FY2026 Q3 - FY2027 Q3 against the transcript library): 43 of 44 exchanges found (median
answer word overlap 0.92), all 43 firms right, analyst names right on 42 (the other is a Whisper spelling of
an analyst the publisher didn't list). Every one of the 45 answers got a speaker and all 45 are right: 2
named for certain (hand-offs) and 43 best guesses (35 from voice, 7 from whom the analyst addressed, 1 from
the speaker referring to the other executive). With the median pitch and no "other executive" rule, 36 of 45
were named, all right, and 9 were left as "Management". `--processed DIR` points the script at a folder of
labeled podcast calls other than `data/processed`.

**Who is speaking.** A podcast recording doesn't say who is talking, so each answer gets one of three labels:

1. *Named* (certain): someone says the name. A hand-off ("I'll turn it over to Colette", "Harvey, anything to
   add?") names whoever speaks next, and an executive who introduces themselves ("This is Colette.") names
   themselves.
2. *Best guess* (marked "best guess" on the page, with the reason on hover): nothing states it, but something
   points to one person. In order: the analyst addressed that executive by name and this is the first answer;
   the speaker refers to the call's other executive as someone else ("Let me start, and Satya can add", so
   it's Amy Hood); the voice's pitch clearly matches that executive's samples from the company's calls; or only
   one executive is known to be on the call. A guess never names someone the speaker referred to as someone
   else. Pitch is used only when, across the company's calls, pitch matches agree with whom analysts
   addressed by name.
3. *Management*: nothing points to anyone.

Pitch here is each 20-second chunk's 20th-percentile pitch, not its median: on phone-quality audio a low
voice's fundamental is faint and the tracker often lands an octave up. With the median, Satya Nadella's Q&A
answers measured 165-213 Hz against Amy Hood's 205-216, and pitch matches agreed with whom analysts addressed
only 2 of 5 times; with the 20th percentile (122-140 Hz against 180-190) they agree 4 of 4, and the three
answers guessed from "the other executive" agree with the voice as well. Microsoft's five calls now have 1
named answer, 33 best guesses and 3 left as "Management" out of 37.

On a podcast-sourced call, "Who is this?" next to any answer's speaker lets the reader pick the person (or type a
name, or say "not sure"). Labels are saved in `data/processed/brief_speakers/<TICKER>.json` and count as
certain names. Only certain names build a person's usual: a best-guess answer is compared with the guessed
person's usual from answers known to be theirs, and voices of answers left as "Management" aren't compared
with anything. Voice samples for pitch matching likewise come only from named stretches (the episode's chapter
markers for the prepared remarks, hand-offs, introductions and labels), so analyzing a company again after
labeling some answers can improve its guesses.

To redo the judging and measuring for a company already downloaded (after a code update, or to re-judge with
Qwen), without downloading or transcribing again: `python scripts/build_sourced_briefs.py --ticker MSFT`.

Prices: Yahoo Finance daily closes (Stooq as a fallback), cached in `data/processed/prices/`. The window
starts at the last close before the earnings release went out, using the time the company filed the release
with the SEC (8-K, Item 2.02; EDGAR stamps it in UTC, converted to New York time): after the 4 PM close it runs from that day's close to the next; before the open,
from the day before's close to that day's. When the filing time isn't available, it runs from the last close
before the call date to the first close after it. SPY over the same window is the market's move. Descriptive only.

Quarter labels: each call is labeled with the fiscal quarter its company's 10-Q / 10-K says it reported (the
filing period that ended in the 100 days before the call) and the calendar months that quarter spans, e.g.
"Q1 FY2027 (Jul-Sep 2026)" for Microsoft's October 2026 call. When that quarter's own filing isn't in SEC's data
yet (NVIDIA's Q3 FY2027 10-Q wasn't, three weeks after its November 17, 2026 call), the call is labeled with the
quarter after the last one filed, and the page says so. SEC figures on a call's page are for that quarter,
with changes against the same quarter a year earlier and the quarter right before; a fourth quarter, which
companies report only inside the 10-K, is the full year minus the first nine months.
