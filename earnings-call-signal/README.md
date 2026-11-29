# Earnings Call Signal

An evidence-supported, company-level earnings-call research system. **Phases 1 through 5 and the Phase 7 review scaffold are implemented; Phase 6 scoring remains gated pending a defensible vocal-uncertainty measure.** The local pipeline imports NVIDIA sources, processes audio/transcripts, computes exploratory features and retrospective baselines, and produces review artifacts. No API keys or paid services are needed.

## Technology stack

| Component | Choice | Purpose |
| --- | --- | --- |
| Language and packaging | Python 3.11+, `pyproject.toml` | Reproducible local package and scripts |
| Input contracts | Pydantic | Validate configuration, source metadata, speaker turns, confidence, and timestamps |
| Persistence | SQLAlchemy 2 with SQLite | Local records for source lineage, features, evidence, runs, signals, and reviews; portable types allow a later PostgreSQL migration |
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
pip install -e '.[api]'                 # optional local dashboard dependency
python scripts/run_dashboard.py         # open http://127.0.0.1:8000
```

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

The local linguistic agent returns structured JSON with directness, evasiveness, hedging, topic avoidance, a short reasoning summary, exact quote offsets, and confidence fixed at 0.4 to reflect its simple heuristic method. It looks for keyword overlap, hedging and deferral phrases, and whether a numeric question receives a numeric figure. These scores are **exploratory descriptors** and should not be read as a deception or investment judgment. A future LLM adapter must use the same structured schema and pass the exact-quote validator before any evidence is stored.

Acoustic features are computed per timed Whisper segment and again for labeled PDF turns that match Whisper words in order with at least 80% coverage. The reported speaker names come from the PDF labels; no voice model has verified speaker identity. Values include duration, words per minute, speaking rate after measured pauses, pause count/length, long pauses (at least 0.5 seconds), RMS and mean-square energy, and exploratory pitch mean/variance/range from sampled voiced windows. Jitter and shimmer are stored as unavailable because reliable voiced-period tracking has not been implemented. A 0.1-second window below 0.015 RMS counts toward a pause; pauses shorter than 0.2 seconds are excluded. The simple pitch method samples at most 20 short frames per turn and must be validated before it contributes to a signal. Synthetic tone features are marked `synthetic_non_speech`; unknown Whisper speakers are marked `speaker_unaligned`; weak or invalid alignments are marked separately.

### Phase 5 historical baselines

`calculate_baselines.py` computes a per-executive, per-feature mean and sample standard deviation from **one aggregate value per earlier call**. Its z-score is `(current value - historical mean) / historical standard deviation`. The required count and maximum allowable audio-silence change are in `configs/signal_config.yaml`. It uses only earlier calls for the same company, speaker name, and role. A prior transcript and, for acoustic features, its audio must have been collected by the target call date. This conservative cutoff prevents later imports or revised content from silently entering a historical replay; it can also exclude material that was public earlier but imported locally later. Only acoustic values with valid text/audio alignment are eligible. Synthetic non-speech data is excluded.

The full result is saved as `data/outputs/<call_id>_baselines_<content-hash>.json` and baseline statistics are recorded in `historical_baselines` under stable, revision-aware IDs. Adding an earlier call creates a new record and preserves the old snapshot. Each output row lists source call IDs and quality flags. Missing current values, fewer than three earlier observations, zero variance, a role change, uncertain speaker identity, and an audio-quality shift are explicit. Default as-of mode excludes sources collected after the target call. `--retrospective` admits those earlier-call sources for research backfill and flags every resulting comparison as `retrospective_source`; it is not a verified live-as-of replay. Current historical coverage consists of three earlier calls with speaker-labeled transcripts. Whisper transcripts from the other calls do not identify executives and are excluded from executive baselines.

The [Podscan NVIDIA podcast page](https://podscan.fm/podcasts/nvidia-corp-earnings-call-podcast-nvda) links a public Castify RSS feed. `import_podscan_history.py` reads that feed, accepts only exact NVIDIA call titles and media URLs under the expected podcast path, excludes the target Q3 call, and downloads MP3s atomically with a 250 MB per-file cap. The current archive contains **29 older audio entries, 28 distinct fiscal quarters, 940,324,858 bytes**. One FY2024 Q2 quarter has two uploads; the alternate is marked `duplicate_candidate`. One FY2020 Q2 listing has a date inconsistent with its fiscal quarter and is quarantined as `date_anomaly`. One Q4 FY2026 RSS length was stale; its actual 63.9 MB download is retained with `rss_length_mismatch`. These warnings are never treated as feature observations. The download index with hashes and URLs is under ignored `data/processed/`, and source records are in SQLite.

The fetched RSS snapshot is retained locally at `data/raw/podscan/nvda_feed_20261126.xml` for reproducibility. Each episode has a completed `AgentRun` with input/output references; failures are recorded with bounded retries from `processing.max_retries`.

Podscan's public Q2 transcript is still marked as processing, so `import_podscan_transcripts.py` pairs the three newest older audio calls with separately sourced NVIDIA-hosted FactSet corrected PDFs listed in `configs/nvda_history_transcripts.json`. It stores 33, 34, and 45 parsed turns and 50, 45, and 70 linguistic feature values for FY2027 Q2, FY2027 Q1, and FY2026 Q4 respectively. The PDFs have reproduction restrictions and remain local. Pairing is by company and fiscal quarter; a voice-level match to each MP3 has not yet been verified. `process_podscan_history.py --transcribe` has now locally processed 27 eligible recordings with Whisper and audio checks. The alternate FY2024 Q2 upload and anomalous FY2020 Q2 listing remain excluded from this processing run. The other Whisper transcripts are timestamped text, but lack verified speaker identities and cannot be used for executive baselines.

### Phase 6 company signal

`generate_signal.py` combines available normalized baseline deviations using the configured weights, renormalizing across available features and surfacing missing-feature warnings. Higher values mean a more concerning communication pattern; thresholds are in `configs/signal_config.yaml`. The report stores raw and standardized values, effective/configured weights, contributors, evidence references, confidence, warnings, version/config digest, and pending review status. It does not produce trade instructions or an investment decision.

The initial retrospective NVIDIA composite (score -0.049) was superseded after review because the acoustic deviation measure was not a valid vocal-uncertainty score and transcript-content features conflicted with the voice-only scope. The current output is **unavailable / needs more evidence**; the legacy composite is retained only as an explicitly unvalidated diagnostic. The current artifact is `data/outputs/nvda-fy2027q3-20261117_signal_c079fff5-b2c.json`. The report warns that source material was collected after the target call. The corrected transcript has no audio timestamps. No directional or predictive conclusion should be drawn.

The database-backed `scripts/generate_signal.py` remains gated and records an unavailable result until voice-only uncertainty is validated.

### Phase 7 validation, review, and dashboard

`validate_signals.py` compares every stored signal's source collection timestamps with its earnings-call timestamp and persists the result in `ValidationResult`. The check uses precise timestamps, so a file collected later on the same calendar day is still flagged. For the NVIDIA backfill, a failure is expected: the source material was imported after the target call. This is useful evidence that the historical reconstruction is retrospective; it does not erase or modify the signal.

Historical return research is separate and strictly offline. To run it, provide a local CSV with `signal_id`, `call_date`, `composite_score`, and `forward_return_30d`, `forward_return_60d`, `forward_return_90d` columns:

```bash
python scripts/validate_signals.py --returns-csv path/to/your_returns.csv --train-fraction 0.7
```

Rows are sorted by the stored call date; signal scores are loaded from the database rather than trusted from the CSV. Rows for signals that fail as-of checks or are marked retrospective are excluded and counted. The later portion is a holdout and is never passed into signal generation. The report includes sample counts, Pearson and Spearman association, p-values, a Pearson confidence interval when sample size permits, and limitations. Missing return observations are counted, and small holdouts do not get performance estimates. No return dataset is bundled, so no predictive-performance result is claimed. Output is written to ignored `data/outputs/phase7_validation.json`.

`record_review.py` records an append-only review and audit event from the command line, or use the optional local FastAPI dashboard. For example: `python scripts/record_review.py --signal-id <id> --reviewer "Your Name" --decision needs_more_evidence --notes "Need audio-linked excerpts"`. The dashboard shows signal direction/score, raw and standardized feature values, effective weights, evidence excerpts, warnings, validation results, and review history. Its form supports approved, modified, rejected, needs-more-evidence, and insufficient-data decisions. Run it bound to localhost only; this MVP has no user authentication and is intended for a trusted local machine.

#### Upload a call and prepare an annotation batch

The local organizer page lets a reviewer upload a call recording, listen to it, mark intervals they believe contain management speech, and export an anonymous reviewer ZIP. It standardizes supported audio (WAV, MP3, M4A, MP4, AAC) to mono 16 kHz WAV. Uploads are limited to 250 MB and calls to three hours. No API key or cloud service is used.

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

The merger checks batch/clip IDs and rating ranges, then writes per-clip means, spread, and pairwise Spearman agreement under the private batch folder. The private `private_key.json` maps anonymous IDs back to call, turn, and transcript speaker labels; do not share it with raters. This first batch has 18 clips from one call and only three transcript-labeled voices. Audio-to-speaker identity has not been voice-verified and speech content may itself reveal context. Treat the batch as a workflow pilot, not model-training evidence.

### Sourcing agent: earnings-call audio for more companies

`source_earnings_calls.py` finds public podcast feeds that replay a company's own earnings calls, so the project can collect more executives than NVIDIA alone. For each ticker it:

1. **Searches and judges (agent loop).** An LLM gets the goal "find genuine earnings-call replay feeds for <company>" and four tools: `search_podcasts(query)` (the free Apple Podcasts search API, no key), `read_feed(url)`, `accept_feed(url, reasoning, episodes)` and `finish(notes, rejected)`. It chooses its own queries and retries with other wording, capped at 8 tool calls per company. `read_feed` returns the feed description, publisher and the 20 newest episodes (title, date, duration, size, description), and the LLM picks up to `--max-calls` episodes (default 6) with a fiscal quarter and reason for each. It must reject AI-generated summary shows (e.g. "Beta Finch"), news or commentary podcasts, multi-company shows and feeds for other companies. `read_feed` only opens feed URLs that search returned, and feed text is treated as untrusted data.
2. **Validates deterministically.** Code checks every chosen episode: the URL must come from that feed, use HTTPS, and not be listed above 250 MB. Episodes whose date contradicts quarter order are flagged `date_anomaly`. A feed with fewer usable episodes than requested is noted in the summary.
3. **Downloads and checks.** Downloads reuse the Podscan importer's safeguards (`.part` file, atomic rename, 250 MB cap, SHA-256). Each call gets `Company`, `EarningsCall`, `DataSource` (provider `itunes_search_public_rss`, URL, retrieval time, hash, usage notes) and `AudioFile` rows. The existing audio checks (16 kHz mono, duration, silence, clipping) run on every file, and the measured length is checked against 20-150 minutes because many feeds publish no durations. Whisper runs only on each company's newest call unless `--transcribe-all` is given.

Without `ANTHROPIC_API_KEY`, the same loop runs on deterministic rules: two fixed queries, then accept a feed only if its title names the company or ticker, at least two recent episodes are titled as quarterly earnings calls, and no summary/news marker words appear. Tests and keyless runs need no key. The model is `models.llm_model` in `configs/signal_config.yaml` (default `claude-haiku-5-5`); set `models.llm: none` to force rules.

```bash
pip install -e '.[llm]'                    # only needed for the LLM path
export ANTHROPIC_API_KEY=...               # optional
python scripts/source_earnings_calls.py --dry-run KO:Coca-Cola JPM:"JPMorgan Chase"
python scripts/source_earnings_calls.py KO:Coca-Cola JPM:"JPMorgan Chase" CAT:Caterpillar \
  JNJ:"Johnson & Johnson" WMT:Walmart CVX:Chevron
```

`--dry-run` prints candidates and decisions and writes nothing. A full run writes `data/outputs/sourcing_summary_<time>.json` with tickers tried, every agent step (tool, input, result summary), feeds found, accepted and rejected feeds with reasons and rule-check evidence, selected episodes, downloads, quality results and `usable_tickers`. Accepted feed snapshots go to `data/raw/sourcing/feeds/` and audio to `data/raw/sourcing/audio/<ticker>/`; all are ignored by Git.

`AgentRun.call_id` must point to a real `EarningsCall`, and no placeholder calls are created. Search, feed-reading and judgement steps for feeds without an imported call are therefore recorded **only in the summary JSON**. Each imported call gets AgentRuns for its feed judgement, every download attempt (including failures and retries, bounded by `processing.max_retries`), the quality check and transcription.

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

## Architecture and project layout

```text
Providers → ingestion → raw storage → audio/transcript processing
          → feature agents → historical baselines → signal engine
          → evidence and validation → human review
```

`configs/` holds signal settings. `data/fixtures/` contains versioned synthetic inputs; `data/raw/`, `data/processed/`, and `data/outputs/` are local working directories. `src/earnings_signal/` contains configuration, database models, schemas, and module boundaries for later pipeline stages. `tests/` contains unit and integration checks. `scripts/` contains CLI entry points. Empty module directories are intentional extension points.

The 19 database tables are: `Company`, `EarningsCall`, `DataSource`, `AudioFile`, `Transcript`, `TranscriptSegment`, `Speaker`, `AnalystQuestion`, `ManagementAnswer`, `LinguisticFeature`, `AcousticFeature`, `HistoricalBaseline`, `ContradictionFlag`, `Signal`, `EvidenceSpan`, `AgentRun`, `ValidationResult`, `HumanReview`, and `AuditLog`. All have IDs and creation/update timestamps. `stable_id()` generates repeatable UUIDs for source-keyed entities. Source records capture provider, URL, local path, MIME type, collection time, content hash, quality, and usage notes. Foreign keys link calls, sources, segments, evidence, and review history. The schema uses portable SQLAlchemy column types; PostgreSQL migration and schema versioning still need to be added before production use.

## Implementation plan and phase gates

Each phase ends with passing tests, a runnable local example, sample output, assumptions, and limitations before moving on.

1. **Foundation — complete:** package, configuration, schema, typed contracts, synthetic fixture, documentation, and tests.
2. **Transcript pipeline — complete:** provider interfaces; local text/JSON/timestamped/PDF import; normalization while preserving original text; prepared/Q&A detection; speaker turns; question/answer links; uncertainty flags; real NVIDIA PDF import.
3. **Audio pipeline — complete:** local WAV/MP3/M4A conversion to 16-kHz mono PCM; duration, silence, RMS, peak, and clipping checks; timestamped clips; waveform, spectrogram, and timestamped speaker-turn plots; mock transcription and local Whisper base adapter. Diarization falls back to transcript labels or unknown.
4. **Features — complete:** structured local-rule Q&A output, cautious inconsistency flags, per-segment and text-aligned speaker acoustic measurements, exact quote verification, quality-aware storage, and timestamp-alignment checks. No quote or timestamp is invented.
5. **Baselines — complete:** prior-call, executive-level feature histories, z-scores, role and quality checks, and explicit insufficient-history flags. Three older NVIDIA PDFs supply retrospective linguistic history; their as-of availability remains unverified.
6. **Signal — gated prototype:** a transparent aggregation prototype exists, but Phase 6 will not publish a direction or score until voice-only uncertainty features have a defensible definition and calibration. The earlier score is marked superseded.
7. **Validation and review — initial implementation complete:** as-of source checks, offline chronological return evaluation, review decisions, audit events, a local signal dashboard, and an organizer UI for uploading calls and preparing anonymous audio-rating batches. No return observations are currently available, and the dashboard is local-only without authentication.
8. **Optional integrations:** other provider adapters, pyannote, and external LLM after the local pipeline works. Expanding speaker-verified transcript coverage and acoustic feature reliability remain open.

## Planned provider and agent contracts

`TranscriptProvider`, `AudioProvider`, `MarketDataProvider`, and `EarningsCalendarProvider` interfaces now exist, with local-file transcript/audio and mock market/calendar implementations. The importer records source lineage and segments in a single transaction. Each future feature agent will accept typed input, return typed output, write an `AgentRun` with versions, input/output references, start/end times, confidence, attempt number, and errors. Retries will be bounded by `processing.max_retries`. Agents will append records rather than overwrite another agent's results. Workflow states will include discovered, quality checked, transcribed, segmented, features extracted, evidence verified, signal generated, pending review, approved, and rejected, with failure states recorded explicitly.

To add a provider, implement the relevant interface, register it by name in configuration, preserve source lineage and licensing notes, and add fixture-based contract tests. To replace the LLM or transcription model, implement the same typed input/output contract, select it in `configs/signal_config.yaml`, and record the model version. Whisper base is implemented as a local optional adapter; an external LLM is scheduled for later phases.

## Signal methodology

The intended sign convention is **higher score = more vocal uncertainty relative to the executive's own baseline**, lower = less. This convention is not yet calibrated. The former composite incorrectly treated any absolute acoustic deviation (including segment duration, energy, pitch, and pause differences) as concerning and mixed in transcript-content features. Its neutral output was therefore not a meaningful assessment. The new generator emits no direction or score until a voice-only measure has been defined and validated. Missing features and insufficient baselines must remain visible rather than silently contributing zero.

Linguistic features measure hedging, directness, unanswered questions, repetition, deflection, and topic avoidance in Q&A. Contradiction flags identify *potential inconsistencies* between prepared remarks and answers with quotes and timestamps when available. Acoustic features describe rate, pauses, pitch, energy, and reliable voice measures; they are communication patterns, **not proof of deception**. Every quoted evidence span must match stored transcript text and valid offsets. Transcription, speaker identification, acoustic features, and overall signal confidence are reported separately. Confidence represents data and evidence quality, not a guarantee of correctness.

For a feature and executive, the implemented baseline uses only earlier eligible calls: `z = (current - historical_mean) / historical_std`. At least `baseline.minimum_observations` prior call values are required. Zero variance, missing values, role changes, uncertain speaker identity, and audio-quality shifts yield explicit quality flags. The signal engine will later decide how these observations affect the company-level signal.

Historical validation is an **offline research module**. It can join past signals to 30/60/90-day forward returns for evaluation, use chronological splits, report sample size, uncertainty, missingness, and out-of-sample metrics, and avoid predictive claims from small samples. Future returns never enter live inference. There is no portfolio sizing, execution, or autonomous investment decision logic.

## Data sources, review, and limitations

The local fixture is fully synthetic. Real transcript and audio sources may have different licenses, access terms, timestamps, and correction policies. The Podscan public-RSS importer records origin, retrieval time, hash, and usage notes; SEC filings, company webcasts, data vendors, and scraped pages are not interchangeable. No paid API is used.

Review decisions are approved, modified, rejected, needs more evidence, and insufficient data. Each decision includes reviewer, time, notes, and an audit event. Reports expose evidence and warnings before a reviewer acts. Source audio and transcripts may contain personal or proprietary information; local files and database should be access controlled, credentials kept in environment variables, and externally sourced records retained only under permitted terms. `.env` and working data are ignored by Git.

To reproduce a historical signal, retain the original source hashes and collection times, call ID, configuration hash, model/code versions, agent runs, evidence spans, and the set of earlier calls used for baselines. The current pipeline records much of this lineage, but a one-command replay and immutable environment capture remain to be implemented.

## Current limitations

- The Phase 7 validation and local review path is implemented. Historical performance remains unevaluated until a suitable local returns dataset is supplied. The dashboard is a local MVP without authentication; the JSON evidence contains text excerpts, while precise audio-linked evidence is unavailable for the corrected historical PDFs.
- Podscan's RSS MP3 links are publicly downloadable, while its visible Q2 transcript is still processing. Twenty-seven eligible recordings have local Whisper transcripts, but only three earlier calls have participant-labeled transcripts suitable for executive baselines. [Podscan's REST API documentation](https://help.podscan.fm/en/article/using-the-rest-api-to-fetch-podcast-episode-data-5f4wyv/) describes account-gated API access; no API key or paid call is used.
- The schema is initial and has no migration framework; changing tables later will require migrations.
- The synthetic WAV is non-speech. The current retrospective baseline has only three earlier speaker-labeled calls; source collection postdates the target call, voice identity is not verified, and the signal cannot establish predictive power.
- The current NVIDIA signal is unavailable pending evidence and voice-only calibration. The old neutral score is marked superseded in the dashboard and retained for audit only.

## Team handoff: remaining work

This is a working research prototype, not a production scoring system. The most important remaining work is to collect defensible human labels on actual earnings-call audio, determine whether acoustic features generalize to that domain, and only then decide whether a company-level signal can be responsibly released. A market move after one call is not a ground-truth label for vocal uncertainty: it can reflect guidance, new information, market conditions, or events unrelated to the call.

### Current state and what teammates can use today

- The source project is in `earnings-call-signal/`. It installs as a Python package and uses SQLite locally. The repository-root `data-all.sav` is user-supplied training data and is deliberately not part of the source-code commit; each teammate must receive it through an approved private channel if they are authorized to use it.
- A single-person local signal/review dashboard is available with `python scripts/run_dashboard.py`. `/` shows stored signals; `/prepare` uploads audio and prepares blinded audio-rating batches.
- The organizer selects management intervals manually and uses pseudonymous voice codes. This is not automatic transcription, diarization, or verification of speaker identity.
- Reviewer bundles work offline. Every reviewer should receive the same ZIP for a batch and rate clips independently. The organizer receives each exported ratings JSON and merges them with `scripts/merge_voice_annotations.py`.
- The private mapping file in `data/processed/voice_annotation_batches/<batch_id>/private_key.json` must stay with the organizer. It contains the call and timestamp mapping and must not be committed or sent with reviewer bundles.
- Signal generation currently gates the direction and score because there is no validated voice-only uncertainty measure for earnings calls. The NVIDIA neutral score is superseded; it should not be used as a result or as a training label.

### Recommended work, in priority order

#### 1. Make team annotation reproducible

Use one coordinator to create each batch, distribute the exact same ZIP to all annotators, and collect one JSON per annotator. Store working exports in an access-controlled team folder, not Git. Agree on a short annotation protocol before rating: rate perceived vocal uncertainty from 1 (very certain) through 5 (very uncertain), focus on delivery rather than what the speaker says, mark poor/unratable audio, and avoid trying to identify speakers. Record the annotator code and batch ID. Do not share the private key.

First useful pilot: annotate 30–50 clips from several calls, with at least three independent reviewers per clip. Include multiple executives, Q&A and prepared remarks, clean and difficult audio, and a few repeated clips to measure reviewer consistency. Inspect rating distributions, missingness, audio-quality flags, and pairwise agreement before training. Treat low agreement as a measurement problem to solve, not a reason to average away disagreement.

#### 2. Improve the organizer and reviewer workflow

The `/prepare` page is intentionally minimal. Next improvements should include a call metadata form (company, ticker, fiscal quarter/date, source and usage notes), a visible waveform/timeline to make interval selection easier, keyboard shortcuts, interval editing, and a saved draft so organizers can resume. The current upload stores audio and a private label, but does not create a normal `EarningsCall`/`AudioFile` database record or ingest a transcript. Add that linkage before treating uploads as pipeline calls. Add a batch index, export/merge status, and a clear duplicate-import warning.

For multi-person teamwork, decide where the coordinator stores source audio, private keys, reviewer ZIPs, and returned ratings. The current app is local-only and has no accounts or shared database; it is not a collaborative web service. Do not expose it to the public internet. If a shared deployment is needed, first add authentication, authorization, encrypted storage, audit trails, retention controls, and a deployment review.

#### 3. Add annotation workflow tests and safeguards

Add tests for upload format and size rejection, corrupted audio, maximum duration, interval validation, clip boundaries, anonymous bundle contents, private-key exclusion, ratings validation, repeated annotator submissions, and merge behavior. Add a small synthetic audio fixture and use temporary directories so tests do not depend on real call recordings. Verify that filenames, metadata, source paths, labels, and timestamps never leak into the reviewer ZIP. These are not covered comprehensively yet.

#### 4. Validate the vocal-uncertainty model in-domain

The `train_voice_uncertainty.py` baseline uses hand-computed tabular acoustic features from `data-all.sav` and listener ratings. Its speaker-held-out validation is preferable to a random row split, but the source is lab speech, not earnings calls. It is a starting baseline, not a deployable model. Compare a simple mean/rater-consensus baseline, regularized linear models, and tree models using grouped splits by both speaker and call where possible. Keep all clips from the same speaker/call on only one side of a split. Report MAE, calibration, confidence intervals, and performance by speaker, call, audio quality, and speaking context. Freeze the feature list and split before reviewing the holdout.

Do not train against stock returns or whether a stock went up/down as a substitute for vocal uncertainty labels. If the eventual research question is whether vocal uncertainty relates to returns, run that as a separate, preregistered, time-based research evaluation after the voice measure is validated. Define the event window and controls, avoid leakage, and report null and negative findings.

#### 5. Improve audio/transcript alignment and speaker attribution

Current historical audio mostly has Whisper transcripts without verified participant identities. Add an optional diarization provider behind the existing provider boundary, preserve per-segment uncertainty, and compare diarization with transcript speaker labels on manually checked samples. Build an alignment review UI or export that lets a human confirm the speaker and word-time mapping. Track transcription confidence, speaker confidence, acoustic-feature quality, and voice-model uncertainty separately. Do not use low-confidence or misaligned segments in executive baselines.

#### 6. Revisit signal methodology only after labels are ready

Define the target precisely (listener-perceived uncertainty in a bounded clip, or change relative to an executive baseline). Decide whether aggregation is by turn, call section, executive, or full call. Establish minimum sample/history rules, missingness handling, and confidence calculations in configuration. Compare against transparent baselines and conduct speaker-held-out and call-held-out evaluation. Keep transcript-content features and acoustic delivery features separate. Do not emit a positive/neutral/negative company direction until the feature is calibrated and the direction is validated; keep human review required.

#### 7. Complete data lineage and research validation

The historical return evaluator is implemented, but no returns CSV is bundled and no predictive result is established. Source licensing and retrieval timestamps need review for every provider. Add a reproducible run manifest that snapshots code commit, dependency versions, config hash, source content hashes, model versions, and baseline call IDs. Implement one-command replay from stored inputs. Add a database migration framework before evolving the schema. Keep future returns confined to offline evaluation.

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

1. From `earnings-call-signal/`, create a virtual environment and install `requirements.txt`; install `.[api]` for the dashboard and `.[research]` for training/evaluation extras.
2. Use a copy of the database and working data for experiments. `data/processed/`, `data/outputs/`, `.env`, source recordings, transcript PDFs, annotation private keys, and model artifacts should remain local or in approved private storage; do not force-add them to Git.
3. Before changing the signal, write down the target label, grouping/split strategy, exclusions, and metrics. Keep experiments reproducible and report negative results.
4. Add focused tests alongside new behavior, then run the suite with `python -m pytest -q` before submitting a PR. Existing fixture tests require no API keys; Whisper model downloads and provider integrations are optional.
5. In the PR description, state what changed, commands run, data used, known limitations, and whether the change affects existing stored records. Never claim predictive performance from the current small/retrospective sample.
