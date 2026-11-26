# Earnings Call Signal

An evidence-supported, company-level earnings-call research system. **Phases 1 through 5 are implemented.** The local pipeline imports the supplied NVIDIA Q3 FY27 transcript PDF and MP3, parses Q&A, checks audio, transcribes with local Whisper, aligns text to audio, stores linguistic and acoustic features, and calculates prior-call executive baselines with quality flags. It does **not** produce a company signal yet. No API keys or paid services are needed.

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
| Later interface | FastAPI | Optional read and review service after the local pipeline works |

SQLite is the default. `docker-compose.yml` offers a PostgreSQL development service under an optional profile; nothing starts automatically.

## Local setup and Phase 5 usage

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

The full result is saved as `data/outputs/<call_id>_baselines_<content-hash>.json` and baseline statistics are recorded in `historical_baselines` under stable, revision-aware IDs. Adding an earlier call creates a new record and preserves the old snapshot. Each output row lists source call IDs and quality flags. Missing current values, fewer than three earlier observations, zero variance, a role change, uncertain speaker identity, and an audio-quality shift are explicit. Default as-of mode excludes sources collected after the target call. `--retrospective` admits those earlier-call sources for research backfill and flags every resulting comparison as `retrospective_source`; it is not a verified live-as-of replay. The current NVIDIA run has 48 feature baselines and four retrospective linguistic z-scores for Colette Kress. All retain speaker-identity and retrospective-source warnings. Acoustic z-scores remain unavailable. It creates no signal.

The [Podscan NVIDIA podcast page](https://podscan.fm/podcasts/nvidia-corp-earnings-call-podcast-nvda) links a public Castify RSS feed. `import_podscan_history.py` reads that feed, accepts only exact NVIDIA call titles and media URLs under the expected podcast path, excludes the target Q3 call, and downloads MP3s atomically with a 250 MB per-file cap. The current archive contains **29 older audio entries, 28 distinct fiscal quarters, 940,324,858 bytes**. One FY2024 Q2 quarter has two uploads; the alternate is marked `duplicate_candidate`. One FY2020 Q2 listing has a date inconsistent with its fiscal quarter and is quarantined as `date_anomaly`. One Q4 FY2026 RSS length was stale; its actual 63.9 MB download is retained with `rss_length_mismatch`. These warnings are never treated as feature observations. The download index with hashes and URLs is under ignored `data/processed/`, and source records are in SQLite.

The fetched RSS snapshot is retained locally at `data/raw/podscan/nvda_feed_20261126.xml` for reproducibility. Each episode has a completed `AgentRun` with input/output references; failures are recorded with bounded retries from `processing.max_retries`.

Podscan's public Q2 transcript is still marked as processing, so `import_podscan_transcripts.py` pairs the three newest older audio calls with separately sourced NVIDIA-hosted FactSet corrected PDFs listed in `configs/nvda_history_transcripts.json`. It stores 33, 34, and 45 parsed turns and 50, 45, and 70 linguistic feature values for FY2027 Q2, FY2027 Q1, and FY2026 Q4 respectively. The PDFs have reproduction restrictions and remain local. Pairing is by company and fiscal quarter; a voice-level match to each MP3 has not yet been verified. The remaining 26 audio entries are downloaded but lack transcript-derived or acoustic features.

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
6. **Signal:** configurable aggregation, direction, confidence components, evidence references, versions, and a human-readable report.
7. **Validation and review:** leakage checks, time-based historical research validation, decision recording, audit log, and review controls.
8. **Optional integrations:** other provider adapters, pyannote, external LLM, FastAPI, and dashboard after the local pipeline works. The Podscan public-RSS audio importer is implemented; expanding transcript coverage and audio feature extraction remain open.

## Planned provider and agent contracts

`TranscriptProvider`, `AudioProvider`, `MarketDataProvider`, and `EarningsCalendarProvider` interfaces now exist, with local-file transcript/audio and mock market/calendar implementations. The importer records source lineage and segments in a single transaction. Each future feature agent will accept typed input, return typed output, write an `AgentRun` with versions, input/output references, start/end times, confidence, attempt number, and errors. Retries will be bounded by `processing.max_retries`. Agents will append records rather than overwrite another agent's results. Workflow states will include discovered, quality checked, transcribed, segmented, features extracted, evidence verified, signal generated, pending review, approved, and rejected, with failure states recorded explicitly.

To add a provider, implement the relevant interface, register it by name in configuration, preserve source lineage and licensing notes, and add fixture-based contract tests. To replace the LLM or transcription model, implement the same typed input/output contract, select it in `configs/signal_config.yaml`, and record the model version. Whisper base is implemented as a local optional adapter; an external LLM is scheduled for later phases.

## Planned signal methodology

The sign convention is **higher score = more concerning communication pattern**, lower = more direct/confident. The configured five weights sum to 1. A later signal engine will combine standardized feature values, then classify scores below `-0.5` as positive, from `-0.5` through `0.5` as neutral, and above `0.5` as negative. Missing features and insufficient baselines will reduce confidence or make the signal unavailable rather than silently contribute zero. The report will show raw values, standardized values, weights, top drivers, exact transcript evidence, audio timestamps, quality warnings, model/config versions, validation status, and human review status.

Linguistic features will measure hedging, directness, unanswered questions, repetition, deflection, and topic avoidance in Q&A. Contradiction flags will identify *potential inconsistencies* between prepared remarks and answers with both quotes and timestamps. Acoustic features will describe rate, pauses, pitch, energy, and reliable voice measures; they are communication patterns, **not proof of deception**. Every quoted evidence span must match stored transcript text and valid offsets. Transcription, speaker identification, acoustic features, and overall signal confidence will be reported separately. Confidence represents data and evidence quality, not a guarantee of correctness.

For a feature and executive, the implemented baseline uses only earlier eligible calls: `z = (current - historical_mean) / historical_std`. At least `baseline.minimum_observations` prior call values are required. Zero variance, missing values, role changes, uncertain speaker identity, and audio-quality shifts yield explicit quality flags. The signal engine will later decide how these observations affect the company-level signal.

Historical validation will be an **offline research module**. It may join past signals to 30/60/90-day forward returns for evaluation, use chronological splits, report sample size, uncertainty, missingness, and out-of-sample metrics, and avoid predictive claims from small samples. Future returns never enter live inference. There is no portfolio sizing, execution, or autonomous investment decision logic.

## Data sources, review, and limitations

The local fixture is fully synthetic. Real transcript and audio sources may have different licenses, access terms, timestamps, and correction policies. The Podscan public-RSS importer records origin, retrieval time, hash, and usage notes; SEC filings, company webcasts, data vendors, and scraped pages are not interchangeable. No paid API is used.

Planned review decisions are approved, modified, rejected, needs more evidence, and insufficient data. Each decision will include reviewer, time, notes, and an audit event. Reports will expose evidence and warnings before a reviewer acts. Source audio and transcripts may contain personal or proprietary information; local files and database should be access controlled, credentials kept in environment variables, and externally sourced records retained only under permitted terms. `.env` and working data are ignored by Git.

To reproduce a future historical signal, retain the original source hashes and collection times, call ID, configuration hash, model/code versions, agent runs, evidence spans, and the set of earlier calls used for baselines. Phase 1 establishes the corresponding schema but does not yet implement signal replay.

## Current limitations

- Transcript import, Q&A linking, audio conversion/quality checks, plots, Whisper transcription, text/audio alignment, exploratory linguistic/acoustic features, and historical baseline calculations are implemented. Model-based diarization, signal generation, historical validation, review reports, API, and dashboard are not implemented yet.
- Podscan's RSS MP3 links are publicly downloadable, while its visible Q2 transcript is still processing. The 26 older audio entries without paired PDFs are staged, not baseline features. [Podscan's REST API documentation](https://help.podscan.fm/en/article/using-the-rest-api-to-fetch-podcast-episode-data-5f4wyv/) describes account-gated API access; no API key or paid call is used.
- The schema is initial and has no migration framework; changing tables later will require migrations.
- The synthetic WAV is non-speech. The current retrospective baseline has only three earlier transcript observations for Colette Kress; its four z-scores are exploratory and cannot establish predictive power.
- `scripts/generate_report.py` exits with a clear message until a signal exists.
