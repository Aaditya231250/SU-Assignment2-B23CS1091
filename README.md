# Speech Understanding — Programming Assignment 2

**Robust Code-Switched Transcription and Cross-Lingual Re-Synthesis of a Hindi–English Interview into Maithili**

> **Source material:** 10-minute extract from the Lex Fridman × Narendra Modi podcast  
> **Target language:** Maithili (ISO 639-3: `mai`)  
> **Framework:** Python 3.10 + PyTorch + torchaudio — no other ML frameworks used

---

## Results at a Glance

| Metric | Result | Threshold |
|---|---|---|
| LID macro-F1 (held-out) | **0.877** | > 0.85 ✅ |
| LID English F1 | 0.885 | — |
| LID Hindi F1 | 0.870 | — |
| English WER (post-processed) | **0.133** | < 0.15 ✅ |
| Hindi WER (post-processed) | **0.045** | < 0.25 ✅ |
| MCD — MMS Maithili | **5.90** | < 8.0 ✅ |
| Spoof EER | **0.0 %** | < 10 % ✅ |
| FGSM min-ε (SNR > 40 dB) | **0.000250** | SNR = 54.99 dB ✅ |

---

## Repository Layout

```
assignment2/
├── lexmodi_original_2h20m_10m_16k.wav   ← source clip (10 min, 16 kHz mono)
├── pyproject.toml
├── impl_note.md                          ← 1-page implementation note
├── report/                               ← CVPR-format 10-page PDF source
│
├── part_1.1/   Task 1.1 — Frame-Level LID (BiLSTM)
├── part_1.2/   Task 1.2 — Constrained Whisper Decoding
├── part_1.3/   Task 1.3 — Denoising & Normalization
├── part_2.1/   Task 2.1 — Hinglish → IPA
├── part_2.2/   Task 2.2 — Maithili Translation
├── part_3.1/   Task 3.1 — Speaker Embedding (ECAPA-TDNN)
├── part_3.2/   Task 3.2 — DTW Prosody Warping
├── part_3.3/   Task 3.3 — MMS Maithili TTS
├── part_4.1/   Task 4.1 — LFCC Anti-Spoofing CM
└── part_4.2/   Task 4.2 — FGSM Adversarial Attack
```

### Key audio files

| File | Description |
|---|---|
| `lexmodi_original_2h20m_10m_16k.wav` | Original 10-min source segment |
| `part_3.1/audi_60s_exact60.wav` | 60 s student voice reference |
| `part_3.3/final_audio/lexmodi_mms_fluent_22050.wav` | Final 10-min Maithili synthesis (22.05 kHz) |
| `part_4.2/audio/lid_fgsm_attack_clean.wav` | 5 s clean Hindi segment used in attack |
| `part_4.2/audio/lid_fgsm_attack_adv.wav` | Same segment after FGSM perturbation |

---

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .                       # installs torch, torchaudio, librosa, etc.
pip install transformers speechbrain   # for Whisper + ECAPA-TDNN
```

> **Python ≥ 3.10 required.** All code is pure Python + PyTorch; no other ML frameworks.

---

## Part I — Code-Switched Transcription

### Task 1.1 · Frame-Level Language Identification

**Model:** 2-layer bidirectional LSTM on 80-bin log-Mel features (10 ms hop).  
**Training:** Two-stage — pretrained on external monolingual corpora, then domain-adapted on pseudo-labeled chunks of the target clip.

```bash
# Stage 1 — Pretrain on external monolingual data
cd part_1.1
python src/training/train_external_mono_lid.py

# Stage 2 — Domain adaptation on clip pseudo-labels
python src/training/finetune_clip_adapt_lid.py \
    --init-checkpoint checkpoints/lid_external_mono_v2_overnight_best.pt \
    --outdir checkpoints/lid_clip_adapt_clean \
    --epochs 12

# Evaluate on held-out chunks
python src/eval/predict_lid_segments.py \
    --checkpoint checkpoints/lid_clip_adapt_clean_v2_best_clip.pt
```

**Best checkpoint:** `part_1.1/checkpoints/lid_clip_adapt_clean_v2_best_clip.pt`  
**Training log:** `part_1.1/checkpoints/lid_clip_adapt_clean_v2_history.json`

> **Non-obvious design choice:** The held-out split is balanced by language-content fraction, not chunk count. An early random split placed all English-heavy chunks in training, making English F1 appear as 0.43 on a Hindi-dominated held-out set. Rebalancing by English frame fraction fixed this without any model changes.

---

### Task 1.2 · Constrained Whisper Decoding

**Model:** Whisper Large v3 with a custom `NgramLexiconBiasProcessor` logits processor.  
**Bias formula:** `z̃_t(v) = z_t(v) + λ_LM · 𝟙[v ∈ C_LM(h<t)] + λ_lex · 𝟙[v ∈ L]`  
where `λ_LM = 2.0`, `λ_lex = 1.0`, domain 3-gram LM trained on course syllabus text.

```bash
cd part_1.2

# Run constrained transcription using oracle LID spans
python scripts/transcribe_whisper_oracle_spans.py \
    --audio ../lexmodi_original_2h20m_10m_16k.wav \
    --spans-csv reference/gemini_pro_spans_clean.csv \
    --outdir stt/

# Score WER (post-processed lenient protocol)
python scripts/score_wer.py \
    --hyp stt/whisper_large_v3_oracle_spans_clean_lexmodi_10m.csv \
    --ref reference/gemini_pro_spans_clean.csv
```

**Outputs:**
- `part_1.2/stt/*.csv` — word-level transcript with timestamps
- `part_1.2/stt/*.hyp.txt` — plain hypothesis text
- `part_1.2/stt/*.postprocessed_metrics.json` — WER breakdown (EN: 0.133, HI: 0.045)

---

### Task 1.3 · Denoising & Normalization

Spectral subtraction with adaptive noise floor + RMS normalization to −24 dBFS.

```bash
cd part_1.3
python scripts/run_preprocess_manifest.py \
    --manifest ../part_1.1/manifests/utterances.csv \
    --outdir denoised/
```

> The module is designed to be a no-op on already clean audio (podcast-quality source). It activates only when estimated noise power exceeds a configurable threshold.

---

## Part II — Phonetic Mapping & Translation

### Task 2.1 · Hinglish → IPA

Three-layer routing: **Devanagari lookup table → romanized-Hindi heuristics → English G2P fallback.**

```bash
cd part_2.1
python scripts/convert_transcript_txt_to_ipa.py \
    --input ../part_1.2/stt/whisper_large_v3_oracle_spans_clean_lexmodi_10m.hyp.txt \
    --output ipa/whisper_large_v3_oracle_spans_clean_lexmodi_10m.ipa.txt
```

**Output:** `part_2.1/ipa/*.ipa.txt` — full IPA string for the 10-min transcript  
**Debug log:** `part_2.1/ipa/*.ipa.debug.json` — per-token routing decisions

Override data: `part_2.1/data/english_overrides_ipa.json`, `roman_hindi_overrides_ipa.json`, `technical_lexicon_ipa.json`

---

### Task 2.2 · Maithili Translation

500-entry parallel dictionary with phrase-level longest-match substitution followed by token-level fallback.

```bash
cd part_2.2

# (Optional) Rebuild dictionary candidates from transcript frequency
python src/build_dictionary_from_transcript_txt.py \
    --input ../part_1.2/stt/whisper_large_v3_oracle_spans_clean_lexmodi_10m.hyp.txt

# Translate transcript
python src/translate_txt_to_maithili.py \
    --input-txt ../part_1.2/stt/whisper_large_v3_oracle_spans_clean_lexmodi_10m.hyp.txt \
    --dictionary-csv dictionary/maithili_parallel_dictionary_500.csv \
    --output-txt output/whisper_large_v3_oracle_spans_clean_lexmodi_10m.maithili.txt
```

**Dictionary:** `part_2.2/dictionary/maithili_parallel_dictionary_500.csv` — 500 entries (34 multi-word phrases, 466 single tokens)  
**Translation:** `part_2.2/output/*.maithili.txt` — Maithili text ready for TTS

---

## Part III — Zero-Shot Voice Cloning

### Task 3.1 · Speaker Embedding Extraction

**Model:** ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`) — 192-dim d-vector.  
**Reference audio:** `part_3.1/audi_60s_exact60.wav` (exactly 60.0 s at 16 kHz)

```bash
cd part_3.1
python scripts/register_voice_reference.py \
    --audio audi_60s_exact60.wav \
    --outdir embeddings/
```

**Output:** `part_3.1/embeddings/audi_60s_exact60_speechbrain.pt` (192-dim tensor, L2 norm ≈ 304.6)  
**Metadata:** `part_3.1/embeddings/audi_60s_exact60_speechbrain.json`

---

### Task 3.2 · DTW Prosody Warping

F0 + energy + voiced mask extracted from source and synthesis; DTW alignment maps reference prosody onto synthesized speech via blockwise pitch shift (120 ms blocks, ±4 semitone clip) + frame-level energy gain + 35% time-warp blend.

```bash
cd part_3.2

# Extract prosody from reference + synthesized audio
python src/extract_prosody.py --audio ../lexmodi_original_2h20m_10m_16k.wav --out prosody/ref.npz
python src/extract_prosody.py --audio <mms_output.wav> --out prosody/qry.npz

# Compute DTW alignment
python src/dtw_align_prosody.py --ref-npz prosody/ref.npz --qry-npz prosody/qry.npz --out dtw/aligned.npz

# Apply pitch/energy/time warping
python src/warp_prosody.py \
    --reference-npz prosody/ref.npz \
    --query-npz prosody/qry.npz \
    --dtw-npz dtw/aligned.npz \
    --query-audio <mms_output.wav> \
    --out-audio warped/output_warped.wav \
    --out-json warped/output_warped.json
```

**Prosody improvement (DTW vs flat synthesis):**

| Metric | Flat | DTW-warped |
|---|---|---|
| F0 correlation with source | 0.139 | 0.242 |
| Energy correlation with source | 0.786 | 0.895 |

---

### Task 3.3 · MMS Maithili TTS

Meta MMS Maithili model (`facebook/mms-tts-mai`) with duration-aware chunk-level synthesis to prevent temporal drift before DTW alignment.

```bash
cd part_3.3

# Build chunk manifest with duration targets
python src/build_lexmodi_maithili_tts_manifest.py

# Synthesize chunk-by-chunk (duration-matched to source)
python src/synthesize_mms_maithili_batch.py \
    --manifest manifests/lexmodi_maithili_tts_duration_aware_fluent.csv \
    --outdir chunks/

# Stitch and crossfade
python src/stitch_synth_chunks.py \
    --manifest manifests/lexmodi_mms_fluent_manifest.csv \
    --output final_audio/lexmodi_mms_fluent_22050.wav
```

**Final output:** `part_3.3/final_audio/lexmodi_mms_fluent_22050.wav` — 10 min Maithili, 22.05 kHz  
**MCD results:** `part_3.3/metrics/part3_mcd_recomputed.json`

| Synthesis config | MCD |
|---|---|
| SpeechT5 (voice-matched) | 4.95 |
| SpeechT5 (lecture style) | 5.27 |
| **MMS Maithili (selected)** | **5.90** |

> MMS was selected despite slightly higher MCD because it produces native Maithili phonology. SpeechT5 applies English phonotactics to Maithili text (retroflexes rendered as plain alveolars, etc.).

---

## Part IV — Adversarial Robustness & Spoofing

### Task 4.1 · LFCC Anti-Spoofing Classifier

**Features:** 20 LFCC coefficients, 64 linear filters, 25 ms window, 10 ms hop, CMVN normalized.  
**Model:** 3-block CNN (16→32→64 channels) + 128-unit dense head, ~1.15 M parameters.

```bash
cd part_4.1

# Build train/test manifest (real vs MMS synthesized)
python scripts/build_lfcc_cm_manifest.py \
    --real-wav ../lexmodi_original_2h20m_10m_16k.wav \
    --spoof-wav ../part_3.3/final_audio/lexmodi_mms_fluent_22050.wav \
    --outdir manifests/

# Train countermeasure
python scripts/train_lfcc_cm.py \
    --manifest manifests/lfcc_cm_manifest.csv \
    --outdir checkpoints/lfcc_cm_v1/ \
    --epochs 20

# Evaluate EER
python src/part_4_1_import.py \
    --checkpoint checkpoints/lfcc_cm_v1/best.pt \
    --manifest manifests/lfcc_cm_manifest.csv
```

**Result:** EER = 0.0% at threshold 0.450  
**Training log:** `part_4.1/checkpoints/lfcc_cm_v1/history.json`  
**Test metrics:** `part_4.1/checkpoints/lfcc_cm_v1/test_metrics.json`

---

### Task 4.2 · FGSM Adversarial Attack on LID

Targeted iterative BIM attack (12 steps, step size ε/6) on the LID BiLSTM, targeting a 5 s pure-Hindi segment. Gradient computed through the exact same `torchaudio.MelSpectrogram` used at LID inference.

```bash
cd part_4.2
python src/run_fgsm_lid_attack.py \
    --lid-checkpoint ../part_1.1/checkpoints/lid_clip_adapt_clean_v2_best_clip.pt \
    --audio ../part_1.1/audio/chunks/lexmodi_original_2h20m_10m__chunk_0024.wav \
    --target-lang english \
    --steps 12 \
    --snr-min-db 40.0 \
    --outdir results/
```

**Result:**

| Condition | Predicted | EN ratio | SNR |
|---|---|---|---|
| Clean segment | Hindi | 0.000 | — |
| FGSM (ε = 0.000250) | **English** | 0.641 | **54.99 dB** |

**Report:** `part_4.2/results/lid_fgsm_attack.json`  
**Audio:** `part_4.2/audio/lid_fgsm_attack_{clean,adv}.wav`

---

## Submission Checklist

- [x] `lexmodi_original_2h20m_10m_16k.wav` — original source segment
- [x] `part_3.1/audi_60s_exact60.wav` — 60 s student voice reference
- [x] `part_3.3/final_audio/lexmodi_mms_fluent_22050.wav` — final 10-min LRL synthesis
- [x] `part_1.1/checkpoints/lid_clip_adapt_clean_v2_best_clip.pt` — LID model weights
- [x] `report/main.tex` + figures — 10-page CVPR-format report
- [x] `impl_note.md` — 1-page implementation note (one design choice per question)
- [x] All Python source files under `part_*/src/` and `part_*/scripts/`
- [x] `pyproject.toml` — environment / dependency spec

---

## Dependencies

Core (via `pyproject.toml`):
```
torch  torchaudio  numpy  scipy  pandas  pyyaml  tqdm  soundfile  librosa  matplotlib
```

Additional (manual install):
```
transformers    # Whisper Large v3
speechbrain     # ECAPA-TDNN speaker encoder
```

All models are downloaded automatically on first run via HuggingFace Hub. No custom weights need to be placed manually except the LID checkpoint provided in this repository.

---

## GitHub Repository

**Link:** https://github.com/Aaditya231250/SU-Assignment2-B23CS1091

> The GitHub link must also be included in the private comment of your Google Classroom submission, per assignment instructions.

---

## References

- Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision*, 2023
- Desplanques et al., *ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation*, Interspeech 2020
- Pratap et al., *Scaling Speech Technology to 1,000+ Languages (MMS)*, 2023
- Sakoe & Chiba, *Dynamic Programming Algorithm Optimization for Spoken Word Recognition*, IEEE TASLP 1978
- McFee et al., *librosa: Audio and Music Signal Analysis in Python*, SciPy 2015
- Goodfellow et al., *Explaining and Harnessing Adversarial Examples*, ICLR 2015
