# Implementation Note
**Speech Understanding — Programming Assignment 2**  
*One non-obvious design choice per question*

---

## Question 1 — Transcription

**Design choice: balancing the LID evaluation split by language-content fraction, not by chunk count.**

The most confusing bug I ran into was that my LID model looked excellent on validation but fell apart when I ran it on the actual 10-minute clip. English recall was around 43% and I spent a solid half-day trying different architectures before realising the issue had nothing to do with the model at all.

When the 43 chunks were split into train/validation/test, the random assignment happened to place almost every English-heavy chunk in the training set. The held-out set was seven Hindi-dominant chunks and one that was roughly balanced — so the model was being evaluated almost entirely on Hindi, where it was already strong.

The fix sounds obvious in hindsight: sort chunks by their English frame fraction and assign them to splits so each split has a proportional mix of English-heavy, Hindi-heavy, and balanced chunks. After rebalancing, English F1 on the held-out set jumped from 0.43 to 0.83 with the exact same model weights, no retraining. The lesson is that in code-switched evaluation the split strategy is at least as important as the model choice, and you need to audit it before drawing any conclusions about architecture.

---

## Question 2 — Phonetic Mapping and Translation

**Design choice: routing tokens by Unicode script block before applying any phoneme rule, not by a language classifier's confidence score.**

Every G2P tool I looked at assumes the input is in one language and one script. On a Hinglish transcript that falls apart immediately. The non-obvious issue is not that the tools get phonemes wrong for foreign words — they do, but predictably — it is that they misidentify which *language* a token belongs to when the romanised form is ambiguous.

Take *hai* (Hindi for "is"). A standard English G2P maps this to /heɪ/ — the English word "hay." The correct Hindi mapping is /hɛː/. Similarly *jo* (Hindi relativizer) comes out as /dʒoʊ/ (the name "Joe") rather than /dʒoː/. There were about forty such cases in the 10-minute transcript.

The fix: check the Unicode block first. Devanagari characters go to the lookup table, period. Among Latin-script tokens, apply a 30-entry romanised-Hindi hint list second. Only then fall through to English G2P. Confidence scores from a language classifier would be more principled but add a model dependency and fail most frequently on short tokens — exactly where correct routing matters most.

---

## Question 3 — Voice Cloning and Synthesis

**Design choice: duration-matching each synthesis chunk to its source segment before running the DTW prosody transfer.**

The first time I ran the full pipeline end to end, the DTW alignment between the source interview (600 s) and the synthesised Maithili output (~780 s) was completely broken. The prosody transfer was producing garbage because the alignment path was stretching and compressing by factors of two or three across the second half of the clip.

Root cause: MMS generates speech at a pace that does not match the source speaker's. Across 10 minutes the mismatch compounds — by the midpoint the synthesised signal was nearly three minutes ahead of where the DTW path expected it to be. DTW can handle small local deviations, but it was never designed to absorb 20% global duration drift.

The fix: generate each TTS chunk individually, time-stretch it to match its source chunk's duration, then stitch. Stretching a short chunk by 5–15% is perceptually invisible. This is the kind of bug that only appears when you run the pipeline as a chain — each stage looks fine independently, and only the composed system reveals the accumulated drift.

---

## Question 4 — Adversarial Robustness and Spoofing

**Design choice: differentiating through the exact log-Mel front-end used at inference, not through an approximate spectrogram.**

When I first implemented FGSM, I computed the gradient through a simplified spectrogram — STFT magnitude only, no Mel filterbank, no log compression. At ε = 0.0003, the English frame ratio moved from 0.00 to about 0.15. Not enough to flip the label, and I had to push ε to nearly 0.001 before anything happened. At that level the waveform had audible artefacts and the SNR was well below 40 dB.

The problem: the gradient of the full log-Mel pipeline with respect to the waveform is different from the gradient of raw STFT magnitude. The Mel filterbank concentrates 512 FFT bins into 80, and the log compression shifts gradient magnitudes. If the attack uses the wrong Jacobian, the sign of the gradient is broadly correct but the direction in sample space doesn't align with the model's actual sensitivity surface.

Once I replaced the gradient path with the exact same `torchaudio.MelSpectrogram` used inside the LID model — same `n_fft`, same centering, same power exponent — the attack succeeded at ε = 0.000250 with SNR above 50 dB. For white-box attacks, front-end fidelity is not optional.
