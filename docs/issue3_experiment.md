# Issue #3 experiment prototype

This standalone script processes the 19 clean WAV files supplied for the experiment. It creates deterministic synthetic white and pink noise at 5 dB and 10 dB SNR, then compares the same spectral-subtraction filter using the first 0.5 seconds and pauses detected by a simple energy VAD. The latter is an approximation; it does not call the repository's Silero VAD.

The repository's `speech_denoise/spectral.py` is currently a contract stub, so the script contains its own experimental magnitude spectral-subtraction implementation. It does not modify the production CLI.

## Run

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-experiment.txt
python scripts/issue3_experiment.py path/to/clean_wavs results/issue3/run
```

The runner writes clean, noisy, and processed WAV files, `metrics.csv`, and `transcripts_template.csv`. The template includes an automatic estimate of leading silence; verify it by listening before treating it as a label. Optional PESQ/STOI columns remain blank unless the optional packages are installed. The repository's Silero VAD is not used by this experiment.

## ASR, WER, and Daniil's analysis

Install `faster-whisper` separately, fill `transcripts_template.csv` with verified reference phrases, then run:

```bash
pip install faster-whisper matplotlib soundfile
python scripts/score_issue3.py results/issue3/run \
  --references results/issue3/transcripts_template.csv \
  --model small --language ru --device cpu --compute-type int8
```

The same model and decoding settings are used for each clean, noisy, and processed WAV. `asr_transcripts.csv` contains hypotheses; `wer.csv` is created only when references are supplied. Normalization lowercases, maps ё to е, and removes punctuation. WER is word-level edit distance divided by reference word count. Hypotheses must not be used as reference text.

When reference text and PESQ/STOI values are present, the scorer also writes `divergence_examples.csv` for outputs where PESQ or STOI improves over the noisy input while WER worsens. Up to ten matching cases receive clean/noisy/processed spectrogram PNGs. This automates candidate selection; listening is still needed to interpret consonant losses and confirm the perceptual result. An empty divergence file means no matching case was found under the computed metrics; it does not prove that no such case exists perceptually.

The checked-in CSV and `results/issue3/RESULTS.md` describe the run over the 19 supplied recordings. Generated WAVs are not checked in because they can be reproduced by the script. `listening_candidates.csv` points to example conditions in the generated output; candidates still need to be listened to and classified.

## Scope still pending

- Verify that the corpus contains five phrases per participant and both initial-pause cases; the supplied 19 files do not establish this.
- Replace synthetic noise with the intended recorded noise sources if the goal is a real-world noise comparison.
- Compare the energy-VAD approximation against the project's Silero VAD.
- Obtain and manually verify reference text, then run the optional ASR/WER workflow above.
- Install PESQ/STOI dependencies and regenerate metrics to support Daniil's requested perceptual-versus-WER analysis.
- Listen to the candidates and identify examples where processing helps, hurts, or has little effect.

The existing run is a partial prototype, not completion of every Issue #3 acceptance criterion or Daniil's analysis. In particular, it does not yet establish the required phrase/pause corpus design, use recorded noise sources or Silero VAD, report WER, or provide listening-confirmed perceptual examples.
