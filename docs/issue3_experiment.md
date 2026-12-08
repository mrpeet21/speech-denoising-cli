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

The runner writes clean, noisy, and processed WAV files, `metrics.csv`, and a blank `transcripts_template.csv`. Optional PESQ/STOI columns remain blank unless the optional packages are installed. WER is not computed: verified reference transcripts and a fixed ASR configuration are not available yet. Do not use ASR output as ground truth.

The checked-in CSV and `results/issue3/RESULTS.md` describe the run over the 19 supplied recordings. Generated WAVs are not checked in because they can be reproduced by the script. `listening_candidates.csv` points to example conditions in the generated output; candidates still need to be listened to and classified.

## Scope still pending

- Verify that the corpus contains five phrases per participant and both initial-pause cases; the supplied 19 files do not establish this.
- Replace synthetic noise with the intended recorded noise sources if the goal is a real-world noise comparison.
- Compare the energy-VAD approximation against the project's Silero VAD.
- Add verified references, run one ASR model with identical decoding and normalization settings across all variants, and calculate WER.
- Listen to the candidates and identify examples where processing helps, hurts, or has little effect.
