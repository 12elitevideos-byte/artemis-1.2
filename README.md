# Artemis 1.2

A 30-million-parameter chat AI that runs **entirely in your browser** (no server, nothing you type leaves your device).
Trained from scratch by McKai Neumann on a single consumer GPU, then tuned to chat.

**It is a tiny hobby model and often gets facts, maths and instructions wrong.** On our own 10-question test it scores 8/20.

Try it: open the GitHub Pages site for this repo (Settings > Pages).

- Model: 7-layer decoder-only transformer, 30.9M parameters, 512-token context, own 16k BPE tokenizer
- Weights: `weights.bin` (fp16, 62 MB), run by `engine.js` (plain JavaScript)

(c) 2026 McKai Neumann. Licensed CC BY-NC-ND 4.0 (see `LICENSE.txt`): share unmodified with credit, no commercial use, no modified versions. Not open source.
Third-party data credits: `NOTICE.txt`.
