# Optional pilot weights

The original intact checkpoint was selected at step 25,000 with seed 33027. Its SHA-256 was `4a8d7436deb990e0676c3b7f30a74b037f12db4c966505551485105fe147ef8b`. It represents the single-seed pilot used for Stage 1 scoring.

The tensor-only export of this checkpoint contains the 64 state-dictionary tensors. Its SHA-256 is `5c14eafe00b9702e23b6aef5afc828d7f8a5d34956a247207aac21c860f079d6`.

The demo accepts either a plain encoder state dictionary or a selected checkpoint with a `weights` field. To exercise the frozen weights on synthetic inputs, run `coral-encoder-demo --weights path/to/pilot_intact.pt`. The demonstration uses unit density scale on the synthetic library. The method notes give the fitted pilot calibration. The standard installation uses a seeded synthetic example. Git ignores local checkpoint files.
