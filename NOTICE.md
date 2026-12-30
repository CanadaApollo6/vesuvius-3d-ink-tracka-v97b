# Third-Party Attributions & Model Licenses

All original Track A v9.7b code in this repository is released under the MIT License (`LICENSE`).
Weights and upstream code files are licensed per `provenance/weights_allowlist.json`:

- **Surface segmentation (`checkpoint_best.pth`, m7)**: Vesuvius Challenge official surface model
  (`https://huggingface.co/scrollprize/surface_m7_nnunet`, commit `cd83ccf7`) (**Apache-2.0**).
- **Zero-umbilicus polarity classifier (`snapnet_v3_best.pth`)**: Trained from scratch by this submission
  on 5 non-Grand-Prize scrolls (`PHerc0139`, `0009B`, `0500P2`, `0814`, `0343P`; 0 GP scrolls) (**MIT**).
- **ScribblePU reader pair (`reader-pu-bhand.pth`, `reader-pu-deconly-soup50.pth`)**: Public
  `domenicor046/scribble-pu` checkpoints fine-tuned from official `reader-v3` on non-GP scrolls (**MIT**).
- **Studio-CPT architecture (`src/studio_model.py`)**: Unchanged upstream `DeepResidualUNet` architecture
  from `https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt` (commit `bf66f753`),
  Copyright (c) 2026 Priyank Aranke, licensed under the **MIT License**.
- **Studio-CPT base (`studio-multiscroll-cpt-20261023-ema.safetensors`) & v9.7b decoder delta
  (`v97_studio_decsharp_decoder_only.safetensors`)**: Public `priyankaranke/vesuvius-studio-multiscroll-cpt`
  base weights (**CC BY-NC 4.0**); our compliant decoder-only delta is distributed under **CC BY-NC 4.0**
  and losslessly merged via `src/reconstruct_studio_v97.py`.
- **Training coordinates**: All 198 logged training regions are recorded in `training_regions.csv`
  (0 placeholders, minimum 870.4-voxel margin below every 2027 Grand Prize reserved boundary).
