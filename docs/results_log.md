# RESULTS_LOG.md

Chronological log of every step, what changed, the results and the decision. All numbers come from code that was actually run.

## Iteration 0: Step 0, project understanding (27 Nov 2026)
**What was done**
- Read the repo (food-ageing mid-sem project), Report Format.docx (template), SafeRoutePlanner_Sonia_Panel2.pdf (sample report).
- Extracted the 5 dataset zips to `data/raw/` (4,851 JPEGs).
- `python -m src.fakeprod.inventory` → `data/manifest_fakeprod.csv`: per-image metadata, EXIF, MD5, pHash/dHash, image statistics on 1024-px copies.
- Exact-duplicate, pHash near-duplicate, burst/time-gap and session analysis.
- Preliminary capture-only leakage test (`results/dataset_analysis/capture_only_leakage_prelim.csv`).
- Contact sheets: `results/dataset_analysis/contact_{adidas,jockey}.jpg`.

**Findings**
- Counts verified against the expected sizes (see PROJECT_UNDERSTANDING.md §3.2). 322 exact duplicates, nearly all in Shashwat 10x Jockey.
- The "100x" folders are labelled 10x; EXIF shows phone digital/hybrid zoom (no microscope).
- Devices: Raghav = CMF by Nothing Phone 1; Shashwat = Samsung Galaxy S23. Everything shot on 27 Nov 2026, 13:47–16:07; each class×zoom cell is a single session.
- Capture-only classifiers reach balanced accuracy 0.99 (Shashwat Adidas), 0.87 (Shashwat Jockey), 0.80 (Raghav Adidas), 0.77 (Raghav Jockey). Shashwat's real Adidas images were all shot with flash.
- Raghav fake 10x: 67 portrait images (orientation leak).

**Decision:** grouped temporal-block CV + held-out temporal blocks + cross-dataset as the primary generalisation test; photometric/orientation normalisation; the capture-only baseline is reported next to every model. Waiting for user review of PROJECT_UNDERSTANDING.md before training.

## Iteration 0b: team answers and restructuring (27 Nov 2026, evening)
- Team: zoom is 10x (not 100x); lighting/background/camera same as the initial set-up; Adidas real and fake are both white (the grey look is colour grading); the professor's combinations and Entrupy notes are "somewhere in notes" (use the defaults). Third Entrupy reference found in docs/midsem_report.md: EP4449351A1.
- New self-contained repo folder `FakeProductDetection/`; raw data moved to `data/raw/`.
- `prepare.py`: 322 MD5 duplicates dropped → 4,529 unique; EXIF transpose + portrait→landscape; 2048-px cache; 10 temporal blocks per cell; test = blocks 2 and 7; burst cells purge 10% at block edges (420 images).

## Iteration 1: capture-only baseline + frozen-feature screen (14 backbones × {global, ms} × 2 persons × 2 brands)
**Protocol:** ridge probe (closed form, inner grouped 3-fold CV for C), dev 5-fold StratifiedGroupKFold × 3 seeds, fit-on-dev → held-out test, and external = other person's full data.
An LBFGS logistic-regression head was too slow under nested CV (minutes per config), so it was replaced by the exact ridge path (seconds per config). LR is kept as an alternative head for finalists.

**Capture-only baseline** (`results/<brand>/capture_baseline.csv`), balanced accuracy, best head:
| | Raghav CV / test / ext | Shashwat CV / test / ext |
|---|---|---|
| Adidas, image stats | 0.763 / 0.825 / 0.362 | 0.980 / 0.977 / 0.400 |
| Adidas, EXIF (XGB) | 0.694 / 0.950 / **0.848** | 0.783 / 0.875 / 0.500 |
| Jockey, all capture (XGB) | 0.871 / 0.925 / 0.472 | 0.822 / 0.949 / 0.488 |
| Jockey, all capture (ridge) | 0.820 / 0.860 / 0.555 | 0.652 / 0.809 / **0.689** |
→ Within-dataset (CV and held-out test) accuracy can be explained largely by capture conditions. External accuracy is mostly ~0.5, but leaks can transfer by coincidence (EXIF exposure R→S Adidas 0.85).

**Frozen screen** (`results/<brand>/frozen_screen.csv`): every backbone reaches CV 0.89–1.00 and held-out test 0.88–1.00 in both phases (saturated, so within-dataset numbers cannot rank models). External accuracy is 0.41–0.78.
Ranking by selection score = mean(CV, external) over both persons; test not used:
- Adidas: dinov2_b global (CV .936, ext .693), dinov2_l ms (.990/.630), dinov2_l global, dinov2_b ms, dinov2_s global (ext .672).
- Jockey: convnext_t_ms ms (.990/.665), dinov2_b global (.949/.704), convnext_t_ms global, dinov2_b ms, deit_s global.

**Decision:** treat cross-dataset accuracy as the discriminating metric. Next: multi-scale ablation on the top backbones, photometric variants (norm/gray) to test whether removing capture cues helps transfer, heads, zoom study, fine-tuning sweep.

## Interruption at ~19:45 (27 Nov): recovery
- The Claude session ended while three background jobs were running. The Adidas fine-tune sweep survived as an orphan process (2/22 runs done), the `norm` feature extraction crashed (multiprocessing `UnpicklingError: pickle data was truncated`; no file written), and the multi-scale ablation was killed (no rows written, because results are only appended at the end of a stage).
- Fix: all remaining compute moved into a **detached, resumable orchestrator** (`src/fakeprod/orchestrate.py`, stage list in `configs/pipeline_stages.json`, done-markers in `results/_state/`, launcher `run_pipeline.ps1`). It is independent of the chat session; re-running the launcher resumes from the first unfinished stage.
- Speed: the XGBoost head now uses a fixed depth of 3 (no inner grid), since it is only an alternative head.
- First fine-tuned results (MobileNetV3, Adidas): inner-val 1.00, held-out test 1.00 / 0.93, external 0.49 / 0.52 (chance level). This matches the frozen screen: within-dataset accuracy is saturated, and cross-person transfer is the real test.

## Iteration 2: multi-scale ablation, Adidas (`results/adidas/frozen_scales.csv`)
Views compared for DINOv2-B/L/S and ConvNeXt-T 4-stage: global, mid, fine, micro, fine+micro, global+mid, global+local, 4-scale concat, all-crop mean, patch vote (fine/micro), handcrafted alone, deep+handcrafted.
- Within-dataset: all views 0.83–1.00 CV, test 0.90–1.00 (saturated).
- Cross-person (external bal. acc.):
  - S→R: best DINOv2-L global+local **0.800**, ms 0.760, global 0.725. Multi-scale helps.
  - R→S: best DINOv2-B **mid 0.750**, global 0.645, micro 0.299 (inverted). Micro-texture learned from Raghav's phone/item flips on Shashwat's.
  - Handcrafted texture alone: within 0.92–0.96 but external 0.28–0.50, so it does not transfer. Deep+handcrafted does not improve transfer.
- Diagnosis: many external scores <0.5 mean the decision threshold shifts across phones/lighting; ranking ability is higher. Sanity check DINOv2-B global: external AUC 0.700 (R→S) / 0.863 (S→R) against bal. acc. 0.645 / 0.740.
- **Change (critic mode):** report external AUC next to balanced accuracy, and add an unsupervised domain-adaptation variant (`target_norm`): external features are standardised with the target set's own unlabelled mean/std (per-phone calibration; labels never used). Sanity: R→S AUC 0.700→0.752, bal. acc. 0.645→0.652; S→R unchanged (0.740). Queued as stages `da_adidas`, `da_jockey`.
- Orchestration: frozen ablations moved to a parallel "frozen" lane (`configs/pipeline_stages_frozen.json`) so they run while `norm`/`gray` features extract on the main lane.

## Iteration 3: Jockey scales, zoom study, multi-zoom fusion, photometric variants
- **Jockey scales** (`results/jockey/frozen_scales.csv`): DINOv2-B **global+local**: external 0.846 R→S (AUC 0.908) / 0.711 S→R, against global alone 0.750 / 0.657 and 4-scale concat 0.567 / 0.676. Global context + local texture is the best transferring view. Handcrafted alone: external 0.49–0.66.
- **Cross-zoom** (`frozen_zoom.csv`): within person, the same zoom gives 0.95–1.00; zoom-to-zoom transfer 0.46–0.98 (6x↔10x best, 3x→10x poor). Single-zoom models transfer across persons poorly (mostly 0.4–0.7), except S 10x→R 10x ConvNeXt 4-stage 0.84. All-zoom training transfers better than any single zoom.
- **Multi-zoom fusion** (`multizoom.csv`): within dataset 1.00. External late fusion: Adidas S→R 0.867 (single zooms 0.68/0.49), Jockey S→R 0.70; R→S ≈ 0.50 (threshold shift).
- **Photometric variants** (`frozen_variants.csv`):
  - Within-dataset CV is unchanged by normalisation or grayscale, so separability is not explained by global brightness/colour alone.
  - Adidas: no consistent transfer gain.
  - Jockey: normalisation raises R→S external AUC (DINOv2-B ms 0.810→0.915, DINOv2-L ms 0.605→0.861, DINOv2-S ms 0.754→0.841) but often lowers S→R.
- Several configs have external bal. acc. 0.50 with AUC 0.80+ (e.g., Adidas DINOv2-L ms R→S: 0.500 / 0.810). The scores rank well but the 0.5 threshold is miscalibrated across phones; the target-standardisation stage (`da_*`) addresses this.
- Added stage `variants2_*` (norm/gray for the global+local, all-crop and mid views) so that `finalize` can rank them too.

## Iteration 4: unsupervised domain adaptation; smoke tests of the downstream pipeline
- **Target standardisation** (`frozen_da.csv`), external bal. acc. plain → DA:
  - Adidas: DINOv2-L ms R→S 0.500→0.759; DINOv2-B mid S→R 0.520→0.765; DINOv2-L global R→S 0.529→0.740. AUC barely changes, confirming the problem was the threshold, not the ranking.
  - Jockey: DINOv2-B global R→S 0.750→0.820; S→R mostly unchanged.
  - Reported as a clearly labelled enhancement (uses unlabelled target-phone images); the pre-registered finalist selection does not use DA.
- **Smoke tests** (`logs/smoke_manifest.json`) on existing artifacts before the automated finalist stages run:
  - Independent re-evaluation from RAW JPEGs, ridge probe: prediction correlation 0.999–1.000, label agreement 99.5–100%, |Δ bal. acc.| ≤ 0.005.
  - Fine-tuned MobileNetV3: correlation ≈ 0.97, label agreement 97–98%; one held-out image flips (0.975 vs 1.000). The cause is the different decode path (full-resolution Lanczos vs JPEG DCT downscaling of the 2048 cache); within tolerance, documented.
  - Robustness and Grad-CAM scripts run correctly. Smoke outputs were deleted so they cannot enter the final results.
- **Failure-mode finding** (Grad-CAM, MobileNetV3 trained on Raghav, tested on Shashwat): the only 5x fake recognised is a blurred frame; Raghav's fake 5x session was less sharp (Laplacian var. 55 vs 77). The network partly learned blur = fake, a capture shortcut.

## Iteration 5: which magnification matters (top-10 frozen configs by the selection rule, all-zoom training)
Mean per-zoom balanced accuracy (held-out test | cross-person):
- Adidas: 2x 0.997 | 0.655; 5x 0.985 | 0.640. Low zoom (logo + global layout) is as informative as 5x texture.
- Jockey: 3x 1.000 | 0.662; 6x 0.997 | 0.590; **10x 1.000 | 0.788** (R→S 0.758, S→R 0.818). For texture-only products, the highest phone zoom carries the most transferable information.
- Within a dataset every zoom is ≈1.0, so magnification matters only for generalisation.
- Extra variants (norm/gray on global+local, all-crop, mid views): raw stays best for the strongest Jockey view (DINOv2-B gl 0.846/0.711).

## Speed fix during the Jockey sweep (27 Nov, ~23:20)
- Jockey runs took ~10 min, of which most was evaluation: GPU at 12% and CPU at 10% during evaluation, because plain and TTA predictions were computed in two separate passes, each spawning a fresh set of Windows DataLoader workers.
- `finetune.predict(..., both=True)` now returns plain and TTA probabilities from one pass. The predictions are identical by construction (same model, same transforms); only wall-clock time changes. Runs from the next sweep job onward use it.

## Iteration 6: user priority = best final real-vs-fake accuracy per brand; combined-data models
**User request (28 Nov, ~00:45):** report the best final accuracy for Adidas vs fake and for Jockey vs fake (single or combined data), not the Raghav-vs-Shashwat difference.
**Change:** a new "combined" lane (`configs/pipeline_stages_combined.json`) trains on BOTH persons' development data, selects by combined grouped 5-fold CV × 3 seeds (test not used), and reports on both persons' held-out test blocks. Cross-person results are kept as a supporting generalisation analysis.

**Frozen probes, combined CV** (`results/<brand>/frozen_combinedcv.csv`), top configs:
| Brand | Best (by CV) | CV bal. acc. | CV AUC | Held-out test acc. / bal. acc. | per zoom (test bal. acc.) |
|---|---|---|---|---|---|
| Adidas | DINOv2-L, 4-scale concat | 0.995 ± 0.006 | 0.9999 | 0.988 / 0.988 | 2x 1.000, 5x 0.977 |
| Jockey | DINOv2-L, 4-scale concat | 0.992 ± 0.002 | 0.9997 | 1.000 / 1.000 | 3x/6x/10x 1.000 |
- Multi-scale vs global view (same encoder family, combined CV): Jockey DINOv2-B global 0.951 vs DINOv2-L 4-scale 0.992; Adidas DINOv2-L global 0.980 vs 4-scale 0.995. **The multi-scale view gives the best accuracy in both phases.**
- Next: combined fine-tuning (8 architectures), `finalize_combined` (test-free selection), multi-seed + CV of the chosen net, equal-weight ensemble decided by development OOF, robustness, Grad-CAM, independent re-evaluation.

## Hang in the combined lane (28 Nov, 00:52–01:04): fixed
- The first combined fine-tune (EfficientNet-B0, Adidas, both persons) hung before epoch 1: 4.9 s CPU in 11 min, GPU 1%. Likely a Windows DataLoader-worker spawn deadlock while two lanes started workers concurrently. Killed with `taskkill /T`; the sweep moved on.
- **Fix:** `sweep.py` now has a progress watchdog. A job whose training log is not written for 12 min is killed (whole process tree) and retried once. Retry stages `ftboth_retry_*` re-run any missing combined jobs before `finalize_combined`. (While editing, `sweep.py` was briefly saved with broken string literals; caught by an `ast.parse` check and fixed before any stage imported it.)

## Worker crashes in the combined lane (28 Nov ~01:20)
- Two combined Adidas fine-tunes crashed: an `OSError: broken data stream` in a DataLoader worker, and "worker exited unexpectedly". A full decode of all 4,529 cached JPEGs found 0 corrupt files. Free RAM was only 5.2 GB / 23.8 GB with two training lanes plus a robustness stage running, so memory pressure is the probable cause.
- Fix: the robustness probe path now loads test images lazily (it previously held all 2048-px test images in RAM, ~7.5 GB for Jockey). Failed combined jobs are re-run by the `ftboth_retry_*` stages; the watchdog retries crashed jobs once.

## Second session drop (28 Nov ~01:27): pipeline killed; scheduled-task auto-resume
- This time the Claude session's end terminated all pipeline processes, including the `Start-Process` orchestrators; only stale lock files remained.
- **Fix:** Windows scheduled task `FakeProductPipeline` runs `run_pipeline.ps1` every 10 min for 24 h. It runs outside the session's process tree. Re-launching is idempotent: an orchestrator exits if its lane's lock PID is alive, and finished stages are skipped via `results/_state/*.done`. Restarted 01:38: main lane resumed `robust_probe_adidas_shashwat`, combined lane resumed `ftboth_jockey` (finished jobs skipped).
- Remove after the project: `Unregister-ScheduledTask -TaskName FakeProductPipeline -Confirm:$false`.

## Combined Jockey fine-tuning trimmed (28 Nov ~02:05)
- With two lanes training concurrently, a combined Jockey fine-tune took ~18 min (≈80 s/epoch). To keep the schedule, the combined Jockey comparison was reduced to EfficientNet-B0, ConvNeXt-T, ViT-S/16, DINOv2-S and MobileNetV3-L (deployment). Swin-T, ResNet-50 and DeiT-S remain covered by the single-dataset sweeps. The running sweep was stopped after ConvNeXt-T finished; the orchestrator re-ran the stage with the shorter list (finished jobs skipped).

## Schedule optimisations (28 Nov ~03:15)
- `evaluate_independent.py`: raw-JPEG reconstruction now runs in a 10-thread pool in chunks of 48 (order preserved, bounded memory). The computation is unchanged. Check on 12 images: probe correlation 0.999 / agreement 100%; fine-tuned correlation 1.000 / agreement 100%.
- Dropped optional stage `ftnormcnn_jockey` (normalised input for the best Jockey CNN). Normalisation is covered by the frozen variants and the finalist `ftnorm_jockey` run.
- Jockey finalist ViT-S/16 CV (Raghav): out-of-fold bal. acc. 0.953, AUC 0.995.

## Iteration 7: combined fine-tuning and finalist selection (28 Nov ~03:56)
Combined (both persons) fine-tunes, inner-val / held-out test bal. acc.:
- Adidas: ConvNeXt-T 0.984/0.964, DeiT-S 0.984/0.964, ViT-S 0.984/0.988, Swin-T 0.953/0.952, ResNet-50 0.952/0.926, EffNet-B0 0.936/0.963, MobileNetV3 0.904/0.951, DINOv2-S 0.748/0.657.
- Jockey: ViT-S 1.000/0.991, MobileNetV3 0.991/0.982, ConvNeXt-T 0.988/0.974, EffNet-B0 0.951/0.954, DINOv2-S 0.563/0.565.
- **Selection (test not used):** frozen DINOv2-L 4-scale for both brands (combined CV 0.995 / 0.992). Fine-tuned: Adidas DeiT-S (3-way tie on the 63-image inner val; tie-break = fewer parameters), Jockey ViT-S/16.
- Observation: fine-tuning DINOv2-S collapsed (inner val 0.56–0.75) although it is among the best frozen encoders; lr 1e-4 is probably too high for its features. Reported as a limitation, not tuned on test.
- Queued: seeds 1–2 and 5-fold CV of the chosen fine-tuned nets, robustness, Grad-CAM, `ensemble` (probe vs fine-tuned vs 0.5/0.5 ensemble, decided by development OOF), independent re-evaluation of the combined models.

## GPU fault with four concurrent GPU jobs (28 Nov 05:51)
- A fourth "extra" lane was started at 05:30 to run combined-Jockey robustness/Grad-CAM early. At 05:51 two probe-robustness processes failed at the same moment with `CUDA error: an illegal memory access`, and the combined Jockey CV training stalled (killed and restarted by the watchdog). This is consistent with a GPU/driver fault under four concurrent GPU processes, not a code error (the same code ran without error with ≤3 processes).
- **Fix:** back to two concurrent lanes (main + combined). The extra lane's stages were returned to the combined lane (after the CV, before `ensemble_combined`), its failure counter cleared, and the extra lane file emptied. Failed stages are retried by the orchestrators.

## Self-audit: silently failed sweep jobs (28 Nov ~06:00)
- Problem: `sweep.py` returned exit code 0 even when a job failed, so a stage could be marked done with missing runs. Found when the combined Jockey CV died in the 05:51 GPU fault but its stage was marked done.
- Audit of all completed sweep stages (expected vs present outputs) found 6 more missing jobs, all from the memory-pressure (≈01:20) and GPU-fault (05:51) windows: Jockey EffNet-B2 (Shashwat); Adidas EffNet-B0 seeds 1–2 (Shashwat); Adidas EffNet-B0 `norm` (both); Jockey ViT-S `norm` (Shashwat).
- Fix: `sweep.py` now exits 1 if any job is missing at the end. The done-markers of the affected stages (`ft_sweep_jockey`, `ftseeds_adidas`, `ftnorm_adidas`, `ftnorm_jockey`, `ftboth_cv_jockey`) were removed, so the orchestrators re-run only the missing jobs.
- Impact on selection: none. EffNet-B2 (Jockey) lacked a Shashwat run and so was not eligible; the other missing runs are extra seeds and ablations of already-selected models.
- 06:40: robustness of the single-person Jockey probe took 48 min (14 perturbations × ~400 images × 23 crops). The Shashwat counterpart was dropped to save time. Robustness is reported for: the Raghav single-person probes (both brands), the Shashwat Adidas probe, all single-person fine-tuned finalists, and both combined final models (full held-out test).

## Bug found and fixed: fp16 overflow in evaluation (28 Nov 07:07)
- Jockey EfficientNet-B2 (Shashwat) failed twice with `ValueError: Input contains NaN`. Training was fine (inner val 0.996, held-out test 0.997). The NaN appeared when scoring the external set: on some images the fp16 logits overflowed to ±inf, and averaging +inf and −inf over TTA views gives NaN. This also explains the original silent failure of this job.
- **Fix** (`finetune.predict`): any batch with non-finite fp16 logits is recomputed in fp32. Finite predictions are unchanged. The stage was re-queued with the fixed code.
- 07:30 re-plan: the combined-Jockey probe robustness (DINOv2-L, ~800 images × 14 perturbations) runs long and was blocking the combined Jockey CV that decides the final Jockey model. Moved `ftboth_cv_jockey` to the main lane (after `ft_sweep_jockey`); `ensemble.py` now waits for the fine-tuned CV predictions before deciding. Dropped the remaining `ftnorm_jockey` re-run (Shashwat; Raghav's run covers the ablation).

## Iteration 8: FINAL MODELS (28 Nov ~08:55)
Decision rule: highest development out-of-fold balanced accuracy on the pooled (both-person) development data, among {frozen probe, fine-tuned net, 0.5/0.5 ensemble}; the test set was not used.
| Brand | Dev OOF: probe / fine-tuned / ensemble | Chosen | Held-out test (both persons) | 95% CI |
|---|---|---|---|---|
| Adidas | 0.988 / 0.910 (DeiT-S) / 0.973 | DINOv2-L 4-scale probe | **98.8%** acc. (81/82), bal. acc. 0.988, AUC 0.999; 2x 100%, 5x 97.6% | 96.3–100% (cluster bootstrap) |
| Jockey | 0.994 / 0.980 (ViT-S) / 0.985 | DINOv2-L 4-scale probe | **100%** acc. (736/736), AUC 1.000; 3x/6x/10x 100% | ≥ 99.6% (rule of three) |
- Alternatives on the same test: Adidas fine-tuned DeiT-S 96.3%, ensemble 96.3%. Jockey fine-tuned ViT-S 99.1%, ensemble 99.2%.
- CI method fix: for zero errors the bootstrap CI degenerates to [1, 1], so the exact one-sided 95% bound (1 − 3/n) is reported instead.
- Robustness (held-out test, bal. acc.): the combined Jockey probe stays ≥ 0.90 under every degradation (blur σ4 0.939, noise σ32 0.903, bright ×1.4 0.926, JPEG q10 0.933) and ≥ 0.99 under mild ones. Fine-tuned EffNet-B0 collapses under strong noise (0.25–0.53).

## Final verification and timing (28 Nov ~09:56)
- Independent re-evaluation of the single-dataset finalists (`results/independent_eval.csv`, 18 checks): frozen probes differ from the logged balanced accuracy by ≤ 0.008 (prediction correlation ≥ 0.994); fine-tuned networks by ≤ 0.04, all on external sets (decode-path sensitivity). Combined final models (`independent_eval_combined.csv`): Adidas probe identical (0.988); Jockey probe 0.999 vs logged 1.000 (1 of 736 images flips).
- Timing bug fixed (half-precision encoder fed float32 without autocast); timing now measures the FINAL combined probes. Per photograph: final DINOv2-L 4-scale probe 0.34 s GPU / 8.3–8.6 s CPU; fine-tuned MobileNetV3 / EffNet-B0 / ViT-S 0.12–0.13 s GPU, 0.13–0.15 s CPU.
- All pipeline stages complete. Next: final report build, visual check, README, git.

## Iteration 9: overfitting review and anti-overfitting study (28 Nov ~10:40)
**User question:** are the final models overfit? **Answer: yes, to the capture session/phone.** Held-out test blocks share the session, sock and lighting with training, and capture statistics alone reach 0.98 within a dataset. Accuracy on the other person's phone was 0.68 (Adidas) / 0.78 (Jockey).
**New evaluation: leave-one-phone-out (LOPO).** Train on all photographs of one phone, test on all of the other. Grid (`src/fakeprod/antioverfit.py`): 11 feature sets × 5 views × domain standardisation {none, per phone, per phone×zoom} × capture-invariant projection {no, yes} × PCA {none, 128} × C {0.01…100}.
**Adidas grid result, and a second kind of overfitting:** the best of 660 configs averages 0.842 (R→S 0.874, S→R 0.810; DINOv2-L gray, 4-scale, per-phone std.). But choosing on one direction and testing on the other gives only 0.453 / 0.725 (mean 0.589). With ~200 images per phone, picking the max over hundreds of settings overfits the selection itself, so 0.842 is optimistic and will not be reported as the result.
**Pre-registered rule (written before seeing the Jockey grid):** each brand's recipe is chosen by the best mean LOPO of the OTHER brand (no labels of the evaluated brand used), and the deployed model of that brand uses exactly this recipe. Its LOPO accuracy is the honest unseen-phone estimate. The within-brand oracle (optimistic) and within-brand cross-fit (pessimistic) are reported as bounds.

## Iteration 10: de-overfitted consensus detector and local web app (28 Nov ~10:50)
- Within-product selection over 660 configs overfits the selection itself; the pre-registered cross-brand rule gave Adidas 0.717 and Jockey 0.642 (strict). Paired average effects over all configs: per-phone×zoom standardisation +0.069 (Adidas, helps 79%) and +0.107 (Jockey, helps 97%); capture projection −0.025/+0.000; PCA −0.029/−0.004. Multi-scale views and grayscale input are best on average in both.
- **Consensus recipe** (one recipe for both products, from average effects, no per-product tuning): DINOv2-B + DINOv2-L (probabilities averaged), grayscale-normalised, global+local view, per-phone×zoom standardisation, C = 1 (`src/fakeprod/consensus.py`).
  - Adidas: seen phones 100.0%; unseen phone R→S 0.657, S→R 0.790, **mean 0.723** (before 0.676).
  - Jockey: seen phones 99.6%; unseen phone R→S 0.838, S→R 0.701, **mean 0.769** (before 0.778, which was optimistic); **10x unseen 0.967 / 0.862**.
  - Disclosure: DINOv2-L alone would score higher on Adidas (0.828/0.820) but was not switched to after seeing the test phone.
- Deploy models saved to `models/deploy/<brand>_dinov2_{b,l}.npz` (trained on all photographs of both phones). Local app `app/app.py` (Streamlit) at http://localhost:8501 with calibration modes (known phone / pooled / batch). Tested in the browser: Adidas 4/4 and Jockey 6/6 sample photos correct; batch calibration on raw JPEGs 8/8 for both products (functional checks; the deploy model saw these photos in training).
- Report: new Section 7.1 (overfitting analysis and reduction) and 7.7 (local web app); abstract and conclusion updated.

## App change: no phone question (28 Nov ~11:15)
- User request: the app must not ask which phone took the photo. Calibration is now automatic (`DeployModel.predict_auto`): EXIF make/model identifies the two training phones (CMF Phone 1, Galaxy S23) and uses that phone's statistics; 8+ photos from unknown phones uploaded together are calibrated on the batch; otherwise the average of the training phones is used.
- Measured the single-photo unknown-phone mode (target standardised with the training phone's per-zoom statistics, leave-one-phone-out): Adidas 0.650 (R→S 0.500, S→R 0.800; AUC 0.60/0.86), Jockey 0.559 (R→S 0.506, S→R 0.612; AUC 0.89/0.70) (`results/app_mode_lopo.json`). The model card shows all three measured cases.
- Verified: EXIF detection on raw JPEGs (both phones identified), no-EXIF fallback, browser run of the app with only Product and Zoom inputs.
