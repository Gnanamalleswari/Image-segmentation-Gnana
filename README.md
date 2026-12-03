# Does attention in the decoder help a segmenter separate objects in cluttered scenes?

Gnana (24097898), Research Methods in Data Science, individual image segmentation project.

## Question

When a photograph is crowded, the skip features a U-Net style decoder receives carry edges and textures of many neighbouring objects. I compare standard skip fusion with additive attention gates (Oktay et al., 2018) on the skips, and ask whether the gates improve five-class segmentation, and whether any gain is larger in high-clutter images than in low-clutter ones. Clutter is measured, not guessed: annotated instances per megapixel and the number of distinct target classes per image, with bins fixed on the training split before the test split is opened.

Labels: background (0), person (1), car (2), chair (3), clock (4).

## Arms

| Arm | Skip at stride 16 | Stride 8 | Stride 4 | Stride 2 | Role |
|---|---|---|---|---|---|
| `concat` | matched mixer | matched mixer | matched mixer | matched mixer | standard concatenation (reference) |
| `gate_all` | gate | gate | gate | gate | attention gates on every skip (main arm) |
| `gate_deep` | gate | gate | matched mixer | matched mixer | gates on the two deepest skips only |

The matched mixer is a residual 1x1 convolution whose normalisation scale is initialised at zero, so at the first step the arm is plain concatenation, and it gives the `concat` arm almost the same parameter count as a gate; the notebook prints the counts per arm. Shared decoder layers are built first under the run seed and the fusion modules last from their own seeded generator, so for a given seed all three arms start from identical shared weights (the notebook checks this).

Held fixed in every arm: Wide ResNet-50-2 encoder with ImageNet weights, decoder widths 256/128/64/32, input side 256, mixed precision on GPU, Adam (encoder 1e-4, decoder 1e-3) with cosine annealing and no warm-up, cross-entropy with class weights fitted on training pixels plus 0.5 times generalised Dice (Sudre weights), the same crops and batches for a given seed, the batch size chosen once by the timing pilot, and one scoring routine at original resolution. Seeds 2801, 2802 and 2803 for every arm; split seed 2890.

## Data placement

Put these next to the notebook or in `/content` on Colab:

* `RMDS_segmentation_dataset_semA_2026.zip` (or its extracted folder holding `annotations.json` and `images/`)
* `Gemini-images.zip`, or a `gemini/` folder with the ten images (`01.png` to `10.png`) and `prompts.txt`

If the dataset is missing on Colab, stage 2 opens an upload prompt, and asks for the Gemini images in the same moment so the run never waits at the end. Without the Gemini images the run still completes and stage 19 says they are missing. Outside Colab a missing dataset stops the run with a message.

## Colab steps

1. Open `Gnana-attention-gates.ipynb` in Colab and choose Runtime, Change runtime type, T4 GPU.
2. Upload the two zip files to `/content` (or wait for the prompt).
3. Leave `START_CLEAN = True` at the top of the settings cell and use Runtime, Run all.
4. Read the last lines of the timing pilot (stage 11). If it prints OVER BUDGET, interrupt, lower `epochs` in the settings cell (or set the environment variable `VK_EPOCHS`) to the value it suggests, and run all again.
5. When the last cell finishes, keep the downloaded `venkatesh_evidence.zip` and save the executed notebook (File, Download, .ipynb). Do this at once, because an idle runtime loses `/content`.

If the session disconnects during training, set `START_CLEAN = False` and Run all again. Each run is stored under a key made from its settings, the batch and the split hash, so finished runs and test counts are read back instead of recomputed. The timing pilot is reused only if the split, candidate batches, timed updates, input side and GPU model all match.

## Run order

| Stage | What it does |
|---|---|
| 1 | installs only missing packages; settings Series with `VK_` overrides shown as a table; device, folders, print helpers |
| 2 | finds the dataset and the Gemini images, upload prompt on Colab |
| 3 | five-class label maps from polygons and both run-length formats, union per class, priority rule for overlaps with a table of overlapping pixels per class pair, crowd ignored |
| 4 | per-image clutter record: annotations per megapixel, target density, distinct target classes |
| 5 | MD5 and ORB keypoint near-duplicate screen with a homography inlier threshold |
| 6 | 70/15/15 split stratified on clutter tercile and clock presence; clock images dealt in a fixed order by deficit on units, clock pixels and tercile; manifest and split table |
| 7 | exploration of the training split: density and frozen bins, class mix by bin, object size against skip strides, class-to-class outline contact, low and high clutter examples |
| 8 | the network and the three arms, parameter counts, check that shared weights start identical |
| 9 | seeded paired crops, class weights, loss, scoring at original resolution |
| 10 | selection rule, main contrast and decision rule, fixed before training |
| 11 | timing pilot that fixes the batch and projects the runtime against the session budget |
| 12 | nine training runs with resume, training curves |
| 13 | selection on validation, deployed weights |
| 14 | test split once per run, per-class tables, paired bootstrap, interval on the high minus low gap, decision |
| 15 | low and high clutter panels with counts, per-image change against density |
| 16 | attention maps for rule-chosen test images, confusion matrix and failure cases |
| 17 | Mask2Former (Swin-Tiny, ADE20K) comparator on the same test split |
| 18 | `segment_any` for any new image |
| 19 | Gemini images through the deployed model |
| 20 | evidence zip and download |

## Runtime

The executed run used a Colab Tesla T4 with mixed precision. The timing pilot chose batch 16 (0.186 s per update) and projected 55.1 min for the whole notebook (30.2 min training, 13.7 min validation passes, 1.1 min test passes and a 10 min allowance) against a session budget of 105 min, so no setting was changed. The nine runs took 40.2 min of summed training time, validation passes included, and the training cell's wall time was 40.4 min.

## What the run writes

`venkatesh_evidence/` (zipped to `venkatesh_evidence.zip`): `settings.json`, `split_manifest.csv`, `clutter_bins.json`, `timing_pilot.json`, `selection.json`, `decision.json`, `deployed_weights_fp16.pt`, `tables/` (every printed table as CSV), `figures/`, `runs/` (history of each run), `counts/` (per-image 5x5 confusion counts for validation at the kept epoch and for test, one npz per run, plus the comparator), `new_images/` and `gemini_out/` (label maps and overlays). Full-precision checkpoints stay in `venkatesh_work/` and are not zipped.

## Segmenting a new image

After the notebook has run:

```python
label_map = segment_any("my_photo.jpg")
```

It returns a label map at the photograph's original size with values 0 to 4 and writes `my_photo_label.png` and `my_photo_overlay.jpg` into `venkatesh_evidence/new_images/`. To use the saved weights in a new session, run stages 1 to 9, build `build_net("<deployed arm>")`, load `deployed_weights_fp16.pt` with `load_state_dict` (convert with `.float()`), and pass the network as `model=`.

## Reproducibility

Every random step is seeded: the split (2890; the clock images are dealt in a fixed order with no randomness), the crop and batch order (the run seed with the epoch), and the network initialisation. Two arms with the same seed see identical batches. cuDNN autotuning is on for speed, so repeated GPU runs can differ in the last digits; the seed SD in the tables is the honest measure of run-to-run spread. Package versions are printed in stage 1; `requirements.txt` lists the packages the notebook imports.
