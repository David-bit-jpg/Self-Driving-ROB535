# Thermal Teacher for Night Person Segmentation (MFNet, day → night)

Course free research project (ROB 535). Mask R-CNN (ResNet-50-FPN, torchvision, COCO init) segments people in MFNet.
Labels exist only for **day** images. At test time the model sees **night RGB only**.

**Poster:** [docs/poster.pdf](docs/poster.pdf)

![poster](figures/readme/poster.jpg)

## Method

![method](figures/readme/method.jpg)

1. *Day-trained IR teacher.* An IR-only Mask R-CNN is trained on *day* IR labels. A person's heat does not depend on light,
   so it works even better at night (36.6 night mask AP on IR, 24.5 by day).
2. *One-shot relabeling.* The teacher labels the unlabeled night training images (IR channel) once, offline.
   A detection with score ≥ 0.5 becomes a pseudo label. 0.5 is the common default score cut of detectors, fixed before any run and never tuned.
3. *Plain RGB student.* An ordinary RGB Mask R-CNN trains on the day labels plus the night pseudo labels. Only the student runs at test time.

**Data.** MFNet (Ha et al., IROS 2017): registered RGB + thermal driving images, 640×480, person instance masks.
Train: 410 day images (1080 people, labeled) + 374 night images (labels hidden, only images used). Test: 188 night images, 366 people, RGB only.

## Results (night test, mask AP, mean ± std over 3 seeds)

| Method | Night mask AP | Night AP50 | Day mask AP |
|---|---|---|---|
| Baseline: day RGB only | 9.7 ± 0.3 | 24.6 | 33.3 |
| Best without night IR: relit RGB teacher, threshold 0.5 | 12.4 ± 0.3 | 36.2 | 33.6 |
| **Ours: IR teacher labels night images → RGB student** | **16.4 ± 0.2** | **48.3** | 34.3 |

- +6.8 over the baseline; the gain is +6.7 / +6.8 / +6.7 on the three seeds.
- Slightly above an RGB model trained on the real night labels (15.6, 1 seed), although we use no night label.
- Night small-object AP doubles, from 3.6 to 7.2.
- Threshold check without labels (`analysis/threshold_check.py`): the best F1 on day validation images is at 0.85 (F1 is flat, 0.62–0.67 for 0.3–0.95).
  Retraining at 0.85 gives 15.7 ± 0.6, and 15.9 ± 0.1 with an ignore band (other detections neither label nor background). Still +6 over the baseline:
  the method is not sensitive to the cut. A stricter cut loses recall (0.82 → 0.74), which matters more than precision here.
- Four extensions (ignore band at 0.5, a second teacher round, score-weighted labels, an RGB+IR fusion teacher) give 16.1 to 16.5, within seed noise of the main method (docs/SUMMARY.md Sec. 6).
- Why it works: at night the RGB teacher finds 19% of people, while the IR teacher finds 81%.
  Below 300 px the gap is 3% against 66%.
- Why IR feature distillation failed: the information is not in night RGB, so imitating IR features loses 0.2–0.9 AP.

Full analysis: [docs/SUMMARY.md](docs/SUMMARY.md). Related work: [docs/LITERATURE.md](docs/LITERATURE.md).
All numbers: [results/table.md](results/table.md) and `results/runs/*.json`.

### Figures

| | |
|---|---|
| ![main](figures/poster/p1_main_result.png) | ![visibility](figures/poster/p6_visibility.png) |
| Night test mask AP, 3 seeds (dots). | People found, split into 3 equal groups by how visible they are in night RGB (contrast to the surroundings). The largest gain is on the hardest group: 13% → 45%. |
| ![who](figures/poster/p3_who_is_seen.png) | ![steps](figures/poster/p2_step_by_step.png) |
| Why a thermal teacher: share of night people each teacher finds, by size. | Step by step: each bar changes one thing, same seeds. |

![examples](figures/poster/p5b_test_examples.png)
*Night test images (RGB input only). Blue: baseline trained on day RGB. Orange: ours. Green: test labels.*

![training](figures/poster/p5_night_examples.png)
*Top: night training images, the IR teacher's pseudo labels and the hidden labels (never used). Bottom: test.*

![not](figures/poster/p4_did_not_help.png)
*What did not help (paired with the same seed).*

## Quick start: the main method in 4 commands

```bash
# 0. environment (Python 3.10, CUDA GPU with >= 4 GB; the versions behind every number are pinned)
conda create -n thermal python=3.10 -y && conda activate thermal
pip install -r requirements.txt

# 1. data: MFNet from its official page (Ha et al., IROS 2017) into data/MFNet (images/, labels/, anno_json/, train.txt, val.txt, test.txt)
python tools/make_instances.py data/MFNet          # per-object polygons (anno_json) -> instances.json

# 2. COCO-pretrained Mask R-CNN weights (torchvision's file name)
mkdir -p weights && wget -P weights https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth

# 3. train and evaluate (each run writes runs_uda/EXP_sSEED/result.json with the test AP)
python src/uda.py  --data data/MFNet --exp src_rgb    --seed 0   # baseline: day RGB only        (~9.7 night mask AP)
python src/irkd.py --data data/MFNet --exp ir_teacher --seed 0   # stage 1: IR teacher on day IR
python src/irkd.py --data data/MFNet --exp st_irlabel --seed 0   # stages 2+3: relabel night, train RGB student (~16.4)

# 4. score a saved model again (CPU is fine)
python src/evaluate.py --data data/MFNet --ckpt runs_uda/st_irlabel_s0/model.pth --check
```

- Each training run takes about 10 to 30 minutes on one GPU. `TMR_MEM` (default 0.15) caps the share of GPU memory per run.
- Seeds 1 and 2: repeat step 3 with `--seed 1` and `--seed 2`. The IR teacher of seed 0 labels the night for every seed.
- All runs of the result table, in dependency order: `bash scripts/reproduce_main.sh "0 1 2"`.
- Tables from the finished runs: `python analysis/uda_report.py data/MFNet` (writes `figures_uda/table.md`).
- Poster figures from `results/`: `bash scripts/reproduce_figures.sh data/MFNet`; the visibility figure: `python analysis/visibility.py data/MFNet runs_uda`.

## Layout

| Folder | Contents |
|---|---|
| `src/` | `evaluate.py` re-score a saved model · `data.py` MFNet reader · `model.py` Mask R-CNN · `run.py` training/eval core · `uda.py` day→night stages and relighting · `ens.py` pseudo-label voting and single-factor controls · `irkd.py` IR teacher, IR distillation, IR pseudo labels |
| `tools/` | `download_mfnet.py`, `make_instances.py` (polygons → instances), `make_fake.py` (smoke-test data) |
| `analysis/` | diagnostics (`diag*.py`, `gain_val_check.py`, `check_figs.py`) and figures/tables (`uda_report.py`, `fig_ir.py`, `report.py`, `poster_figs.py`) |
| `scripts/` | `reproduce_main.sh` (main table), `reproduce_figures.sh`, `smoke_test.sh`; the other `run_*.sh` are the queues used for every experiment |
| `results/` | per-run `result.json` and pseudo-label quality |
| `figures/` | report figures; `figures/poster/` poster figures |

## Reproduce in detail

Setup (versions pinned to the ones that produced every number here):

```bash
pip install -r requirements.txt
# MFNet in data/MFNet (images/, labels/, train.txt, test.txt, ...), then:
python tools/make_instances.py data/MFNet
# COCO weights go in weights/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth (torchvision download), or set TMR_COCO
```

Three levels, from fastest to slowest:

| Level | Command | Time | What you get |
|---|---|---|---|
| 1. Figures | `bash scripts/reproduce_figures.sh data/MFNet` | minutes, CPU | `figures/poster/*` regenerated from `results/`, identical |
| 2. Re-score a model | `python src/evaluate.py --data data/MFNet --ckpt runs_uda/EXP_sSEED/model.pth --check` | ~15 min, CPU | test AP of a saved model; `--check` compares with its `result.json` |
| 3. Retrain | `bash scripts/reproduce_main.sh "0 1 2"` | GPU hours | every run of the main table, in dependency order |

- `bash scripts/smoke_test.sh` runs the whole pipeline on tiny fake data on CPU in a few minutes. Use it to check an install.
- Level 2 is exact: re-scoring the saved baseline (`src_rgb_s0`) on CPU gave a 0.000 AP difference to the original GPU run.
- Level 3 matches up to GPU nondeterminism. Expect about ±0.3 AP per seed.
  Retraining the main method with seed 0 (12-04) gave 16.16 night mask AP against 16.40 originally, with byte-identical pseudo labels (`results/runs/st_irlabel_s0_retrain.json`).
  The 3-seed std of the main method is 0.2.
- Every run uses the same recipe and number of iterations, and the last epoch is scored.
- No model or hyperparameter is chosen on the test split.
- Hidden night training labels are used only to measure pseudo-label quality.
