# Model card: traffic signs under degradation

The models the web demo loads, published as weights in the Hugging Face model repo [`mjoez26/traffic-signs-under-damage`](https://huggingface.co/mjoez26/traffic-signs-under-damage) and rebuilt by `uv run signs demo-bundle`. The numbers behind every statement are in the [README](README.md) and the [technical report](report/report.pdf).

## What they are

| File | Model | Trained on |
|---|---|---|
| `clean/model.pt` | Small CNN: three blocks of two 3 × 3 convolutions with batch normalisation, global average pooling, dropout 0.3, 43 outputs. 75,099 parameters, 0.31 MB | GTSRB training crops at 64 × 64, rotation ±15° and colour jitter (run `cnn_scratch-seed0`) |
| `adapted/model.pt` | The same network | The same crops, each with probability 0.5 put under one random degradation of the eight at a random severity 1 to 5 (run `cnn_degrade-seed0`) |
| `*/temperature.json` | One temperature per network and a confidence threshold for a 1% error target, both fitted on clean validation crops | — |
| `verifier.pkl` (classical) | HOG on 32 px crops + class-balanced linear SVM (C = 1), sign against background | Proposals on GTSDB training photos (0–599, without the validation blocks) |
| `proposals.json` (classical) | Colour and shape proposer thresholds (HSV value ≥ 0.06, saturation ≥ 0.30, shape score ≥ 0.70) | Grid-searched on GTSDB training photos, at most 80 boxes per photo |
| `learned/model.pt` | Faster R-CNN, MobileNetV3-Large FPN backbone, two outputs (sign, background): finds signs, the small CNNs name them. 18.9 million parameters, 76 MB | COCO weights, fine-tuned 6 epochs on the 480 GTSDB training photos at 1100 px, half of them under a random degradation (run `detector_degrade-seed0`) |
| `detector.json` | Score cuts, best F1 on GTSDB validation photos: verifier +0.85, learned detector 0.72 | — |

## Intended use

Teaching and research on how image damage affects sign recognition: the demo, and as a baseline for robustness, calibration and restoration experiments. **Not for driving.** Nothing here has been tested on real driving footage, outside Germany, at night, in rain or snow, or for latency on a vehicle.

## Results (official test sets)

| | Clean network | Damage-trained network |
|---|---|---|
| GTSRB test accuracy, this seed | 95.1% | 95.0% |
| Test macro-F1, this seed | 91.0% | 90.3% |
| Mean accuracy over 8 degradations × 5 severities, this seed | 60.5% | 77.5% |
| Temperature *T* (clean fit) | 0.56 | 0.50 |

Over 3 seeds the clean network scores 95.3 ± 0.4% and the damage-trained one 94.5% clean and 76.7% under damage.

On the 300 GTSDB test photos (361 signs), single runs:

| Detector + classifier | AP any sign | Signs named right, clean | Named right, mean of 8 degradations × severities 1, 3, 5 |
|---|---|---|---|
| Classical (`proposals.json` + `verifier.pkl`) + clean network | 0.614 | 59.3% | 26.0% |
| Learned (`learned/`) + clean network | 0.982 | 94.5% | 63.5% |
| Learned (`learned/`) + damage-trained network | 0.982 | 95.3% | 73.8% |

The learned detector's AP per category: prohibitory 0.996, danger 0.976, mandatory 0.883, other 0.983.

## Limitations and risks

- **Low light is the hardest case**: even the learned detector with the damage-trained network names 48% of signs right on average under low light, and under every degradation severity 5 is far worse than the mean.
- **The classical detector** (kept for comparison) misses 31% of signs clean, white end-of signs most, and most signs under noise, JPEG or haze, because its colour proposer no longer finds them.
- **The learned detector is a single run on 480 photos**, trained and tested on the same eight degradations; mandatory signs (49 in the test set) are its weakest category.
- **The clean temperature is unsafe under damage.** With it, the clean network at its 1% threshold is wrong on about a quarter of the damaged images it answers. Fitting on mixed clean and damaged images brings this to 7.5%, still far above 1%.
- **Speed limits are the weak classes**: 30 ↔ 50, 80 → 50 and 20 → 70 are the most frequent mistakes, since the signs differ only by their digits.
- **76.7% under damage is in-distribution**: the damage-trained network is trained on the same eight degradation types and five severities it is tested on. With one family left out of training, blur and noise keep part of the gain and haze keeps none.
- **Damage is synthetic**: eight degradations applied one at a time, modelled on image formation. Real images mix them.
- **Data**: GTSRB and GTSDB come from German roads, mostly in daylight, from one camera setup. Other countries' signs and other cameras are out of distribution.
- `verifier.pkl` is a Python pickle: load it only from a source you trust.

## Data and licence

GTSRB (Stallkamp et al., 2012) and GTSDB (Houben et al., 2013), German Traffic Sign Recognition and Detection Benchmarks. Code and weights: Apache License 2.0.
