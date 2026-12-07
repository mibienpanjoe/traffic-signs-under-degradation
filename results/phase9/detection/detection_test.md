# Detection on GTSDB test photos

Faster R-CNN (MobileNetV3-Large FPN) fine-tuned to find signs, small CNN classifier. Found: some detector box above the score floor overlaps the sign. A detection counts when IoU >= 0.5 with a true sign of its category.

| | signs | detections | AP | best F1 | recall at end |
|---|---|---|---|---|---|
| any sign | 361 | 515 | 0.982 | 0.958 | 0.992 |
| prohibitory | 161 | 188 | 0.998 | 0.994 | 1.000 |
| danger | 63 | 82 | 0.961 | 0.959 | 0.968 |
| mandatory | 49 | 84 | 0.952 | 0.911 | 1.000 |
| other | 88 | 161 | 0.973 | 0.944 | 0.989 |

## Where signs are lost (score cut +0.608, best F1 on validation)

| stage | signs | share |
|---|---|---|
| true signs | 361 | 100.0% |
| found by the detector | 358 | 99.2% |
| kept at the score cut | 350 | 97.0% |
| named right | 347 | 96.1% |
