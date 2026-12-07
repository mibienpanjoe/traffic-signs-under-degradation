# Detection on GTSDB test photos

Faster R-CNN (MobileNetV3-Large FPN) fine-tuned to find signs, small CNN classifier. Found: some detector box above the score floor overlaps the sign. A detection counts when IoU >= 0.5 with a true sign of its category.

| | signs | detections | AP | best F1 | recall at end |
|---|---|---|---|---|---|
| any sign | 361 | 855 | 0.982 | 0.939 | 0.997 |
| prohibitory | 161 | 258 | 0.996 | 0.979 | 1.000 |
| danger | 63 | 123 | 0.976 | 0.959 | 0.984 |
| mandatory | 49 | 165 | 0.883 | 0.812 | 1.000 |
| other | 88 | 309 | 0.983 | 0.940 | 1.000 |

## Where signs are lost (score cut +0.715, best F1 on validation)

| stage | signs | share |
|---|---|---|
| true signs | 361 | 100.0% |
| found by the detector | 360 | 99.7% |
| kept at the score cut | 344 | 95.3% |
| named right | 341 | 94.5% |
