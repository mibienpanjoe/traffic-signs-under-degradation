# Detection on GTSDB val photos

Faster R-CNN (MobileNetV3-Large FPN) fine-tuned to find signs, small CNN classifier. Found: some detector box above the score floor overlaps the sign. A detection counts when IoU >= 0.5 with a true sign of its category.

| | signs | detections | AP | best F1 | recall at end |
|---|---|---|---|---|---|
| any sign | 172 | 336 | 0.984 | 0.956 | 0.994 |
| prohibitory | 83 | 129 | 0.981 | 0.975 | 0.988 |
| danger | 33 | 58 | 0.968 | 0.970 | 0.970 |
| mandatory | 20 | 42 | 0.963 | 0.950 | 1.000 |
| other | 36 | 107 | 0.998 | 0.986 | 1.000 |

## Where signs are lost (score cut +0.715, best F1 on validation)

| stage | signs | share |
|---|---|---|
| true signs | 172 | 100.0% |
| found by the detector | 171 | 99.4% |
| kept at the score cut | 163 | 94.8% |
| named right | 159 | 92.4% |
