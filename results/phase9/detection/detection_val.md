# Detection on GTSDB val photos

Faster R-CNN (MobileNetV3-Large FPN) fine-tuned to find signs, small CNN classifier. Found: some detector box above the score floor overlaps the sign. A detection counts when IoU >= 0.5 with a true sign of its category.

| | signs | detections | AP | best F1 | recall at end |
|---|---|---|---|---|---|
| any sign | 172 | 216 | 0.978 | 0.956 | 0.983 |
| prohibitory | 83 | 100 | 0.973 | 0.963 | 0.976 |
| danger | 33 | 37 | 0.999 | 0.985 | 1.000 |
| mandatory | 20 | 27 | 0.943 | 0.947 | 0.950 |
| other | 36 | 52 | 0.992 | 0.960 | 1.000 |

## Where signs are lost (score cut +0.608, best F1 on validation)

| stage | signs | share |
|---|---|---|
| true signs | 172 | 100.0% |
| found by the detector | 169 | 98.3% |
| kept at the score cut | 164 | 95.3% |
| named right | 160 | 93.0% |
