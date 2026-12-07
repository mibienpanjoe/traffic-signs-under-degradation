# Detection under damage, GTSDB test photos

Learned detector (Faster R-CNN, MobileNetV3-Large FPN). Whole photos damaged, blur sized to a 49 px reference crop (the median sign plus the GTSRB border). Proposed: some detector box above the score floor overlaps the sign; kept: at or above the score cut fixed at the clean validation best-F1 value. Stage shares use the clean CNN classifier; the last column names the same kept boxes with the other one. AP is for any sign (box right, class ignored) and per category (class decides the category).

| degradation | severity | proposed | kept | named right | AP any sign | AP prohibitory | AP danger | AP mandatory | AP other | named right, damage-trained CNN |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | 0 | 99.7% | 95.3% | 94.5% | 0.982 | 0.996 | 0.976 | 0.883 | 0.983 | 95.3% |
| motion_blur | 1 | 99.2% | 92.8% | 91.1% | 0.971 | 0.991 | 0.970 | 0.886 | 0.971 | 92.8% |
| motion_blur | 3 | 96.4% | 89.8% | 68.4% | 0.938 | 0.908 | 0.858 | 0.813 | 0.892 | 79.0% |
| motion_blur | 5 | 92.2% | 70.9% | 39.6% | 0.874 | 0.715 | 0.681 | 0.628 | 0.662 | 51.2% |
| defocus_blur | 1 | 99.5% | 93.3% | 92.2% | 0.974 | 0.991 | 0.958 | 0.914 | 0.972 | 93.1% |
| defocus_blur | 3 | 97.0% | 90.3% | 68.7% | 0.942 | 0.946 | 0.873 | 0.788 | 0.922 | 83.9% |
| defocus_blur | 5 | 94.7% | 79.5% | 37.4% | 0.877 | 0.809 | 0.606 | 0.688 | 0.674 | 62.6% |
| sensor_noise | 1 | 95.8% | 87.3% | 83.7% | 0.937 | 0.916 | 0.917 | 0.846 | 0.888 | 86.2% |
| sensor_noise | 3 | 93.3% | 81.7% | 73.7% | 0.897 | 0.829 | 0.842 | 0.744 | 0.812 | 80.9% |
| sensor_noise | 5 | 76.2% | 59.8% | 43.2% | 0.707 | 0.500 | 0.555 | 0.569 | 0.528 | 55.1% |
| low_light | 1 | 89.2% | 77.3% | 73.4% | 0.851 | 0.796 | 0.829 | 0.792 | 0.799 | 75.9% |
| low_light | 3 | 68.4% | 52.9% | 44.3% | 0.626 | 0.474 | 0.479 | 0.520 | 0.577 | 49.3% |
| low_light | 5 | 39.1% | 22.2% | 10.0% | 0.310 | 0.127 | 0.053 | 0.268 | 0.148 | 18.3% |
| overexposure | 1 | 99.5% | 95.3% | 94.5% | 0.980 | 0.996 | 0.977 | 0.882 | 0.976 | 95.0% |
| overexposure | 3 | 98.3% | 93.6% | 90.6% | 0.970 | 0.998 | 0.978 | 0.867 | 0.936 | 91.1% |
| overexposure | 5 | 96.7% | 90.0% | 82.0% | 0.948 | 0.928 | 0.978 | 0.827 | 0.825 | 84.2% |
| low_resolution | 1 | 98.9% | 92.0% | 90.3% | 0.969 | 0.989 | 0.956 | 0.892 | 0.973 | 91.7% |
| low_resolution | 3 | 96.7% | 87.8% | 75.9% | 0.941 | 0.931 | 0.869 | 0.809 | 0.938 | 84.2% |
| low_resolution | 5 | 90.6% | 65.1% | 29.6% | 0.829 | 0.755 | 0.496 | 0.551 | 0.595 | 42.4% |
| jpeg | 1 | 97.8% | 91.7% | 88.6% | 0.963 | 0.975 | 0.944 | 0.894 | 0.953 | 90.9% |
| jpeg | 3 | 94.2% | 83.7% | 74.8% | 0.910 | 0.877 | 0.888 | 0.810 | 0.897 | 80.9% |
| jpeg | 5 | 75.3% | 45.4% | 34.6% | 0.620 | 0.438 | 0.504 | 0.518 | 0.484 | 42.1% |
| haze | 1 | 98.6% | 92.8% | 79.8% | 0.965 | 0.879 | 0.882 | 0.721 | 0.835 | 91.4% |
| haze | 3 | 95.3% | 86.2% | 41.0% | 0.914 | 0.381 | 0.463 | 0.324 | 0.495 | 82.0% |
| haze | 5 | 88.1% | 73.1% | 16.1% | 0.814 | 0.116 | 0.122 | 0.041 | 0.319 | 65.9% |
