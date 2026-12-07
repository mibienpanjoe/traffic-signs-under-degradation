# Detection under damage, GTSDB test photos

Learned detector (Faster R-CNN, MobileNetV3-Large FPN). Whole photos damaged, blur sized to a 49 px reference crop (the median sign plus the GTSRB border). Proposed: some detector box above the score floor overlaps the sign; kept: at or above the score cut fixed at the clean validation best-F1 value. Stage shares use the clean CNN classifier; the last column names the same kept boxes with the other one. AP is for any sign (box right, class ignored) and per category (class decides the category).

| degradation | severity | proposed | kept | named right | AP any sign | AP prohibitory | AP danger | AP mandatory | AP other | named right, damage-trained CNN |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | 0 | 99.2% | 97.0% | 96.1% | 0.982 | 0.998 | 0.961 | 0.952 | 0.973 | 96.4% |
| motion_blur | 1 | 97.5% | 95.0% | 93.6% | 0.966 | 0.998 | 0.934 | 0.915 | 0.947 | 94.5% |
| motion_blur | 3 | 91.7% | 83.1% | 65.4% | 0.900 | 0.893 | 0.820 | 0.730 | 0.854 | 74.5% |
| motion_blur | 5 | 75.3% | 56.5% | 33.5% | 0.729 | 0.635 | 0.593 | 0.565 | 0.553 | 42.1% |
| defocus_blur | 1 | 97.5% | 95.0% | 93.9% | 0.966 | 0.990 | 0.934 | 0.928 | 0.958 | 95.0% |
| defocus_blur | 3 | 92.8% | 85.9% | 67.6% | 0.912 | 0.939 | 0.840 | 0.764 | 0.881 | 80.9% |
| defocus_blur | 5 | 80.6% | 66.2% | 36.8% | 0.775 | 0.776 | 0.546 | 0.605 | 0.575 | 54.3% |
| sensor_noise | 1 | 84.8% | 80.9% | 78.7% | 0.840 | 0.849 | 0.877 | 0.752 | 0.829 | 80.3% |
| sensor_noise | 3 | 75.3% | 67.6% | 63.7% | 0.743 | 0.734 | 0.752 | 0.669 | 0.718 | 67.0% |
| sensor_noise | 5 | 47.9% | 35.5% | 30.2% | 0.469 | 0.421 | 0.371 | 0.369 | 0.428 | 34.1% |
| low_light | 1 | 72.9% | 67.3% | 64.5% | 0.720 | 0.697 | 0.719 | 0.671 | 0.735 | 66.2% |
| low_light | 3 | 45.4% | 38.0% | 34.4% | 0.446 | 0.379 | 0.384 | 0.399 | 0.444 | 36.0% |
| low_light | 5 | 13.0% | 8.0% | 6.1% | 0.129 | 0.086 | 0.052 | 0.102 | 0.114 | 7.8% |
| overexposure | 1 | 99.5% | 96.7% | 95.6% | 0.984 | 1.000 | 0.971 | 0.942 | 0.977 | 96.4% |
| overexposure | 3 | 98.6% | 95.8% | 93.1% | 0.976 | 0.993 | 0.977 | 0.901 | 0.949 | 93.1% |
| overexposure | 5 | 95.0% | 91.4% | 82.5% | 0.939 | 0.918 | 0.958 | 0.888 | 0.804 | 85.6% |
| low_resolution | 1 | 97.8% | 94.7% | 93.1% | 0.969 | 0.998 | 0.920 | 0.920 | 0.956 | 94.7% |
| low_resolution | 3 | 91.1% | 81.2% | 72.3% | 0.897 | 0.921 | 0.824 | 0.762 | 0.859 | 78.1% |
| low_resolution | 5 | 54.3% | 28.8% | 16.3% | 0.532 | 0.600 | 0.364 | 0.361 | 0.308 | 22.7% |
| jpeg | 1 | 95.3% | 90.3% | 88.6% | 0.944 | 0.959 | 0.916 | 0.914 | 0.943 | 90.3% |
| jpeg | 3 | 79.5% | 69.2% | 64.5% | 0.783 | 0.742 | 0.827 | 0.751 | 0.768 | 68.1% |
| jpeg | 5 | 37.4% | 24.1% | 19.7% | 0.358 | 0.312 | 0.274 | 0.306 | 0.326 | 21.9% |
| haze | 1 | 95.3% | 92.2% | 81.2% | 0.944 | 0.868 | 0.886 | 0.738 | 0.815 | 90.9% |
| haze | 3 | 85.0% | 77.0% | 40.7% | 0.832 | 0.383 | 0.476 | 0.325 | 0.455 | 75.1% |
| haze | 5 | 70.1% | 61.2% | 16.1% | 0.683 | 0.111 | 0.126 | 0.061 | 0.280 | 57.1% |
