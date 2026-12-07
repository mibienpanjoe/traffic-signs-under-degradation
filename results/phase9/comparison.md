# Detectors on damaged GTSDB test photos

Share of the 361 test signs named right (box kept at the cut chosen on clean validation photos, class right), in percent; damaged columns average severities 1, 3 and 5.

| Detector + classifier | Clean | Motion blur | Defocus blur | Sensor noise | Low light | Overexposure | Low resolution | JPEG | Dust haze | Mean degraded |
|---|---|---|---|---|---|---|---|---|---|---|
| Classical + CNN | 59.3 | 29.5 | 31.2 | 23.0 | 11.5 | 53.6 | 29.3 | 20.6 | 9.3 | 26.0 |
| Learned + CNN | 96.1 | 64.2 | 66.1 | 57.5 | 35.0 | 90.4 | 60.6 | 57.6 | 46.0 | 59.7 |
| Learned on damage + CNN | 94.5 | 66.4 | 66.1 | 66.8 | 42.6 | 89.0 | 65.3 | 66.0 | 45.6 | 63.5 |
| Learned on damage + CNN on damage | 95.3 | 74.3 | 79.9 | 74.1 | 47.8 | 90.1 | 72.8 | 71.3 | 79.8 | 73.8 |

AP for any sign (box right, class ignored):

| Detector | Clean | Motion blur | Defocus blur | Sensor noise | Low light | Overexposure | Low resolution | JPEG | Dust haze | Mean degraded |
|---|---|---|---|---|---|---|---|---|---|---|
| Classical + CNN | 0.614 | 0.296 | 0.300 | 0.242 | 0.119 | 0.555 | 0.297 | 0.220 | 0.104 | 0.267 |
| Learned + CNN | 0.982 | 0.865 | 0.884 | 0.684 | 0.432 | 0.966 | 0.799 | 0.695 | 0.820 | 0.768 |
| Learned on damage + CNN | 0.982 | 0.928 | 0.931 | 0.847 | 0.595 | 0.966 | 0.913 | 0.831 | 0.898 | 0.864 |
| Learned on damage + CNN on damage | 0.982 | 0.928 | 0.931 | 0.847 | 0.595 | 0.966 | 0.913 | 0.831 | 0.898 | 0.864 |
