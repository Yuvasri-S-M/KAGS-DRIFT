### mimic 0.5
| detector | caught | detection | det_ci | per_seed_min_max | days_before | false_alarm | fa_ci | thin_file_false_alarm |
|---|---|---|---|---|---|---|---|---|
| baseline (drift features) | 61/78 | 0.782 | 0.68-0.86 | 0.72-0.84 | 84.100 | 0.057 | 0.03-0.10 | 0.235 |
| + atlas | 65/78 | 0.833 | 0.74-0.90 | 0.82-0.84 | 94.454 | 0.062 | 0.04-0.10 | 0.235 |
| + maturation | 75/78 | 0.962 | 0.89-0.99 | 0.88-1.00 | 113.184 | 0.031 | 0.02-0.06 | 0.137 |
| + atlas + maturation (full) | 76/78 | 0.974 | 0.91-0.99 | 0.92-1.00 | 112.820 | 0.053 | 0.03-0.09 | 0.216 |
| full - rarity scores | 75/78 | 0.962 | 0.89-0.99 | 0.92-1.00 | 114.091 | 0.044 | 0.02-0.08 | 0.176 |
| full - cleanliness | 76/78 | 0.974 | 0.91-0.99 | 0.92-1.00 | 110.427 | 0.066 | 0.04-0.11 | 0.196 |
| full - session-timing regularity | 71/78 | 0.910 | 0.83-0.96 | 0.84-0.96 | 105.124 | 0.053 | 0.03-0.09 | 0.235 |
| full - deviation/velocity | 75/78 | 0.962 | 0.89-0.99 | 0.88-1.00 | 110.777 | 0.035 | 0.02-0.07 | 0.157 |
| full + v8 hugging features | 75/78 | 0.962 | 0.89-0.99 | 0.88-1.00 | 109.838 | 0.026 | 0.01-0.06 | 0.118 |
| EWMA(distance) (label-free) | 0/78 | 0.000 | 0.00-0.05 | 0.00-0.00 | nan | 0.097 | 0.06-0.14 | 0.078 |
| too-clean rarity alone (label-free) | 50/78 | 0.641 | 0.53-0.74 | 0.04-0.96 | 115.425 | 0.066 | 0.04-0.11 | 0.294 |
| threshold-proximity statistic alone (on EWMA) | 0/78 | 0.000 | 0.00-0.05 | 0.00-0.00 | nan | 0.057 | 0.03-0.10 | 0.039 |
| threshold-proximity statistic alone (on full model) | 0/78 | 0.000 | 0.00-0.05 | 0.00-0.00 | nan | 0.101 | 0.07-0.15 | 0.059 |

### mimic 0.9
| detector | caught | detection | det_ci | per_seed_min_max | days_before | false_alarm | fa_ci | thin_file_false_alarm |
|---|---|---|---|---|---|---|---|---|
| baseline (drift features) | 33/78 | 0.423 | 0.32-0.53 | 0.28-0.52 | 28.877 | 0.048 | 0.03-0.08 | 0.000 |
| + atlas | 33/78 | 0.423 | 0.32-0.53 | 0.28-0.52 | 25.828 | 0.048 | 0.03-0.08 | 0.000 |
| + maturation | 44/78 | 0.564 | 0.45-0.67 | 0.43-0.76 | 39.590 | 0.018 | 0.01-0.04 | 0.000 |
| + atlas + maturation (full) | 37/78 | 0.474 | 0.37-0.58 | 0.29-0.76 | 42.804 | 0.018 | 0.01-0.04 | 0.000 |
| full - rarity scores | 44/78 | 0.564 | 0.45-0.67 | 0.39-0.76 | 41.122 | 0.022 | 0.01-0.05 | 0.000 |
| full - cleanliness | 42/78 | 0.538 | 0.43-0.64 | 0.43-0.72 | 38.391 | 0.031 | 0.02-0.06 | 0.020 |
| full - session-timing regularity | 36/78 | 0.462 | 0.36-0.57 | 0.40-0.52 | 34.560 | 0.053 | 0.03-0.09 | 0.020 |
| full - deviation/velocity | 40/78 | 0.513 | 0.40-0.62 | 0.39-0.76 | 39.218 | 0.044 | 0.02-0.08 | 0.020 |
| full + v8 hugging features | 44/78 | 0.564 | 0.45-0.67 | 0.43-0.72 | 40.271 | 0.018 | 0.01-0.04 | 0.000 |
| EWMA(distance) (label-free) | 0/78 | 0.000 | 0.00-0.05 | 0.00-0.00 | nan | 0.070 | 0.04-0.11 | 0.059 |
| too-clean rarity alone (label-free) | 1/78 | 0.013 | 0.00-0.07 | 0.00-0.04 | 52.573 | 0.053 | 0.03-0.09 | 0.235 |
| threshold-proximity statistic alone (on EWMA) | 0/78 | 0.000 | 0.00-0.05 | 0.00-0.00 | nan | 0.053 | 0.03-0.09 | 0.059 |
| threshold-proximity statistic alone (on full model) | 0/78 | 0.000 | 0.00-0.05 | 0.00-0.00 | nan | 0.115 | 0.08-0.16 | 0.137 |

### targeted (knows the statistic)
| detector | caught | detection | det_ci | per_seed_min_max | days_before | false_alarm | fa_ci | thin_file_false_alarm |
|---|---|---|---|---|---|---|---|---|
| baseline (drift features) | 27/78 | 0.346 | 0.25-0.46 | 0.28-0.40 | 33.210 | 0.057 | 0.03-0.10 | 0.000 |
| + atlas | 26/78 | 0.333 | 0.24-0.44 | 0.28-0.40 | 33.385 | 0.062 | 0.04-0.10 | 0.000 |
| + maturation | 34/78 | 0.436 | 0.33-0.55 | 0.28-0.57 | 35.826 | 0.053 | 0.03-0.09 | 0.020 |
| + atlas + maturation (full) | 36/78 | 0.462 | 0.36-0.57 | 0.28-0.57 | 36.142 | 0.066 | 0.04-0.11 | 0.000 |
| full - rarity scores | 35/78 | 0.449 | 0.34-0.56 | 0.24-0.57 | 37.696 | 0.062 | 0.04-0.10 | 0.000 |
| full - cleanliness | 32/78 | 0.410 | 0.31-0.52 | 0.24-0.52 | 37.026 | 0.057 | 0.03-0.10 | 0.000 |
| full - session-timing regularity | 35/78 | 0.449 | 0.34-0.56 | 0.24-0.57 | 34.670 | 0.066 | 0.04-0.11 | 0.000 |
| full - deviation/velocity | 31/78 | 0.397 | 0.30-0.51 | 0.24-0.50 | 36.938 | 0.053 | 0.03-0.09 | 0.000 |
| full + v8 hugging features | 35/78 | 0.449 | 0.34-0.56 | 0.32-0.61 | 35.165 | 0.070 | 0.04-0.11 | 0.000 |
| EWMA(distance) (label-free) | 0/78 | 0.000 | 0.00-0.05 | 0.00-0.00 | nan | 0.057 | 0.03-0.10 | 0.020 |
| too-clean rarity alone (label-free) | 0/78 | 0.000 | 0.00-0.05 | 0.00-0.00 | nan | 0.066 | 0.04-0.11 | 0.294 |
| threshold-proximity statistic alone (on EWMA) | 1/78 | 0.013 | 0.00-0.07 | 0.00-0.04 | 108.465 | 0.031 | 0.02-0.06 | 0.020 |
| threshold-proximity statistic alone (on full model) | 0/78 | 0.000 | 0.00-0.05 | 0.00-0.00 | nan | 0.048 | 0.03-0.08 | 0.176 |

### retail_hug: hiders (adaptive + hugging)
| detector | caught | detection | det_ci | per_seed_min_max | days_before | false_alarm | fa_ci | thin_file_false_alarm |
|---|---|---|---|---|---|---|---|---|
| EWMA(distance) | 1/66 | 0.015 | 0.00-0.08 | 0.00-0.04 | 0.956 | 0.049 | 0.03-0.09 | nan |
| EWMA(distance): threshold-proximity statistic alone | 0/66 | 0.000 | 0.00-0.06 | 0.00-0.00 | nan | 0.038 | 0.02-0.08 | nan |
| EWMA(distance) OR threshold-proximity | 0/66 | 0.000 | 0.00-0.06 | 0.00-0.00 | nan | 0.060 | 0.03-0.10 | nan |
| GBM baseline | 62/66 | 0.939 | 0.85-0.98 | 0.86-1.00 | 21.515 | 0.055 | 0.03-0.10 | nan |
| GBM baseline: threshold-proximity statistic alone | 4/66 | 0.061 | 0.02-0.15 | 0.00-0.09 | 17.183 | 0.104 | 0.07-0.16 | nan |
| GBM baseline OR threshold-proximity | 58/66 | 0.879 | 0.78-0.94 | 0.77-1.00 | 19.218 | 0.071 | 0.04-0.12 | nan |

### retail_hug: all attacks
| detector | caught | detection | det_ci | per_seed_min_max | days_before | false_alarm | fa_ci | thin_file_false_alarm |
|---|---|---|---|---|---|---|---|---|
| EWMA(distance) | 5/127 | 0.039 | 0.02-0.09 | 0.02-0.07 | 1.912 | 0.049 | 0.03-0.09 | nan |
| EWMA(distance): threshold-proximity statistic alone | 0/127 | 0.000 | 0.00-0.03 | 0.00-0.00 | nan | 0.038 | 0.02-0.08 | nan |
| EWMA(distance) OR threshold-proximity | 2/127 | 0.016 | 0.00-0.06 | 0.00-0.02 | 2.326 | 0.060 | 0.03-0.10 | nan |
| GBM baseline | 78/127 | 0.614 | 0.53-0.69 | 0.54-0.71 | 15.162 | 0.055 | 0.03-0.10 | nan |
| GBM baseline: threshold-proximity statistic alone | 4/127 | 0.031 | 0.01-0.08 | 0.00-0.05 | 17.183 | 0.104 | 0.07-0.16 | nan |
| GBM baseline OR threshold-proximity | 67/127 | 0.528 | 0.44-0.61 | 0.44-0.64 | 16.226 | 0.071 | 0.04-0.12 | nan |