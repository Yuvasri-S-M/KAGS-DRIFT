# Threshold-Hugging Red-Team (CERT-adapted)

## retail

### Ordinary attackers (test split)
                                       detector  detection  false_alarm  attackers  normal
                       stage 1 (baseline drift)      0.458        0.076         83     157
stage 1 (baseline drift) + randomised threshold      0.434        0.051         83     157
                 stage 2a (+hug signature only)      0.578        0.064         83     157
        stage 2b (+channel/path/direction only)      0.602        0.057         83     157
           control (different features, no hug)      0.602        0.057         83     157
                            stage 2 (hug-aware)      0.627        0.070         83     157
     stage 2 (hug-aware) + randomised threshold      0.410        0.038         83     157

### Oracle evaders (gamma* = max attack kept while hiding)
round                                            hide_from_s1  hide_from_s2  hide_from_s2x
stage 1 (baseline drift)                                 0.00          0.00           0.28
stage 1 (baseline drift) + randomised threshold          0.00          0.00           0.17
stage 2a (+hug signature only)                           0.33          0.00           0.39
stage 2b (+channel/path/direction only)                  0.28          0.06           0.39
control (different features, no hug)                     0.28          0.00           0.39
stage 2 (hug-aware)                                      0.33          0.00           0.44
stage 2 (hug-aware) + randomised threshold               0.11          0.00           0.11
gamma                                                    0.93          0.79           0.98
could_hide                                               1.00          1.00           1.00

## mule

### Ordinary attackers (test split)
                                       detector  detection  false_alarm  attackers  normal
                       stage 1 (baseline drift)      0.311        0.036         74     166
stage 1 (baseline drift) + randomised threshold      0.270        0.036         74     166
                 stage 2a (+hug signature only)      0.473        0.048         74     166
        stage 2b (+channel/path/direction only)      0.446        0.036         74     166
           control (different features, no hug)      0.459        0.072         74     166
                            stage 2 (hug-aware)      0.446        0.054         74     166
     stage 2 (hug-aware) + randomised threshold      0.257        0.042         74     166

### Oracle evaders (gamma* = max attack kept while hiding)
round                                            hide_from_s1  hide_from_s2  hide_from_s2x
stage 1 (baseline drift)                                 0.00          0.00           0.28
stage 1 (baseline drift) + randomised threshold          0.17          0.06           0.28
stage 2a (+hug signature only)                           0.33          0.00           0.39
stage 2b (+channel/path/direction only)                  0.17          0.00           0.33
control (different features, no hug)                     0.33          0.06           0.44
stage 2 (hug-aware)                                      0.22          0.00           0.33
stage 2 (hug-aware) + randomised threshold               0.28          0.11           0.33
gamma                                                    0.92          0.82           1.00
could_hide                                               1.00          1.00           1.00

## pair

### Ordinary attackers (test split)
                                       detector  detection  false_alarm  attackers  normal
                       stage 1 (baseline drift)      0.590        0.051         83     157
stage 1 (baseline drift) + randomised threshold      0.446        0.025         83     157
                 stage 2a (+hug signature only)      0.578        0.064         83     157
        stage 2b (+channel/path/direction only)      0.578        0.045         83     157
           control (different features, no hug)      0.554        0.057         83     157
                            stage 2 (hug-aware)      0.566        0.045         83     157
     stage 2 (hug-aware) + randomised threshold      0.349        0.038         83     157

### Oracle evaders (gamma* = max attack kept while hiding)
round                                            hide_from_s1  hide_from_s2  hide_from_s2x
stage 1 (baseline drift)                                 0.00           0.0           0.39
stage 1 (baseline drift) + randomised threshold          0.00           0.0           0.00
stage 2a (+hug signature only)                           0.44           0.0           0.44
stage 2b (+channel/path/direction only)                  0.39           0.0           0.44
control (different features, no hug)                     0.44           0.0           0.44
stage 2 (hug-aware)                                      0.39           0.0           0.44
stage 2 (hug-aware) + randomised threshold               0.06           0.0           0.06
gamma                                                    0.91           0.8           1.00
could_hide                                               1.00           1.0           1.00
