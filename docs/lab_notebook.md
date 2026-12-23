
## 2026-10-18 12:21 UTC - evidence run
- command settings: {'seeds': [7, 11, 13], 'clients': 500, 'fpr': 0.05}
- environment: python 3.12.3, numpy 2.4.4, pandas 3.0.2, scikit-learn 1.8.0
- source fingerprints (sha256, first 12): hugging.py:2b5c6e52c0e8, maturation.py:0bf70b73c99b, evasion.py:3b79e0ed13fc, cashout.py:a332a371d89f, simulate.py:2b806fe5541e, synth_study.py:408ad3a32353, evidence.py:a55568c90896, detectors.py:4d316207efd8
- results (caught before the bust-out starts, pooled over seeds):
  - mimic 0.5: baseline 61/78 (0.68-0.86), full 76/78 (0.91-0.99)
  - mimic 0.9: baseline 33/78 (0.32-0.53), full 37/78 (0.37-0.58)
  - targeted (knows the statistic): baseline 27/78 (0.25-0.46), full 36/78 (0.36-0.57)
- decision note: record here what you decided and why (design choices, what you dropped, who thought of what).
