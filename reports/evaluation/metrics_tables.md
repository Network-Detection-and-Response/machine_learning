# Exported model evaluation (v2)

Source: `models\metrics_v2.json`
Artifact SHA-256: `00445593a4a5e08da351602f820ec9491b2e6f7244aabec53e7336e81c642c9e`
Independent capture validation: `False`

## Headline metrics (held-out test, after calibration)

- Accuracy: **0.992564**
- Macro F1: **0.986870**
- Weighted F1: **0.992553**
- Log loss: 0.213158
- Brier (multiclass sum): 0.059733
- ECE (10 bins): 0.170796

## Per-class

| Class | Support | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | 6947 | 0.9941 | 0.9708 | 0.9823 | 6744 | 40 | 203 |
| PortScan | 20009 | 0.9975 | 0.9999 | 0.9987 | 20006 | 51 | 3 |
| DDoS | 6608 | 0.9851 | 0.9920 | 0.9885 | 6555 | 99 | 53 |
| BruteForce | 1669 | 0.9586 | 0.9982 | 0.9780 | 1666 | 72 | 3 |

## Confusion matrix (rows = true, cols = predicted)

| True \ Pred | Normal | PortScan | DDoS | BruteForce |
| --- | ---: | ---: | ---: | ---: |
| Normal | 6744 | 35 | 98 | 70 |
| PortScan | 1 | 20006 | 1 | 1 |
| DDoS | 36 | 16 | 6555 | 1 |
| BruteForce | 3 | 0 | 0 | 1666 |

## Critical misclassification focus

- Normal→PortScan: **35**
- PortScan→Normal: **1**
- Normal→DDoS: **98**
- DDoS→Normal: **36**
- Normal→BruteForce: **70**
- BruteForce→Normal: **3**

## Limitations (from training metadata)

- CICIDS2017 flow byte and TCP flag semantics may differ from the sensor.
- Feature grouping prevents exact-vector leakage, not capture/session leakage.
- DDoS label combines DoS and DDoS; flow-only BruteForce identification is limited.
- Probabilities are calibrated on the sampled dataset, not deployment prevalence.
- The model is a research candidate; independent sensor capture validation is still required.
