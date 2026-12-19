# OCR benchmark — synthetic bilingual samples

CER = character error rate (lower is better). `pre` = OpenCV preprocessing enabled (grayscale, conditional upscale, denoise, deskew). Engine: EasyOCR (ar+en), CPU.

| subset | n | CER raw | CER preprocessed | mean conf (pre) |
|---|---|---|---|---|
| English — all | 5 | 0.121 | 0.042 | 0.69 |
| English — clean | 1 | 0.029 | 0.029 | 0.72 |
| English — degraded | 4 | 0.144 | 0.046 | 0.68 |
| Arabic — all | 5 | 0.021 | 0.030 | 0.74 |
| Arabic — clean | 1 | 0.019 | 0.019 | 0.79 |
| Arabic — degraded | 4 | 0.021 | 0.032 | 0.72 |
| Mixed | 2 | 0.016 | 0.016 | 0.64 |

## Per-sample results

| sample | language | degradation | CER raw | CER pre |
|---|---|---|---|---|
| `01_en_clean` | en | clean | 0.029 | 0.029 |
| `02_en_noise` | en | noise | 0.034 | 0.029 |
| `03_en_blur` | en | blur | 0.063 | 0.080 |
| `04_en_rotate` | en | rotate | 0.440 | 0.034 |
| `05_en_small` | en | small | 0.040 | 0.040 |
| `06_ar_clean` | ar | clean | 0.019 | 0.019 |
| `07_ar_noise` | ar | noise | 0.000 | 0.019 |
| `08_ar_blur` | ar | blur | 0.013 | 0.039 |
| `09_ar_rotate` | ar | rotate | 0.019 | 0.019 |
| `10_ar_small` | ar | small | 0.052 | 0.052 |
| `11_mixed_clean` | mixed | clean | 0.016 | 0.016 |
| `12_mixed_rotate` | mixed | rotate | 0.016 | 0.016 |