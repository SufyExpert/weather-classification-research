# Weather Image Classification Using CNNs, Transfer Learning & Soft-Voting Ensemble

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-2.21-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69-ff4b4b.svg)](https://streamlit.io/)

> **Controlled comparative research study & interactive Streamlit deployment** classifying outdoor sky photographs into **Cloudy**, **Rain**, **Shine**, and **Sunrise** using the 1,125-image Multi-class Weather Dataset.  
> *COMSATS University Islamabad, Lahore Campus — Artificial Neural Networks & Deep Learning (AIC-380), Fall 2026*  
> **Authors:** Aimen Munir (`FA23-BCS-027`) & Sufyan Ahmad (`FA23-BCS-161`) · **Instructor:** Ms. Gull Bano Anwar

---

## Why This Project Exists (Challenging Published Baselines Fairly)

Published studies on the **Multi-class Weather Dataset** report accuracies between **80.53% and 98.2%**, yet almost none use the same experimental rules: some evaluate on `70/20/10` or `70/30` splits, one uses an `860`-image subset, and others report validation accuracy instead of held-out test accuracy.

To separate **true architectural gain** from **evaluation setup differences**, we:
1. Re-implemented the base paper CNN ([Sihite & Yo, 2026](#references)) and evaluated **all 8 models** on **one identical stratified 70/15/15 split** (`787` train / `169` val / `169` test, `random_state=42`).
2. Validated every model with **5-Fold Stratified Cross-Validation** on `X_train ∪ X_val` (`956` images), keeping the `169`-image test set completely untouched.
3. Introduced an **equal-weight probability-averaging Ensemble (`ResNet50 + DenseNet121`)** with zero extra trainable parameters.
4. Deployed all three saved models + Ensemble into a **Streamlit GUI** and stress-tested them on **5 unseen external stock photographs**.

---

## Key Results at a Glance

![All 8 Models Comparison](assets/fig_all_models.png)

| Model | Stage | Saved File | Test Acc (`n=169`) | 5-Fold CV Acc ± Std (`n=956`) | Total Params |
|---|---|---|---:|---:|---:|
| **CNN V1 (Baseline)** | Stage 1 | `best_cnn.keras` | **92.31%** | **88.70% ± 1.79%** | 11.17M |
| CNN V2 (Dropout) | Stage 1 | — | 86.98% | 87.97% ± 1.63% | 11.17M |
| CNN V3 (Augmented) | Stage 1 | — | 89.35% | 85.25% ± 2.40% | 11.17M |
| CNN V4 (Aug + 4th Conv) | Stage 1 | — | 88.76% | 87.55% ± 0.62% | 5.11M |
| Base Paper CNN `[1]` | Baseline | — | 88.17% | 75.01% ± 9.77% | 11.17M |
| **ResNet50 (frozen base)** | Stage 2 | `resnet50.keras` | **97.63%** | **97.38% ± 0.33%** | 24.11M (`525K` trainable) |
| **DenseNet121 (frozen base)** | Stage 3 | `densenet121.keras` | **98.22%** | 95.82% ± 1.10% | 7.30M (`263K` trainable) |
| **Ensemble (`ResNet50 + DenseNet121`)** | Innovation | Live average | **98.22%** | **96.86% ± 0.93%** | 0 extra |

### Per-Class F1-Scores (Held-Out Test Set, `n = 169`)

| Model | Cloudy F1 | Rain F1 | Shine F1 | Sunrise F1 | Macro P / R / F1 | Errors / 169 |
|---|---:|---:|---:|---:|---:|---:|
| Best CNN (V1) | 0.9070 | 0.8889 | 0.8947 | 0.9808 | 0.9166 / 0.9233 / 0.9178 | 13 |
| ResNet50 | 0.9670 | **1.0000** | 0.9474 | 0.9905 | 0.9760 / 0.9766 / 0.9762 | 4 |
| DenseNet121 | **0.9888** | 0.9851 | **0.9610** | **0.9905** | 0.9798 / 0.9831 / 0.9813 | **3** |
| **Ensemble (`R50 + D121`)** | 0.9778 | **1.0000** | **0.9610** | **0.9905** | **0.9816 / 0.9831 / 0.9823** | **3** |

![Confusion Matrices](assets/fig_confusion_matrices_grid.png)

---

## Comparison Against Published Papers

![Published Papers vs Ours](assets/fig_paper_comparison.png)

| Study / Model | Reported Accuracy | Reported On | How Our Work Compares |
|---|---:|---|---|
| `[1]` Sihite & Yo (2026) — Custom CNN | 90.00% | Test (`90.22%` val) | Base paper target; our **Best CNN (V1)** beat it (**92.31%**, `+2.31` pts). |
| `[4]` PREDATECS — Plain CNN | 80.53% | Test (`70:30`) | Our **Best CNN (V1)** gained `+11.78` pts under a controlled split. |
| `[4]` PREDATECS — DenseNet169 | 92.33% | Test (`88.46%` val) | Our **DenseNet121** gained `+5.89` pts with a `2.03`-pt train–val gap (vs. ~10 pts in `[4]`). |
| `[5]` JINACS — ResNet50 (`860` imgs) | 94.00% | Validation | Our **ResNet50** reached **97.63%** test and **97.38% ± 0.33%** 5-fold CV on full data. |
| `[2]` *Front. Environ. Sci.* — ResNet152V2 | 97.60% | Test (`70/20/10`) | Our frozen **ResNet50** (**97.63%**) matched the much deeper ResNet152V2. |
| `[9]` Gupta & Goel — DenseNet-161 feats | ~98.20% | Approx. (via `[2]`) | Both our **DenseNet121** and **Ensemble** achieved **98.22%** on `n=169` test. |

### Key Experimental Takeaways
- **Why K-Fold CV matters:** On the single `169`-image test set, DenseNet121 edged out ResNet50 by 1 image (`98.22%` vs. `97.63%`). Across `956` CV images, however, **ResNet50 was substantially more consistent (`97.38% ± 0.33%` vs. `95.82% ± 1.10%`)**, and the **Ensemble improved CV over DenseNet121 by `+1.04` pts (`96.86%`)** with the single highest fold score (`98.43%`).
- **Why V1 beat V2–V4 in 15 epochs:** With only 15 epochs, V1 converged fastest. Augmentation (`V3`, `V4`) substantially lowered test loss (`0.2673`–`0.2803` vs. `0.3935`) and CV variance (`±0.62%` on `V4`), indicating better probability calibration despite needing more epochs to surpass `V1` accuracy.
- **Why the Base Paper CNN CV fluctuated (`75.01% ± 9.77%`):** Early stopping triggered prematurely inside folds that used a 10% internal validation split (~69 images), demonstrating sensitivity to tiny validation splits.

---

## Dataset & Preprocessing

- **Source:** [Multi-class Weather Dataset](https://www.kaggle.com/datasets/pratik2901/multiclass-weather-dataset) (`1,125` RGB images across 4 classes)
- **Stratified Split (`random_state=42`):**
  - `Cloudy`: 300 total (`26.7%`) → `210` train / `45` val / `45` test
  - `Rain`: 215 total (`19.1%`) → `150` train / `32` val / `33` test
  - `Shine`: 253 total (`22.5%`) → `177` train / `38` val / `38` test
  - `Sunrise`: 357 total (`31.7%`) → `250` train / `54` val / `53` test
- **Model-Specific Preprocessing (`224×224` RGB):**
  - `Best CNN (V1)`: rescaled to `[0, 1]` (`array / 255.0`)
  - `ResNet50`: `tensorflow.keras.applications.resnet50.preprocess_input` on `[0, 255]`
  - `DenseNet121`: `tensorflow.keras.applications.densenet.preprocess_input` on `[0, 255]`

---

## External Unseen Image Evaluation (`test images/`)

We stress-tested all three saved models and the Ensemble on **5 completely unseen stock photos** inside [`test images/`](test%20images/):

![External Unseen Test Images](assets/fig_external_test_grid.png)

| External Test Image | Visual Scene | Best CNN (V1) | ResNet50 | DenseNet121 | Ensemble |
|---|---|---|---|---|---|
| `360_F_911416885_...jpg` | Rain | Rain (`65.27%`) | Rain (`100.00%`) | Rain (`99.47%`) | Rain (`99.73%`) |
| `images (1).jpg` | Shine | Shine (`55.19%`) | Shine (`99.99%`) | Shine (`99.88%`) | Shine (`99.94%`) |
| `images (2).jpg` | Sunrise | Sunrise (`99.98%`) | Sunrise (`100.00%`) | Sunrise (`100.00%`) | Sunrise (`100.00%`) |
| `images (3).jpg` | Rain (night street) | Rain (`99.99%`) | Rain (`100.00%`) | Rain (`99.97%`) | Rain (`99.98%`) |
| `istockphoto-2183276741-612x612.jpg` | Rain (storm + lightning) | Cloudy (`45.23%`) | Cloudy (`92.74%`) | **Rain (`55.33%`)** | Cloudy (`64.23%`) |

**Observations:**
- **Out-of-distribution generalization:** All models unanimously detected `Rain` (`≥99.97%`) on the nighttime wet city street (`images (3).jpg`) despite training primarily on daytime sky photographs.
- **Calibration lesson on storm imagery:** DenseNet121 achieved `5/5` (`100%`) on the external images, softly catching `Rain` (`55.33%` vs. `35.72%` `Cloudy`) on the lightning storm photo. Because ResNet50 was overconfident on `Cloudy` (`92.74%`), equal-weight probability averaging pulled the Ensemble to `Cloudy` (`64.23%`), illustrating why **temperature scaling** is an important next step.

---

## Streamlit Web Application

The interactive frontend (`app.py`) has three pages: **Welcome**, **Predict Weather**, and **Model Results & Papers**.

| Welcome Page | Live Disagreement Inspection |
|---|---|
| ![Welcome Page](assets/app_welcome.png) | ![Predict Disagree](assets/app_predict_disagree.png) |

---

## Repository Structure

```text
├── app.py                              # 3-page Streamlit prediction & analytics GUI
├── Weather_Classification_Final.ipynb  # Full Kaggle training, CV & paper comparison notebook
├── requirements.txt                    # Python dependencies
├── .streamlit/config.toml              # Light sky theme & upload configuration
├── models/README.txt                   # Instructions for placing exported .keras weights
├── test images/                        # 5 unseen external test photos
├── assets/                             # Key charts & GUI screenshots for README
└── .gitignore                          # Excludes *.docx, *.pdf, *.keras, caches & env files
```

---

## Running the App Locally

> **Note:** Trained `.keras` model weights (`best_cnn.keras`, `resnet50.keras`, `densenet121.keras`) and `.docx`/`.pdf` documents are excluded via `.gitignore`.

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Train or export the 3 saved models** by running [`Weather_Classification_Final.ipynb`](Weather_Classification_Final.ipynb) (which exports `best_cnn.keras`, `resnet50.keras`, and `densenet121.keras`) and place them in `models/`:
   ```text
   models/
   ├── best_cnn.keras
   ├── resnet50.keras
   └── densenet121.keras
   ```
3. **Launch Streamlit:**
   ```bash
   python -m streamlit run app.py
   ```
4. Open the local URL shown in your terminal, go to **Predict Weather**, and upload any image from `test images/` or your PC.

---

## References

1. N. S. L. Sihite and C. G. Yo, *"Pengembangan sistem klasifikasi cuaca visual berbasis IoT menggunakan convolutional neural network,"* *TIKomSiN*, 2026.
2. *"Enhanced weather classification using Xception with SENet and attention mechanisms,"* *Frontiers in Environmental Science*, vol. 14, Art. no. 1797545, 2026.
3. M. Elhoseiny, S. Huang, and A. Elgammal, *"Weather classification with deep convolutional neural networks,"* *IEEE ICIP*, 2015, pp. 3349–3353.
4. *"Comparative analysis of weather image classification using CNN algorithm with InceptionV3, DenseNet169, and NASNetMobile architecture models,"* *PREDATECS*.
5. *"Pre-trained convolutional neural network benchmark for multi-class weather modeling,"* *JINACS*.
6. G. Ajayi, *"Multi-class weather dataset for image classification,"* Mendeley Data, V1, 2018.
7. *"Multi-class Weather Dataset,"* Kaggle (`pratik2901/multiclass-weather-dataset`).
8. *"Comparison of weather classification methods on weather images using GLCM feature extraction with Random Forest and CatBoost algorithms,"* *IJADIS*.
9. A. Gupta and S. Goel, *"Deep learning empowered weather image classification for accurate analysis,"* *IEEE ICIDeA*, 2023, pp. 567–572.
10. S. Ioffe and C. Szegedy, *"Batch normalization,"* *ICML*, 2015.
11. N. Srivastava et al., *"Dropout: A simple way to prevent neural networks from overfitting,"* *JMLR*, 2014.
12. K. He et al., *"Deep residual learning for image recognition,"* *IEEE CVPR*, 2016.
13. G. Huang et al., *"Densely connected convolutional networks,"* *IEEE CVPR*, 2017.
14. D. P. Kingma and J. Ba, *"Adam: A method for stochastic optimization,"* *ICLR*, 2015.
