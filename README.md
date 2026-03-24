# 🚦 Classification des Panneaux de Signalisation Allemands — GTSRB

> **CNN léger pour la reconnaissance de panneaux routiers en temps réel**

[![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch)](https://pytorch.org)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-95.62%25-success)]()
[![License](https://img.shields.io/badge/License-MIT-green)]()

---

## 📌 Description

Conception et entraînement d'un réseau de neurones convolutifs (CNN) pour classifier **43 classes de panneaux routiers allemands** sur **51 839 images réelles** issues du dataset [GTSRB](https://benchmark.ini.rub.de/gtsrb_news.html).

Le modèle intègre **dropout**, **augmentation de données** et **visualisation des activations (Grad-CAM)** pour une interprétabilité maximale.

---

## ✨ Contributions Clés

- 🏗️ **Architecture CNN légère** (549 355 paramètres) avec 2 blocs convolutifs + dropout
- 🔄 **Augmentation de données** : rotation, variation de luminosité, zoom simulé
- 📊 **Comparaison CNN vs HOG** via t-SNE pour quantifier l'apport du deep learning
- 🔥 **Visualisation Grad-CAM** des heatmaps d'activation pour l'interprétabilité

---

## 📈 Performances

| Métrique | Score |
|---|---|
| **Précision — Validation (80/20)** | 99,44% |
| **Précision — Jeu de test officiel** | 95,62% |
| **Nombre de classes** | 43 |
| **Taille du dataset** | 51 839 images |
| **Paramètres du modèle** | 549 355 |

---

## 🗂️ Structure du Projet

```
GTSRB-CNN-Classification/
│
├── notebook.ipynb                  # Notebook principal
├── requirements.txt                # Dépendances
├── README.md
├── training_metrics_80-20.json     # Métriques d'entraînement (loss, accuracy par époque)
│
├── Models/
│   └── cnn_gtsrb.pth       # Poids du modèle entraîné
│
├── results/
│   ├── confusion_matrix.png
│   ├── learning_curves.png
│   ├── tsne_visualization.png
│   └── gradcam_examples.png
│
└── GTSRB/                  # Dataset (non inclus — voir ci-dessous)
```

---

## ⚙️ Installation

```bash
# Cloner le repo
git clone https://github.com/TON_USERNAME/GTSRB-CNN-Classification.git
cd GTSRB-CNN-Classification

# Installer les dépendances
pip install -r requirements.txt
```

### Télécharger le dataset

Le dataset GTSRB n'est pas inclus dans ce repo. Télécharge-le depuis :
👉 [https://benchmark.ini.rub.de/gtsrb_dataset.html](https://benchmark.ini.rub.de/gtsrb_dataset.html)

Place les fichiers dans un dossier `GTSRB/` à la racine du projet.

---

## 🛠️ Stack Technique

| Outil | Usage |
|---|---|
| **Python 3.8+** | Langage principal |
| **PyTorch** | Entraînement du CNN |
| **OpenCV** | Prétraitement des images |
| **Matplotlib** | Visualisations |
| **Scikit-learn** | Métriques, HOG, t-SNE |

---

## 🏗️ Architecture CNN

```
Input (32×32×3)
    ↓
Conv2D(32, 3×3) → BatchNorm → ReLU → MaxPool → Dropout(0.25)
    ↓
Conv2D(64, 3×3) → BatchNorm → ReLU → MaxPool → Dropout(0.25)
    ↓
Flatten
    ↓
Dense(256) → ReLU → Dropout(0.5)
    ↓
Dense(43) → Softmax
```

---

## 🎯 Impact

> Modèle robuste et léger applicable aux **systèmes embarqués de véhicules autonomes** — faible empreinte mémoire, haute précision, inférence temps réel.

---

## 👨‍🎓 Contexte Académique

Projet réalisé dans le cadre du cours de **Deep Learning** — IFI-VNU (Institut de la Francophonie pour l'Informatique), Promotion 26.

---

## 🔗 Liens

- 📓 [Voir le notebook (à venir)]()
- 📊 [Dataset GTSRB officiel](https://benchmark.ini.rub.de/)
