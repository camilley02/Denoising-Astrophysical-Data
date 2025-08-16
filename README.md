# Denoising-Synthetic-3D-Filaments

Implémentation, en PyTorch, de modèles de débruitage 3D (Autoencodeur convolutif et UNet 3D) pour des données astrophysiques issues du spectromètre-imageur SITELLE.
Ce projet fait suite au projet précédent Denoising-Synthetic-3D-Filaments, également disponible sur GitHub.
Projet réalisé dans le cadre de mon stage de recherche à l'Université Laval.


## 📑 Sommaire

- [Auteure](#auteure)
- [Présentation](#présentation)
- [Structure du projet](#structure-du-projet)
- [Installation des dépendances](#installation-des-dépendances)
- [Exemples d’utilisation](#exemples-dutilisation)
- [Références](#références)
- [Remerciements](#remerciements)


## 👥 Auteure

Ce projet a été réalisé par Camille Yverneau, stagiaire de recherche dans le groupe d'astrophysique de l'Université Laval (Québec).


## 🖼️ Présentation

Ce projet propose une génération de données synthétiques de filaments 3D bruités, et l’entraînement de modèles de débruitage :
- **Autoencodeur convolutif 3D**
- **UNet 3D**

L’objectif est d’apprendre à reconstruire un volume propre à partir d’un volume bruité, en utilisant des architectures modernes de deep learning, et d'appliquer ces méthodes à des données astrophysiques réelles.


## 🗂️ Structure du projet

```
denoising_astrophysical_data/
├── autoencoder/
│   ├── config.py
│   └── model.py
├── unet/
│   ├── config.py
│   └── model.py
├── noise2self/
│   ├── config.py
│   ├── dataset.py
│   ├── inference.py
│   ├── loss.py
│   ├── mask.py
│   ├── model.py
│   └── train.py
├── one_loss/
│   ├── train.py
│   ├── eval.py
│   └── inference.py
├── two_losses/
│   ├── train.py
│   ├── eval.py
│   ├── inference_continuum.py
│   ├── inference_global_normalization.py
│   └── inference_patch_wise_normalization.py
├── real_dataset/
│   ├── config.py
│   ├── dataset_continuum.py
│   ├── dataset_global_normalization.py
│   ├── dataset_patch_wise_normalization.py
│   ├── augmentations.py
│   └── gaussian.py
├── synthetic_dataset/
│   ├── config.py
│   ├── dataset.py
│   ├── filament.py
│   ├── gaussian.py
│   ├── train.py
│   ├── eval.py
│   └── inference.py
├── preprocessing/
│   ├── continuum_removal_and_denoising/
│   │   ├── continuum_removal.py
│   │   └── preprocessing.py
│   └── denoising_only/
│       └── preprocessing.py
├── unsupervised_real_dataset/
│   ├── config.py
│   ├── dataset.py
│   ├── inference.py
│   └── train.py
├── metrics.py
├── utils.py
├── old_gaussian.py
├── training_continuum_removal.ipynb
├── training_global_normalization.ipynb
├── training_patch_wise_normalization.ipynb
├── infere_cube_continuum_removal.ipynb
├── infere_cube_global_normalization.ipynb
├── infere_cube_patch_wise_normalization.ipynb
└── README.md
```


## 🚀 Installation des dépendances

Pour exécuter les notebooks du dossier preprocessing : utilisez l’environnement orb3 disponible ici : https://github.com/thomasorb/orb
Pour exécuter le reste du projet : demandez à Thomas Martin l’environnement nn (ou utilisez un environnement équivalent avec les dépendances nécessaires).

> **Remarque** : Si vous exécutez le code sur CPU (et non sur GPU), pensez à désactiver `pin_memory=True` dans les DataLoader pour éviter des erreurs ou des ralentissements.


## Exemples d'utilisation 

1. Créez un dossier `data` et ajoutez-y le cube que vous souhaitez débruiter.
2. Lancez le notebook dans le dossier preprocessing (sous-dossier denoising_only ou autre selon la tâche souhaité) et adaptez les chemins dans ce notebook au nom de votre cube.
3. Lancez le notebook training_patch_wise_normalization.ipynb pour entraîner un modèle de débruitage, en utilisant comme données d'entraînement un quart de votre cube initial (déjà prévu par le code).
4. Pour inférer et débruiter complètement votre cube, lancez le notebook infere_cube_patch_wise_normalization.ipynb.

Plus d'informations sont présentes dans chacun des notebooks.

Les fichiers sont actuellement écrits pour utiliser l'entraînement à deux fonctions de perte (two_losses), mais ils peuvent être modifiés pour utiliser l'entraînement à une seule fonction de perte (one_loss). L'entraînement à deux fonctions de perte donne de meilleurs résultats.


## A venir

Les notebooks `infere_cube_continuum_removal`, `infere_cube_global_normalization`, `training_continuum_removal` et `training_global_normalization` sont en cours de développement : ils sont presque terminés mais nécessitent encore des tests de validation. Il en va de même pour la partie consacrée à l'apprentissage non supervisé.

Les tests d'entraînement et d'inférence présentés dans le rapport ont été réalisés à partir de cubes bruités avec le fichier old_gaussian.py. Si vous souhaitez reproduire les résultats du rapport, adaptez les différents codes pour qu'ils utilisent ce fichier lors de la génération du bruit.

La suite du projet, qui sera poursuivie par un.e autre étudiant.e, consistera à généraliser notre modèle afin de débruiter l'ensemble des cubes de SITELLE avec un seul et même modèle. Ces différents cubes concernent divers objets et présentent également des niveaux de bruit différents, etc.


## Références

- Çiçek et al. 2016 – [3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation](https://arxiv.org/pdf/1606.06650)
- [SecretMG/UNet-for-Image-Denoising (MIT)](https://github.com/SecretMG/UNet-for-Image-Denoising/blob/master/mod.py) — base pour l’implémentation du UNet, adaptée à l’architecture 3D
- [lartpang/mssim.pytorch](https://github.com/lartpang/mssim.pytorch) — utilisation SSIM
- [Cours IMN530 – Qualité d’image et débruitage, Université de Sherbrooke](https://scil.usherbrooke.ca/imn_courses/imn530/cours/imagequalitedebruitage.pdf) — pour le choix des métriques



## Remerciements

Je remercie chaleureusement Thomas Martin et Marie-Lou Gendron-Marsolais, mes encadrants durant ce stage, pour leur accompagnement et leurs conseils. Merci également aux communautés open-source dont les ressources ont été utilisées pour ce projet.

