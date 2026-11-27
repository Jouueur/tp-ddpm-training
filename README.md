# DDPM – Entraînement d'un modèle de diffusion

TP 3.2 du cours *Introduction to Deep Generative Models* : **entraînement d'un modèle de diffusion (DDPM)** en **PyTorch** sur des sprites 16 × 16, puis génération plus rapide avec **DDIM**.

📓 Notebook : [`Brosset_TP3_2_DDPM_Training.ipynb`](Brosset_TP3_2_DDPM_Training.ipynb)

## Idée

- **Entraînement** : on prend une image, un pas de temps t au hasard et un bruit ε. On bruite l'image directement au niveau t avec $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$, puis le **U-Net** doit retrouver ε. La perte est la **MSE** entre le bruit prédit et le vrai bruit.
- **DDPM** : génération en 500 étapes, en retirant le bruit prédit et en rajoutant un peu de bruit à chaque étape.
- **DDIM** : version **déterministe** (pas de bruit ajouté), qui saute plusieurs étapes d'un coup → seulement 25 étapes, beaucoup plus rapide.

## Données et modèle

- **Dataset** : 89 400 sprites 16 × 16 (personnages, objets)
- **U-Net** (`ContextUnet`) : même modèle que le TP 3.1
- **Entraînement** : Adam (lr = 1e-3, décroissance linéaire), batch de 256, T = 500

![Dataset samples](images/dataset_samples.png)

## Résultats

**Mon modèle après 1 époque** : encore du bruit coloré, l'entraînement est bien trop court.

![My model after 1 epoch](images/ddpm_my_model_epoch0.png)

**Comparaison des époques 4, 8, 20 et 31** (poids fournis) : plus il y a d'époques, plus les images ressemblent à de vrais sprites. Aux premières époques, les sprites sont flous et de la même couleur. *(Les animations sont visibles en ouvrant le notebook dans Colab.)*

**DDIM en 25 étapes** (modèle de l'époque 31) : sprites nets et variés, obtenus beaucoup plus vite qu'avec DDPM.

![DDIM samples](images/ddim_samples.png)

## Lancer le notebook

Ouvrir `Brosset_TP3_2_DDPM_Training.ipynb` dans [Google Colab](https://colab.research.google.com/) avec un **GPU**. Il faut ajouter `diffusion_utilities.py`, les fichiers du dataset (`sprites_1788_16x16.npy`, `sprite_labels_nc_1788_16x16.npy`) et les poids `model_*.pth` fournis avec le TP.
