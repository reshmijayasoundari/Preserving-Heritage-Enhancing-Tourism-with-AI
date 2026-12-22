# Preserving Heritage: Enhancing Tourism with AI

Using deep learning to recognise heritage architecture in photos, and data analysis plus a recommender to help tourists find places they will enjoy.

> Capstone project for the **Professional Certificate Program in Generative AI, Machine Learning, and Intelligent Automation** by the **Technology Innovation Hub of IIT Delhi**, powered by **Simplilearn**.

## The problem

Heritage sites attract tourists, but recognising architectural features takes expert knowledge, and travellers struggle to pick places that suit them. This project builds (1) an image classifier for 10 types of historical structures and (2) an analysis of Indonesian tourism data with a place recommender.

## Results

### Part 1: Heritage structure classification

| Run | Best val accuracy | Test accuracy | Train–val gap |
|---|---|---|---|
| **Without augmentation (final model)** | 0.958 | **0.942** | 3.8 points |
| With augmentation | 0.947 | 0.921 | −0.9 points |

- **94.2% test accuracy** on 1,472 unseen images across 10 classes (1,386 correct).
- Backbone: **MobileNetV2** (2.3M parameters), chosen over ResNet50 (0.929 trial accuracy, 23.6M parameters) and VGG16 (0.866).
- Weakest class: apse (45 of 57 correct). Top mix-ups: vault → altar (7), inner dome → vault (6), outer dome → bell tower (5).

![Training curves](part1_structure_classification/outputs/curve_plain.png)

![Confusion matrix](part1_structure_classification/outputs/confusion_matrix.png)

### Part 2: Tourism insights and recommender

- **Tourists** are young adults (18–40, median 29); 39% come from West Java (Jawa Barat), with Bekasi the largest single origin (39 of 300).
- **Best city:** Yogyakarta, average user rating 3.105 (n = 2,848) and 4 of the 10 most loved places.
- **Best category:** Amusement & Theme Park, 3.118 (n = 3,024).
- **Most loved place:** Surabaya Royal Palace (3.93 from 30 ratings).
- **City specialities:** Bandung for nature (54 nature reserves), Jakarta for culture (32 places), Yogyakarta for beaches (34 of 47) and theme parks (36).

**Recommender example:** `recommend('Fantasy World (Dufan)')`

| Recommended place | Similarity | City | Category |
|---|---|---|---|
| SnowBay Waterpark | 0.217 | Jakarta | Amusement & Theme Park |
| Kauman Pakualaman Yogyakarta | 0.208 | Yogyakarta | Culture & Heritage |
| Cipanas Waterfall (Curug) | 0.207 | Bandung | Nature Reserve & Eco-Tourism |
| Studio Alam Gamplong | 0.200 | Yogyakarta | Amusement & Theme Park |
| Jomblo Park | 0.167 | Bandung | Amusement & Theme Park |

![Average rating by city and category](part2_tourism_recommender/outputs/rating_by_city_and_category.png)

## Report and slides

- [Write-up report (PDF)](report/Capstone%20Project%20-%20Preserving%20Heritage%20and%20Enhancing%20Tourism%20using%20AI%20Writeup.pdf)
- [Presentation (PowerPoint)](report/Capstone%20Project%20-%20Preserving%20Heritage%20and%20Enhancing%20Tourism%20using%20AI%20PPT.pptx)

## How it works

**Part 1: structure classification (TensorFlow / Keras)**
1. Load 10,235 training images (10 classes, 128 × 128) with an 80/20 train/validation split; remove 4 broken test files (1,472 test images left).
2. Compare three ImageNet backbones on a short trial and choose MobileNetV2 for its accuracy-to-size ratio.
3. Freeze the backbone and add a head: GlobalAveragePooling → Dense(128, ReLU) → Dropout(0.3) → Dense(10, softmax).
4. Train for 20 epochs with Adam (1e-3), balanced class weights and a stop-at-target-accuracy callback, once without and once with data augmentation.
5. Check overfitting from the train–validation gap, evaluate on the test set, and save the best model.

**Part 2: tourism EDA and recommender (pandas / scikit-learn)**
1. Load users (300), ratings (10,000) and places (437); check that ids match.
2. Clean: remove 79 duplicate ratings (9,921 left), check for anomalies, save clean tables.
3. Explore tourists (age, origin) and places (categories, city × category mix, price, visit time).
4. Merge into one master table (9,921 rows) and rank places, cities and categories by mean rating.
5. Build an item-based collaborative filtering recommender (mean-centred cosine similarity), compared with TruncatedSVD.

## Folder structure

```
preserving-heritage-capstone/
  README.md
  requirements.txt
  .gitignore
  part1_structure_classification/
    Part 1 Capstone Project - Preserving Heritage .ipynb           all of Part 1, with outputs
    data/                         train and test images (not committed)
    models/                       saved models (not committed)
    outputs/                      sample images, curves, confusion matrix, predictions
  part2_tourism_recommender/
    Part 2 Capstone Project - Enhancing Tourism Reccommender .ipynb  all of Part 2, with outputs
    data/raw/                     original data files (not committed)
    data/clean/                   cleaned and merged CSV files
    outputs/                      charts
  report/
    Capstone Project - Preserving Heritage and Enhancing Tourism using AI Writeup.pdf   write-up report
    Capstone Project - Preserving Heritage and Enhancing Tourism using AI PPT.pptx      presentation slides
```

## How to run

1. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
2. Open each notebook in Google Colab (**File → Open notebook → GitHub** tab, paste this repository's URL), or in Jupyter.
   - [Part 1 notebook](part1_structure_classification/Part%201%20Capstone%20Project%20-%20Preserving%20Heritage%20.ipynb): use a **T4 GPU** runtime.
   - [Part 2 notebook](part2_tourism_recommender/Part%202%20Capstone%20Project%20-%20Enhancing%20Tourism%20Reccommender%20.ipynb): CPU is enough.
3. Put the datasets in the `data/` folders shown above and run the cells top to bottom.

**Datasets:** provided with the capstone by Simplilearn.
- Part 1: `Structures_dataset` (training images, 10 classes) and `dataset_test` (test images).
- Part 2: `user.csv`, `tourism_rating.csv` and `tourism_with_id` (places in Jakarta, Yogyakarta, Bandung, Semarang and Surabaya). The place names, categories and descriptions were translated from Indonesian to English for this project (`tourism_with_id_english.xlsx`).

The image datasets, raw data files and trained models are not in this repository because of their size.

## Limits and next steps

**Limits**
- Interior classes with arches and gold decoration (apse, altar, vault) are confused with each other; apse recall is about 0.79.
- Augmentation was tested for only 20 epochs; it may overtake the baseline with longer training.
- The rating matrix is 92.7% empty and ratings differ by only about 0.1 between cities, categories and ages, so recommendations are weak and new places cannot be recommended (cold start).
- The tourism data covers 300 tourists aged 18–40, mostly from Java. Price and visit time (missing for 53% of places) are not used by the recommender.

**Next steps**
- Fine-tune the top MobileNetV2 layers with a small learning rate (1e-5) and collect more apse images.
- Show "not sure" when prediction confidence is below about 80% (wrong predictions had 51–75% confidence).
- Build a hybrid recommender that adds category, city, description, price and visit time to the ratings.
