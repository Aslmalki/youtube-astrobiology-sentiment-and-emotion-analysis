# Sentiment and Emotion are Weak Predictors of Engagement: A Multi-Method Analysis of Astrobiology Topics on YouTube

**Authors:** Abdullah Almalki, Anamaria Berea, Andreas Schwarz

**Status:** under review in PLOS Complex Systems

---

## Description

This repository contains the code and analysis pipeline for a computational social science study examining sentiment and emotion in YouTube comments on astrobiology topics. The analysis compares three sentiment methods (TextBlob, VADER, Transformer) and evaluates their relationship to user engagement (likes, replies) across five astrobiology discoveries: Venus phosphine, 3I/ATLAS, Oumuamua, K2-18b, and Tabby's Star.

**Research Questions:**
1. How does public sentiment vary across astrobiology topics on YouTube?
2. What engagement patterns characterize discussions of different discoveries?
3. Does sentiment relate to user engagement (likes and replies)?

---

## Requirements

- Python 3.8+
- 8GB+ RAM (16GB recommended for transformer models)
- GPU optional but recommended for faster inference

### Dependencies

```bash
pip install -r requirements.txt
```

**Required Python libraries:** pandas, numpy, matplotlib, seaborn, scikit-learn, scipy, textblob, vaderSentiment, transformers, torch, langdetect, nltk, contractions, tqdm, jupyter, openpyxl, networkx

**NLTK data** (run once after install):
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

---

## Repository Structure

```
youtube-astrobiology-sentiment-and-emotion-analysis/
├── data/
│   ├── README.md           # YouTube API data structure documentation
│   └── sample_data.csv     # 100-row sample for testing
├── notebooks/              # Jupyter notebooks (01-05 pipeline)
├── scripts/                # Standalone Python analysis scripts
├── utils/                  # Helper functions for preprocessing
├── REPRODUCIBILITY.md      # Maps paper figures/tables to scripts
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Usage

### Pipeline (run in order)

1. **Data Preparation:** `scripts/data_preparation.py` or `notebooks/01_data_preparation.ipynb`
2. **Exploratory Analysis:** `scripts/exploratory_data_analysis.py` or `notebooks/02_exploratory_data_analysis.ipynb`
3. **Preprocessing:** `scripts/preprocessing_and_feature_engineering.py` or `notebooks/03_preprocessing_and_feature_engineering.ipynb`
4. **Sentiment Modeling:** `scripts/sentiment_modeling.py` or `notebooks/04_sentiment_modeling_and_validation.ipynb`
5. **Downstream Analysis:** `scripts/downstream_analysis.py` or `notebooks/05_downstream_analysis_and_reporting.ipynb`

### Additional Analysis Scripts

- `correlation_analysis.py` - Pearson/Spearman correlations (sentiment vs engagement)
- `regression_analysis.py` - Linear regression models
- `engagement_statistical_tests.py` - Kruskal-Wallis tests
- `chi_square_sentiment_test.py` - Chi-square tests for sentiment by topic
- `emotion_analysis.py` - Emotion classification and engagement regression

---

## Data Availability

The processed dataset (152,501 comments) is available on Zenodo:

**DOI:** [10.5281/zenodo.18738200](https://doi.org/10.5281/zenodo.18738200)

Download the archive, extract the `data` folder into this repository, and run the scripts as described in REPRODUCIBILITY.md.

---

## Citation

**Paper:**
```bibtex
@article{almalki2026sentiment,
  title={Sentiment and emotion are weak predictors of engagement: A multi-method analysis of astrobiology topics on YouTube},
  author={Almalki, Abdullah and Berea, Anamaria and Schwarz, Andreas},
  journal={PLOS Complex Systems},
  year={2026},
  note={To appear}
}
```

**Dataset:**
```bibtex
@dataset{almalki2026youtube_astrobiology,
  author = {Almalki, Abdullah and Berea, Anamaria and Schwarz, Andreas},
  title = {YouTube comments on astrobiology topics: sentiment and emotion analysis dataset},
  year = {2026},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.18738200},
  url = {https://doi.org/10.5281/zenodo.18738200}
}
```

---

## License

MIT License. See LICENSE file.
