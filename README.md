# Email Spam Detector

A Machine Learning project to detect email spam, structured according to standard data science best practices.

## Project Structure

```text
├── data/
│   ├── raw/           <- The original, immutable data dump.
│   └── processed/     <- The final, canonical data sets for modeling.
├── models/            <- Trained and serialized models, model predictions, or model summaries.
├── notebooks/         <- Jupyter notebooks for data exploration and prototyping.
├── src/               <- Source code for use in this project.
│   ├── data/          <- Scripts to download or generate data.
│   ├── features/      <- Scripts to turn raw data into features for modeling.
│   └── models/        <- Scripts to train models and then use trained models to make predictions.
├── requirements.txt   <- The requirements file for reproducing the analysis environment.
├── README.md          <- The top-level README for developers using this project.
└── .gitignore         <- Files to ignore in git.
```

## Setup Instructions

1. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   ```
2. **Activate the environment**:
   - Windows: `.venv\Scripts\activate`
   - Linux/Mac: `source .venv/bin/activate`
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
