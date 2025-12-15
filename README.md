## Credit Risk Analysis

This repository contains an exploratory data analysis and simple modeling workflow for a credit risk dataset (German-style credit risk data from Kaggle).

The main work is done in a Jupyter notebook, supported by a small utility module for reusable analysis functions.

### Project Structure

- `notebook3ceac8f8f8.ipynb`  
  Main analysis notebook: data exploration, feature engineering, statistical tests, and baseline models (Logistic Regression, Random Forest).

- `src/credit_risk_utils.py`  
  Reusable helper functions for:
  - Distribution analysis and plots (`analyze_distributions`)
  - Correlation analysis (`analyze_correlation`, `remove_correlated_features`)
  - Categorical association (`cramers_v`)

- `requirements.txt`  
  Python dependencies for running the notebook.

- `.gitignore`  
  Ignores temporary files, large data files, and notebook checkpoints.

### Data

This project assumes the Kaggle credit risk dataset (e.g. `credit-risk-dataset/dataset.csv`).

1. Download the dataset from Kaggle to your local machine.
2. Create a `data/` folder in the project root.
3. Place the CSV (e.g. `dataset.csv`) into the `data/` folder.
4. Update the path in the notebook (currently points to the original Kaggle path) if needed, for example:

```python
import pandas as pd

df = pd.read_csv("data/dataset.csv")
```

### Setup & Usage

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start Jupyter:

```bash
jupyter notebook
```

4. Open `notebook3ceac8f8f8.ipynb` and run the cells.

### Using the Utility Module in Other Notebooks

You can reuse the helper functions in other notebooks within this repo:

```python
from src.credit_risk_utils import (
    analyze_distributions,
    analyze_correlation,
    remove_correlated_features,
    cramers_v,
)
```

Then call them with your own `pandas` DataFrame:

```python
analyze_distributions(df)
results = analyze_correlation(df, target_col="Status of existing checking account")
```

### Notes

- The notebook is exploratory and includes several experimental cells and visualizations.
- For reproducible modeling or deployment, you could later move model training into separate `.py` scripts and add configuration.


