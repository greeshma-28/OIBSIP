# Sales Prediction Using Python

## Oasis Infobyte Data Science Internship – Task 5

### Project Overview
This project focuses on predicting product sales based on advertising budgets spent on three different channels: TV, Radio, and Newspaper.

The project uses regression techniques to understand the relationship between advertising expenditure and product sales.

### Objectives
- Analyze the advertising dataset.
- Perform Exploratory Data Analysis (EDA).
- Visualize relationships between advertising channels and sales.
- Build Linear Regression and Polynomial Regression models.
- Evaluate model performance using different metrics.
- Predict sales using new advertising budgets.

### Dataset
The project uses the Advertising dataset containing 200 records and four columns:

- **TV:** Advertising budget spent on TV.
- **Radio:** Advertising budget spent on Radio.
- **Newspaper:** Advertising budget spent on Newspaper.
- **Sales:** Product sales.

Dataset source: [Advertising.csv](https://raw.githubusercontent.com/justmarkham/scikit-learn-videos/master/data/Advertising.csv)

### Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook

### Machine Learning Models
1. Linear Regression
2. Polynomial Regression

Both models are implemented using NumPy.

### Evaluation Metrics
The models are evaluated using:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### Project Results
Polynomial Regression performed better than Linear Regression on the selected test dataset.

| Metric | Linear Regression | Polynomial Regression |
|---|---:|---:|
| MAE | 1.2286 | 0.4130 |
| MSE | 2.4346 | 0.2790 |
| RMSE | 1.5603 | 0.5282 |
| R² Score | 0.8910 | 0.9875 |

**Key Finding:** TV advertising showed the strongest correlation with Sales (0.7822).

Note: Correlation indicates a relationship and does not prove causation. The reported model scores are based on one train-test split.

### Project Structure
```text
Sales_Prediction/
│
├── Advertising.csv
├── sales.py
├── sales_prediction.ipynb
└── README.md
```

### How to Run the Project

1. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn notebook
```

2. Keep `Advertising.csv`, `sales.py`, and `sales_prediction.ipynb` in the same folder.

3. Run the Python file:

```bash
python sales.py
```

4. To open the Jupyter Notebook:

```bash
python -m notebook
```

5. Open `sales_prediction.ipynb` and run the notebook cells.

### Conclusion
This project demonstrates how regression models can be used to predict product sales based on advertising expenditure. Polynomial Regression achieved better evaluation scores than Linear Regression on the selected test dataset.

---

**Project:** Sales Prediction Using Python  
**Internship:** Oasis Infobyte  
**Track:** Data Science  
**Task:** Task 5
