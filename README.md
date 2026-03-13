# 💰 Salary Prediction Using Machine Learning (Regression)

## 📌 Project Overview

This project focuses on predicting employee salaries using **Machine Learning regression models**.
The model learns patterns from historical data and predicts the **expected salary** based on employee characteristics such as **Age** and **Years of Experience**.

The objective of this project is to demonstrate a **complete machine learning pipeline**, starting from data analysis to model evaluation.

Key goals of this project:

* Understand the relationship between **experience and salary**
* Build a **regression model** for salary prediction
* Visualize data trends using graphs
* Evaluate model performance using standard regression metrics

This project can be extended for **HR analytics, salary benchmarking, and compensation analysis**.

---

# 📊 Dataset

The dataset contains information about employees and their salaries.

| Column     | Description                       |
| ---------- | --------------------------------- |
| Age        | Age of the employee               |
| Experience | Years of professional experience  |
| Salary     | Employee salary (target variable) |

Example data:

| Age | Experience | Salary |
| --- | ---------- | ------ |
| 25  | 2          | 65000  |
| 30  | 5          | 90000  |
| 35  | 8          | 110000 |
| 40  | 15         | 150000 |
| 45  | 20         | 180000 |

The dataset is used to train a regression model that learns the relationship between the **input features** and the **target variable**.

---

# 🛠 Technologies Used

This project uses the following tools and libraries:

* Python
* Pandas
* NumPy
* Scikit-learn
* Seaborn
* Matplotlib

These libraries are commonly used for **data science and machine learning workflows**.

---

# 📈 Data Visualization

Before training the model, we analyze the dataset using visualizations.

## 1️⃣ Experience vs Salary Scatter Plot

This plot helps understand the relationship between **experience and salary**.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.scatterplot(x="Experience", y="Salary", data=df)

plt.title("Experience vs Salary")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.show()
```

This visualization typically shows that **salary increases with experience**.

---

## 2️⃣ Regression Plot

A regression plot shows the **trend line** between experience and salary.

```python
sns.regplot(x="Experience", y="Salary", data=df)

plt.title("Regression Relationship Between Experience and Salary")
plt.show()
```

The regression line indicates how salary is expected to increase as experience grows.

---

## 3️⃣ Correlation Heatmap

A correlation matrix helps understand the relationship between variables.

```python
corr = df.corr()

sns.heatmap(corr, annot=True, cmap="coolwarm")

plt.title("Feature Correlation Matrix")
plt.show()
```

Example correlation interpretation:

| Feature    | Correlation with Salary |
| ---------- | ----------------------- |
| Age        | Moderate correlation    |
| Experience | Strong correlation      |

This indicates that **experience has a strong influence on salary**.

---

# ⚙️ Machine Learning Workflow

## 1️⃣ Load Dataset

```python
import pandas as pd

df = pd.read_csv("salary_data.csv")
```

---

## 2️⃣ Feature Selection

Input features are selected from the dataset.

```python
X = df[['Age','Experience']]
y = df['Salary']
```

---

## 3️⃣ Train-Test Split

The dataset is divided into training and testing sets.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

Training data is used to **train the model**, while testing data is used to **evaluate performance**.

---



---

## 5️⃣ Model Prediction

```python
y_pred = model.predict(X_test)
```

The model generates salary predictions for the test dataset.

---

# 📊 Model Evaluation

We evaluate the model using two common regression metrics.

## R² Score

Measures how well the model explains the variance in the data.

```python
from sklearn.metrics import r2_score

print("R2 Score:", r2_score(y_test, y_pred))
```

---

## Root Mean Squared Error (RMSE)

Measures the average prediction error.

```python
from sklearn.metrics import mean_squared_error
import numpy as np

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)
```

---

# 📉 Salary Distribution Graph

Understanding salary distribution helps identify data patterns.

```python
sns.histplot(df["Salary"], kde=True)

plt.title("Salary Distribution")
plt.xlabel("Salary")
plt.show()
```

This graph shows how salaries are distributed across the dataset.

---

# 📊 Pair Plot (Feature Relationships)

Pair plots show relationships between all features.

```python
sns.pairplot(df)

plt.show()
```

This visualization helps identify **patterns and correlations** in the dataset.

---

# 📈 Results

Example output from the trained model:

```
R2 Score: 0.97
RMSE: 3500
```

Interpretation:

* The model explains **97% of the variation in salary**
* The average prediction error is around **3500**

This indicates the model performs **very well on the dataset**.

---

# 🚀 Future Improvements

This project can be expanded with additional improvements:

* Include more features such as:

  * Education level
  * Job role
  * Skills
  * Location
* Use larger real-world datasets
* Experiment with advanced models:

  * Gradient Boosting
  * XGBoost
  * Neural Networks
* Deploy the model as a **web application** using Streamlit or Flask.

---

# 📂 Project Structure

```
salary-prediction/
│
├── dataset/
│   └── salary_data.csv
│
├── notebooks/
│   └── salary_prediction.ipynb
│
├── src/
│   └── model.py
│
├── README.md
```

---

# 👨‍💻 Author

Shaily Chandra




---


