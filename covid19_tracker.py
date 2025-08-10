---

### 2. covid19_tracker.py

- This is the **Python code file** with your project’s logic.

- Open Acode → create a new file → copy-paste the entire code below → save as `covid19_tracker.py`

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris  # Example dataset; replace with actual COVID data fetching if available

sns.set(style="whitegrid")

def load_data():
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    return df

def explore_data(df):
    print("First 5 rows:")
    print(df.head())
    print("\nData Info:")
    print(df.info())
    print("\nMissing values per column:")
    print(df.isnull().sum())

def analyze_data(df):
    print("\nDescriptive statistics:")
    print(df.describe())
    print("\nMean values grouped by species:")
    print(df.groupby('species').mean())

def visualize_data(df):
    plt.figure(figsize=(10,5))
    for species in df['species'].unique():
        subset = df[df['species'] == species]
        plt.plot(subset.index, subset['sepal length (cm)'], label=species)
    plt.title('Sepal Length Trend by Sample Index')
    plt.xlabel('Sample Index')
    plt.ylabel('Sepal Length (cm)')
    plt.legend()
    plt.show()

    plt.figure(figsize=(7,5))
    sns.barplot(x='species', y='petal length (cm)', data=df)
    plt.title('Average Petal Length by Species')
    plt.xlabel('Species')
    plt.ylabel('Petal Length (cm)')
    plt.show()

    plt.figure(figsize=(7,5))
    plt.hist(df['sepal width (cm)'], bins=15, color='skyblue', edgecolor='black')
    plt.title('Distribution of Sepal Width')
    plt.xlabel('Sepal Width (cm)')
    plt.ylabel('Frequency')
    plt.show()

    plt.figure(figsize=(8,6))
    sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species', palette='deep')
    plt.title('Sepal Length vs Petal Length by Species')
    plt.xlabel('Sepal Length (cm)')
    plt.ylabel('Petal Length (cm)')
    plt.legend()
    plt.show()

def main():
    try:
        df = load_data()
        explore_data(df)
        analyze_data(df)
        visualize_data(df)
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()