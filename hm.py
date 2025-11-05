import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
import pandas as pd

# Load Iris data
iris_raw = load_iris()
iris = pd.DataFrame(iris_raw.data, columns=iris_raw.feature_names)
iris['species'] = pd.Categorical.from_codes(iris_raw.target, iris_raw.target_names)

# 1. Sepal Length vs Sepal Width
colors = {'setosa':'red', 'versicolor':'green', 'virginica':'blue'}
for species in iris['species'].unique():
    subset = iris[iris['species'] == species]
    plt.scatter(subset['sepal length (cm)'], subset['sepal width (cm)'], label=species, color=colors[species])
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Sepal Width (cm)')
plt.title('Sepal Length vs Width by Species')
plt.legend()
plt.show()

# 2. Petal Length vs Petal Width
for species in iris['species'].unique():
    subset = iris[iris['species'] == species]
    plt.scatter(subset['petal length (cm)'], subset['petal width (cm)'], label=species, color=colors[species])
plt.xlabel('Petal Length (cm)')
plt.ylabel('Petal Width (cm)')
plt.title('Petal Length vs Width by Species')
plt.legend()
plt.show()

# 3. Pairwise plots manually
features = iris_raw.feature_names
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for i, ax in enumerate(axes.flat):
    x = features[i % 4]
    y = features[(i + 1) % 4]
    for species in iris['species'].unique():
        subset = iris[iris['species'] == species]
        ax.scatter(subset[x], subset[y], label=species, alpha=0.6)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f'{x} vs {y}')
fig.legend(iris['species'].unique(), loc='upper right')
plt.tight_layout()
plt.show()

# Load loan data
loan = pd.read_csv('loan_data.csv')

# 1. Loan Status Counts
loan['Loan_Status'].value_counts().plot(kind='bar', color=['skyblue', 'salmon'])
plt.title('Loan Status Distribution')
plt.xlabel('Loan Status')
plt.ylabel('Count')
plt.show()

# 2. Applicant Income by Loan Status
approved = loan[loan['Loan_Status'] == 'Y']['ApplicantIncome']
rejected = loan[loan['Loan_Status'] == 'N']['ApplicantIncome']
plt.boxplot([approved, rejected], labels=['Approved', 'Rejected'])
plt.title('Applicant Income by Loan Status')
plt.ylabel('Income')
plt.show()

# 3. Loan Amount Histogram
loan['LoanAmount'].dropna().plot(kind='hist', bins=30, color='purple')
plt.title('Loan Amount Distribution')
plt.xlabel('Loan Amount')
plt.show()