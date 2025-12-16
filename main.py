import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
import sklearn
from sklearn.datasets import fetch_california_housing

print(fetch_california_housing().DESCR)

housing = fetch_california_housing
housing_df = pd.DataFrame(data=housing().data, columns=housing().feature_names)
display(housing_df.head(5))
housing = fetch_california_housing()
housing_df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)
housing_df['target'] = housing.target
filtered_df = housing_df[
    (housing_df['AveOccup'] < 10) &
    (housing_df['AveBedrms'] < 10)
]# to remove places like hotels and short-term rentals

# Avrage Income vs Avrage House Value
filtered_df.plot.scatter(
    x='MedInc',
    y='target',
    alpha=0.3,
    figsize=(8, 5),

)
plt.xlabel('Median Income (×10,000 USD)')
plt.ylabel('Median House Value (×100,000 USD)')
plt.savefig('Median Income vs Median House Value', dpi=300, bbox_inches='tight')

#Average Rooms per Household vs Median House Value (×100,000 USD)
filtered_df.plot.scatter(
    x='AveRooms',
    y='target',
    alpha=0.3,
    figsize=(8, 5),

)
plt.xlabel('Average Rooms per Household')
plt.ylabel('Median House Value (×100,000 USD)')
plt.savefig('Average Rooms per Household vs Median House Value', dpi=300, bbox_inches='tight')

#Average Occupants per Household vs Median House Value (×100,000 USD)
filtered_df.plot.scatter(
    x='AveOccup',
    y='target',
    alpha=0.3,
    figsize=(8, 5),
)
plt.xlabel('Average Occupants per Household')
plt.ylabel('Median House Value (×100,000 USD)')
plt.savefig('Average Occupancy vs House Value', dpi=300, bbox_inches='tight')
