import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("features_dataset.csv")
corr = df.corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr, cmap='RdYlBu_r', center=0, square=True, 
            cbar_kws={'label': ''})
plt.title('', fontsize=14)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150)
plt.show()