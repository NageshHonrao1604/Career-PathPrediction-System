import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda():
    # Paths
    project_dir = r"D:\career-guidance-system"
    dataset_path = os.path.join(project_dir, "data", "PS2_Dataset.csv")
    static_dir = os.path.join(project_dir, "static")
    os.makedirs(static_dir, exist_ok=True)
    
    # Load dataset
    df = pd.read_csv(dataset_path)
    df.columns = df.columns.str.strip()
    
    # Set plot styles
    sns.set_theme(style="darkgrid")
    plt.rcParams.update({
        'figure.facecolor': '#1E1E2F',
        'axes.facecolor': '#1E1E2F',
        'text.color': '#FFFFFF',
        'axes.labelcolor': '#FFFFFF',
        'xtick.color': '#FFFFFF',
        'ytick.color': '#FFFFFF',
        'axes.edgecolor': '#2D2D44',
        'grid.color': '#2D2D44'
    })
    
    # 1. Suggested Job Role Distribution
    plt.figure(figsize=(12, 6))
    role_counts = df['Suggested Job Role'].value_counts()
    sns.barplot(x=role_counts.values, y=role_counts.index, hue=role_counts.index, palette='viridis', legend=False)
    plt.title('Distribution of Suggested Job Roles', fontsize=16, color='white', pad=15)
    plt.xlabel('Count', fontsize=12)
    plt.ylabel('Job Role', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(static_dir, 'job_role_distribution.png'), dpi=150)
    plt.close()
    
    # 2. Correlation Matrix of Numerical Features
    numerical_cols = ['Logical quotient rating', 'hackathons', 'coding skills rating', 'public speaking points']
    plt.figure(figsize=(8, 6))
    corr = df[numerical_cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, cbar=True, annot_kws={"size": 12})
    plt.title('Correlation Matrix of Student Scores', fontsize=16, color='white', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(static_dir, 'correlation_matrix.png'), dpi=150)
    plt.close()
    
    # 3. Coding Skill vs Logical Quotient
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='coding skills rating', y='Logical quotient rating', hue='Suggested Job Role', palette='tab20', alpha=0.7)
    plt.title('Coding Skills vs Logical Quotient by Suggested Role', fontsize=16, color='white', pad=15)
    plt.xlabel('Coding Skills Rating', fontsize=12)
    plt.ylabel('Logical Quotient Rating', fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
    plt.tight_layout()
    plt.savefig(os.path.join(static_dir, 'coding_vs_logical.png'), dpi=150)
    plt.close()
    
    print("EDA completed! Visualizations saved to:", static_dir)

if __name__ == "__main__":
    run_eda()
