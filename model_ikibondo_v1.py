import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# 1. DATA CLEANING
health_df = pd.read_csv(r'datasets\newborn_health_monitoring_with_risk.csv')
missing_before = health_df.isnull().sum().sum()
duplicates_before = health_df.duplicated().sum()

health_cleaned = health_df.drop_duplicates().copy()
for col in health_cleaned.select_dtypes('number').columns:
    health_cleaned[col] = health_cleaned[col].fillna(health_cleaned[col].median())
for col in health_cleaned.select_dtypes('object').columns:
    health_cleaned[col] = health_cleaned[col].fillna(health_cleaned[col].mode()[0])
missing_after = health_cleaned.isnull().sum().sum()
duplicates_after = health_cleaned.duplicated().sum()

plt.bar(['Before', 'After'], [missing_before, missing_after])
plt.title('Total Missing Values')
plt.show()

plt.bar(['Before', 'After'], [duplicates_before, duplicates_after])
plt.title('Total Duplicate Rows')
plt.show()

# 2. DATA INTEGRATION
vaccine_df = pd.read_csv(r'datasets\preprocessed_health_dataset.csv')
vaccine_windows = {
    'Birth': (0, 2), '6 weeks': (42, 48), '10 weeks': (70, 76),
    '14 weeks': (98, 104), '9 months': (270, 275), '15 months': (455, 461)
}
health_cleaned['scheduled_vaccine'] = None
health_cleaned['vaccine_dose'] = None
health_cleaned['vaccine_notes'] = None
for idx, row in vaccine_df.iterrows():
    if row['Age'] in vaccine_windows:
        low, high = vaccine_windows[row['Age']]
        mask = (health_cleaned['age_days'] >= low) & (health_cleaned['age_days'] <= high)
        health_cleaned.loc[mask, 'scheduled_vaccine'] = row['Vaccine']
        health_cleaned.loc[mask, 'vaccine_dose'] = row['Dose']
        health_cleaned.loc[mask, 'vaccine_notes'] = row['Notes']

plt.bar(['Before', 'After'], [0, health_cleaned['scheduled_vaccine'].notnull().sum()])
plt.title('Scheduled Vaccines Assigned')
plt.ylabel('Number of Records With Assigned Vaccine')
plt.show()

# 3. DATA REDUCTION
selected_cols = [
    'baby_id', 'gender', 'age_days', 'weight_kg', 'length_cm', 'head_circumference_cm',
    'immunizations_done', 'risk_level', 'scheduled_vaccine', 'vaccine_dose', 'vaccine_notes'
]
health_reduced = health_cleaned[selected_cols].copy()
plt.bar(['Before Reduction', 'After Reduction'], [health_cleaned.shape[1], health_reduced.shape[1]])
plt.title('Number of Columns Before vs After Reduction')
plt.ylabel('Columns')
plt.show()

# 4. DATA TRANSFORMATION
sns.histplot(health_reduced['weight_kg'].dropna(), kde=True, color='gray', label='Before')
plt.title('Weight Distribution Before Scaling')
plt.show()

scaler = MinMaxScaler()
health_reduced[['weight_kg', 'length_cm', 'head_circumference_cm']] = scaler.fit_transform(
    health_reduced[['weight_kg', 'length_cm', 'head_circumference_cm']])
health_reduced['gender_encoded'] = LabelEncoder().fit_transform(health_reduced['gender'])
sns.histplot(health_reduced['weight_kg'], kde=True, color='green', label='After')
plt.title('Weight Distribution After Scaling')
plt.show()

# 5. DATA DISCRETIZATION
bins = [0, 365, 1825, 2190]
labels = ['Infant', 'Toddler', 'Preschool']
health_reduced['age_group'] = pd.cut(health_reduced['age_days'], bins=bins, labels=labels)
plt.figure(figsize=(7,4))
sns.countplot(x=health_reduced['age_group'], palette='pastel')
plt.title('Age Group Distribution After Discretization')
plt.show()

# 6. DATA AUGMENTATION
augmented = health_reduced.sample(frac=0.1, random_state=42)
augmented[['weight_kg','length_cm','head_circumference_cm']] += np.random.normal(0, 0.05, size=(augmented.shape[0],3))
augmented['age_days'] += np.random.randint(-30,30, size=augmented.shape[0])
augmented['risk_level'] = 'Synthetic'
augmented_df = pd.concat([health_reduced, augmented], ignore_index=True)
plt.bar(['Before Augmentation', 'After Augmentation'], [health_reduced.shape[0], augmented_df.shape[0]])
plt.title('Dataset Size Before vs After Augmentation')
plt.ylabel('Records')
plt.show()

# Optionally save your final processed dataset:
