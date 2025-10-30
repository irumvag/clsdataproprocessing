import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# Load health monitoring dataset with cleaned header
health_cols = [
    'babyid', 'name', 'gender', 'gestationalageweeks', 'birthweightkg', 'birthlengthcm', 'birthheadcircumferencecm',
    'date', 'agedays', 'weightkg', 'lengthcm', 'headcircumferencecm', 'temperature', 'heartratebpm', 'respiratoryratebpm',
    'oxygensaturation', 'feedingtype', 'feedingfrequencyperday', 'urineoutputcount', 'stoolcount', 'jaundicelevelmgdl',
    'apgarscore', 'immunizationsdone', 'reflexesnormal', 'risklevel'
]
health_df = pd.read_csv(r".\datasets\newborn_health_monitoring_with_risk.csv", names=health_cols, header=0)

# 1. DATA CLEANING
missing_before = health_df.isnull().sum().sum()
duplicates_before = health_df.duplicated().sum()
health_cleaned = health_df.drop_duplicates()
for col in health_cleaned.select_dtypes(include='number').columns:
    health_cleaned[col].fillna(health_cleaned[col].median(), inplace=True)
for col in health_cleaned.select_dtypes(include='object').columns:
    health_cleaned[col].fillna(health_cleaned[col].mode()[0], inplace=True)

# Visualize missing & duplicates before/after
plt.figure(figsize=(8,4))
plt.bar(['Before', 'After'], [missing_before, health_cleaned.isnull().sum().sum()])
plt.title('Missing Values Before vs After Cleaning')
plt.ylabel('Total Missing Values')
plt.show()

plt.figure(figsize=(8,4))
plt.bar(['Before', 'After'], [duplicates_before, health_cleaned.duplicated().sum()])
plt.title('Duplicate Rows Before vs After Cleaning')
plt.ylabel('Total Duplicates')
plt.show()

# 2. DATA INTEGRATION
vaccine_df = pd.read_csv(r'datasets\rwanda_vaccination_schedule_days.csv')
integrated_df = health_cleaned.copy()
integrated_df['scheduled_vaccine'] = None
for idx, row in vaccine_df.iterrows():
    mask = (integrated_df['agedays'] >= row['AgeStart_days']) & (integrated_df['agedays'] <= row['AgeEnd_days'])
    # Merge vaccine name, dose, and target group for context
    info = f"{row['Vaccine']} (Dose {row['Doses']}, Group: {row['TargetGroup']})"
    integrated_df.loc[mask, 'scheduled_vaccine'] = info
#integrated_df.to_csv('integrated_dataset.csv', index=False)


# Visualize integration
plt.figure(figsize=(8,4))
plt.bar(['Before', 'After'], [0, integrated_df['scheduled_vaccine'].notnull().sum()])
plt.title('Records with Vaccine Scheduled Before vs After Integration')
plt.ylabel('Records Mapped')
plt.show()

# 3. DATA REDUCTION
reduce_cols = [
    'babyid', 'gender', 'agedays', 'weightkg', 'lengthcm', 'headcircumferencecm',
    'immunizationsdone', 'risklevel', 'scheduled_vaccine'
]
health_reduced = integrated_df[reduce_cols].copy()

plt.figure(figsize=(8,4))
plt.bar(['Before', 'After'], [integrated_df.shape[1], health_reduced.shape[1]])
plt.title('Number of Columns Before vs After Reduction')
plt.ylabel('Columns')
plt.show()

# 4. DATA TRANSFORMATION
scaler = MinMaxScaler()
health_reduced[['weightkg','lengthcm','headcircumferencecm']] =scaler.fit_transform(health_reduced[['weightkg','lengthcm','headcircumferencecm']])
health_reduced['gender_encoded'] = LabelEncoder().fit_transform(health_reduced['gender'])

plt.figure(figsize=(8,4))
sns.histplot(health_df['weightkg'].dropna(), kde=True, color='gray', label='Before')
sns.histplot(health_reduced['weightkg'], kde=True, color='blue', label='After')
plt.legend()
plt.title('Weight Distribution Before vs After Scaling')
plt.show()

# 5. DATA DISCRETIZATION
bins = [0, 365, 1825, 2190]
labels = ['Infant', 'Toddler', 'Preschool']
health_reduced['age_group'] = pd.cut(health_reduced['agedays'], bins=bins, labels=labels)

plt.figure(figsize=(8,4))
sns.countplot(x=health_df['agedays'].dropna().apply(lambda x: labels[0] if x<=365 else labels[1] if x<=1825 else labels[2]), palette='pastel')
plt.title('Age Group Distribution Before Discretization')
plt.ylabel('Records')
plt.show()

plt.figure(figsize=(8,4))
sns.countplot(x=health_reduced['age_group'], palette='muted')
plt.title('Age Group Distribution After Discretization')
plt.ylabel('Records')
plt.show()

# 6. DATA AUGMENTATION
augmented = health_reduced.sample(frac=0.1, random_state=42)
augmented[['weightkg','lengthcm','headcircumferencecm']] += np.random.normal(0, 0.05, size=(augmented.shape[0],3))
augmented['agedays'] += np.random.randint(-30,30, size=augmented.shape[0])
augmented['risklevel'] = 'Synthetic'
augmented_df = pd.concat([health_reduced, augmented], ignore_index=True)

plt.figure(figsize=(8,4))
plt.bar(['Before', 'After'], [health_reduced.shape[0], augmented_df.shape[0]])
plt.title('Dataset Size Before vs After Augmentation')
plt.ylabel('Records')
plt.show()
