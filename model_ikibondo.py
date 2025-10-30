import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import numpy as np

"""
Dataset Overview
Source: Synthetic public dataset resembling baby health and immunization records 
(attributes: demographics, growth, feeding, immunizations, health status).​
Attributes:
- Demographics: babyid, name, gender, gestational_age_weeks
- Growth: birth_weight_kg, birth_length_cm, birth_headcircumference_cm, age_days, weight_kg, length_cm, head_circumference_cm
- Vitals: temperature, heart_rate_bpm, respiratory_rate_bpm, oxygen_saturation
- Nutrition: feeding_type, feeding_frequency_per_day, urine_output_count, stool_count
- Vaccination: immunizations_done, risk_level (Healthy, At Risk), jaundice_level, apgar_score, reflexes_normal
"""

df = pd.read_csv("datasets\\newborn_health_monitoring_with_risk.csv")

#1. Data Cleaning
df = df.drop_duplicates()
df = df.fillna(df.mean(numeric_only=True))
# For categorical: df['gender'].fillna('Unknown')

#2. Data integration
# Assuming another DataFrame (e.g., vaccines): df2
df2 = pd.read_csv("datasets\\Rwanda_vaccine_Schedule.csv")
df = df.merge(df2, on='babyid', how='left')

#3. Data reduction
# Drop irrelevant columns
columns_to_keep = ['babyid', 'gender', 'age_days', 'weight_kg', 'length_cm', 'head_circumference_cm', 'immunizations_done', 'risk_level']
df = df[columns_to_keep]

#4. Data transformation
scaler = MinMaxScaler()
df[['weight_kg','length_cm','head_circumference_cm']] = scaler.fit_transform(df[['weight_kg','length_cm','head_circumference_cm']])
df['feeding_type'] = LabelEncoder().fit_transform(df['feeding_type'])

#5. Data discretization
# Discretizing age_days
df['age_group'] = pd.cut(df['age_days'], bins=[0, 365, 1825, 2190], labels=['Infant', 'Toddler', 'Preschool'])

#6. Data augumentation
augmented = df.sample(frac=0.1)  # 10% sample
augmented[['weight_kg','length_cm']] += np.random.normal(0, 0.2, size=(augmented.shape[0],2))
df_augmented = pd.concat([df, augmented])
