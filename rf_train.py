import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# 1. Load Data
df = pd.read_csv('diabetes.csv') 

# 2. Handling 0 as NaN
cols_to_fix = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[cols_to_fix] = df[cols_to_fix].replace(0, np.nan)

# 3. Feature Engineering
def bmi_cat(bmi):
    if bmi < 18.5: return 0
    elif bmi < 25: return 1
    elif bmi < 30: return 2
    else: return 3

df['BMI_cat'] = df['BMI'].apply(bmi_cat)
df['Insulin_log'] = np.log1p(df['Insulin'])

# 4. Features (X) and Target (y)
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# 5. Preprocessing Block (Using ColumnTransformer)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), X.columns) 
    ]
)

# 6. Final Pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=300, class_weight='balanced'))
])

# 7. Training & Saving
model_pipeline.fit(X, y)

with open('diabetes_model.pkl', 'wb') as file:
    pickle.dump(model_pipeline, file)

print("Success! Model saved with Preprocessing Block.")