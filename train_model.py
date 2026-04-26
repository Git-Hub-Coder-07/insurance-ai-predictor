import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import pickle

# 1. Load Data
print("Loading data...")
df = pd.read_csv('insurance.csv')

# 2. Currency Conversion (USD to INR)
# Assuming 1 USD = ~83 INR
df['charges_inr'] = df['charges'] * 83

# 3. Preprocessing (Text to Numbers)
le_sex = LabelEncoder()
le_smoker = LabelEncoder()
le_region = LabelEncoder()

df['sex'] = le_sex.fit_transform(df['sex'])
df['smoker'] = le_smoker.fit_transform(df['smoker'])
df['region'] = le_region.fit_transform(df['region'])

# 4. Features (X) and Target (y)
X = df[['age', 'sex', 'bmi', 'children', 'smoker', 'region']]
y = df['charges_inr'] # Using the INR column as the target

# 5. Train Linear Regression Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Save Model and Encoders for the Frontend
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('encoders.pkl', 'wb') as f:
    pickle.dump({
        'le_sex': le_sex,
        'le_smoker': le_smoker,
        'le_region': le_region,
        'sex_list': list(le_sex.classes_),
        'smoker_list': list(le_smoker.classes_),
        'region_list': list(le_region.classes_)
    }, f)

print("✅ Model trained successfully! 'model.pkl' and 'encoders.pkl' have been saved.")