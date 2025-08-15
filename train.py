# there are several types of algorithm to manipulate the dataset given 
# and the algorith used in this model is refered to as Random forest 


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


import joblib
import matplotlib.pyplot as plt
import os
from sklearn.svm import SVC


print(os.getcwd())
data = pd.read_csv('Crop_recommendation.csv');
print(data.head(100))


# Step 4: Separate features (X) and target variable (y)
X = data[['K.1','P', 'K','temperature','humidity', 'ph', 'rainfall']]  # Features
y = data['crops']  # Target variable (crop type)

print("Columns in the dataset:", data.columns)

if 'crops' in data.columns:
    y = data['crops']
else:
    raise KeyError("The dataset does not contain the 'crop_type' column. Please check the column names.")


X = data[['K.1','P','K','temperature','humidity','ph', 'rainfall']]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

print(X_test)
print(y_test)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

new_data = [[63,	411,	312,	0.04371912,	84.96907142,	5.999969054,	186.7536767]]
new_data_scaled = scaler.transform(new_data)
predicted_crop = rf_model.predict(new_data_scaled)
predicted_crop_label = label_encoder.inverse_transform(predicted_crop)

print(f"Predicted Crop Type: {predicted_crop_label[0]}")