import pandas as pd
from keras.models import model_from_json

# Load dataset
data = pd.read_csv("diabetes.csv")

X = data.iloc[:, 0:8].values
y = data.iloc[:, 8].values

# Load model architecture
with open("model.json", "r") as json_file:
    loaded_model_json = json_file.read()

model = model_from_json(loaded_model_json)

# Load weights
model.load_weights("model.weights.h5")


print("Loaded model from disk")

# Compile model
model.compile(loss='binary_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

# Predict
predictions = model.predict(X)

# Show some predictions
for i in range(10, 15):
    print(
        "X=%s, Predicted=%d, Actual=%d"
        % (X[i].tolist(), predictions[i] > 0.5, y[i])
    )
