import pandas as pd
from keras.models import Sequential
from keras.layers import Dense

# Load dataset (handles column names)
data = pd.read_csv("diabetes.csv")

# Convert to numpy arrays
X = data.iloc[:, 0:8].values   # Inputs
y = data.iloc[:, 8].values     # Output

print(X)
print(y)

# Create model
model = Sequential()
model.add(Dense(12, input_dim=8, activation='relu'))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

# Compile model
model.compile(loss='binary_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

# Train model
model.fit(X, y, epochs=70, batch_size=10)

# Evaluate model
accuracy = model.evaluate(X, y)
print("Accuracy: %.2f%%" % (accuracy[1] * 100))


# -------- Model Save --------
model_json = model.to_json()
with open("model.json", "w") as json_file:
    json_file.write(model_json)

model.save_weights("model.weights.h5")
print("Saved model to disk")



