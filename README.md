🩺 Diabetes Prediction using Machine Learning
📌 Project Overview

This project predicts whether a person has Diabetes based on medical parameters using Machine Learning / Deep Learning techniques.

The system is trained on a real-world medical dataset and classifies patients as Diabetic (1) or Non-Diabetic (0).
This project is suitable for academic submission, mini project, or major project extension.

🎯 Problem Statement

Diabetes is a chronic disease that requires early diagnosis to prevent severe health complications.
Manual diagnosis can be time-consuming and error-prone.

Objective:
To build an automated ML model that accurately predicts diabetes using patient health data.

📂 Dataset Details

The project uses the Pima Indians Diabetes Dataset.

Features Used:

Pregnancies

Glucose

Blood Pressure

Skin Thickness

Insulin

BMI

Diabetes Pedigree Function

Age

Target:

0 → Non-Diabetic

1 → Diabetic

🧠 Model Description

Data preprocessing and normalization

Model trained using Machine Learning / Deep Learning

Model architecture saved as model.json

Model weights stored separately (.h5 file – ignored in GitHub)

🛠️ Technologies Used

Python

NumPy

Pandas

Scikit-learn

TensorFlow / Keras

VS Code

📁 Project Structure
diabetes-prediction-ml/
│
├── diabetes.csv          # Dataset
├── train.py              # Model training script
├── test.py               # Model testing & prediction
├── model.json            # Saved model architecture
├── README.md             # Project documentation
├── .gitignore            # Ignored files

⚙️ How to Run the Project
1️⃣ Install Dependencies
pip install numpy pandas scikit-learn tensorflow keras

2️⃣ Train the Model
python train.py

3️⃣ Test the Model
python test.py

📊 Output

Predicts whether the patient has diabetes or not

Output example:

The Patient Has Diabetes – Please consult a Doctor


or

The Patient Does Not Have Diabetes

✅ Applications

Medical decision support systems

Early diabetes diagnosis

Healthcare analytics

AI-based health monitoring systems