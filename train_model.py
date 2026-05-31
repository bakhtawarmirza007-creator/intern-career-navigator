import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import pickle

# 1. Define Synthetic Data
# Features (Skills): [Python, Prompt_Engineering, AI_Management, Agile, Web_Dev, Cloud]
X_train = np.array([
    [1, 1, 1, 1, 0, 0],  # AI Product Manager / Consultant
    [1, 1, 0, 0, 1, 0],  # GenAI Engineer
    [1, 0, 0, 0, 1, 1],  # Backend / Cloud Engineer
    [0, 0, 1, 1, 0, 0],  # Agile Scrum Master / Tech PM
    [1, 1, 1, 0, 0, 1],  # AI Solutions Architect
    [0, 1, 0, 1, 1, 0],  # Technical Prompt Designer
])

# Labels (Job Roles represented as integers):
# 0: GenAI Developer, 1: AI Product Manager, 2: Cloud/Backend Engineer, 3: Technical Project Manager
y_train = np.array([1, 0, 2, 3, 1, 0]) 

# Map integers to actual names for output
job_mapping = {
    0: "GenAI Developer",
    1: "AI Product Manager",
    2: "Cloud/Backend Engineer",
    3: "Technical Project Manager"
}

# 2. Build the Neural Network Model
model = Sequential([
    Dense(16, activation='relu', input_shape=(6,)),
    Dropout(0.2),
    Dense(8, activation='relu'),
    Dense(4, activation='softmax') # 4 possible career outcomes
])

# 3. Compile the Model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 4. Train the Model
print("Training the TensorFlow Career Matching Model...")
model.fit(X_train, y_train, epochs=100, batch_size=2, verbose=0)
print("Model training complete!")

# 5. Save the trained model and metadata
model.save('career_model.h5')

with open('job_mapping.pkl', 'wb') as f:
    pickle.dump(job_mapping, f)

print("Saved 'career_model.h5' and 'job_mapping.pkl' successfully.")