import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_curve, auc
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import layers, Model, Input

# Set up directories and parameters
base_dir = r"C:\Users\jperi\OneDrive\Documents\PROJECTS\AUTISM SPECTRUM DISORDER CLASSIFICATION USING MULTI SCALE RESNET\AUTISM SPECTRUM DISORDER CLASSIFICATION USING MULTI SCALE RESNET( Python Program)/"
train_dir = os.path.join(base_dir, "train - Copy")
test_dir = os.path.join(base_dir, "test copy")
WIDTH, HEIGHT, CHANNEL = 224, 224, 3
NUM_CLASSES = len(os.listdir(train_dir))  # Number of classes is based on training directory structure
EPOCHS = 100
VERBOSE = 1

# Define image processing function
def process_block(img, width, height):
    img = cv2.resize(img, (width, height))
    img = img / 255.0
    return img

# Prepare training data
X_train = []
y_train = []

for dirname in os.listdir(train_dir):
    print(f"Processing training images in {dirname}")
    for file_name in os.listdir(os.path.join(train_dir, dirname)):
        img_path = os.path.join(train_dir, dirname, file_name)
        img = cv2.imread(img_path)
        img = process_block(img, WIDTH, HEIGHT)
        X_train.append(img)
        y_train.append(dirname)

# Prepare testing data
X_test = []
y_test = []

for dirname in os.listdir(test_dir):
    print(f"Processing testing images in {dirname}")
    for file_name in os.listdir(os.path.join(test_dir, dirname)):
        img_path = os.path.join(test_dir, dirname, file_name)
        img = cv2.imread(img_path)
        img = process_block(img, WIDTH, HEIGHT)
        X_test.append(img)
        y_test.append(dirname)

# Encode labels
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(y_train)
y_test = label_encoder.transform(y_test)
np.save('label_encoder_classes.npy', label_encoder.classes_)  # Save label encoder classes

# Convert lists to numpy arrays
X_train = np.array(X_train)
X_test = np.array(X_test)

print(f"Shape of images in X_train: {X_train.shape}")
print(f"Shape of images in X_test: {X_test.shape}")

# Define a basic Vision Transformer model
def build_vit_model(input_shape, num_classes, projection_dim=64, num_heads=4, transformer_layers=8):
    inputs = Input(shape=input_shape)
    # Patch creation
    patches = layers.Conv2D(projection_dim, kernel_size=(16, 16), strides=(16, 16), padding='valid')(inputs)
    patches = layers.Reshape((-1, projection_dim))(patches)
    
    # Positional encoding
    positions = np.arange(patches.shape[1])
    position_embedding = layers.Embedding(input_dim=positions.size, output_dim=projection_dim)(positions)
    patches += position_embedding
    
    # Transformer layers
    for _ in range(transformer_layers):
        attention_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=projection_dim)(patches, patches)
        attention_output = layers.Add()([patches, attention_output])
        patches = layers.LayerNormalization(epsilon=1e-6)(attention_output)
        
        feed_forward = layers.Dense(units=projection_dim * 2, activation="relu")(patches)
        feed_forward = layers.Dense(units=projection_dim)(feed_forward)
        patches = layers.Add()([patches, feed_forward])
        patches = layers.LayerNormalization(epsilon=1e-6)(patches)
    
    # Classification head
    cls_token = patches[:, 0, :]  # Use the first token for classification
    outputs = layers.Dense(num_classes, activation='softmax')(cls_token)
    return Model(inputs, outputs)

# Build the ViT model
vit_model = build_vit_model(input_shape=(HEIGHT, WIDTH, CHANNEL), num_classes=NUM_CLASSES)
vit_model.summary()

# Extract features from the ViT model
def extract_vit_features(images, model):
    """Extract features using Vision Transformer."""
    return model.predict(images, batch_size=32)

# Extract features
print("Extracting features using Vision Transformer...")
X_train_features = extract_vit_features(X_train, vit_model)
X_test_features = extract_vit_features(X_test, vit_model)

print(f"Shape of extracted features in X_train_features: {X_train_features.shape}")
print(f"Shape of extracted features in X_test_features: {X_test_features.shape}")

# Train XGBoost classifier
xgb_classifier = XGBClassifier()
xgb_classifier.fit(X_train_features, y_train)

# Predict on test set
y_pred = xgb_classifier.predict(X_test_features)

# Evaluate the classifier
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=label_encoder.classes_)

print(f"Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")

# Save the XGBoost model
xgb_classifier.save_model("xgb_classifier_model.json")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig("confusion_matrix.png")
plt.show()

# Feature Importance
importance = xgb_classifier.feature_importances_
plt.figure(figsize=(12, 6))
plt.bar(range(len(importance)), importance)
plt.xlabel('Feature Index')
plt.ylabel('Importance')
plt.title('Feature Importance')
plt.savefig("feature_importance.png")
plt.show()

# ROC Curve and AUC
y_test_onehot = to_categorical(y_test, num_classes=NUM_CLASSES)
y_pred_proba = xgb_classifier.predict_proba(X_test_features)
plt.figure(figsize=(12, 8))
for i in range(NUM_CLASSES):
    fpr, tpr, _ = roc_curve(y_test_onehot[:, i], y_pred_proba[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f'Class {label_encoder.classes_[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.savefig("roc_curve.png")
plt.show()
