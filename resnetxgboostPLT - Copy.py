import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_curve, auc
from xgboost import XGBClassifier
from tensorflow.keras.models import Model
import joblib

from tensorflow.keras.layers import (
    Input,
    Conv2D,
    BatchNormalization,
    Activation,
    Add,
    MaxPooling2D,
    GlobalAveragePooling2D
)
from tensorflow.keras.utils import to_categorical

# Directories and parameters
base_dir = r"C:\Users\jperi\OneDrive\Documents\PROJECTS\AUTISM SPECTRUM DISORDER CLASSIFICATION USING MULTI SCALE RESNET\AUTISM SPECTRUM DISORDER CLASSIFICATION USING MULTI SCALE RESNET( Python Program)/"
train_dir = os.path.join(base_dir, "train - Copy")
test_dir = os.path.join(base_dir, "test copy")
WIDTH, HEIGHT, CHANNEL = 224, 224, 3
NUM_CLASSES = len(os.listdir(train_dir))  # Automatically determine number of classes

# Helper function to process images
def process_image(img, width, height):
    img = cv2.resize(img, (width, height))
    img = img / 255.0
    return img

# ResNet block
def resnet_block(x, filters, kernel_size, stride=1, identity_downsample=None):
    shortcut = x
    x = Conv2D(filters, kernel_size, strides=stride, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    x = Conv2D(filters, kernel_size, strides=1, padding='same')(x)
    x = BatchNormalization()(x)

    # Add shortcut
    if identity_downsample is not None:
        shortcut = identity_downsample(shortcut)
    x = Add()([x, shortcut])
    x = Activation('relu')(x)
    return x

# Define ResNet model from scratch
def build_resnet(input_shape):
    inputs = Input(shape=input_shape)

    # Initial convolutional layer
    x = Conv2D(64, (7, 7), strides=(2, 2), padding='same')(inputs)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)

    # ResNet blocks
    x = resnet_block(x, filters=64, kernel_size=(3, 3))
    x = resnet_block(x, filters=128, kernel_size=(3, 3), stride=2, identity_downsample=lambda shortcut: Conv2D(128, (1, 1), strides=(2, 2))(shortcut))
    x = resnet_block(x, filters=256, kernel_size=(3, 3), stride=2, identity_downsample=lambda shortcut: Conv2D(256, (1, 1), strides=(2, 2))(shortcut))
    x = resnet_block(x, filters=512, kernel_size=(3, 3), stride=2, identity_downsample=lambda shortcut: Conv2D(512, (1, 1), strides=(2, 2))(shortcut))

    # Global average pooling
    x = GlobalAveragePooling2D()(x)

    # Create model
    model = Model(inputs, x)
    return model

# Data preparation
X_train, y_train = [], []
for dirname in os.listdir(train_dir):
    for filename in os.listdir(os.path.join(train_dir, dirname)):
        img_path = os.path.join(train_dir, dirname, filename)
        img = cv2.imread(img_path)
        img = process_image(img, WIDTH, HEIGHT)
        X_train.append(img)
        y_train.append(dirname)

X_test, y_test = [], []
for dirname in os.listdir(test_dir):
    for filename in os.listdir(os.path.join(test_dir, dirname)):
        img_path = os.path.join(test_dir, dirname, filename)
        img = cv2.imread(img_path)
        img = process_image(img, WIDTH, HEIGHT)
        X_test.append(img)
        y_test.append(dirname)

# Label encoding
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(y_train)
y_test = label_encoder.transform(y_test)

X_train, X_test = np.array(X_train), np.array(X_test)

# Build ResNet model for feature extraction
resnet_model = build_resnet((WIDTH, HEIGHT, CHANNEL))
resnet_model.summary()

# Extract features using ResNet
train_features = resnet_model.predict(X_train, verbose=1)
test_features = resnet_model.predict(X_test, verbose=1)

# Save extracted features and labels
np.save("train_features.npy", train_features)
np.save("test_features.npy", test_features)
np.save("y_train.npy", y_train)
np.save("y_test.npy", y_test)

# Train an XGBoost classifier
clf = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
clf.fit(train_features, y_train)

# Save the XGBoost classifier
joblib.dump(clf, "xgboost_classifier.joblib")

# Save ResNet model weights if needed for future use
resnet_model.save("resnet_model.h5")

# Evaluate the classifier
y_pred = clf.predict(test_features)
y_pred_proba = clf.predict_proba(test_features)

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# ROC and AUC for each class
plt.figure(figsize=(12, 8))
for i, class_name in enumerate(label_encoder.classes_):
    fpr, tpr, _ = roc_curve(y_test == i, y_pred_proba[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{class_name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.grid()
plt.show()

# Save the label encoder
joblib.dump(label_encoder, "label_encoder.joblib")
