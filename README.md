# Human Activity Recognition Using KNN

## Live Demo
Try the deployed application here:
[Human Activity Recognition – Live Demo](https://human-activity-knn-ml.streamlit.app/)

## Project Overview
This project uses a K-Nearest Neighbors (KNN) machine learning algorithm to classify six different human activities based on smartphone sensor-derived features.

The model identifies the following activities:
- LAYING
- SITTING
- STANDING
- WALKING
- WALKING_DOWNSTAIRS
- WALKING_UPSTAIRS

## Technologies Used
- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Project Workflow
1. Loaded and explored the training and testing datasets.
2. Checked for missing values and duplicate records.
3. Separated input features and target labels.
4. Applied StandardScaler for feature scaling.
5. Trained a K-Nearest Neighbors (KNN) classifier.
6. Used 5-fold cross-validation to select the K value.
7. Evaluated the final model using accuracy, confusion matrix and classification report.
8. Saved the trained model and scaler using Joblib.

## Model Details
- Algorithm: K-Nearest Neighbors (KNN)
- Selected K Value: 11
- Cross-Validation: 5-Fold
- Input Features: 561
- Activity Classes: 6

## Final Results
- Cross-Validation Accuracy: 87.87%
- Test Accuracy: 88.67%

## Project Files
- `human_activity_recognition.ipynb` – Jupyter Notebook containing the complete project workflow.
- `knn_activity_model.pkl` – Saved trained KNN model.
- `activity_scaler.pkl` – Saved StandardScaler.

## Conclusion
The KNN model successfully classified six human activities using sensor-derived features and achieved 88.67% accuracy on the test dataset. This project helped develop practical understanding of data preprocessing, feature scaling, model training, cross-validation and model evaluation.
