# Human Activity Recognition for Healthy Lifestyle Monitoring

## Table of Contents
- Overview
- Dataset Description
- Project Structure
- Installation
- Usage
- Methodology
- Results
- Contributors
- License

## Overview

This project implements a comprehensive human activity recognition system using smartphone sensor data to monitor healthy lifestyle activities. The system employs both supervised and unsupervised machine learning approaches to classify different human activities based on accelerometer, gyroscope, and gravity sensor measurements.

**Course**: 5ARE0 - Data Analysis  
**Academic Year**: 2025-2026  
**Assignment**: Assignment 1

## Dataset Description

### Data Collection
The dataset contains smartphone sensor recordings from multiple participants performing various physical activities. Data was collected using built-in smartphone sensors in the SensorLogger App at approximately 100Hz sampling rate.

### Sensor Types
- **Accelerometer**: Measures linear acceleration in 3D space (x, y, z axes)
- **Gyroscope**: Measures angular velocity around 3D axes  
- **Gravity**: Measures gravitational force components

### Activities Recorded
1. **Movement 1**: Sitting down
2. **Movement 2**: Standing up  
3. **Movement 3**: Climbing stairs
4. **Movement 4**: Walking
5. **Movement 5**: Running

### Data Structure
```
Group 19/
├── data
│   ├── movement_1/
│   │   ├── movement_1_participant_1_trial_1/
│   │   │   ├── Accelerometer.csv
│   │   │   ├── Gyroscope.csv
│   │   │   └── Gravity.csv
│   │   └── ... (more trials)
│   ├── movement_2/
│   ├── movement_3/
│   ├── movement_4/
│   └── movement_5/
└── group19_activity_recognition.ipynb
|__ README.md
```

### File Format
Each sensor file contains:
- `time`: Timestamp
- `seconds_elapsed`: Time elapsed since recording start
- `x, y, z`: Sensor readings for respective axes

### Dataset Statistics
- **Participants**: 3 participants
- **Total Files**: ~393 sensor files
- **Activities**: 5 different movement types
- **Trials per Activity**: Variable (15-183 trials per movement)

## Project Structure

```
├── Group 19/
│   ├── group19_activity_recognition.ipynb    # Main analysis notebook
│   ├── data/                                 # Raw sensor data
│   └── README.md                            # This file
```

## Installation

### Prerequisites
- Python 3.12.9 or higher
- Jupyter Notebook

### Required Packages
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy tabulate
```

### Optional Packages (for enhanced clustering)
```bash
pip install scikit-fuzzy  # For Fuzzy C-Means clustering
```

## Usage

### Running the Complete Analysis
1. Clone the repository:
```bash
git clone [repository-url]
cd [repository-name]
```

2. Open and run the Jupyter notebook:
```bash
jupyter notebook "Group 19/group19_activity_recognition.ipynb"
```

3. Execute cells sequentially to reproduce the analysis

### Key Functions

#### Data Loading and Preprocessing
```python
# Load and preprocess data
preprocessed, qc_report, summary_df = preprocess_and_qc(data_root)

# Merge sensor data by trial
merged_trials = merge_trials(preprocessed, sensors=("Accelerometer", "Gyroscope", "Gravity"))
```

#### Feature Extraction
```python
# Extract sliding windows
X_windows, y_windows, metadata, t_windows = extract_windows(
    merged_trials, window_size_sec=1.0, overlap_pct=0.5, sampling_rate=100.0
)

# Extract features from windows
features_df = extract_features_from_windows(X_windows, metadata)
```

#### Model Training
```python
# Run supervised learning models
results = section_8_to_10(X_train, X_train_z, X_test, X_test_z, y_train, y_test, selected_features)
```

## Methodology

### 1. Data Preprocessing
- **Quality Control**: File validation, missing data detection, sampling rate analysis
- **Cleaning**: Outlier removal, interpolation of small gaps
- **Smoothing**: Centered rolling window (20 samples)
- **Time Alignment**: Merge multiple sensors using nearest-neighbor matching

### 2. Feature Engineering
- **Windowing**: 1-second sliding windows with 50% overlap
- **Time Domain Features**: Mean, std, min, max, range, median, RMS, IQR, skewness, kurtosis
- **Frequency Domain Features**: Dominant frequency, spectral energy, entropy
- **Cross-sensor Features**: Correlation between axes, vector magnitude statistics

### 3. Feature Selection
- **Correlation Pruning**: Remove highly correlated features (>95%)
- **ANOVA F-test**: Rank features by discriminative power
- **Wrapper Method**: Cross-validated logistic regression for optimal feature count

### 4. Supervised Learning
- **Models**: Logistic Regression, K-Nearest Neighbors, Gaussian Naive Bayes, Decision Tree
- **Optimization**: Grid search with 5-fold cross-validation
- **Evaluation**: Accuracy, F1-score, Cohen's Kappa, confusion matrices

### 5. Unsupervised Learning
- **Clustering**: K-Means, Gaussian Mixture Models, Fuzzy C-Means
- **Dimensionality Reduction**: PCA for visualization
- **Evaluation**: Silhouette score, Calinski-Harabasz index, Davies-Bouldin score

## Results

### Supervised Learning Performance
- **Best Model**: Logistic Regression (tuned)
- **Test Accuracy**: ~95-98% (varies by run)
- **F1-Score (Macro)**: ~94-97%

### Unsupervised Learning
- **Optimal Clusters**: 5 clusters (matching true activities)
- **Best Method**: Gaussian Mixture Models
- **Silhouette Score**: ~0.6-0.8

### Key Findings
- **Most Discriminative Features**: Accelerometer and gyroscope magnitude statistics
- **Activity Separability**: Walking and running are most distinct; sitting/standing transitions require careful feature engineering
- **Sensor Importance**: All three sensors contribute significantly to classification accuracy

## Contributors

- **Finuras, Catarina**
- **Domensino, Roel**
- **Christos, Oikonomou**

**Group**: 19  
**Course**: 5ARE0 - Data Analysis and Learning Methods 
**Institution**: Technical University of Eindhoven

## License

This project is developed as part of academic coursework. Please respect academic integrity policies when using this code.

## Acknowledgments

- SensorLogger App
- Scikit-learn machine learning library
- Course instructors and teaching assistants

---

*For questions or issues, please contact the contributors or refer to the course materials.*
