# Steel Load Classification

Neural network (Keras/TensorFlow) that classifies the electricity load type of a steel plant (Light, Medium or Maximum) from sensor readings.

*Coursework project (M507 Methods of Prediction, MSc Data Science, AI & Digital Business, Gisma University of Applied Sciences).*

## Problem
The plant's electricity bill is 2–3 times higher during Maximum load. The plant has no system to tell the current load type automatically. This project tests whether a neural network can classify the current load type from concurrent sensor data, as a first step towards monitoring and early warnings.

## Data
- Source: [Steel Industry Energy Consumption (Kaggle)](https://www.kaggle.com/datasets/csafrit2/steel-industry-energy-consumption), originally from the [UCI Machine Learning Repository](https://doi.org/10.24432/C52G8C).
- 35,040 readings (every 15 minutes, one year), 11 columns, no missing values.
- Classes: Light_Load 18,072, Medium_Load 9,696, Maximum_Load 7,272 (imbalanced).
- The data file is not included in this repository.

## Method
1. Encode WeekStatus (0/1) and one-hot encode Day_of_week; drop the raw date column
2. Stratified 80/20 train-test split (28,032 / 7,008 rows)
3. Scale features with StandardScaler (fitted on training data only)
4. Compare 10 neural network architectures by validation accuracy
5. Choose the best one by validation accuracy, then evaluate it once on the test set

## Results
Best architecture: 2 hidden layers (64, 32), validation accuracy 87.41%.

| Metric (test set) | Value |
|---|---|
| Accuracy | 87.1% |
| Macro F1-score | 0.83 |

| Class | F1-score |
|---|---|
| Light_Load | 0.96 |
| Medium_Load | 0.77 |
| Maximum_Load | 0.76 |

## How to run
1. Download `Steel_industry_data.csv` from the Kaggle link above.
2. Change the file path in the first code cell to where you saved it.
3. Install the libraries: `pip install pandas numpy scikit-learn tensorflow jupyter`
4. Run all cells. Results can vary slightly between runs, as is normal for neural networks.

## Limitations
- The classes are imbalanced, and Maximum_Load (the most costly class) is predicted least well.
- The split is random, so neighbouring 15-minute readings can appear in both training and test sets, which may make results look better than on future data.
- No simple baseline model (such as Logistic Regression or Random Forest) was compared.
- Only a limited set of architectures and settings was tested.

## Planned improvements
- Add baseline models for comparison
- Use a time-based split (train on earlier months, test on later months)
- Predict the load type ahead in time for real early warnings
