 # Online Retail Data Preprocessing for Cancellation Prediction

## Project Overview

This project focuses on the comprehensive preprocessing of an online retail transactional dataset. The primary goal is to clean, transform, and engineer features to prepare the data for a machine learning model that will predict order cancellations. The preprocessing pipeline is divided into six distinct tasks, each handled by a different team member.

---

## ⚙️ Preprocessing Workflow & Member Contributions

### Member 1: Foundational Data Cleaning & Type Conversion
* **Task**: Clean the dataset by handling invalid data entries and ensuring all columns have the correct data types for analysis.
* **Justification**: The raw dataset contains errors like negative `Quantity` and zero `UnitPrice`, which can corrupt calculations. Key columns like `InvoiceDate` and `CustomerID` also need to be converted to the correct format (datetime and string) for feature engineering.
* **Implementation**:
    * Removed any rows where `Quantity` or `UnitPrice` was less than or equal to zero.
    * Converted the `InvoiceDate` column to a datetime object.
    * Converted `CustomerID` to a string type to be treated as a unique identifier.

---

### Member 2: Feature Engineering I - Transaction Value
* **Task**: Create a new, powerful feature called `TotalAmount`.
* **Justification**: The `Quantity` and `UnitPrice` features individually don't represent the full value of a transaction. `TotalAmount` (`Quantity` × `UnitPrice`) captures the monetary value, which is likely a strong predictor of cancellation behavior.
* **Implementation**:
    * Multiplied the `Quantity` column by the `UnitPrice` column to create the `TotalAmount` feature.

---

### Member 3: Feature Engineering II - Temporal Features
* **Task**: Extract time-based features from the `InvoiceDate` column.
* **Justification**: Transaction patterns can vary significantly depending on the time of day, day of the week, or month. Extracting these features allows the model to learn if cancellations are more likely to occur at specific times (e.g., on weekends).
* **Implementation**:
    * Created new columns for `InvoiceMonth`, `InvoiceDayOfWeek`, and `InvoiceHour` from the `InvoiceDate` object.

---

### Member 4: Handling Categorical Data - Country
* **Task**: Preprocess the `Country` feature using an appropriate encoding technique.
* **Justification**: Machine learning models cannot process text-based categorical data directly. Since there are many unique countries, a simple one-hot encoding would create too many columns. A better approach is to group less frequent countries into an 'Other' category before encoding.
* **Implementation**:
    * Grouped the least frequent countries into a single 'Other' category.
    * Applied one-hot encoding to the modified `Country` column.

---

### Member 5: Outlier Detection and Removal
* **Task**: Identify and handle outliers in the numerical columns (`Quantity`, `UnitPrice`, `TotalAmount`).
* **Justification**: Outliers are extreme values that can skew the training of a machine learning model, leading to poorer performance. Removing them helps improve model robustness.
* **Implementation**:
    * Used the Interquartile Range (IQR) method to define upper and lower bounds for the `TotalAmount` column.
    * Removed rows where `TotalAmount` fell outside these bounds.

---

### Member 6: Feature Scaling
* **Task**: Apply normalization/scaling to all numerical features.
* **Justification**: Algorithms like Logistic Regression are sensitive to the scale of features. Features with large ranges (like `TotalAmount`) can dominate those with smaller ranges (like `InvoiceHour`). Scaling brings all features to a similar magnitude.
* **Implementation**:
    * Applied `StandardScaler` or `MinMaxScaler` to all numerical columns to standardize their ranges.

---

## 🚀 How to Run

To see the full preprocessing pipeline, open and run the provided Python script or Jupyter Notebook. Ensure you have the required libraries (pandas, scikit-learn, seaborn) installed.