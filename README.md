# Project Name: Supply Chain Value-at-Risk (VAR) Analytics

### 🛑 Problem Statement
The company is facing a systemic logistics crisis where **57.29%** of all customer orders arrive late, resulting in an astronomical **\$1.78M** in historical capital leakage from Service Level Agreement (SLA) penalties. Traditional tracking metrics are entirely value-blind, meaning critical, multi-thousand-dollar shipments are given the exact same operational priority as low-value commodity items, causing extreme margin erosion in core product corridors.

---

### 📋 Project Overview
This data science project transforms a standard delivery log into an intelligent, financial risk-prioritized operations queue. By feeding operational features (such as regions, time-stamps, and categories) into an optimized machine learning model, the framework extracts a live, continuous probability of delay for every active, in-transit shipment. It then integrates these probability scores with actual order values to calculate a continuous **Value-at-Risk (VAR)** matrix. The final output automatically sorts active shipments by financial exposure rather than simple delay percentages, handing logistics managers a clear, actionable dashboard to target and rescue the highest-dollar threats in real time.

---

### 🛠️ Tech Stack & Technologies
* **Core Language & Processing:** Python, Pandas, NumPy
* **Data Visualization & Analytics:** Matplotlib, Seaborn
* **Class Imbalance Management:** SMOTE (Synthetic Minority Over-sampling Technique)
* **Machine Learning Classifiers:** Logistic Regression, Random Forest Classifier, XGBoost Classifier
* **Primary Optimization Metric:** Precision-Recall AUC (PR-AUC)
* **Financial Layer Modeling:** Continuous Value-at-Risk (VAR) Equations

---

### 🏃 Framework Steps

* **Step 1: Operational Data Cleaning:** Filters out canceled or fraudulent transactions to isolate true shipping timelines, engineers a binary target variable `is_late` ($\text{Actual Days} > \text{Scheduled Days}$), and extracts time-based features (`order_month`, `order_hour`, `order_day_of_week`) to account for shift-based transit rushes.
* **Step 2: Diagnostic Financial EDA:** Applies a baseline 10% penalty rate to historical late shipments to expose the exact **\$1,788,466.92** in lost capital, while using a red heatmap to map the exact corridors (like *Fishing gear* moving through *Central America*) bleeding the most money.
* **Step 3: Root Cause Analysis (RCA):** Drills down into delivery tiers to reveal a major structural bottleneck—**100% of premium First Class shipments arrived late**—and isolates this broken express network to rank the top 10 specific product categories causing the premium shipment cash drain.
* **Step 4: Predictive Multi-Model Training:** Secures high-cardinality categorical data using Frequency Encoding and balances labels using SMOTE, before training multiple models optimized for **PR-AUC** to eliminate operational alert fatigue. The **Random Forest Classifier** wins the algorithm competition with a score of **0.8803**.
* **Step 5: Value-at-Risk Layer Calculation:** Deploys the winning model onto active, in-transit shipments (`X_test`) to generate fresh, continuous delay probabilities ($0\%$ to $100\%$) and runs them through the financial risk equation:
$$\text{Value-at-Risk (VAR)} = \text{Late Probability} \times \text{Order Item Total} \times 0.10 \text{ Penalty Rate}$$
* **Step 6: Control Queue Deployment:** Generates a styled, orange-to-red gradient control queue sorting all live shipments strictly by financial risk exposure, seamlessly guiding warehouse managers to intercept high-value vulnerabilities first.


### 📊 Dataset Access & Setup
Due to GitHub's file size restrictions for large datasets, the raw source file must be downloaded externally before running the notebook.

* **Dataset Link:** [Download the Dataset on Kaggle](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis)
* **Setup Instructions:** 1. Download the `DataCoSupplyChainDataset.csv` file from the Kaggle link above.
  2. Create a folder named `data/` in the root directory of this project on your machine.
  3. Place the downloaded CSV file inside your new `data/` folder before launching the Jupyter Notebook.
