Mobile Product Recommendation System

1. Project Overview

The Mobile Product Recommendation System is a Machine Learning-based web application developed using Python and Streamlit.

The main objective of this project is to help users find suitable mobile phones based on their preferences, budget, brand, and customer review ratings.

The system analyses mobile product review data and provides personalized mobile recommendations.

2. Objectives

* To analyse mobile phone customer reviews.
* To understand customer sentiment and preferences.
* To recommend suitable mobile phones based on user requirements.
* To compare mobile phones based on estimated price and average ratings.
* To develop an interactive recommendation application.

3. Technologies Used

* Python
* Machine Learning
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Matplotlib
* Seaborn
* Git and GitHub

* ---

## 4. Project Methodology

The project follows these major steps:

1. Data Collection – Load the mobile customer reviews dataset.
2. Data Preprocessing – Handle missing values and prepare numerical and categorical data.
3. Exploratory Data Analysis – Analyse brand distribution, mobile prices, customer ratings and sentiment.
4. Product Segmentation – Apply K-Means clustering to group similar mobile products.
5. Customer Segmentation – Apply K-Means clustering to identify customer review-profile groups.
6. Recommendation System – Use Cosine Similarity to identify similar mobile products.
7. Web Application – Display product information and recommendations using Streamlit.

## 5. Machine Learning Algorithms

### K-Means Clustering
Used to group mobile products and customer review profiles into clusters based on their features.

### Cosine Similarity
Used to measure similarity between mobile products and generate product recommendations.

### Model Evaluation
- Elbow Method
- Silhouette Score

## 6. Project Results

### Product Segmentation
- Number of product clusters: 3
- Silhouette Score: 0.3125
- Products analysed: 22

### Customer Segmentation
- Number of customer clusters: 2
- Best Silhouette Score among tested values: 0.3263

### Product Recommendations
The system generates similar mobile recommendations using product features and Cosine Similarity.

## 7. Application Features

- Mobile brand selection
- Currency selection
- Budget-based filtering
- Product ratings
- Product cluster information
- Similar mobile recommendations

## 8. Project Folder Structure

```text
Mobile_Product_Recommendation_System/
│
├── app.py
├── dataset/
│   └── mobile_reviews.csv
├── notebooks/
│   └── Mobile_Product_Recommendation.ipynb
├── reports/
│   ├── kmeans_clustered_products.csv
│   ├── cosine_similarity_recommendations.csv
│   └── customer_segmentation_results.csv
├── models/
├── requirements.txt
└── README.md
```

## 9. How to Run the Project

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the Streamlit Application

```bash
streamlit run app.py
```

### Step 3: Open the Application

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## 10. Future Enhancements

- Dynamic recommendations for every selected mobile.
- Improved customer identification and segmentation.
- More advanced recommendation algorithms.
- Deployment as a publicly accessible web application.

## 11. Conclusion

The Mobile Product Segmentation and Recommendation System combines data analysis, unsupervised machine learning and similarity-based recommendations to help users explore mobile products.

The project demonstrates how Python and Streamlit can be used to develop an interactive mobile product recommendation application.

4. Machine Learning Algorithms

The project contains the following trained model files:

* Decision Tree Classifier
* Random Forest
* Improved Random Forest
* Logistic Regression

These models are used in the project’s machine learning workflow.

5. Project Features

* Currency selection (INR).
* User budget selection.
* Preferred brand selection.
* Mobile phone recommendations.
* Estimated mobile phone prices.
* Average customer ratings.
* Interactive Streamlit dashboard.

6. Project Structure

Mobile_Product_Recommendation/
│
├── dataset/
├── models/
├── notebooks/
├── reports/
│
├── 01_dataset_inspection.py
├── 02_model_training.py
├── 03_model_evaluation.py
├── 04_model_improvement.py
├── 05_recommendation_engine.py
├── 06_recommendation_system.py
├── 07_streamlit_app.py
│
├── mobile_reviews.csv
├── requirements.txt
├── README.md
└── .gitignore

7. Installation and Execution

Step 1: Clone the Repository

git clone YOUR_GITHUB_REPOSITORY_URL

Step 2: Open the Project Folder

cd Mobile_Product_Recommendation

Step 3: Install Required Libraries

pip install -r requirements.txt

Step 4: Run the Streamlit Application

streamlit run 07_streamlit_app.py

The application will open in your web browser.

8. Application Workflow

1. Collect mobile phone review data.
2. Inspect and clean the dataset.
3. Perform exploratory data analysis.
4. Train machine learning models.
5. Evaluate and improve the models.
6. Develop the recommendation engine.
7. Build the Streamlit web application.
8. Display recommendations based on user preferences.

9. Expected Output

The application allows users to select their preferred currency, maximum budget, and mobile brand.

Based on these preferences, the system displays recommended mobile phones with estimated prices and average customer ratings.

10. Future Enhancements

* Integrate live mobile phone price information.
* Improve recommendation accuracy.
* Add more mobile brands and products.
* Deploy the application online.
* Develop a user login and recommendation history feature.

11. Conclusion

The Mobile Product Recommendation System demonstrates how Machine Learning can be applied to product recommendation and customer review analysis.

The project combines Python, Machine Learning, and Streamlit to create an interactive application that helps users make better mobile purchasing decisions.

⸻

Project Domain: Machine Learning and Data Science

Programming Language: Python

Application Framework: Streamlit
