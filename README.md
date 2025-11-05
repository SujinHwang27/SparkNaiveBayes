# Problem Definition
pyspark_naivebayes.ipynb implements a multinomial Naive Bayes Classifier that reads and classifies resumes by their industry category in PySpark. For beginners in PySpark, the code can be run in Google Colab by loading the notebook. The word counts for Naive Bayes algorithm are weighted with inverse document frequencies.


# Dataset
The public resume dataset from Kaggle includes 2484 resumes with 24 categories (class). https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset/data
The category includes: ['HR', 'designer', 'Information-Technology', 'Teacher', 'Advocate','Business-Development', 'Healthcare', 'Fitness', 'Agriculture', 'BPO', 'Sales', 'Consultant','Digital-Media', 'Automobile', 'Chef', 'Finance','Apparel', 'Engineering', 'Accountant', 'Construction', 'Public-Relations', 'Banking', 'Arts', 'Aviation']


# Pseudocode
The pseudocode of the core algorithm (of Section 7.  Naive Bayes Training) follows.
1. Build global vocabulary
2. Turn each document (resume) into a TF-IDF sparse vector
3. Calculate log prior
    * 3-a.	calculate class priors (# of docs of the class / # of toal docs)
    * 3-b.	calculate log prior
4. Calculate log likelihoods
    * 4-a.	aggregate the sparse vectors from 2, grouped by class
    * 4-b.	calculate likelihood P(x_i|C_k)= (x_ik + 1) / (C_k + alpha * num_features), which is probability of token i occurring in class k. 1 and alpha*num_features are added for Laplace Smoothing.
    * 4-c.	calculate log likelihood


# Code
The code is in pyspark_naivebayes.ipynb file. To make it run regardless of the local environment, it is written in Google Colab environment. **Open this notebook in Google Colab** and run cell by cell or, to run all the cells at once, click the 'Run all' icon under the tabs. 

# PySpark Environment
PySpark will be set automatically as you run the cell in Section 1. Setting up PySpark Environment.

# Loading the Dataset
Dataset will be loaded automatically as you run the cell in Section 3. Download Dataset

# Output and result
Model details like class priors will be printed out as you run the cell in Section 7. Naive Bayes Training & Result. 

Prediction results such as test accuracy and confusion matrix on test data will be printed out as you run the cell in Section 8. Naive Bayes Prediction & Accuracy. 

# Observation and Remarks
The number of data per category can be found here(https://www.kaggle.com/code/rashedsumon/resume-dataset). As shown in the plot, the size of each class is not uniform. Although the whole process from splitting the data to evaluation ensured the class balance, smaller classes like Automobile, Agriculture or BPO didn’t do well in the test prediction.


## In case of Errors
If you are running the notebook in Colab, click 'Runtime' tab and select 'Disconnect and delete runtime' and then run all again.
