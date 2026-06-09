# OBJECTIVE:TRYING TO SEE IF MONEY SPENT ON ADVERTISING INFLUENCE SALES

# importing libraries
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as mpp

#load dataset 
data=pd.read_csv('linear_regression/Advertising.csv')

# check first 5 rows 
print(data.head())

# check for null values,information  about data types,number of rows and columns
print(data.info())
# we have no null values in  the dataset and we have 200 rows and 5 columns in the dataset

# check for statistical summary of the data
print(data.describe())
# most money was spent on tv advertising and least money on nespaper adverstising
# the standard deviation on Tv advertisment is  smaller compared to mean meaning values are closer to mean

# VISULIZATION USING  SEABORN 
# find patterns in the data
# check for outliers in each category
'''sns.boxplot(x='TV',data=data)
mpp.show()
sns.boxplot(x='Radio',data=data)
mpp.show()
sns.boxplot(data=data,x='Newspaper')
mpp.show()
#newspaper has outliers we have to remove before training the model

# 1.FINDING RELATIONSHIPS WITHIN DATASETS
# find relationships withinn data sets using{pairplot,scatterplot,lineplot,relplot,implot,jointplot}
# 1 show relationship between all pairs of features(x values) and target(y) in the dataset
pairplot=sns.pairplot(data)
mpp.show()
# there is relationship between all feature(x_values)=['TV','Radio','Newspaper'] and target(y)='Sales'

#show relationship between TV and Sales
sns.scatterplot(x='TV',y='Sales',data=data)
mpp.show()
#as the money spent on Tv advertising insreases sales also increases

# show realtionship betweeen Radio and sales
sns.scatterplot(x='Radio',y='Sales',data=data)
mpp.show()
# as the money spent on Radio advertising increases sales also increases

# show reletionship between Newspaper and sales
sns.relplot(x='Newspaper',y='Sales',data=data)
mpp.show()
# shows little to no relationship between moneyspent and sales
# some parts show that even as money spent increases sales decreases


# 2.FIND DISTRIBUTION WITHIN DATASET
# find distribution within dataset using(histplot,displot,boxplot,violinplot,pairplot,cateplot,countplot)

# show distribution of TV and sales using hue=sales
sns.histplot(x='TV',data=data)
mpp.show()
# most money spent on tv advertising is between 197 and 231 because its a longer bar

# show distribution of features using catplot
sns.catplot(x='TV',y='Sales',data=data)
mpp.show()

# distribution using countplot
sns.countplot(x='Newspaper',data=data)
mpp.show()
#i cant see any distribution in the newspaper,tv and radio because they are all numerical data and count plot is for categorical

# 3 USE COMPARISON FUNCTIONS TO COMPARE CATEGORIES 
# compare categories using barplot,countplot,boxplot,violinplot,catplott
sns.barplot(y='TV',data=data)
mpp.show()

# CHECK FOR CORRELATION IN THE DATASET
# chek for corelation using heatmaap
sns.heatmap(data.corr(),annot=True)
mpp.show()
# the is moderate correlation between sales and tv advertisment
# the is weak correlation between sales and newspaper advertisement

# DATA PREPROCESSING AND FEATURE ENGINEERING
# 1.remove missing values
# there are no missing values in the dataset
# 2.convert categorical data to numerical data
# the is no categorical data in the dataset
# 3.remove outliers
sns.boxplot(x='Newspaper',data=data)
mpp.show()

# 4.scale continous variables (values hat can be measured
# 5.transformations
# 6.balacing data for classification

# FEATURE SELECTION (choosing the best x(values to train))
# 1. dropping unwanted variable/feature
unwanted_variable=['Unnamed: 0']
data.drop(unwanted_variable,axis=1,inplace=True)
print(data.head())


# 2. check for correlation 
sns.heatmap(data.corr(),annot=True)
mpp.show()'''
# we dont have any  strongly correletated features in the dataset so we will use all features to train the model 


# MODEL CREATION
# 1.Independent and dependent variable creation
X=data[['TV','Radio','Newspaper']]
y=data['Sales']
print(y.head())

# 2.Training and testing data creation
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=(0.2),random_state=4)
print(X_train)# these are the features(x) given to the model for training 80% of the data
print(X_test)# these are features(x) that the model hasnt seen befpore 20%
print(y_train)# these are the real target values/output(y) of the training data 80%
print(y_test)# these are the output(target(y)) of the X_test data used to campare with  the y_predict values

# 3.creating the model
from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(X_train,y_train) # traing the model

# 4. making predictions
y_predict=model.predict(X_test) # predicting the unseen features
print(y_predict) # predicted values by the models
print(y_test) # real y values



# coeffients of the trained model
print(model.coef_)
print(model.intercept_)
X1='TV'
X2='Radio'
X3='Newspaper'
#y= 0.046*X1 + 0.1776*X2 + 0.00031*X3  + 3.0578
#this is the equation of the line of best fit of the trained model

# TESTING THE MODEL/MODEL EVALUATION
# 1. check for r2 score = how well the model predicts the target values
from sklearn.metrics import r2_score
score=r2_score(y_test,y_predict)# comparing the real target variable with the model predicted target variable
print(score)
# the model predicted well 0.90 which is closer to 1
 
from sklearn.metrics import mean_squared_error
mse_model=mean_squared_error(y_test,y_predict)
print(mse_model)











