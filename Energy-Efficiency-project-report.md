# 1. Introduction
Data set was obtained from UCI (https://archive.ics.uci.edu/ml/datasets/energy+efficiency
). The dataset was created to analysis building energy efficacy with respect to the glazing area, the glazing area distribution, and the orientation, amongst other parameters. The simulations have been done for 768 different buildings.

# 2. Objective
My approach to this project is to apply different Regression algorithms to make predict then compare the accuracy of each algorithm. 

# 3. Attribute Information
Dataset contains eight attributes (X1 ~ X8) and two responses (y1 and y2). I will use Heating Load (y1) as my target variable. Cooling Load (y2) might be highly correlated to Heating Load. Let’s assume we only know buildings feature to make prediction.  So Cooling Load won’t be included.
![](https://github.com/louislau66/Energy_Efficiency1_Python/blob/master/image/Screen%20Shot%202020-02-08%20at%201.01.44%20AM.png)

# 4. Exploring the dataset & Preprocessing
There’s no missing values. I first applied standard scalar to X features. The analysis distribution of Heating Load as diagram below.  
![](https://github.com/louislau66/Energy_Efficiency1_Python/blob/master/image/Picture2.png)

From correlation diagram. We can see Heating Load has strong correlation with overall height and Roof Area. And very weak correlation (close to 0) with Orientation. 

![](https://github.com/louislau66/Energy_Efficiency1_Python/blob/master/image/Picture3.png)
# 5. Model Comparing
The following algorithms have been applied to build models for prediction: Linear regression, KNN, Adaboost, Random forest, SVM. 

## 5.1 Linear Regression
OLS regression result indicates that X6(‘Orientation’) has a high P value of 0.509. We can get rid of this feature to simplify the model (Same observation as in correlation analysis). 

And here’s result of Linear Regression: 

![](https://github.com/louislau66/Energy_Efficiency1_Python/blob/master/image/Picture4.png)

## 5.2 KNN
I run a for-loop (k=1 to 19) to check which k value generate the best result. From the diagram below, we can see when k=1, r2 score is the highest. 
MSE of KNN:  0.4097718750000001
Cross validation score (cv=4) of KNN: 0.8668572133344008

![](https://github.com/louislau66/Energy_Efficiency1_Python/blob/master/image/Picture5.png)
## 5.3 Adaboost
I’ve verified different combination with 'n_estimators':[300,350,400,450] & 'learning_rate':[0.5,1,2,4,6]}. When the learning rate =2 and n_estimators=350, the model achieved highest accuracy. 
MSE of Adaboost:  2.841691563626096
Cross validation score (cv=4) of Adaboost: 0.9299706612106879

## 5.4 Random Forest
I set max_deptch=3. Then search best parameters from  'n_estimators':[20,50,80]. When the n_estimators=50. The model achieved highest accuracy. 
MSE of Random Forest:  5.153634097468212
Cross validation score (cv=4) of Random Forest: 0.8834072195940302

## 5.5 SVM
rbf kernel has been used. The model achieved the following accuracy with C=1200 and gamma=0.1. 
MSE of SVR:  0.3464049817769268
Cross validation score (cv=4) of SVR: 0.9785400696367902

# 6. Model Evaluation and conclusion
* From the K-fold score table, we can see Adaboost and SVM did a very good job on predicting the target values for this dataset.   
![](https://github.com/louislau66/Energy_Efficiency1_Python/blob/master/image/Screen%20Shot%202020-02-08%20at%201.03.32%20AM.png)
* Parameters tuning (n_estimators, learning_rate, max_depth…etc.) is crucial for algorithms like Random Forest and Adaboost. This could be very time consuming. But once the right parameters are set, the accuracy will increase notably.  

# 7. Conclusion: 
Which model is better? It’s depends on the problem. If the relationship between features and response is well approximated by a linear model, then the linear regression will likely work well. If instead there’s a highly non-linear and complex relationship between the features and the response, then the model like decision tree or Random Forest might work better. Also, it is crucial to perform parameter tuning for algorithms like Random Forest and Adaboost. This will help increase the prediction accuracy.  


