###########################################
## Multiple Linear Regression
###########################################

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.float_format", lambda x: '%.2f' % x)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split,cross_val_score

df = pd.read_csv(r"C:\Users\HP\PycharmProjects\MachineLearningMiuul\datasets\advertising.csv")

X = df.drop('sales', axis=1)
y = df[["sales"]]

##############################
## Model
##############################

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=1)

reg_model = LinearRegression().fit(X_train, y_train)


##############################
## Tahmin Başarısını Değerlendirme
##############################
y_pred = reg_model.predict(X_train)

# Train MSE
mse = mean_squared_error(y_train,y_pred)
# Train RMSE
rmse = np.sqrt(mean_squared_error(y_train,y_pred))
# Train MAE
mae = mean_absolute_error(y_train,y_pred)
# Train R KARE
r_kare = reg_model.score(X_train,y_train)


# Test RMSE
y_pred = reg_model.predict(X_test)
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred))

# Test R KARE
r_kare = reg_model.score(X_test,y_test)

# 10 katlı CV RMSE
cv_rmse = np.mean(np.sqrt(-cross_val_score(reg_model,X,y,cv=10, scoring="neg_mean_squared_error")))