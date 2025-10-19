###########################################
## Sales Prediction with Linear Regression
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
df.shape

"""
X = df["TV"]       ----> tek köşeli parantez ile seçildiği için type Series
y = df[["sales"]]  ----> iki köşeli parantez ile seçildiği için type DataFrame
type(X)            ----> Series
type(y)            ----> DataFrame
"""
######################
## Model
#####################
X = df[["TV"]]
y = df[["sales"]]

reg_model = LinearRegression().fit(X,y)

# y_hat = b + w*x

# sabit (b - bias)
b = reg_model.intercept_[0]
type(reg_model.intercept_)
#7.032593549127695

# agırlık (w1)
w = reg_model.coef_[0][0]
type(reg_model.coef_)
# 0.04753664043301975

######################
## Tahmin
#####################

# 150 birimlik TV harcaması olsa ne kadar satış olur?

reg_model.intercept_[0] + reg_model.coef_[0][0] * 150

# 500 birimlik TV harcaması olsa ne kadar satış olur?

reg_model.intercept_[0] + reg_model.coef_[0][0] * 500

g = sns.regplot(x=X, y=y, scatter_kws={'color': 'b', 's':9},
                ci=False, color="r")
g.set_title(f"Model denklemi: Sales = {round(reg_model.intercept_[0],2)} + TV * {round(reg_model.coef_[0][0],2)}")
g.set_ylabel("Satış Sayısı")
g.set_xlabel("TV Harcamaları")
plt.xlim(-10,310)
plt.ylim(bottom=0)
plt.show()


######################
## Tahmin Başarısı
#####################

# MSE
y_pred = reg_model.predict(X)
mse = mean_squared_error(y,y_pred)
y.mean()
y.std()
#10.51

# RMSE
rmse = np.sqrt(mean_squared_error(y, y_pred))
#3.24

# MAE
mae = mean_absolute_error(y, y_pred)
#2.54

# R-KARE (veri setindeki bagımsız degiskenlerin bagımlı degiskeni acıklama yüzdesidir.)
r_kare = reg_model.score(X,y)
#0.611


