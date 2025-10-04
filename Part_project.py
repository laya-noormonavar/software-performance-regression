#!/usr/bin/env python
# coding: utf-8

# In[215]:


import pandas as pd
performance_data=pd.read_csv(r"D:\Laya\project-laya\Part-ML-project\test_performance_data.csv")
performance_data.head(6)


# In[216]:


performance_data.info()


# In[219]:


#Is null data..?
performance_data.isna()


# In[217]:


performance_data.describe()


# In[218]:


import matplotlib.pyplot as plt
performance_data.hist(bins=100,figsize=(10,7))
plt.show()


# In[220]:


#normalize
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
performance_data[['response_time','processing_speed','num_of_users','cpu_usage','ram_usage','errors_encountered']] = scaler.fit_transform(performance_data[['response_time','processing_speed','num_of_users','cpu_usage','ram_usage','errors_encountered']])


# In[221]:


performance_data.head(6)


# In[222]:


data_features=['response_time','processing_speed','num_of_users','cpu_usage','ram_usage','errors_encountered']
X=performance_data[data_features]
y=performance_data.time_to_failure
plt.plot(X,y,'o')
plt.title("Normalize_Feature")
plt.show()


# In[223]:


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2, random_state=42)


# In[224]:


#Linear Regression model:
from sklearn.linear_model import LinearRegression
model = LinearRegression()
#Fit train data
model.fit(X_train, y_train)


# In[230]:


#Predict by LinearRegresion Model
y_pred = model.predict(X_test)
(y_test,y_pred)


# In[226]:


#MSE For LinearRegresion
from sklearn.metrics import mean_squared_error, r2_score
mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

(mse,r2)


# In[227]:


#DecisionTreeRegressor
from sklearn.tree import DecisionTreeRegressor
model_reg = DecisionTreeRegressor()
#Fit train data
model_reg.fit(X_train, y_train)
#predict
y_pred_reg = model_reg.predict(X_test)
(y_test,y_pred_reg)


# In[228]:


#MSE For DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
mse_reg = mean_squared_error(y_test, y_pred_reg)

r2_reg = r2_score(y_test, y_pred_reg)

(mse,r2)


# In[231]:


X_test


# In[232]:


y_test


# In[233]:


y_pred


# In[234]:


y_pred_reg

