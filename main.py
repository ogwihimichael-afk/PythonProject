import numpy as np
import pandas as pd
df=pd.read_csv(r"C:\Users\grace\Downloads\house_prices.csv")
x=df[['sqft','price_log',
      'days_on_market',
      'price_per_sqm_ngn',
      'lot_sqm',
      'condition',
      'description' ]]
x=x.fillna({ 'sqft':x['sqft'].mean(),
             'price_log':x['price_log'].mean(),
             'days_on_market':x['days_on_market'].mean(),
            'price_per_sqm_ngn':x['price_per_sqm_ngn'].mean(),
             'lot_sqm':x['lot_sqm'].mean(), 'condition':'absent',
             'description':'none'})
y=np.log(df['sale_price_ngn'])
from sklearn.model_selection import train_test_split, GridSearchCV
x_train,x_test,y_train,y_test=train_test_split(x,y, random_state=42, test_size=0.25)
cat_col=[
         'condition',
         'description' ]
num_col=['sqft','price_log',
      'days_on_market','price_per_sqm_ngn',
      'lot_sqm']
from sklearn.preprocessing import StandardScaler,OneHotEncoder,PolynomialFeatures
from sklearn.pipeline import Pipeline
num_pipeline=Pipeline([('scaler',StandardScaler()),
                       ('poly',PolynomialFeatures(degree=2,include_bias=True))])
cat_pipeline=Pipeline([('encoder',
                        OneHotEncoder(handle_unknown='ignore'))])
from sklearn.compose import ColumnTransformer
transformer=ColumnTransformer(transformers=[('num',num_pipeline,num_col),
                                            ('cat',cat_pipeline,cat_col)])
from sklearn.kernel_ridge import KernelRidge
pipe=Pipeline(steps=[('transformer',transformer),
                    ('model',KernelRidge(kernel='rbf'))])
param_grid={'model__alpha':[0.01,0.1,1,10,100],
            'model__gamma':[0.01,0.1,1,10,100]}
grid=GridSearchCV(pipe,param_grid,cv=5,n_jobs=-1)
grid.fit(x_train,y_train)
prediction=grid.predict(x_test)
from sklearn.metrics import mean_squared_error, r2_score
mse=mean_squared_error(y_test,prediction)
#print(mse)
new_house = pd.DataFrame([{
    'sqft': 1200,
    'price_log': 18,
    'days_on_market': 136,
    'price_per_sqm_ngn': 36012,
    'lot_sqm': 804,
    'condition': 'good',
    'description': '4 bed 1 bath apartment in Abuja'
}])
new_house_price=grid.predict(new_house)
#print(new_house_price)
price=np.exp(new_house_price)
print(price)




