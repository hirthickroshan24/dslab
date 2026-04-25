import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,MinMaxScaler

df=pd.read_csv('/final_dataset.csv')

imputer=SimpleImputer(strategy='mean')
df[['PM2.5','PM10']]=imputer.fit_transform(df[['PM2.5','PM10']])

numerical_cols = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'Ozone', 'AQI']

ss=StandardScaler()
df_new=pd.DataFrame(
    ss.fit_transform(df[numerical_cols]),
    columns=numerical_cols
)

MinMax=MinMaxScaler()
df_new=pd.DataFrame(
    MinMax.fit_transform(df[numerical_cols]),
    columns=numerical_cols
)

print(df_new.head())