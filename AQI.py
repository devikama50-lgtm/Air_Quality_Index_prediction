import streamlit

import numpy
import pandas
from matplotlib import pyplot
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


data=pandas.read_csv("c:/Users/jyoth/OneDrive/Desktop/ML_project/ml_project/globalAirQuality.csv")
print("done")

df=pandas.DataFrame(data)
print("done")

streamlit.subheader("AIR QUALITY INDEX PREDICTION")
streamlit.caption("How Clean Is the Air? Let's Take a Look!")

tab1, tab2 = streamlit.tabs(["Home", "Graphs"])
def create_class(aqi):
    if aqi <= 100:
        return "Good"
    elif aqi <= 200:
        return "Moderate"
    else:
        return "Poor"

df["aqi_category"] = df["aqi"].apply(create_class)


le = LabelEncoder()
df["aqi_encoded"] = le.fit_transform(df["aqi_category"].astype(str))

y = df["aqi_encoded"]
X = df[["pm25","pm10","no2","so2","o3","co","temperature","humidity","wind_speed"]]

x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

model = RandomForestClassifier(n_estimators=100,criterion="gini",max_depth=None)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)


print(accuracy_score(y_pred,y_test))
with tab1:
    streamlit.title("AQI DASHBOARD")

    def input_features():
     pm25 = streamlit.number_input("Enter the value of pm25 ",0.0,500.0,1.0)
     pm10= streamlit.number_input("Enter the value of pm10 ",0.0,1000.0,1.0)
     no2 = streamlit.number_input("Enter the value of no2 ",0.0,400.0,1.0)
     so2 = streamlit.number_input("Enter the  value of so2 ",0.0,500.0,1.0)
     o3 = streamlit.number_input("Enter the value of  o3 ",0.0,300.0,1.0)
     co = streamlit.number_input("Enter the value of co ",0.0,50.0,1.0)
     temperature= streamlit.number_input("Enter the temperature",-10,50,1)
     humidity = streamlit.number_input("Enter the humidity",0,100,1)
     wind_speed = streamlit.number_input("Enter the speed of wind",0,70,1)

     data={"pm25":pm25,"pm10":pm10,"no2":no2,"so2":so2,"o3":o3,"co":co,"temperature":temperature,"humidity":humidity,"wind_speed":wind_speed}
     features=pandas.DataFrame([data])
     return features
    input_df=input_features()
    input_scaled=scaler.transform(input_df)
    result=model.predict(input_scaled)
    result_labeled = le.inverse_transform(result)

    streamlit.success(f"Predicted AQI Category: {result_labeled[0]}")

    
    latest = input_df.iloc[-1]
    pollutant_cols = ["pm25", "pm10", "no2", "so2", "o3", "co"]
    top_pollutants = latest[pollutant_cols].sort_values(ascending=False).head(3)
    
    streamlit.subheader("Current Conditions")
    streamlit.write(f"Air Quality is currently **{result_labeled[0]}**.")
    streamlit.write(f"Primary pollutants are: **{', '.join(top_pollutants.index.tolist())}**")

    if len(df) > 1:
        if df["aqi_encoded"].iloc[-1] > df["aqi_encoded"].iloc[-2]:
         trend = "deteriorating"
        elif df["aqi_encoded"].iloc[-1] < df["aqi_encoded"].iloc[-2]:
         trend = "improving"
        else:
         trend = "stable"
        streamlit.write(f"The AQI trend is **{trend}**.")


with tab2:
    streamlit.title("Graphs")

    streamlit.write("### Distribution of AQI Categories")
    order = ["Good", "Moderate", "Poor"]
    counts = df["aqi_category"].value_counts().reindex(order)

    fig1, ax = pyplot.subplots()
    counts.plot(kind="bar",color=["#73EBA1","#ecea7b","#f86666"],ax=ax)
    ax.set_title("Distribution of AQI Categories")
    ax.set_xlabel("Category")
    ax.set_ylabel("Count")
    streamlit.pyplot(fig1)


    
    streamlit.write("### Top 3 Highest Pollutants")
    pollutant_cols = ["pm25", "pm10", "no2", "so2", "o3", "co"]
    latest_input = input_df.iloc[0]
    top_pollutants = latest[pollutant_cols].sort_values(ascending=False).head(3)
    fig2,ax = pyplot.subplots()
    ax.pie(top_pollutants, labels=top_pollutants.index,autopct="%1.1f%%",colors=["#AAC3E6", "#D6A1BC", "#D1F1A7"])
    ax.set_title("Distribution of pollutants")
    streamlit.pyplot(fig2)


