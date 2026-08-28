import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("dataset/train_and_test2.csv")
print(df.head())
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

######### PANDAS ########
df = pd.read_csv("dataset/train_and_test2.csv")

print(df.head())
print(df.tail())
print(df.sample(5))

print(df.shape)
print(df.columns)
print(df.dtypes)

df.info()

print(df.describe())

df = df.rename(columns={
    "Passengerid": "PassengerID",
    "2urvived": "Survived"
})

print(df["Age"])
print(df[["Age", "Fare", "Sex"]])

print(df.iloc[0])
print(df.iloc[0:5])
print(df.iloc[[0, 2, 4]])

print(df.loc[0, "Age"])

print(df.isnull().sum())
print(df.isnull().sum().sum())

df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Fare"] = df["Fare"].fillna(df["Fare"].mean())

print(df[["Age", "Fare"]].isnull().sum())

print(df.duplicated().sum())

df = df.drop_duplicates()

print(df.shape)

print(df["Age"].mean())
print(df["Age"].median())
print(df["Age"].mode())
print(df["Age"].min())
print(df["Age"].max())
print(df["Age"].std())
print(df["Age"].var())

print(df["Fare"].mean())
print(df["Fare"].median())
print(df["Fare"].min())
print(df["Fare"].max())

print(df["Sex"].value_counts())
print(df["Pclass"].value_counts())
print(df["Survived"].value_counts())
print(df["Embarked"].value_counts())

older_than_50 = df[df["Age"] > 50]
print(older_than_50)

younger_than_18 = df[df["Age"] < 18]
print(younger_than_18)

expensive_tickets = df[df["Fare"] > 100]
print(expensive_tickets)

result = df[
    (df["Age"] > 30) &
    (df["Fare"] > 50)
]
print(result)

result = df[
    (df["Age"] < 18) |
    (df["Fare"] > 100)
]
print(result)

print(df.sort_values("Age").head(10))

print(
    df.sort_values(
        "Age",
        ascending=False
    ).head(10)
)

print(
    df.sort_values(
        "Fare",
        ascending=False
    ).head(10)
)

print(df.groupby("Pclass")["Age"].mean())

print(df.groupby("Pclass")["Fare"].mean())

print(df.groupby("Pclass")["Survived"].mean())

print(df.groupby("Sex")["Survived"].mean())

print(
    df.groupby("Pclass")["Fare"].agg(
        ["mean", "min", "max", "std"]
    )
)

print(df["Pclass"].unique())
print(df["Pclass"].nunique())

df["Age_Group"] = np.where(
    df["Age"] < 18,
    "Child",
    "Adult"
)

print(df[["Age", "Age_Group"]].head(20))

######## Numpy ########

ages = df["Age"].to_numpy()
fares = df["Fare"].to_numpy()

print(np.mean(ages))
print(np.median(ages))
print(np.std(ages))
print(np.var(ages))
print(np.min(ages))
print(np.max(ages))
print(np.sum(ages))

print(np.mean(fares))
print(np.median(fares))
print(np.std(fares))
print(np.min(fares))
print(np.max(fares))

print(ages[0])
print(ages[1])
print(ages[2])
print(ages[-1])

print(ages[:5])
print(ages[2:7])
print(ages[::2])

print(ages[:10])
print(ages[:10] + 5)
print(ages[:10] * 2)
print(ages[:10] / 2)

print(np.sum(ages > 50))
print(np.sum(ages < 18))

rounded_fares = np.round(fares[:10], 2)
print(rounded_fares)


####### MATPLOTLIB #######

plt.figure(figsize=(8, 5))

plt.plot(df["Age"])

plt.title("Age of Passengers")
plt.xlabel("Passenger Index")
plt.ylabel("Age")
plt.grid()

plt.show()


plt.figure(figsize=(8, 5))

plt.hist(df["Age"], bins=20)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.show()


plt.figure(figsize=(8, 5))

plt.hist(df["Fare"], bins=20)

plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Number of Passengers")

plt.show()


class_count = df["Pclass"].value_counts().sort_index()

plt.figure(figsize=(8, 5))

plt.bar(
    class_count.index,
    class_count.values
)

plt.title("Number of Passengers by Class")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")

plt.show()


survival_count = df["Survived"].value_counts().sort_index()

plt.figure(figsize=(8, 5))

plt.bar(
    survival_count.index,
    survival_count.values
)

plt.title("Survival Count")
plt.xlabel("Survived")
plt.ylabel("Number of Passengers")

plt.show()


plt.figure(figsize=(8, 5))

plt.scatter(
    df["Age"],
    df["Fare"]
)

plt.title("Age vs Fare")
plt.xlabel("Age")
plt.ylabel("Fare")

plt.show()


survival_count = df["Survived"].value_counts()

plt.figure(figsize=(7, 7))

plt.pie(
    survival_count.values,
    labels=survival_count.index,
    autopct="%1.1f%%"
)

plt.title("Survival Distribution")

plt.show()


correlation = df.corr(numeric_only=True)

print(correlation)

plt.figure(figsize=(12, 8))

plt.imshow(
    correlation,
    cmap="coolwarm",
    interpolation="nearest"
)

plt.colorbar()

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.show()


df.to_csv(
    "cleaned_titanic_dataset.csv",
    index=False
)