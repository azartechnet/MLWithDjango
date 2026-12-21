import pandas as pd
import numpy as np

np.random.seed(42)

records=[]

for i in range(1000):
    month=np.random.randint(1,13)
    price=np.random.randint(50,500)
    quantity=np.random.randint(10,200)
    discount=np.random.randint(0,30)
    marketing_spend=np.random.randint(100,2000)
    previous_sales=np.random.randint(1000,2000)

    #calculate sales revenu
    sales=(
        price*quantity*(1-discount/100)
        +marketing_spend*0.5
        +previous_sales*0.2
        +np.random.normal(0,300)
    )
    records.append([
        f"2025-{month:02d}-01",
        f"P{np.random.randint(101,110)}",
        price,
        quantity,
        discount,
        marketing_spend,
        previous_sales,
        month,
        round(max(0,sales),2)
    ])
columns=[
    "Date",
    "Product_ID",
    "Price",
    "Quantity",
    "Discount",
    "Maketing_Spend",
    "Previous_Sales",
    "Month",
    "Sales"
]
df=pd.DataFrame(records,columns=columns)
df.to_csv("sales_dataset.csv",index=False)
print(df.head())
print("\nDataset Shape:",df.shape)
print("\nDataSet Created Perfect!!!")