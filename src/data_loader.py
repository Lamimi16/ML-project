"""
SCB ML — Data Loader
Prévision des ventes journalières de ciment
"""

import pyodbc
import pandas as pd


def get_connection():

    conn = pyodbc.connect(

        'DRIVER={ODBC Driver 17 for SQL Server};'
        'SERVER=localhost;'
        'DATABASE=DW_Ciments_Bizerte;'
        'Trusted_Connection=yes;'
    )

    return conn


def load_sales_data():

    conn = get_connection()

    query = """
SELECT
    D.date_complete as ds,
    F.id_produit,
    SUM(F.quantite_vendue) as y,
    AVG(F.pu) as pu
FROM fait.Fait_Vente_Logistique F
INNER JOIN dim.Dim_Date D
    ON F.id_date = D.id_date
WHERE F.id_produit = 100
GROUP BY D.date_complete, F.id_produit
"""

    df = pd.read_sql(query, conn)

    conn.close()

    # Conversion date
    df['ds'] = pd.to_datetime(df['ds'])

    print(f"✅ Données chargées : {len(df)} transactions")

    return df


if __name__ == "__main__":

    df = load_sales_data()
    print("Date min :", df["ds"].min())
    print("Date max :", df["ds"].max())

    print(df["ds"].dt.year.value_counts().sort_index())

    print(df.head())