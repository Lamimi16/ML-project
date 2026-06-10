from data_loader import load_sales_data
from preprocessing import clean_data, add_temporal_features
from models import SCBPredictionPipeline

def main():

    print("\n" + "="*50)
    print("🚀 SCB LOGISTIQUE PIPELINE (CIMENT)")
    print("="*50)

    # -------------------------
    # 1. LOAD DATA
    # -------------------------
    print("\n📥 Chargement des données...")
    df = load_sales_data()

    print("RAW SHAPE:", df.shape)
    print(df.head())

    # -------------------------
    # 2. CLEAN
    # -------------------------
    print("\n🧹 Cleaning + agrégation...")
    df = clean_data(df)

    print("AFTER CLEAN:", df.shape)

    if df.empty:
        print("❌ Dataset vide après clean_data")
        return

    # -------------------------
    # 3. FEATURES
    # -------------------------
    print("\n⚙️ Feature engineering...")
    df = add_temporal_features(df)

    print("AFTER FEATURES:", df.shape)

    if df.empty:
        print("❌ Dataset vide après features")
        return

    print("\n📊 Columns:", df.columns.tolist())

    # -------------------------
    # 4. PIPELINE
    # -------------------------
    print("\n🤖 Training models...")

    pipeline = SCBPredictionPipeline(df)

    pipeline.run_all()

    print("\n✅ PIPELINE FINISHED")


if __name__ == "__main__":
    main()