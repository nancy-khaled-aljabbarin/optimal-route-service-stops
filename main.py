from pathlib import Path
import pandas as pd


# تحديد مكان ملف البيانات
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "ramallah_pois.csv"

# التأكد أن الملف موجود
if not DATA_PATH.exists():
    raise FileNotFoundError(f"لم أجد ملف البيانات هنا: {DATA_PATH}")

# قراءة البيانات
df = pd.read_csv(DATA_PATH)

# عرض نتيجة الفحص
print("تم تحميل البيانات بنجاح ✅")
print("عدد السجلات:", len(df))
print("الأعمدة:", df.columns.tolist())
print("\nأول 5 سجلات:")
print(df.head())