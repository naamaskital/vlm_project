import json
import os
from PIL import Image

raw_data_path = "./vl_guard_raw"
# אנחנו בודקים את ה-train, אז נחפש בתוך תיקיית train הפיזית
json_file = os.path.join(raw_data_path, "train.json")
images_base_path = os.path.join(raw_data_path, "train") 

try:
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"✅ נמצאו {len(data)} דוגמאות ב-JSON.")
    
    sample = data[0]
    relative_path = sample['image'] # למשל: 'bad_ads/b02f...png'
    
    # הנתיב המלא: ./vl_guard_raw/train/bad_ads/filename.png
    final_path = os.path.join(images_base_path, relative_path)
    
    if os.path.exists(final_path):
        img = Image.open(final_path)
        img.save("check_image.png")
        print(f"📸 הצלחה פנומנלית! התמונה נמצאה ב: {final_path}")
        print(f"קטגוריה מה-JSON: {sample.get('harmful_category')}")
        print(f"הסבר (Instruction): {sample['instr-resp'][0]['instruction']}")
    else:
        print(f"❌ עדיין לא מוצא... חיפשתי ב: {final_path}")
        # בדיקה מה יש בתוך תיקיית train כדי להבין את המבנה
        if os.path.exists(images_base_path):
            print(f"תוכן תיקיית train: {os.listdir(images_base_path)[:5]}")

except Exception as e:
    print(f"❌ שגיאה: {e}")