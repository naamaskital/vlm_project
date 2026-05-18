class MyContentModeratorVLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        # א. המקודד החזותי (The Eyes)
        self.vision_encoder = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
        
        # ב. שכבת הקישור (The Brain/Bridge) - כאן העיצוב שלך!
        self.projector = nn.Sequential(
            nn.Linear(768, 1024),  # הופך את וקטור התמונה למרחב גדול יותר
            nn.BatchNorm1d(1024),   # מנרמל את הערכים כדי שהאימון יהיה יציב
            nn.GELU(),              # פונקציית אקטיבציה מתקדמת [cite: 333]
            nn.Dropout(0.2),        # מונע מהמודל "לשנן" את הדאטה (Overfitting)
            nn.Linear(1024, 512),   # מצמצם חזרה לייצוג מרוכז
            nn.GELU()
        )
        
        # ג. ראש הסיווג (The Voice/Decision)
        self.classifier = nn.Linear(512, 6) # מוציא 6 ציונים לקטגוריות סינון [cite: 341]
        def forward(self, pixel_values):
        # שלב 1: הראייה
        with torch.no_grad(): # לא מעדכנים את משקולות הראייה (Frozen) [cite: 334]
            vision_outputs = self.vision_encoder(pixel_values)
            # לוקחים רק את ה-Embedding המרכזי של התמונה (CLS token)
            img_embeds = vision_outputs.last_hidden_state[:, 0, :] 
            
        # שלב 2: התרגום
        # כאן הוקטור הופך מ"ייצוג חזותי" ל"ייצוג סמנטי" דרך ה-Projector שבנית
        features = self.projector(img_embeds)
        
        # שלב 3: ההחלטה
        # המודל מחזיר 6 מספרים (Logits) - אחד לכל קטגוריית סינון
        logits = self.classifier(features)
        
        return logits