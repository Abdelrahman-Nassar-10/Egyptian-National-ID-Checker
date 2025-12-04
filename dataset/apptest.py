import streamlit as st
import json
import cv2
import numpy as np
from ultralytics import YOLO
import easyocr
import re
from pathlib import Path

class EgyptianIDProcessor:
    def __init__(self, model_path):
        """Initialize YOLO and OCR models"""
        self.model = YOLO(model_path)
        self.reader = easyocr.Reader(['en', 'ar'], gpu=False)
    
    def extract_id_number(self, text):
        """Extract 14-digit Egyptian national ID number"""
        cleaned_text = re.sub(r'[^\d]', '', text)
        match = re.search(r'\d{14}', cleaned_text)
        return match.group() if match else None
    
    def extract_name(self, text):
        """Extract name from OCR text"""
        lines = text.strip().split('\n')
        name_pattern = r'([A-Za-z\u0600-\u06FF\s]{3,50})'

        for line in lines:
            line = line.strip()
            if re.search(r'\d{5,}', line):
                continue
            match = re.search(name_pattern, line)
            if match:
                potential_name = match.group(1).strip()
                words = potential_name.split()
                if len(words) >= 2 and len(potential_name) > 5:
                    return potential_name
        return None
    
    def validate_id_number(self, id_number):
        """Validate Egyptian national ID number"""
        if not id_number or len(id_number) != 14:
            return False
        try:
            century = int(id_number[0])
            year = int(id_number[1:3])
            month = int(id_number[3:5])
            day = int(id_number[5:7])
            if century not in [2, 3] or not (1 <= month <= 12) or not (1 <= day <= 31):
                return False
            return True
        except (ValueError, IndexError):
            return False
    
    def process_image(self, image_path):
        """Process ID image and return extracted information as dict"""
        result = {"id_number": None, "name": None, "valid": False, "error": None}
        try:
            if not Path(image_path).exists():
                result["error"] = "Image file not found"
                return result

            image = cv2.imread(image_path)
            if image is None:
                result["error"] = "Failed to read image"
                return result

            results = self.model(image_path, verbose=False, conf=0.25)
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)

            if len(boxes) == 0:
                result["error"] = "No ID card detected"
                return result

            # Use first detection
            x1, y1, x2, y2 = boxes[0]
            cropped = image[y1:y2, x1:x2]
            ocr_results = self.reader.readtext(cropped)

            if not ocr_results:
                result["error"] = "No text detected"
                return result

            text_list = [r[1] for r in ocr_results]
            full_text = " ".join(text_list)
            text_with_newlines = "\n".join(text_list)

            id_number = self.extract_id_number(full_text)
            if id_number:
                result["id_number"] = id_number
                result["valid"] = self.validate_id_number(id_number)

            name = self.extract_name(text_with_newlines)
            if name:
                result["name"] = name

            if not id_number and not name:
                result["error"] = "Could not extract ID number or name"

            return result
        except Exception as e:
            result["error"] = str(e)
            return result


# ---------------- Streamlit App ---------------- #
st.title("🆔 Egyptian ID Detector & OCR")

MODEL_PATH = r"C:\Users\abdon\Desktop\Kaggle ID dataset\dataset\runs\detect\train2\weights\best.pt"

@st.cache_resource
def load_processor():
    return EgyptianIDProcessor(MODEL_PATH)

processor = load_processor()

uploaded = st.file_uploader("Upload an image of an Egyptian ID", type=["jpg", "jpeg", "png"])

if uploaded:
    temp_path = Path("temp.jpg")
    temp_path.write_bytes(uploaded.read())

    st.image(str(temp_path), caption="Uploaded Image", use_column_width=True)

    with st.spinner("Processing..."):
        result = processor.process_image(str(temp_path))

    st.subheader("🧾 Extracted Data")
    st.json(result)
