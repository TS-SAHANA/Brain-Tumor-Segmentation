# src/utils.py
import numpy as np
import cv2
from PIL import Image
from fpdf import FPDF
from datetime import datetime
from tensorflow.keras import backend as K
from io import BytesIO
import tensorflow as tf # Re-importing here for safety

# --- Model Artifacts ---
IMAGE_SIZE = (128, 128) 
MODEL_PATH = 'hybrid_segmentation_model.h5' 

# Dice and IoU are critical for loading models saved with custom loss/metrics
def dice_coefficient(y_true, y_pred, smooth=1e-7):
    y_true_f = tf.cast(tf.experimental.flatten(y_true), tf.float32)
    y_pred_f = tf.experimental.flatten(y_pred)
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

def iou_score(y_true, y_pred, smooth=1e-7):
    y_true_f = tf.cast(tf.experimental.flatten(y_true), tf.float32)
    y_pred_f = tf.experimental.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)

# --- Watershed Implementation (Generates the 2nd Model Input) ---
def watershed_from_array(image_array):
    """Performs Watershed segmentation for the hybrid input."""
    img_uint8 = (image_array.squeeze() * 255).astype(np.uint8) 
    image = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2RGB)
    gray = img_uint8 

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray)
    _, intensity_mask = cv2.threshold(gray_clahe, 120, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(intensity_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.6 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers += 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image, markers)
    mask = np.zeros_like(gray, dtype=np.uint8)
    mask[markers > 1] = 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 100: 
            cleaned[labels == i] = 255
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)
    cleaned = cleaned / 255.0
    return cleaned[..., np.newaxis] 

def load_and_preprocess_image(uploaded_file):
    """Loads image, resizes, converts to grayscale, and normalizes for model input."""
    img = Image.open(uploaded_file).convert("L") 
    resized_img = img.resize(IMAGE_SIZE)
    img_array = np.asarray(resized_img, dtype=np.float32) / 255.0
    if img_array.ndim == 2:
        img_array = img_array[..., np.newaxis]
    return img_array 

def get_hybrid_model_inputs(uploaded_file):
    """Creates the two required inputs for the hybrid model."""
    processed_img_array = load_and_preprocess_image(uploaded_file)
    watershed_mask_array = watershed_from_array(processed_img_array)
    image_input_tensor = np.expand_dims(processed_img_array, axis=0)
    watershed_input_tensor = np.expand_dims(watershed_mask_array, axis=0)
    return processed_img_array, [image_input_tensor, watershed_input_tensor], watershed_mask_array

def create_overlay_image(original_img_array, mask, alpha=0.3):
    """Creates a blended image of the original with the segmented mask."""
    img_255 = (original_img_array.squeeze() * 255).astype(np.uint8)
    original_img_rgb = cv2.cvtColor(img_255, cv2.COLOR_GRAY2RGB)
    mask_uint8 = (mask.squeeze() > 0.5).astype(np.uint8) * 255
    color_mask = np.zeros_like(original_img_rgb, dtype=np.uint8)
    color_mask[mask_uint8 == 255] = [255, 0, 0] 
    segmented_img = cv2.addWeighted(
        original_img_rgb, 
        1 - alpha, 
        color_mask, 
        alpha, 
        0
    )
    return segmented_img

def predict_and_process(model, model_inputs):
    """Runs prediction, processes output, and calculates tumor metrics/location."""
    
    prediction = model.predict(model_inputs)[0] 
    mask = (prediction > 0.5).astype(np.uint8) 
    
    # -----------------------------------------------------
    # 1. Calculate Core Metrics
    # -----------------------------------------------------
    tumor_pixels = np.sum(mask)
    confidence_score = np.mean(prediction[mask.squeeze() == 1]) * 100 if tumor_pixels > 0 else 0
    
    # Placeholder dimensions: 1 pixel = 0.5mm x 0.5mm, slice thickness 5mm
    pixel_volume_mm3 = (0.5 * 0.5 * 5) 
    
    size_metrics = {
        "Volume (Approx.)": f"{(tumor_pixels * pixel_volume_mm3 / 1000):.2f} cm³", 
        "Max Diameter (Approx.)": f"{np.sqrt(tumor_pixels) * 0.5 / 10:.2f} cm" 
    }
    
    # Simplified staging logic based on volume
    if tumor_pixels * pixel_volume_mm3 > 4000:
        stage = "Stage IV (High Grade)"
    elif tumor_pixels * pixel_volume_mm3 > 1000:
        stage = "Stage III (Intermediate Grade)"
    else:
        stage = "Stage I/II (Low Grade)"

    # -----------------------------------------------------
    # 2. Centroid and Anatomical Location (The Real Logic)
    # -----------------------------------------------------
    tumor_location = "N/A (No Tumor Detected)"

    if tumor_pixels > 0:
        M = cv2.moments(mask.squeeze())
        
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            
            image_width = mask.shape[1] 
            midline = image_width / 2
            
            hemisphere = "Left Hemisphere" if cX < midline else "Right Hemisphere"
            
            if cY < midline: 
                lobe_estimate = "Frontal/Parietal Lobe"
            else: 
                lobe_estimate = "Temporal/Occipital Lobe"
                
            tumor_location = f"{hemisphere}: {lobe_estimate} (Centroid: X={cX}, Y={cY})"
        else:
            tumor_location = f"Fragmented Tumor: Centroid calculation inconclusive."

    return mask, confidence_score, size_metrics, stage, tumor_location

# --- PDF Generation Function (Feature 2) ---

def generate_pdf_report(original_img_buffer, segmented_img_buffer, metrics, stage, confidence, location, patient_data):
    """Generates a detailed PDF report from image buffers, metrics, and patient data."""
    
    class PDF(FPDF):
        def header(self):
            self.set_font("Arial", "B", 18)
            self.cell(0, 10, "Brain Tumor Segmentation & Clinical Analysis Report", 0, 1, "C")
            self.set_font("Arial", "", 10)
            self.cell(0, 5, f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 0, 1, "C")
            self.ln(5)

        def footer(self):
            self.set_y(-15)
            self.set_font("Arial", "I", 8)
            self.cell(0, 10, f"Page {self.page_no()}/{{nb}} | Automated Segmentation by Hybrid Model", 0, 0, "C")

    pdf = PDF()
    pdf.alias_nb_pages()
    pdf.add_page()
    
    # Helper to add section titles
    def add_section_title(title):
        pdf.ln(2)
        pdf.set_font("Arial", "B", 14)
        pdf.set_fill_color(220, 220, 255)
        pdf.cell(0, 8, title, 0, 1, "L", 1)
        pdf.set_font("Arial", "", 11)
        pdf.ln(1)
    
    # --- PATIENT DEMOGRAPHICS (New Section) ---
    add_section_title("Patient Demographics")
    pdf.set_font("Arial", "B", 12)
    pdf.cell(50, 7, "Patient Name:", 0, 0)
    pdf.set_font("Arial", "", 12)
    pdf.cell(0, 7, patient_data.get('name', 'N/A'), 0, 1)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(50, 7, "Patient Age:", 0, 0)
    pdf.set_font("Arial", "", 12)
    pdf.cell(0, 7, patient_data.get('age', 'N/A'), 0, 1)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(50, 7, "Patient Contact No.:", 0, 0)
    pdf.set_font("Arial", "", 12)
    pdf.cell(0, 7, patient_data.get('id', 'N/A'), 0, 1)
    pdf.ln(5)
    
    # 1. Diagnosis and Tumor Type
    add_section_title("1. Segmentation Diagnosis & Tumor Grade Estimation")
    
    pdf.set_font("Arial", "B", 12)
    pdf.cell(50, 7, "Estimated Tumor Stage:", 0, 0)
    pdf.set_font("Arial", "", 12)
    pdf.set_fill_color(255, 230, 230)
    pdf.cell(0, 7, stage, 0, 1, "L", 1) 
    
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 6, "Type Estimation:", 0, 1)
    pdf.set_font("Arial", "", 11)
    if "Stage IV" in stage:
        pdf.multi_cell(190, 5, "The size and density metrics strongly suggest a high-grade, aggressive tumor, potentially a Glioblastoma (WHO Grade IV).")
    elif "Stage III" in stage:
        pdf.multi_cell(190, 5, "Metrics are consistent with an intermediate-grade tumor, such as Anaplastic Astrocytoma (WHO Grade III).")
    else:
        pdf.multi_cell(190, 5, "The segmented region size is small, consistent with a low-grade (WHO Grade I/II) or early-stage lesion.")
    pdf.ln(2)

    # 2. Tumor Location & Impact
    add_section_title("2. Tumor Location and Estimated Impact on Function")
    
    # Precise Location Label and Value
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 5, "Precise Location (from Segmentation):", 0, 1) 
    
    pdf.set_font("Arial", "", 11)
    pdf.set_x(10) # Reset X position
    pdf.multi_cell(190, 5, location) # Use 190mm width
    
    # Potential Functional Impact Label
    pdf.set_font("Arial", "B", 11)
    pdf.set_x(10) # Reset X position
    pdf.cell(0, 6, "Potential Functional Impact:", 0, 1) 
    
    pdf.set_font("Arial", "", 11)
    pdf.set_x(10) # Reset X position
    
    # The problematic multi_cell block: Use 190mm width instead of 0
    if "Frontal" in location:
        pdf.multi_cell(190, 5, "The location estimate points towards the Frontal/Parietal regions, associated with executive function, motor planning, and sensation. Potential impact may include motor deficits or cognitive changes.")
    elif "Temporal" in location:
        pdf.multi_cell(190, 5, "The location estimate points towards the Temporal/Occipital regions, associated with memory, language comprehension, and vision. Potential impact may include speech difficulties (aphasia) or visual field loss.")
    else:
         pdf.multi_cell(190, 5, "Location is near the brain's midline or deep structure. Requires specialized clinical assessment to determine functional risk. Immediate effects may be minimal, but tumor growth poses high risk.")
    pdf.ln(2)

    # 3. Tumor Size and Volume
    add_section_title("3. Quantitative Segmentation Metrics")
    pdf.set_font("Arial", "B", 11)
    pdf.cell(50, 7, "Estimated Tumor Volume:", 0, 0)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 7, metrics["Volume (Approx.)"], 0, 1)

    pdf.set_font("Arial", "B", 11)
    pdf.cell(50, 7, "Max Estimated Diameter:", 0, 0)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 7, metrics["Max Diameter (Approx.)"], 0, 1)

    pdf.set_font("Arial", "B", 11)
    pdf.cell(50, 7, "Model Confidence Score:", 0, 0)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 7, f"{confidence:.2f}%", 0, 1)
    pdf.ln(2)

    # 4. Visual Aids
    add_section_title("4. Visual Aids (Annotated MRI Scans)")
    image_width = 80
    image_x = 15
    
    # Original Image
    pdf.set_xy(image_x, pdf.get_y())
    pdf.set_font("Arial", "B", 10)
    pdf.cell(image_width, 5, "Original MRI Scan", 0, 0, "C")
    # pdf.set_font("Arial", "I", 8)
    pdf.cell(0, 5, "", 0, 1, "R")
    pdf.image(original_img_buffer, x=image_x, y=pdf.get_y(), w=image_width, type='PNG')
    
    # Segmented Image
    pdf.set_xy(image_x + image_width + 10, pdf.get_y() - 5)
    pdf.set_font("Arial", "B", 10)
    pdf.cell(image_width, 5, "Hybrid Segmentation Output", 0, 1, "C")
    pdf.image(segmented_img_buffer, x=image_x + image_width + 10, y=pdf.get_y(), w=image_width, type='PNG')

    # Ensure cursor is moved down after images
    pdf.set_y(pdf.get_y() + image_width + 5) 
    pdf.ln(2) 
    
    # 5. Treatment Implications and Monitoring Plan 
    add_section_title("5. Treatment Implications and Monitoring Plan")
    
    pdf.set_font("Arial", "B", 11)
    pdf.set_x(10) 
    pdf.multi_cell(190, 5, "Treatment Implication:", 0) 
    
    pdf.set_font("Arial", "", 11)
    pdf.set_x(10) 
    pdf.multi_cell(190, 5, "The clear demarcation provided by this hybrid model is critical for pre-surgical planning (resection feasibility) and radiation therapy dose planning. The estimated size directly impacts surgical approach and prognosis.", 0)
    
    pdf.set_font("Arial", "B", 11)
    pdf.set_x(10) 
    pdf.multi_cell(190, 5, "Prognosis and Monitoring Plan:", 0) 
    
    pdf.set_font("Arial", "", 11)
    pdf.set_x(10) 
    pdf.multi_cell(190, 5, "This report serves as a technical analysis. Prognosis depends on histological confirmation. A monitoring plan with repeat MRI scans (e.g., 3-6 month intervals) is standard to assess recurrence or treatment response. Consult a Neuro-Oncology specialist for definitive treatment recommendations.")
    
    # Final return
    return bytes(pdf.output(dest='S'))