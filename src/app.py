# # src/app.py - FINAL CORRECTED WORKFLOW (KeyError Fix)
import streamlit as st
import tensorflow as tf
from streamlit_image_comparison import image_comparison
import numpy as np
from PIL import Image
from io import BytesIO
import os
import sys
from datetime import datetime

# --- ENVIRONMENT FIX: Add project root to path for Streamlit to find 'src' ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# --- Use the absolute import path: src.utils ---
from src.utils import ( 
    create_overlay_image, 
    predict_and_process, 
    generate_pdf_report,
    dice_coefficient, 
    iou_score,       
    MODEL_PATH,
    get_hybrid_model_inputs,
    watershed_from_array
)


# --- Load Model Function (Module 6 & 7 Backend) ---
@st.cache_resource
def load_segmentation_model(path):
    try:
        model = tf.keras.models.load_model(
            path,
            custom_objects={'dice_coefficient': dice_coefficient, 'iou_score': iou_score},
            compile=False 
        )
        return model
    except Exception as e:
        st.error(f"Error loading model from {path}. Please check the file path and custom_objects in utils.py. Error: {e}")
        return None

# Load the single hybrid model for the main analysis
HYBRID_MODEL = load_segmentation_model(MODEL_PATH)


# --- Streamlit UI Components ---

def display_input_form():
    """Displays the patient input form and file uploader."""
    st.title("🧠 **AI-Powered Brain Tumor Analysis Tool**")
    st.markdown("<p style='font-size: 1.2rem; color: #888888;'>Instant Segmentation, Volumetrics, and Clinical Decision Support</p>", unsafe_allow_html=True)
    st.markdown("---")

    st.header("Patient Data & MRI Upload")
    
    # Use a form to group inputs and control submission
    with st.form("patient_data_form"):
        st.subheader("Patient Demographics")
        col_dem1, col_dem2, col_dem3 = st.columns(3)
        
        with col_dem1:
            patient_name = st.text_input("Patient Name", key="patient_name_input", help="Used in the final report.")
        with col_dem2:
            patient_age = st.text_input("Age", key="patient_age_input", help="Used in the final report.")
        with col_dem3:
            patient_id = st.text_input("Patient Contact No.", key="patient_id_input", help="Optional identifier.")
            
        st.markdown("---")
        st.subheader("MRI Image Upload")
        
        # File Uploader
        uploaded_file = st.file_uploader("Upload Brain MRI Slice (PNG/JPG)", type=["png", "jpg", "jpeg"], key="main_uploader_form")
        
        submitted = st.form_submit_button("Start Analysis")

        if submitted:
            if not patient_name or not patient_age:
                st.error("Please enter Patient Name and Age to proceed.")
            elif not uploaded_file:
                st.error("Please upload an MRI image slice to proceed.")
            else:
                # Store data in session state and trigger analysis
                st.session_state['patient_data'] = {
                    'name': patient_name,
                    'age': patient_age,
                    'id': patient_id,
                }
                st.session_state['uploaded_file'] = uploaded_file
                st.session_state['analysis_complete'] = True # Set flag to true
                st.rerun() # FIX: Using st.rerun()

# --- Reverted and Corrected Display Functions ---

def display_visualization_tab(processed_img_array, segmented_img_array):
    """Tab 1: Interactive Slider in small, contained view."""
    st.markdown("## 🔬 Tumor Boundary Visualization")
    st.info("Use the slider below to precisely compare the model's segmented boundary (Red Overlay) against the raw MRI image. This is crucial for verifying surgical margins.")
    
    col_vis, col_preview = st.columns([3, 1])
    
    with col_vis:
        st.subheader("Interactive Segmentation Output")
        
        original_pil_rgb = Image.fromarray((processed_img_array.squeeze() * 255).astype(np.uint8)).convert("RGB")
        segmented_pil = Image.fromarray(segmented_img_array)
        
        image_comparison(
            img1=original_pil_rgb, 
            img2=segmented_pil,
            label1="Original MRI Slice",
            label2="Segmented Tumor",
            width=500, # Reduced width
            show_labels=True
        )
        st.caption("Image displayed is resized to 128x128 resolution for model input.")
        
    with col_preview:
        st.subheader("Output Preview")
        st.image(segmented_img_array, caption="Hybrid Segmentation Output", width='stretch')


def display_analysis_tab(size_metrics, tumor_stage, tumor_location, confidence_score, uploaded_file, processed_img_array, segmented_img_array):
    """Tab 2: Clinical Decision Support and Report Download (Uses patient_data from state)."""
    
    patient_data = st.session_state.get('patient_data', {}) # Get patient data
    
    st.markdown("## 📝 Clinical Analysis & Planning")
    st.info("Review the AI-generated risk assessment and download the final comprehensive PDF report to share with the patient or include in the clinical chart.")
    
    col_decision, col_report_summary = st.columns([4, 2]) 
    
    with col_decision:
        st.subheader("Risk Assessment & Treatment Implications")
        
        if "Stage IV" in tumor_stage or "Stage III" in tumor_stage:
            st.error("🚨 HIGH RISK FINDING: Consistent with high-grade pathology (WHO Grade III/IV).")
            st.markdown(f"**Est. Grade:** <span style='color:red; font-weight:bold;'>{tumor_stage}</span>", unsafe_allow_html=True)
            st.markdown("""
            * **Primary Recommendation:** Immediate Neuro-Oncology referral for molecular confirmation and definitive treatment planning.
            * **Surgical Strategy:** Segmentation data supports planning for **Maximum Safe Resection (MSR)**, with clear boundaries aiding neuronavigation.
            * **Adjuvant Therapy:** Highly likely requires concurrent **Radiotherapy and Chemotherapy** (e.g., Temozolomide).
            * **Monitoring:** Intensive follow-up with repeat MRI (e.g., 8-12 weeks post-treatment).
            """)
        else:
            st.warning("ℹ️ MODERATE RISK FINDING: Consistent with lower-grade pathology (WHO Grade I/II).")
            st.markdown(f"**Est. Grade:** <span style='color:orange; font-weight:bold;'>{tumor_stage}</span>", unsafe_allow_html=True)
            st.markdown("""
            * **Primary Recommendation:** Histological confirmation (biopsy) is mandatory. The decision between observation or immediate intervention is crucial.
            * **Surgical Strategy:** Evaluate the need for total vs. subtotal resection based on **functional mapping** (if near eloquent areas). The clear boundaries ensure accurate planning.
            * **Monitoring:** Schedule repeat MRI scans (e.g., 3-6 months) to assess **tumor growth kinetics** and predict transformation risk.
            """)
        
        # Methodology details (non-intrusive)
        with st.expander("⚙️ System Technical Details (For Clinician Verification)"):
            st.markdown("""
            The segmentation used a **2-Input Hybrid U-Net** model (MRI + Watershed mask). This technique is validated to **reduce false positives** and **increase Dice Score fidelity**. The analysis time is typically under 5 seconds per slice.
            """)

    with col_report_summary:
        st.subheader("Report & Export Options")
        
        # Location Box (Clean Alignment)
        st.markdown(f'**Estimated Tumor Location:**')
        st.caption("Derived from mask centroid calculation (X/Y coordinates) and anatomical quadrant mapping.")
        st.markdown(f'<div style="background-color: #f0f2f6; padding: 10px; border-radius: 5px; margin-bottom: 20px; font-weight: bold; color: #4682B4;">{tumor_location}</div>', unsafe_allow_html=True)


        # Report Download Logic
        original_img_buffer = BytesIO()
        Image.fromarray((processed_img_array.squeeze() * 255).astype(np.uint8)).convert("RGB").save(original_img_buffer, format="PNG")
        
        segmented_img_buffer = BytesIO()
        Image.fromarray(segmented_img_array).save(segmented_img_buffer, format="PNG")
        
        # NOTE: Passing patient_data to the PDF function
        pdf_bytes = generate_pdf_report(
            original_img_buffer,
            segmented_img_buffer,
            size_metrics,
            tumor_stage,
            confidence_score,
            tumor_location,
            st.session_state.get('patient_data', {}) # Pass data from state
        )

        # st.button(
        #     label="⬇️ Download Clinical Report (PDF)",
        #     type="primary",
        #     use_container_width=True
        # )

        st.download_button(
            label="⬇️ Download Clinical Report (PDF)",
            data=pdf_bytes,
            file_name=f"Report_{st.session_state.get('patient_data', {}).get('name', 'Patient')}_{datetime.now().strftime('%Y%m%d')}.pdf",
            mime="application/pdf",
            type="primary",
            width='stretch'
        )


def display_metrics_tab(confidence_score, size_metrics, tumor_stage):
    """Tab 3: Detailed numeric metrics highlighted."""
    st.markdown("## 📊 Quantitative Metrics Review")
    st.info("All quantitative data derived from the segmented mask.")
    
    # Confidence Metric (Highly Highlighted)
    conf_color = "green" if confidence_score > 90 else "orange" if confidence_score > 70 else "red"
    st.markdown(f'<div style="background-color: #e0f7fa; padding: 20px; border-radius: 10px; text-align: center;">'
                f'<p style="font-size: 1.2rem; color: #00796b; margin-bottom: 5px;">AI Segmentation Confidence</p>'
                f'<p style="font-size: 4rem; font-weight: bold; color: {conf_color}; margin-top: 0px;">{confidence_score:.2f}%</p>'
                '</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Detailed Metrics
    st.subheader("Detailed Tumor Quantification")
    
    col_v, col_d, col_s = st.columns(3)
    
    with col_v:
        st.markdown(f'<div style="background-color: #fff3e0; padding: 15px; border-radius: 10px;">'
                    f'<p style="font-size: 1rem; color: #e65100;">Estimated Volume</p>'
                    f'<p style="font-size: 2.2rem; font-weight: bold; margin-top: 0px;">{size_metrics["Volume (Approx.)"]}</p>'
                    '</div>', unsafe_allow_html=True)
    with col_d:
        st.markdown(f'<div style="background-color: #e8f5e9; padding: 15px; border-radius: 10px;">'
                    f'<p style="font-size: 1rem; color: #388e3c;">Max Diameter</p>'
                    f'<p style="font-size: 2.2rem; font-weight: bold; margin-top: 0px;">{size_metrics["Max Diameter (Approx.)"]}</p>'
                    '</div>', unsafe_allow_html=True)
    with col_s:
        st.markdown(f'<div style="background-color: #fce4ec; padding: 15px; border-radius: 10px;">'
                    f'<p style="font-size: 1rem; color: #c2185b;">Est. WHO Grade</p>'
                    f'<p style="font-size: 2.2rem; font-weight: bold; margin-top: 0px;">{tumor_stage}</p>'
                    '</div>', unsafe_allow_html=True)


def main():
    st.set_page_config(
        page_title="🧠 Efficient Brain Tumor Segmentation", 
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Check if analysis has been run
    if st.session_state.get('analysis_complete', False):
        # --- UI FOR RESULTS ---
        st.title("🧠 **AI-Powered Brain Tumor Analysis Tool**")
        st.markdown("<p style='font-size: 1.2rem; color: #888888;'>Instant Segmentation, Volumetrics, and Clinical Decision Support</p>", unsafe_allow_html=True)
        
        tab_vis, tab_analysis, tab_metrics = st.tabs(["✨ Visualization", "📝 Analysis & Report", "📊 Metrics Detail"])
        
        # Rerunning the full analysis pipeline and storage on every load is crucial 
        # for stability, but we must ensure the required inputs exist.
        if st.session_state.get('uploaded_file') and st.session_state.get('patient_data'):
            
            uploaded_file = st.session_state['uploaded_file']
            
            try:
                # 1. Pipeline Execution
                processed_img_array, model_inputs, watershed_mask_array = get_hybrid_model_inputs(uploaded_file)
                hybrid_mask, confidence_score, size_metrics, tumor_stage, tumor_location = predict_and_process(HYBRID_MODEL, model_inputs)
                segmented_img_array = create_overlay_image(processed_img_array, hybrid_mask)
                
                # 2. Store results (Updating the existing dictionary)
                st.session_state['analysis_results'] = {
                    'processed_img_array': processed_img_array,
                    'segmented_img_array': segmented_img_array,
                    'confidence_score': confidence_score,
                    'size_metrics': size_metrics,
                    'tumor_stage': tumor_stage,
                    'tumor_location': tumor_location,
                    'uploaded_file': uploaded_file
                }
                results = st.session_state['analysis_results'] # Safe access now
            
            except Exception as e:
                st.error(f"Analysis failed during processing. Please try a different image. Error: {e}")
                st.session_state['analysis_complete'] = False
                st.rerun()
                return

        else:
            # If analysis_complete is true but inputs are gone (e.g., cached session state), reset.
            st.session_state['analysis_complete'] = False
            st.warning("Session data lost. Please re-enter patient data.")
            st.rerun()
            return
            
        # 3. Display Results
        with tab_vis:
            display_visualization_tab(
                results['processed_img_array'], 
                results['segmented_img_array']
            )
        
        with tab_analysis:
            display_analysis_tab(
                results['size_metrics'], 
                results['tumor_stage'], 
                results['tumor_location'],
                results['confidence_score'],
                results['uploaded_file'],
                results['processed_img_array'],
                results['segmented_img_array']
            )
        
        with tab_metrics:
            display_metrics_tab(
                results['confidence_score'], 
                results['size_metrics'], 
                results['tumor_stage']
            )
        
        # Button to start a new analysis
        if st.button("⬅️ Start New Analysis for New Patient", type="secondary"):
            st.session_state.clear()
            st.rerun() # FIX: Using st.rerun()

    else:
        # --- UI FOR INPUT FORM ---
        display_input_form()


if __name__ == "__main__":
    # Initialize all required session state keys to prevent KeyErrors
    if 'analysis_complete' not in st.session_state:
        st.session_state['analysis_complete'] = False
    if 'uploaded_file' not in st.session_state:
        st.session_state['uploaded_file'] = None
    if 'patient_data' not in st.session_state:
        st.session_state['patient_data'] = {}
    # FIX: Initialize 'analysis_results' to ensure it always exists before the results loop
    if 'analysis_results' not in st.session_state:
        st.session_state['analysis_results'] = {}
        
    main()

# src/app.py
# import streamlit as st
# import tensorflow as tf
# from streamlit_image_comparison import image_comparison
# import numpy as np
# from PIL import Image
# from io import BytesIO
# import os
# import sys
# from datetime import datetime

# # ---------------------------------------------------------
# # ENV FIX
# # ---------------------------------------------------------
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# from src.utils import (
#     create_overlay_image,
#     predict_and_process,
#     generate_pdf_report,
#     dice_coefficient,
#     iou_score,
#     MODEL_PATH,
#     get_hybrid_model_inputs
# )

# # ---------------------------------------------------------
# # PAGE CONFIG
# # ---------------------------------------------------------
# st.set_page_config(
#     page_title="NeuroAI Dashboard",
#     layout="wide",
#     initial_sidebar_state="expanded"
# )

# # ---------------------------------------------------------
# # CUSTOM CSS
# # ---------------------------------------------------------
# def inject_css():
#     st.markdown("""
#     <style>
#     .block-container {
#         padding: 1.5rem 2.5rem;
#         background-color: #F9FAFB;
#     }

#     .card {
#         background: white;
#         padding: 1.4rem;
#         border-radius: 14px;
#         box-shadow: 0 8px 24px rgba(0,0,0,0.06);
#         margin-bottom: 1.2rem;
#     }

#     .kpi-label {
#         font-size: 0.9rem;
#         color: #6B7280;
#     }

#     .kpi-value {
#         font-size: 2.4rem;
#         font-weight: 700;
#         color: #4F46E5;
#     }

#     .section-title {
#         font-size: 1.15rem;
#         font-weight: 600;
#         margin-bottom: 0.8rem;
#     }
#     </style>
#     """, unsafe_allow_html=True)

# inject_css()

# # ---------------------------------------------------------
# # LOAD MODEL
# # ---------------------------------------------------------
# @st.cache_resource
# def load_model():
#     return tf.keras.models.load_model(
#         MODEL_PATH,
#         custom_objects={'dice_coefficient': dice_coefficient, 'iou_score': iou_score},
#         compile=False
#     )

# MODEL = load_model()

# # ---------------------------------------------------------
# # SESSION STATE INIT
# # ---------------------------------------------------------
# defaults = {
#     "analysis_complete": False,
#     "uploaded_file": None,
#     "patient_data": {},
#     "analysis_results": {}
# }
# for k, v in defaults.items():
#     if k not in st.session_state:
#         st.session_state[k] = v

# # ---------------------------------------------------------
# # TOP NAV BAR (ALWAYS VISIBLE)
# # ---------------------------------------------------------
# nav_l, nav_r = st.columns([6, 1])

# with nav_l:
#     st.markdown("## 🧠 Brain Tumor Analysis Dashboard")

# with nav_r:
#     if st.button("➕ New Patient", use_container_width=True):
#         st.session_state.clear()
#         st.rerun()

# st.markdown("---")

# # ---------------------------------------------------------
# # SIDEBAR NAVIGATION
# # ---------------------------------------------------------
# with st.sidebar:
#     st.markdown("## 🧠 NeuroAI")
#     st.caption("Clinical Decision Support")

#     page = st.radio(
#         "Navigation",
#         [
#             "📊 Overview",
#             "🔬 Segmentation Viewer",
#             "📝 Clinical Summary",
#             "📈 Metrics"
#         ]
#     )

#     st.markdown("---")
#     st.caption("© 2026 NeuroAI")

# # ---------------------------------------------------------
# # PATIENT INTAKE (FIRST TIME ONLY)
# # ---------------------------------------------------------
# if not st.session_state.analysis_complete:

#     st.markdown("### 🧾 Patient Intake")

#     with st.form("patient_form"):
#         c1, c2, c3 = st.columns(3)

#         with c1:
#             name = st.text_input("Patient Name")
#         with c2:
#             age = st.text_input("Age")
#         with c3:
#             contact = st.text_input("Contact No.")

#         uploaded_file = st.file_uploader(
#             "Upload Brain MRI (PNG/JPG)",
#             type=["png", "jpg", "jpeg"]
#         )

#         submitted = st.form_submit_button("🚀 Start Analysis")

#     if submitted:
#         if not name or not age or not uploaded_file:
#             st.error("Please complete all required fields.")
#         else:
#             st.session_state.patient_data = {
#                 "name": name,
#                 "age": age,
#                 "id": contact
#             }
#             st.session_state.uploaded_file = uploaded_file
#             st.session_state.analysis_complete = True
#             st.rerun()

#     st.stop()

# # ---------------------------------------------------------
# # RUN MODEL ONCE
# # ---------------------------------------------------------
# if not st.session_state.analysis_results:
#     processed_img, model_inputs, _ = get_hybrid_model_inputs(st.session_state.uploaded_file)
#     mask, confidence, metrics, stage, location = predict_and_process(MODEL, model_inputs)
#     overlay = create_overlay_image(processed_img, mask)

#     st.session_state.analysis_results = {
#         "processed_img": processed_img,
#         "overlay": overlay,
#         "confidence": confidence,
#         "metrics": metrics,
#         "stage": stage,
#         "location": location
#     }

# results = st.session_state.analysis_results

# # ---------------------------------------------------------
# # 📊 OVERVIEW PAGE
# # ---------------------------------------------------------
# if page == "📊 Overview":

#     k1, k2, k3 = st.columns(3)

#     with k1:
#         st.markdown(f"""
#         <div class="card">
#             <div class="kpi-label">AI Confidence</div>
#             <div class="kpi-value">{results['confidence']:.1f}%</div>
#         </div>
#         """, unsafe_allow_html=True)

#     with k2:
#         st.markdown(f"""
#         <div class="card">
#             <div class="kpi-label">Tumor Volume</div>
#             <div class="kpi-value">{results['metrics']['Volume (Approx.)']}</div>
#         </div>
#         """, unsafe_allow_html=True)

#     with k3:
#         st.markdown(f"""
#         <div class="card">
#             <div class="kpi-label">Tumor Stage</div>
#             <div class="kpi-value">{results['stage'].split()[0]}</div>
#         </div>
#         """, unsafe_allow_html=True)

# # ---------------------------------------------------------
# # 🔬 SEGMENTATION VIEWER
# # ---------------------------------------------------------
# elif page == "🔬 Segmentation Viewer":

#     st.markdown('<div class="card">', unsafe_allow_html=True)
#     st.markdown('<div class="section-title">Tumor Segmentation Comparison</div>', unsafe_allow_html=True)

#     original = Image.fromarray(
#         (results["processed_img"].squeeze() * 255).astype(np.uint8)
#     ).convert("RGB")

#     segmented = Image.fromarray(results["overlay"])

#     image_comparison(
#         img1=original,
#         img2=segmented,
#         label1="Original MRI",
#         label2="Segmented Tumor",
#         width=700
#     )

#     st.markdown('</div>', unsafe_allow_html=True)

# # ---------------------------------------------------------
# # 📝 CLINICAL SUMMARY
# # ---------------------------------------------------------
# elif page == "📝 Clinical Summary":

#     st.markdown('<div class="card">', unsafe_allow_html=True)
#     st.markdown('<div class="section-title">Clinical Summary</div>', unsafe_allow_html=True)

#     st.write(f"**Patient Name:** {st.session_state.patient_data['name']}")
#     st.write(f"**Age:** {st.session_state.patient_data['age']}")
#     st.write(f"**Tumor Location:** {results['location']}")
#     st.write(f"**WHO Stage:** {results['stage']}")

#     buf_orig, buf_seg = BytesIO(), BytesIO()
#     original = Image.fromarray(
#         (results["processed_img"].squeeze() * 255).astype(np.uint8)
#     ).convert("RGB")
#     original.save(buf_orig, format="PNG")
#     Image.fromarray(results["overlay"]).save(buf_seg, format="PNG")

#     pdf = generate_pdf_report(
#         buf_orig,
#         buf_seg,
#         results["metrics"],
#         results["stage"],
#         results["confidence"],
#         results["location"],
#         st.session_state.patient_data
#     )

#     st.download_button(
#         "⬇ Download Clinical Report (PDF)",
#         data=pdf,
#         file_name="Brain_Tumor_Report.pdf",
#         mime="application/pdf",
#         use_container_width=True
#     )

#     st.markdown('</div>', unsafe_allow_html=True)

# # ---------------------------------------------------------
# # 📈 METRICS PAGE
# # ---------------------------------------------------------
# elif page == "📈 Metrics":

#     m1, m2, m3 = st.columns(3)

#     with m1:
#         st.markdown(f"""
#         <div class="card">
#             <div class="kpi-label">Volume</div>
#             <div class="kpi-value">{results['metrics']['Volume (Approx.)']}</div>
#         </div>
#         """, unsafe_allow_html=True)

#     with m2:
#         st.markdown(f"""
#         <div class="card">
#             <div class="kpi-label">Max Diameter</div>
#             <div class="kpi-value">{results['metrics']['Max Diameter (Approx.)']}</div>
#         </div>
#         """, unsafe_allow_html=True)

#     with m3:
#         st.markdown(f"""
#         <div class="card">
#             <div class="kpi-label">AI Confidence</div>
#             <div class="kpi-value">{results['confidence']:.2f}%</div>
#         </div>
#         """, unsafe_allow_html=True)
