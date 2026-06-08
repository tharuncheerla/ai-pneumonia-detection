from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
import os
import io
import uuid
from datetime import datetime
from PIL import Image

# Add ML directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'ml')))
from inference import PredictionEngine

app = Flask(__name__)
# Enable CORS for frontend integration
CORS(app)

# Initialize the robust prediction engine
engine = PredictionEngine()

@app.route('/', methods=['GET'])
def index():
    return jsonify({
        "status": "online",
        "message": "AI Pneumonia Detection Flask API is running.",
        "version": "1.0.0"
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        # 1. Retrieve Data from Multipart Form
        name = request.form.get("name", "Unknown Patient")
        age = request.form.get("age", "")
        gender = request.form.get("gender", "")
        symptoms = request.form.get("symptoms", "")
        
        # 2. Retrieve Files
        if 'xray_image' not in request.files or 'ct_image' not in request.files:
            return jsonify({"error": "Missing image files (xray_image and ct_image required)"}), 400
            
        xray_file = request.files['xray_image']
        ct_file = request.files['ct_image']
        
        xray_bytes = xray_file.read()
        ct_bytes = ct_file.read()
        
        # 3. Perform AI Inference
        # This handles: Preprocessing -> Ensemble Pred -> Grad-CAM -> Report Gen
        prediction_results = engine.predict(xray_bytes, ct_bytes)
        
        # 4. Construct Structured Diagnostic Report
        # This matches the user's requirement for a reliable report.
        report_id = str(uuid.uuid4())[:8].upper()
        
        # Calculate Risk Level based on confidence
        conf = prediction_results["confidence"]
        is_pneumonia = "PNEUMONIA" in prediction_results["final_diagnosis"].upper()
        
        if not is_pneumonia:
            risk_level = "LOW"
        elif conf > 85.0:
            risk_level = "HIGH (Immediate Clinical Intervention Required)"
        elif conf > 65.0:
            risk_level = "MEDIUM (Follow-up Scan Recommended)"
        else:
            risk_level = "LOW (Observation Advised)"

        record_data = {
            "PatientID": f"REP-{report_id}",
            "DateTime": datetime.now().isoformat(),
            "Name": name,
            "Age": age,
            "Gender": gender,
            "Symptoms": symptoms,
            "FinalDiagnosis": prediction_results["final_diagnosis"],
            "ConfidenceScore": float(prediction_results["confidence"]),
            "BestModel": prediction_results["best_model"],
            "Predictions": prediction_results["models"],
            "RiskLevel": risk_level,
            "ClinicalFindings": prediction_results["clinical_details"]["findings"],
            "QuadrantDensities": prediction_results["clinical_details"]["quadrant_densities"]
        }
        
        return jsonify({
            "success": True,
            "patient_record": record_data,
            "heatmap": prediction_results["heatmap_base64"]
        })
        
    except ValueError as ve:
        # Handles validation errors (e.g. invalid medical image)
        return jsonify({"success": False, "error": str(ve)}), 400
    except Exception as e:
        print(f"Server Error: {str(e)}")
        return jsonify({"success": False, "error": "Internal diagnostic failure. Please check image quality."}), 500

if __name__ == '__main__':
    # Flask port 3000
    print("🚀 Starting AI Pneumonia Detection System (Flask Backend)...")
    app.run(host='0.0.0.0', port=3000, debug=True)
