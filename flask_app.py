from flask import Flask, request, jsonify
from datetime import datetime
import numpy as np
import joblib
import tensorflow as tf
import collections
import cv2
import json
import os
from inference_sdk import InferenceHTTPClient

app = Flask(__name__)

# Load saved models and scaler
scaler = joblib.load('data_scaler.joblib')
lstm_model = tf.keras.models.load_model('lstm_model.keras')
tcn_kan_model = tf.keras.models.load_model('tcn_kan_model.keras')
try:
    rf_model = joblib.load('rf_environmental_model.joblib')
except:
    rf_model = None

# Initialize Roboflow Vision Client
ROBOFLOW_API_KEY = os.getenv('ROBOFLOW_API_KEY', 'YOUR_API_KEY')
client = InferenceHTTPClient(api_url='https://serverless.roboflow.com', api_key=ROBOFLOW_API_KEY)
TARGET_MODEL_ID = 'shubhangini-sharma/apple-cold-storage-cv-6-yolo26n-t1'

CSI_MAP = {
    'Apple_Fresh': {'csi': '0', 'days': 15.0},
    'Apple_Slight_Spoil': {'csi': '2', 'days': 7.0},
    'Apple_Mod_Spoil': {'csi': '3-8', 'days': 3.0},
    'Apple_Severe_Spoil': {'csi': '8-10', 'days': 1.0}
}

# Sliding window buffer to accumulate the 70-second sequence (sampled at 1 Hz)
sensor_history = collections.deque(maxlen=70)

def calibrate_sensor_data(mq3_raw, mq5_raw):
    # Convert analog readings (0-1023) to calibrated ethylene and h2s concentrations
    ethylene_ppm = (mq3_raw / 1023.0) * 5.0
    h2s_ppm = (mq5_raw / 1023.0) * 2.0
    return float(ethylene_ppm), float(h2s_ppm)

@app.route('/sensor', methods=['POST'])
def receive_sensor_data():
    # We accept form data to handle both file uploads and json fields in a single request
    mq3_val = request.form.get('mq3_raw')
    mq5_val = request.form.get('mq5_raw')
    temperature_val = request.form.get('temperature')
    humidity_val = request.form.get('humidity')

    # Fallback to JSON if not submitted via form
    if mq3_val is None:
        data = request.get_json() or {}
        mq3 = data.get('mq3_raw')
        mq5 = data.get('mq5_raw')
        temperature = data.get('temperature')
        humidity = data.get('humidity')
    else:
        mq3 = float(mq3_val)
        mq5 = float(mq5_val)
        temperature = float(temperature_val) if temperature_val else None
        humidity = float(humidity_val) if humidity_val else None

    if mq3 is None or mq5 is None:
        return jsonify({'error': 'Missing raw gas readings (mq3_raw/mq5_raw)'}), 400

    # 1. Calibrate raw readings
    eth_ppm, h2s_ppm = calibrate_sensor_data(mq3, mq5)
    sensor_history.append([eth_ppm, h2s_ppm])

    # 2. Sequence bootstrap matching for 70 seconds
    if len(sensor_history) < 70:
        temp_seq = list(sensor_history) + [[eth_ppm, h2s_ppm]] * (70 - len(sensor_history))
    else:
        temp_seq = list(sensor_history)

    # 3. Predict via deep temporal models
    seq_array = np.array(temp_seq, dtype=np.float32)
    seq_scaled = scaler.transform(seq_array.reshape(-1, 2)).reshape(1, 70, 2)
    p_lstm = float(lstm_model.predict(seq_scaled, verbose=0).flatten()[0])
    p_tcn_kan = float(tcn_kan_model.predict(seq_scaled, verbose=0).flatten()[0])
    fused_sensor_days = 0.6 * p_lstm + 0.4 * p_tcn_kan

    # 4. Handle Visual RGB Image from Raspberry Pi Module
    visual_stage = 'Apple_Fresh'
    image_file = request.files.get('image')
    if image_file:
        # Read image directly into OpenCV memory matrix avoiding SD write latency
        file_bytes = np.frombuffer(image_file.read(), np.uint8)
        cv_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        try:
            res = client.infer(cv_img, model_id=TARGET_MODEL_ID)
            preds = res.get('predictions', [])
            if preds:
                visual_stage = preds[0].get('class', 'Apple_Fresh')
        except Exception as e:
            print(f'Roboflow inference failed: {e}')

    # 5. Hybrid CSI Override Execution
    vis_info = CSI_MAP.get(visual_stage, {'csi': '0', 'days': 15.0})
    vis_days = vis_info['days']
    csi_val = vis_info['csi']

    final_shelf_life = fused_sensor_days
    if visual_stage == 'Apple_Fresh' and fused_sensor_days < vis_days:
        final_shelf_life = fused_sensor_days
    else:
        final_shelf_life = vis_days

    alert_status = 'Normal' if final_shelf_life > 3.0 else 'CRITICAL SPOILAGE ALERT'

    return jsonify({
        'status': 'processed',
        'time': datetime.now().isoformat(),
        'visual_stage': visual_stage,
        'csi_range': csi_val,
        'predictions': {
            'lstm_days': round(p_lstm, 2),
            'tcn_kan_days': round(p_tcn_kan, 2),
            'fused_shelf_life_days': round(final_shelf_life, 2)
        },
        'alert_status': alert_status
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)