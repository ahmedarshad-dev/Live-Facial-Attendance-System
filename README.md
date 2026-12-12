# Automated Attendance via Face Recognition

**Course:** Artificial Intelligence (BSCS 5)  
**Institution:** Bahria University, Lahore Campus

## Group Members
- Abdul Rafey (`03-134242-004`)
- Abdullah Bashir (`03-134242-009`)
- Muhammad Ahmed Ashrad (`03-134242-048`)

---

## Project Files
- `app.py` — Streamlit web interface with live webcam attendance, class photo upload, student enrollment, teacher admin panel, and privacy controls.
- `src/config.py` — Central paths, similarity thresholds, retention defaults, and liveness settings.
- `src/recognition.py` — CPU-friendly face detection (`MTCNN`) and 512-D face embedding matching (`InceptionResnetV1`).
- `src/liveness.py` — Dual anti-spoofing module (Strategy A: MediaPipe blink/head-turn, Strategy B: LBP/FFT/color texture analysis, and Cascaded mode).
- `src/database.py` — Local SQLite database storing Fernet-encrypted biometric templates, attendance records, and audit logs.
- `src/evaluate.py` — Offline evaluation script for FAR/FRR/EER, open-set recognition, anti-spoofing (APCER/BPCER/ACER), and report plots.
- `requirements.txt` — Python packages required to run the project.

---

## How to Setup & Run (Windows PowerShell)

 unzip src than follow these steps
 
1. **Create a virtual environment:**
   ```powershell
   python -m venv .venv
   ```

2. **Install dependencies:**
   ```powershell
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```

3. **Run the Streamlit web application:**
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```

4. **(Optional) Run offline evaluation & generate plots:**
   ```powershell
   .\.venv\Scripts\python.exe -m src.evaluate --dataset-dir dataset
   ```
