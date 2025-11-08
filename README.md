# 🧠 A Multimodal AI Framework for Real-Time Mental Health Monitoring Using Facial, Voice, and Text Emotion Recognition

### 📍 Overview
This project is a **Python-based real-time multimodal AI framework** that detects and monitors mental health conditions through **facial expressions**, **voice tone**, and **text sentiment**.  
It leverages **deep learning models** for each input modality and performs **cross-modal fusion** to evaluate a user’s emotional and mental health state dynamically.  
The system is deployed via an **interactive Streamlit dashboard**, enabling live visualization, risk assessment, and personalized emotional insights.

---

## 🚀 Key Features
- 🎥 **Facial Analysis**: Detects micro-expressions using `OpenCV` and `MobileNet/EfficientNet`.
- 🎤 **Voice Emotion Recognition**: Analyzes tone, pitch, and rhythm with `Wav2Vec2.0` and `CNN-LSTM`.
- 💬 **Text Sentiment Analysis**: Processes speech or typed input using `DistilBERT` for advanced NLP-based emotion intent detection.
- 🧩 **Multimodal Fusion**: Combines outputs from all three modalities via attention-based fusion to produce a unified emotional risk score.
- 📊 **Real-Time Dashboard**: Built with `Streamlit` and `Plotly`, showing live metrics, emotion trends, risk graphs, and alerts.
- 🔐 **Privacy-Focused**: All processing is performed on-device with optional encryption (`AES-256`) for saved data.
- 🧠 **Advanced Mental State Detection**: Detects 10 mental states such as depression, anxiety, panic, PTSD, OCD, and others.
- 🧾 **Session Analytics**: Tracks risk progression over time with heatmaps, radar plots, and AI-generated recommendations.

---

## ⚙️ Tech Stack
| Category | Tools / Libraries |
|-----------|-------------------|
| **Frontend / Dashboard** | Streamlit, Plotly, Plotly Graph Objects |
| **Backend** | Python 3.10+, FastAPI (optional for API) |
| **Computer Vision** | OpenCV, Mediapipe, NumPy |
| **Speech Analysis** | Librosa, Torchaudio, Wav2Vec2.0 |
| **Natural Language Processing** | DistilBERT (Transformers), NLTK, TextBlob |
| **AI Models** | CNN, LSTM, MLP, Attention-based Fusion |
| **Utilities** | Pandas, Deque, Time, IO, AES Encryption |

---
## 🧱 Installation

### 1️⃣ Clone this Repository
```bash

git clone https://github.com/Abhinav-sbhat/Mindfull-sense.git
```


Run the Application
```bash

streamlit run app.py
```


📂 Project Root
│
├── app.py             # Main Streamlit dashboard
├── analyzers/
│   ├── facial_analyzer.py
│   ├── voice_analyzer.py
│   ├── text_analyzer.py
│
├── fusion/
│   └── multimodal_fusion.py
│
├── utils/
│   ├── encryption.py
│   ├── mental_health_classifier.py
│
├── data/                      # Optional dataset folder
├── models/                    # Pre-trained models / weights
├── requirements.txt
└── README.md
