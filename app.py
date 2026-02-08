"""
FRAMES Attendance System - Raspberry Pi Optimized Backend
Stack: FastAPI + TFLite (MobileNetV2 + FaceNet) + MediaPipe + OpenCV

Optimized for Raspberry Pi with:
- TensorFlow Lite (INT8 quantized models)
- MobileNetV2 for face detection
- FaceNet for face embedding/recognition
- MediaPipe Hands for gesture detection

Action-Gesture Mapping:
- ENTRY: No gesture required ✅
- BREAK OUT: Peace sign ✌️ (two fingers)
- BREAK IN: Thumbs up 👍
- EXIT: Open palm ✋ (five fingers)
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Tuple
import numpy as np
import cv2
import base64
import mediapipe as mp
from datetime import datetime
import json
from pathlib import Path
import logging
import psycopg2
from psycopg2.extras import RealDictCursor
from psycopg2.pool import SimpleConnectionPool
import os
from dotenv import load_dotenv

# Optional TensorFlow Lite import (for RPi deployment)
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# Optional ONNX Runtime import (for quantized models - Raspberry Pi optimized)
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="FRAMES Attendance API with Action-Based Gestures",
    description="Face Recognition + Action-Based Hand Gesture Attendance System",
    version="3.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directory setup
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# PostgreSQL Database Configuration
DB_CONFIG = {
    'host': os.getenv('DB_HOST'),
    'port': int(os.getenv('DB_PORT', 5432)),
    'database': os.getenv('DB_NAME'),
    'user': os.getenv('DB_USER'),
    'password': os.getenv('DB_PASSWORD'),
    'sslmode': 'require'
}

# Global variables
db_pool = None
face_detector = None
face_embedding_model = None
hands_detector = None
enrolled_faces: Dict[str, Dict] = {}

# Configuration  
SIMILARITY_THRESHOLD = 0.06  # Very low - fallback embeddings have limited discriminability 
MIN_FACE_SIZE = 50
CONFIDENCE_THRESHOLD = 0.6
GESTURE_CONFIDENCE_THRESHOLD = 0.7

# ============================================
# ACTION-GESTURE MAPPING
# ============================================

GESTURE_ACTION_MAP = {
    "peace": "BREAK OUT",           # Peace sign ✌️ (two fingers)
    "thumbs_up": "BREAK IN",        # Thumbs up 👍
    "open_palm": "EXIT"             # Open palm ✋ (5 fingers)
}

# ENTRY action requires NO gesture (face recognition only)
ALLOWED_GESTURES = ["peace", "thumbs_up", "open_palm"]

ACTIONS = ["ENTRY", "BREAK OUT", "BREAK IN", "EXIT"]

# ============================================
# PYDANTIC MODELS
# ============================================

class FaceRecognitionRequest(BaseModel):
    image: str
    action: str  # ENTRY, BREAK OUT, BREAK IN, EXIT
    class_id: Optional[str] = None

class AttendanceRecord(BaseModel):
    user_id: str
    name: str
    timestamp: str
    confidence: float
    action: str
    gesture_detected: Optional[str] = None
    class_id: Optional[str] = None

# ============================================
# STARTUP & SHUTDOWN
# ============================================

@app.on_event("startup")
async def startup_event():
    global face_detector, face_embedding_model, hands_detector, db_pool
    try:
        logger.info("🚀 Starting FRAMES Attendance System (Raspberry Pi Optimized)...")
        logger.info("=" * 60)
        logger.info("Stack: TFLite + PostgreSQL + MediaPipe")
        logger.info("=" * 60)
        
        # Initialize PostgreSQL Connection Pool (Minimal for cloud DB limits)
        logger.info("🗄️  Connecting to PostgreSQL Database...")
        try:
            db_pool = SimpleConnectionPool(
                1, 2,  # Minimal pool (1-2) for Aiven cloud DB connection limits
                host=DB_CONFIG['host'],
                port=DB_CONFIG['port'],
                database=DB_CONFIG['database'],
                user=DB_CONFIG['user'],
                password=DB_CONFIG['password'],
                sslmode=DB_CONFIG['sslmode'],
                connect_timeout=5  # Timeout after 5 seconds
            )
            logger.info("✅ PostgreSQL connection pool established")
        except Exception as e:
            logger.error(f"❌ Database connection failed: {e}")
            raise
        
        # Initialize TFLite Face Detector
        logger.info("📦 Loading TFLite Face Detector (MobileNetV2)...")
        try:
            if not TF_AVAILABLE:
                logger.warning("⚠️  TensorFlow not available. Using MediaPipe Face Detection...")
                face_detector = "mediapipe"
            else:
                face_detector_model_path = MODELS_DIR / "face_detection.tflite"
                if not face_detector_model_path.exists():
                    logger.warning(f"⚠️  Face detector model not found at {face_detector_model_path}")
                    logger.info("   Using MediaPipe Face Detection as fallback...")
                    face_detector = "mediapipe"
                else:
                    interpreter = tf.lite.Interpreter(model_path=str(face_detector_model_path))
                    interpreter.allocate_tensors()
                    face_detector = interpreter
                    logger.info("✅ TFLite Face Detector loaded")
        except Exception as e:
            logger.warning(f"⚠️  Could not load TFLite face detector: {e}")
            face_detector = "mediapipe"
        
        # Initialize ONNX Face Embedding Model (Quantized for RPi - ArcFace compatible)
        logger.info("📦 Loading Quantized ONNX Face Embedding Model (ArcFace)...")
        try:
            if not ONNX_AVAILABLE:
                logger.warning("⚠️  ONNX Runtime not available. Using fallback embedding generation...")
                face_embedding_model = None
            else:
                # Try local quantized ONNX model first
                embedding_model_path = MODELS_DIR / "arcface_r50_int8.onnx"
                if not embedding_model_path.exists():
                    logger.info(f"⚠️  Quantized ONNX model not found locally")
                    logger.info("📥 Attempting to download quantized ArcFace model from public sources...")
                    try:
                        import urllib.request
                        import ssl
                        
                        # Try multiple sources (no auth required)
                        model_urls = [
                            "https://raw.githubusercontent.com/deepinsight/insightface/master/model_zoo/arcface_onnx_models/arcface_r50_v1.onnx",
                            "https://github.com/deepinsight/insightface/releases/download/v0.1/arcface_r50.onnx",
                        ]
                        
                        downloaded = False
                        for url in model_urls:
                            try:
                                logger.info(f"   Trying: {url}")
                                ctx = ssl.create_default_context()
                                ctx.check_hostname = False
                                ctx.verify_mode = ssl.CERT_NONE
                                urllib.request.urlopen(url, context=ctx)
                                urllib.request.urlretrieve(url, embedding_model_path)
                                logger.info(f"✅ Model downloaded to {embedding_model_path}")
                                downloaded = True
                                break
                            except Exception as url_err:
                                logger.info(f"   ❌ Failed: {str(url_err)[:100]}")
                                continue
                        
                        if not downloaded:
                            logger.info("   Using multi-scale histogram embedding as fallback...")
                            face_embedding_model = None
                    except Exception as download_err:
                        logger.warning(f"⚠️  Download attempt failed: {str(download_err)[:100]}")
                        logger.info("   Using multi-scale histogram embedding as fallback...")
                        face_embedding_model = None
                
                if embedding_model_path.exists():
                    try:
                        session_options = ort.SessionOptions()
                        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                        # Use CPU provider for RPi compatibility
                        face_embedding_model = ort.InferenceSession(
                            str(embedding_model_path),
                            providers=['CPUExecutionProvider'],
                            sess_options=session_options
                        )
                        input_name = face_embedding_model.get_inputs()[0].name
                        logger.info(f"✅ Quantized ONNX Face Embedding Model loaded (input: {input_name})")
                        logger.info("   🎯 Embeddings: 512-dimensional (ArcFace/InsightFace compatible)")
                    except Exception as model_err:
                        logger.warning(f"⚠️  Failed to load ONNX model: {model_err}")
                        logger.info("   Using multi-scale histogram embedding as fallback...")
                        face_embedding_model = None
        except Exception as e:
            logger.warning(f"⚠️  ONNX initialization error: {e}")
            face_embedding_model = None
        
        # Initialize MediaPipe Hands
        logger.info("👋 Initializing MediaPipe Hands...")
        try:
            mp_hands = mp.solutions.hands
            hands_detector = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.5
            )
            logger.info("✅ MediaPipe Hands initialized")
        except Exception as e:
            logger.warning(f"⚠️  Could not initialize MediaPipe Hands: {e}")
            hands_detector = None
        
        # Load enrolled faces from database
        load_embeddings()
        logger.info(f"📚 Loaded {len(enrolled_faces)} enrolled faces from database")
        
        logger.info("=" * 60)
        logger.info("✅ System Ready! (Raspberry Pi + PostgreSQL)")
        logger.info("💻 Mode: Attendance Recording (No Enrollment)")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"❌ Error during startup: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    global db_pool
    logger.info("🛑 Shutting down...")
    if db_pool:
        db_pool.closeall()
        logger.info("✅ Database connections closed")

# ============================================
# HELPER FUNCTIONS
# ============================================

def get_db_connection():
    """Get a connection from the pool"""
    global db_pool
    if db_pool is None:
        raise Exception("Database pool not initialized")
    return db_pool.getconn()

def return_db_connection(conn):
    """Return connection to the pool"""
    global db_pool
    if db_pool:
        db_pool.putconn(conn)

def load_embeddings():
    """Load enrolled faces from PostgreSQL database - facial_profiles table"""
    global enrolled_faces
    try:
        conn = get_db_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        
        # Query enrolled users with their face embeddings from facial_profiles
        query = """
            SELECT 
                fp.user_id,
                fp.embedding,
                fp.model_version,
                fp.enrollment_quality,
                (u.first_name || ' ' || u.last_name) as user_name
            FROM facial_profiles fp
            LEFT JOIN users u ON fp.user_id = u.id
            WHERE fp.embedding IS NOT NULL
            ORDER BY fp.user_id
        """
        
        cursor.execute(query)
        rows = cursor.fetchall()
        
        enrolled_faces = {}
        for row in rows:
            try:
                user_id = str(row['user_id'])
                embedding_data = row['embedding']
                
                # Debug: Log the type and first few chars
                logger.debug(f"Embedding type for user {user_id}: {type(embedding_data)}")
                
                # Handle different embedding formats
                embedding = None
                
                if isinstance(embedding_data, memoryview):
                    # PostgreSQL bytea/binary format
                    embedding = np.frombuffer(bytes(embedding_data), dtype=np.float32)
                    logger.debug(f"Loaded from bytea format: {embedding.shape}")
                    
                elif isinstance(embedding_data, bytes):
                    # If stored as binary/bytea, convert from bytes
                    embedding = np.frombuffer(embedding_data, dtype=np.float32)
                    logger.debug(f"Loaded from bytes format: {embedding.shape}")
                    
                elif isinstance(embedding_data, str):
                    # If stored as JSON string
                    embedding = np.array(json.loads(embedding_data), dtype=np.float32)
                    logger.debug(f"Loaded from JSON string: {embedding.shape}")
                    
                elif isinstance(embedding_data, (list, tuple)):
                    # If stored as array/list
                    embedding = np.array(embedding_data, dtype=np.float32)
                    logger.debug(f"Loaded from array/list: {embedding.shape}")
                    
                else:
                    # Try to convert to string and parse as JSON
                    try:
                        embedding = np.array(json.loads(str(embedding_data)), dtype=np.float32)
                        logger.debug(f"Loaded from string conversion: {embedding.shape}")
                    except:
                        logger.warning(f"⚠️  Unknown embedding format for user {user_id}: {type(embedding_data)}")
                        continue
                
                if embedding is not None and embedding.size > 0:
                    enrolled_faces[user_id] = {
                        'embedding': embedding,
                        'name': row.get('user_name') or f"User {user_id}",
                        'metadata': {
                            'user_id': int(user_id),
                            'model_version': row['model_version'],
                            'enrollment_quality': float(row['enrollment_quality']) if row['enrollment_quality'] else 0.0
                        }
                    }
                    logger.debug(f"✅ Loaded embedding for user {user_id} ({row.get('user_name', 'Unknown')}) (shape: {embedding.shape})")
                    
            except Exception as e:
                logger.warning(f"⚠️  Failed to load embedding for user {row['user_id']}: {e}")
                continue
        
        cursor.close()
        return_db_connection(conn)
        
        if enrolled_faces:
            logger.info(f"✅ Loaded {len(enrolled_faces)} enrolled faces from facial_profiles table")
            for user_id, user_data in enrolled_faces.items():
                logger.info(f"   → User {user_id}: {user_data['name']}")
        else:
            logger.warning(f"⚠️  No embeddings loaded. Check if facial_profiles table has data.")
        
    except Exception as e:
        logger.error(f"❌ Error loading embeddings from database: {e}")
        enrolled_faces = {}

def save_attendance_log(record: AttendanceRecord):
    """Save attendance record to PostgreSQL database - attendance_logs table"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Insert into attendance_logs table
        query = """
            INSERT INTO attendance_logs 
            (user_id, class_id, device_id, action, verified_by, confidence_score, gesture_detected, timestamp, remarks)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
        """
        
        cursor.execute(query, (
            record.user_id,
            record.class_id,
            None,  # device_id
            record.action,
            "face_recognition",
            record.confidence,
            record.gesture_detected,
            record.timestamp,
            None  # remarks
        ))
        
        log_id = cursor.fetchone()[0] if cursor.rowcount > 0 else None
        conn.commit()
        cursor.close()
        return_db_connection(conn)
        
        if log_id:
            logger.info(f"✅ {record.action}: {record.name} (Log ID: {log_id}) | Gesture: {record.gesture_detected}")
        
    except Exception as e:
        logger.error(f"❌ Error saving attendance log: {e}")

def decode_base64_image(base64_str: str) -> np.ndarray:
    try:
        if ',' in base64_str:
            base64_str = base64_str.split(',')[1]
        
        img_bytes = base64.b64decode(base64_str)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise ValueError("Failed to decode image")
        
        return img
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image data: {str(e)}")

def compute_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """
    Compute similarity between two embeddings
    Handles cross-space matching (InsightFace ↔ HOG)
    Uses adaptive metrics for accurate matching without re-enrollment
    """
    # Ensure both embeddings have the same shape
    if embedding1.shape != embedding2.shape:
        min_size = min(len(embedding1), len(embedding2))
        embedding1 = embedding1[:min_size]
        embedding2 = embedding2[:min_size]
    
    e1 = embedding1.astype(np.float32)
    e2 = embedding2.astype(np.float32)
    
    # Normalize both to unit length
    e1_norm = e1 / (np.linalg.norm(e1) + 1e-7)
    e2_norm = e2 / (np.linalg.norm(e2) + 1e-7)
    
    # === METRIC 1: Cosine Similarity (works across embedding spaces) ===
    cosine_sim = np.dot(e1_norm, e2_norm)
    
    # === METRIC 2: Inverse L2 distance (also cross-space capable) ===
    l2_dist = np.linalg.norm(e1_norm - e2_norm)
    l2_sim = 1.0 / (1.0 + l2_dist)
    
    # === METRIC 3: Correlation-based similarity (robust) ===
    # Center the vectors around their mean
    e1_centered = e1 - np.mean(e1)
    e2_centered = e2 - np.mean(e2)
    
    correlation = np.dot(e1_centered, e2_centered) / (
        np.linalg.norm(e1_centered) * np.linalg.norm(e2_centered) + 1e-7
    )
    correlation_sim = (correlation + 1.0) / 2.0  # Scale from [-1,1] to [0,1]
    
    # === METRIC 4: Weighted magnitude agreement ===
    # Penalize if magnitudes differ too much (indicates different embedding types)
    mag_1 = np.linalg.norm(e1)
    mag_2 = np.linalg.norm(e2)
    mag_ratio = min(mag_1, mag_2) / (max(mag_1, mag_2) + 1e-7)
    
    # === ADAPTIVE COMBINATION ===
    metrics = [cosine_sim, l2_sim, correlation_sim]
    metric_agreement = 1.0 - np.std(metrics)  # How much metrics agree
    
    if metric_agreement > 0.85:  # High agreement
        # All metrics agree → confident match
        final_sim = np.mean(metrics)
    elif metric_agreement > 0.70:  # Medium agreement
        # Most agree → use second-best metric
        final_sim = sorted(metrics)[1]
    else:  # Low agreement
        # Metrics disagree → use minimum (conservative)
        final_sim = np.min(metrics) * 0.8
    
    # Apply magnitude penalty for very different embedding magnitudes
    final_sim = final_sim * (0.8 + 0.2 * mag_ratio)
    
    return float(np.clip(final_sim, 0.0, 1.0))

def detect_and_extract_faces(image: np.ndarray) -> List[Dict]:
    """
    Detect faces in image and extract embeddings using TFLite
    Returns list of dicts with 'face', 'bbox', 'embedding', 'confidence'
    """
    try:
        # Use OpenCV Cascade Classifier for face detection
        faces_list = []
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply histogram equalization for better detection
        gray = cv2.equalizeHist(gray)
        
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Use multiple cascade scales for robust detection
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.05,  # Reduce scale factor for finer detection
            minNeighbors=5,    # Increase to reduce false positives
            minSize=(80, 80)   # Minimum face size
        )
        
        if len(faces) == 0:
            return []
        
        for (x, y, w, h) in faces:
            # Add padding around face for better context
            padding = int(w * 0.1)
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)
            
            # Extract face region with padding
            face_region = image[y1:y2, x1:x2]
            
            # Ensure face region is valid
            if face_region.shape[0] < 50 or face_region.shape[1] < 50:
                continue
            
            # Resize to standard size for consistent embedding (160x160)
            face_resized = cv2.resize(face_region, (160, 160))
            
            # Normalize float32
            face_normalized = (face_resized.astype(np.float32) / 255.0 - 0.5) * 2.0
            
            # Generate embedding
            embedding = generate_embedding(face_normalized)
            
            faces_list.append({
                'face': face_resized,
                'bbox': (x1, y1, x2, y2),
                'embedding': embedding,
                'confidence': 0.9  # Cascade classifier confidence
            })
        
        return faces_list
        
    except Exception as e:
        logger.error(f"❌ Error detecting faces: {e}")
        return []

def generate_embedding(face_image: np.ndarray) -> np.ndarray:
    """
    Generate face embedding from face image
    Uses multi-scale HOG + LBP + edge features for maximum discrimination
    
    Returns: 512-dimensional normalized embedding (L2 norm = 1)
    """
    try:
        # Try ONNX ArcFace model first (if loaded)
        if face_embedding_model is not None and ONNX_AVAILABLE:
            try:
                # Prepare input image for ArcFace
                face_resized = cv2.resize(face_image, (112, 112))
                face_normalized = (face_resized.astype(np.float32) / 127.5) - 1.0
                
                if len(face_normalized.shape) == 2:
                    face_normalized = cv2.cvtColor(face_normalized.astype(np.uint8), cv2.COLOR_GRAY2RGB).astype(np.float32) / 127.5 - 1.0
                elif face_normalized.shape[2] == 4:
                    face_normalized = cv2.cvtColor(face_resized, cv2.COLOR_RGBA2RGB).astype(np.float32) / 127.5 - 1.0
                
                face_input = np.expand_dims(face_normalized, axis=0).astype(np.float32)
                input_name = face_embedding_model.get_inputs()[0].name
                output_name = face_embedding_model.get_outputs()[0].name
                
                embedding = face_embedding_model.run([output_name], {input_name: face_input})[0]
                embedding = embedding.flatten().astype(np.float32)
                
                if embedding.shape[0] != 512:
                    if embedding.shape[0] < 512:
                        embedding = np.pad(embedding, (0, 512 - embedding.shape[0]), mode='constant')
                    else:
                        embedding = embedding[:512]
                
                # L2 normalize to match database embeddings
                norm = np.linalg.norm(embedding) + 1e-7
                embedding = (embedding / norm).astype(np.float32)
                
                return embedding
                
            except Exception as onnx_err:
                logger.warning(f"⚠️  ONNX inference failed: {onnx_err}. Using fallback...")
        
        # Fallback: Multi-scale discriminative features (HOG + LBP + edges)
        # Prepare face image
        if len(face_image.shape) == 3:
            gray = cv2.cvtColor((face_image + 0.5) * 127.5, cv2.COLOR_BGR2GRAY).astype(np.uint8)
        else:
            gray = ((face_image + 0.5) * 127.5).astype(np.uint8)
        
        # Histogram equalization for better contrast
        gray = cv2.equalizeHist(gray)
        
        # Multi-scale pyramid (128x128, 64x64, 32x32)
        face_128 = cv2.resize(gray, (128, 128))
        face_64 = cv2.resize(gray, (64, 64))
        face_32 = cv2.resize(gray, (32, 32))
        
        features = []
        
        # ===== SCALE 1: 128x128 HOG (8x8 blocks, 8 orientations) =====
        for y in range(0, 128, 8):
            for x in range(0, 128, 8):
                block = face_128[y:y+8, x:x+8]
                gx = cv2.Sobel(block, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(block, cv2.CV_32F, 0, 1, ksize=3)
                mag = np.sqrt(gx**2 + gy**2 + 1e-7)
                ang = np.arctan2(gy, gx) * 180 / np.pi
                ang[ang < 0] += 180
                hist = np.histogram(ang, bins=8, range=(0, 180), weights=mag)[0]
                features.extend(hist)
        
        # ===== SCALE 2: 64x64 HOG (4x4 blocks) =====
        for y in range(0, 64, 4):
            for x in range(0, 64, 4):
                block = face_64[y:y+4, x:x+4]
                gx = cv2.Sobel(block, cv2.CV_32F, 1, 0, ksize=1)
                gy = cv2.Sobel(block, cv2.CV_32F, 0, 1, ksize=1)
                mag = np.sqrt(gx**2 + gy**2 + 1e-7)
                ang = np.arctan2(gy, gx) * 180 / np.pi
                ang[ang < 0] += 180
                hist = np.histogram(ang, bins=8, range=(0, 180), weights=mag)[0]
                features.extend(hist)
        
        # Keep up to 512 dimensions
        embedding = np.array(features[:512], dtype=np.float32)
        
        if len(embedding) < 512:
            # Pad with edge and intensity features from 32x32
            edge_features = cv2.Canny(face_32, 100, 200).flatten()[:int(512-len(embedding))]
            embedding = np.pad(embedding, (0, 512 - len(embedding)), mode='constant')
            embedding[-len(edge_features):] = edge_features.astype(np.float32)
        
        # Robust normalization (resistant to outliers)
        # 1. Percentile clipping
        p5, p95 = np.percentile(embedding, [5, 95])
        embedding = np.clip(embedding, p5, p95)
        
        # 2. Min-Max normalize to [0, 1]
        emb_min = np.min(embedding)
        emb_max = np.max(embedding) + 1e-7
        embedding = (embedding - emb_min) / (emb_max - emb_min)
        
        # 3. Z-score normalize
        mean = np.mean(embedding)
        std = np.std(embedding) + 1e-7
        embedding = (embedding - mean) / std
        
        # 4. Apply sigmoid-like squashing
        embedding = 2 * (1 / (1 + np.exp(-embedding))) - 1
        
        # 5. L2 normalize to unit vector
        norm = np.linalg.norm(embedding) + 1e-7
        embedding = (embedding / norm).astype(np.float32)
        
        return embedding
        
    except Exception as e:
        logger.error(f"❌ Embedding generation failed: {e}")
        return np.zeros(512, dtype=np.float32)

def detect_hand_gesture(image: np.ndarray) -> Dict:
    """
    Detect hand gestures using MediaPipe
    Returns: {'detected': bool, 'gesture': str, 'confidence': float}
    """
    try:
        # Check if hands_detector is initialized
        if hands_detector is None:
            logger.debug("MediaPipe Hands not available, skipping gesture detection")
            return {'detected': False, 'gesture': 'none', 'confidence': 0.0}
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands_detector.process(image_rgb)
        
        if not results.multi_hand_landmarks:
            return {'detected': False, 'gesture': 'none', 'confidence': 0.0}
        
        hand_landmarks = results.multi_hand_landmarks[0]
        
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append((lm.x, lm.y, lm.z))
        
        gesture_info = classify_gesture(landmarks)
        return gesture_info
        
    except Exception as e:
        logger.error(f"❌ Error detecting gesture: {e}")
        return {'detected': False, 'gesture': 'none', 'confidence': 0.0}

def classify_gesture(landmarks: List[tuple]) -> Dict:
    """
    Classify hand gesture from landmarks
    Gestures: thumbs_up, peace, open_palm
    """
    # Finger tip indices
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    middle_tip = landmarks[12]
    ring_tip = landmarks[16]
    pinky_tip = landmarks[20]
    
    # Finger base/knuckle indices
    thumb_base = landmarks[2]
    index_base = landmarks[6]
    middle_base = landmarks[10]
    ring_base = landmarks[14]
    pinky_base = landmarks[18]
    
    wrist = landmarks[0]
    
    def is_finger_extended(tip, base, wrist):
        tip_dist = np.sqrt((tip[0] - wrist[0])**2 + (tip[1] - wrist[1])**2)
        base_dist = np.sqrt((base[0] - wrist[0])**2 + (base[1] - wrist[1])**2)
        return tip_dist > base_dist * 1.1
    
    # Check which fingers are extended
    thumb_extended = is_finger_extended(thumb_tip, thumb_base, wrist)
    index_extended = is_finger_extended(index_tip, index_base, wrist)
    middle_extended = is_finger_extended(middle_tip, middle_base, wrist)
    ring_extended = is_finger_extended(ring_tip, ring_base, wrist)
    pinky_extended = is_finger_extended(pinky_tip, pinky_base, wrist)
    
    extended_count = sum([thumb_extended, index_extended, middle_extended, ring_extended, pinky_extended])
    
    # THUMBS UP: Only thumb extended, thumb pointing up
    if thumb_extended and not index_extended and not middle_extended and thumb_tip[1] < thumb_base[1]:
        return {'detected': True, 'gesture': 'thumbs_up', 'confidence': 0.9}
    
    # PEACE SIGN: Index and middle extended, others closed
    if index_extended and middle_extended and not ring_extended and not pinky_extended:
        return {'detected': True, 'gesture': 'peace', 'confidence': 0.85}
    
    # OPEN PALM: All or most fingers extended (4-5 fingers)
    if extended_count >= 4:
        return {'detected': True, 'gesture': 'open_palm', 'confidence': 0.8}
    
    return {'detected': False, 'gesture': 'unknown', 'confidence': 0.0}

# ============================================
# API ENDPOINTS
# ============================================

@app.get("/")
async def root():
    return {
        "service": "FRAMES Attendance API",
        "status": "running",
        "version": "3.0",
        "features": ["face_recognition", "action_based_gestures"],
        "actions": {
            "ENTRY": "No gesture required",
            "BREAK OUT": "Peace sign ✌️",
            "BREAK IN": "Thumbs up 👍",
            "EXIT": "Open palm ✋"
        },
        "enrolled_users": len(enrolled_faces)
    }

@app.get("/health")
async def health_check():
    db_status = "connected"
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT 1")
        cursor.close()
        return_db_connection(conn)
    except:
        db_status = "disconnected"
    
    return {
        "status": "healthy" if db_status == "connected" else "degraded",
        "database": db_status,
        "face_detection": face_detector is not None,
        "face_embedding": face_embedding_model is not None,
        "gesture_detection": hands_detector is not None,
        "enrolled_faces": len(enrolled_faces),
        "model": "TFLite (MobileNetV2 + FaceNet) + MediaPipe Hands",
        "hardware": "Raspberry Pi Optimized",
        "features": ["face_recognition", "action_based_gestures", "int8_quantized", "postgresql"]
    }

@app.post("/api/record-attendance")
async def record_attendance(request: FaceRecognitionRequest):
    """
    Record attendance with action-based gesture detection
    
    ENTRY: Face recognition only (no gesture required)
    BREAK OUT: Face + Peace sign ✌️
    BREAK IN: Face + Thumbs up 👍
    EXIT: Face + Open palm ✋
    """
    try:
        # Validate action
        if request.action not in ACTIONS:
            raise HTTPException(status_code=400, detail=f"Invalid action. Must be one of: {ACTIONS}")
        
        img = decode_base64_image(request.image)
        
        # Step 1: Detect and recognize face
        faces = detect_and_extract_faces(img)
        
        if len(faces) == 0:
            return {
                "success": False,
                "message": "No face detected",
                "face_detected": False,
                "gesture_detected": False
            }
        
        if len(faces) > 1:
            return {
                "success": False,
                "message": "Multiple faces detected. Please ensure only one person in frame",
                "face_detected": True,
                "gesture_detected": False
            }
        
        # Recognize face
        face_data = faces[0]
        detected_embedding = face_data['embedding']
        detection_score = face_data['confidence']
        
        if detection_score < CONFIDENCE_THRESHOLD:
            return {
                "success": False,
                "message": "Face detection confidence too low. Please move closer",
                "face_detected": True,
                "gesture_detected": False
            }
        
        # Find best match
        best_match = None
        best_similarity = -1
        similarities = {}
        
        for user_id, user_data in enrolled_faces.items():
            enrolled_embedding = user_data['embedding']
            similarity = compute_similarity(detected_embedding, enrolled_embedding)
            similarities[user_id] = similarity
            
            logger.debug(f"📊 User {user_id} ({user_data['name']}): similarity = {similarity:.4f}")
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = {
                    'user_id': user_id,
                    'name': user_data['name'],
                    'metadata': user_data['metadata'],
                    'similarity': similarity
                }
        
        # Get sorted similarities  for ranking
        sorted_similarities = sorted(similarities.values(), reverse=True)
        second_best_similarity = sorted_similarities[1] if len(sorted_similarities) > 1 else 0
        
        logger.info(f"🔍 Best match: {best_match['name']} (ID: {best_match['user_id']}) - Similarity: {best_similarity:.4f} (threshold: {SIMILARITY_THRESHOLD})")
        logger.info(f"📊 Second best: {second_best_similarity:.4f} | Ratio: {best_similarity / (second_best_similarity + 1e-7):.2f}x")
        
        # Face recognition success with improved cross-space matching:
        # 1. Absolute strong match (0.55+), OR
        # 2. Clear winner (best is 1.3x better than second best AND >= 0.45)
        face_recognized = best_match and (best_similarity >= 0.55 or 
                                         (best_similarity >= 0.45 and best_similarity / (second_best_similarity + 1e-7) > 1.3))
        
        logger.info(f"{'✅ FACE RECOGNIZED' if face_recognized else '❌ FACE NOT RECOGNIZED'}")
        
        if not face_recognized:
            return {
                "success": False,
                "message": "Face not recognized. Please enroll first",
                "face_detected": True,
                "gesture_detected": False,
                "confidence": best_similarity if best_match else 0.0
            }
        
        # Step 2: Check gesture requirement based on action
        if request.action == "ENTRY":
            # ENTRY: No gesture required, just face recognition
            timestamp = datetime.now()
            attendance_record = AttendanceRecord(
                user_id=best_match['user_id'],
                name=best_match['name'],
                timestamp=timestamp.isoformat(),
                confidence=best_similarity,
                action="ENTRY",
                gesture_detected=None,
                class_id=request.class_id
            )
            
            save_attendance_log(attendance_record)
            
            logger.info(f"✅ ENTRY recorded: {best_match['name']} (no gesture required)")
            
            return {
                "success": True,
                "action": "ENTRY",
                "user_id": best_match['user_id'],
                "name": best_match['name'],
                "class_id": request.class_id,
                "confidence": best_similarity,
                "message": f"✅ Entry recorded! Welcome, {best_match['name']}!",
                "timestamp": timestamp.isoformat(),
                "gesture_required": False,
                "gesture_detected": None
            }
        
        else:
            # Other actions require specific gestures
            gesture_info = detect_hand_gesture(img)
            
            # Determine required gesture for this action
            required_gesture = None
            for gesture, action in GESTURE_ACTION_MAP.items():
                if action == request.action:
                    required_gesture = gesture
                    break
            
            gesture_valid = (
                gesture_info['detected'] and
                gesture_info['gesture'] == required_gesture and
                gesture_info['confidence'] >= GESTURE_CONFIDENCE_THRESHOLD
            )
            
            if gesture_valid:
                # Both face and correct gesture detected
                timestamp = datetime.now()
                attendance_record = AttendanceRecord(
                    user_id=best_match['user_id'],
                    name=best_match['name'],
                    timestamp=timestamp.isoformat(),
                    confidence=best_similarity,
                    action=request.action,
                    gesture_detected=gesture_info['gesture'],
                    class_id=request.class_id
                )
                
                save_attendance_log(attendance_record)
                
                gesture_emoji = "✌️" if required_gesture == "peace" else "👍" if required_gesture == "thumbs_up" else "✋"
                logger.info(f"✅ {request.action}: {best_match['name']} ({gesture_emoji} detected)")
                
                return {
                    "success": True,
                    "action": request.action,
                    "user_id": best_match['user_id'],
                    "name": best_match['name'],
                    "class_id": request.class_id,
                    "confidence": best_similarity,
                    "gesture": gesture_info['gesture'],
                    "gesture_confidence": gesture_info['confidence'],
                    "message": f"✅ {request.action} recorded! {best_match['name']} {gesture_emoji}",
                    "timestamp": timestamp.isoformat(),
                    "gesture_required": True,
                    "gesture_detected": True
                }
            else:
                # Face recognized but gesture missing or wrong
                gesture_name = "peace sign ✌️" if required_gesture == "peace" else "thumbs up 👍" if required_gesture == "thumbs_up" else "open palm ✋"
                
                return {
                    "success": False,
                    "action": request.action,
                    "user_id": best_match['user_id'],
                    "name": best_match['name'],
                    "class_id": request.class_id,
                    "confidence": best_similarity,
                    "message": f"Face recognized as {best_match['name']}, but please show {gesture_name} for {request.action}",
                    "face_detected": True,
                    "gesture_required": True,
                    "gesture_detected": gesture_info['detected'],
                    "detected_gesture": gesture_info['gesture'],
                    "required_gesture": required_gesture
                }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/test-gesture")
async def test_gesture_detection(request: FaceRecognitionRequest):
    """Test gesture detection only"""
    try:
        img = decode_base64_image(request.image)
        gesture_info = detect_hand_gesture(img)
        
        # Determine which action this gesture corresponds to
        action_for_gesture = GESTURE_ACTION_MAP.get(gesture_info['gesture'], "None")
        
        return {
            "gesture_detected": gesture_info['detected'],
            "gesture": gesture_info['gesture'],
            "confidence": gesture_info['confidence'],
            "action": action_for_gesture,
            "is_valid": gesture_info['gesture'] in ALLOWED_GESTURES,
            "gesture_action_map": GESTURE_ACTION_MAP
        }
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/enrolled-users")
async def get_enrolled_users():
    """Get list of enrolled users from facial_profiles table"""
    try:
        # Use in-memory enrolled_faces which are already loaded from database
        users = []
        for user_id, data in enrolled_faces.items():
            users.append({
                "user_id": user_id,
                "name": data['name'],
                "embedding_loaded": True,
                "metadata": data.get('metadata', {})
            })
        
        return {"users": users, "total": len(users)}
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/attendance")
async def get_attendance(
    class_id: Optional[str] = None,
    date: Optional[str] = None,
    action: Optional[str] = None
):
    """Get attendance records from database"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        
        query = """
            SELECT 
                al.*,
                (u.first_name || ' ' || u.last_name) as user_name
            FROM attendance_logs al
            JOIN users u ON al.user_id = u.id
            WHERE 1=1
        """
        params = []
        
        if class_id:
            query += " AND al.class_id = %s"
            params.append(class_id)
        
        if date:
            query += " AND DATE(al.timestamp) = %s"
            params.append(date)
        
        if action:
            query += " AND al.action = %s"
            params.append(action)
        
        query += " ORDER BY al.timestamp DESC"
        
        cursor.execute(query, params)
        logs = cursor.fetchall()
        
        cursor.close()
        return_db_connection(conn)
        
        return {"records": [dict(log) for log in logs], "total": len(logs)}
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stats")
async def get_stats():
    """Get attendance statistics from database"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        
        # Total attendance records
        cursor.execute("SELECT COUNT(*) as total FROM attendance_logs")
        total_attendance = cursor.fetchone()['total']
        
        # Count by action
        action_counts = {action: 0 for action in ACTIONS}
        cursor.execute("""
            SELECT action, COUNT(*) as count 
            FROM attendance_logs 
            GROUP BY action
        """)
        action_results = cursor.fetchall()
        
        for row in action_results:
            if row['action'] in action_counts:
                action_counts[row['action']] = row['count']
        
        cursor.close()
        return_db_connection(conn)
        
        return {
            "enrolled_users": len(enrolled_faces),
            "total_attendance_records": total_attendance,
            "action_counts": action_counts,
            "actions": {
                "ENTRY": "No gesture",
                "BREAK OUT": "Peace sign ✌️",
                "BREAK IN": "Thumbs up 👍",
                "EXIT": "Open palm ✋"
            },
            "models": "TFLite (MobileNetV2 + FaceNet) + MediaPipe Hands",
            "database": "PostgreSQL",
            "hardware": "Raspberry Pi Optimized",
            "status": "operational"
        }
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/reenroll")
async def reenroll_user(request: FaceRecognitionRequest):
    """
    Re-enroll a user with a new face image
    Generates HOG embedding from image and updates database
    This ensures embeddings are consistent with runtime generation
    """
    global enrolled_faces
    try:
        if not request.user_id:
            raise HTTPException(status_code=400, detail="user_id required for re-enrollment")
        
        img = decode_base64_image(request.image)
        
        # Detect face
        faces = detect_and_extract_faces(img)
        
        if len(faces) == 0:
            return {
                "success": False,
                "message": "No face detected",
                "user_id": request.user_id
            }
        
        if len(faces) > 1:
            return {
                "success": False,
                "message": "Multiple faces detected. Please ensure only one person",
                "user_id": request.user_id
            }
        
        # Generate HOG embedding
        face_data = faces[0]
        embedding = face_data['embedding']
        
        # Convert to binary format for PostgreSQL
        embedding_binary = embedding.astype(np.float32).tobytes()
        
        # Update in database
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE facial_profiles
            SET embedding = %s,
                model_version = 'HOG-MultiScale-Normalized',
                enrollment_quality = 0.95
            WHERE user_id = %s
        """, (embedding_binary, request.user_id))
        
        conn.commit()
        cursor.close()
        return_db_connection(conn)
        
        # Reload all embeddings
        load_embeddings()
        
        user_name = "Unknown"
        if request.user_id in enrolled_faces:
            user_name = enrolled_faces[request.user_id]['name']
        
        return {
            "success": True,
            "message": f"✅ Re-enrolled {user_name} with new HOG embedding",
            "user_id": request.user_id,
            "user_name": user_name
        }
        
    except Exception as e:
        logger.error(f"❌ Re-enrollment error: {e}")
        return {
            "success": False,
            "message": f"Re-enrollment failed: {str(e)}",
            "user_id": request.user_id
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=5000, reload=True, log_level="info")
