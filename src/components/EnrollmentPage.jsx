import React, { useState, useRef, useEffect } from 'react';
import axios from 'axios';
import 'bootstrap/dist/css/bootstrap.min.css';
import './EnrollmentPage.css';

const EnrollmentPage = ({ onEnrollmentComplete }) => {
    const [mode, setMode] = useState('enroll'); // 'enroll' or 'view'
    const [cameraActive, setCameraActive] = useState(false);
    const [userId, setUserId] = useState('');
    const [userName, setUserName] = useState('');
    const [enrolledUsers, setEnrolledUsers] = useState([]);
    const [enrollmentStatus, setEnrollmentStatus] = useState('');
    const [successMessage, setSuccessMessage] = useState(null);
    const [errorMessage, setErrorMessage] = useState(null);
    const [isEnrolling, setIsEnrolling] = useState(false);
    const [faceDetected, setFaceDetected] = useState(false);
    const [detectionScore, setDetectionScore] = useState(0);

    const videoRef = useRef(null);
    const canvasRef = useRef(null);
    const streamRef = useRef(null);

    const API_URL = 'http://localhost:5000';

    useEffect(() => {
        loadEnrolledUsers();
    }, []);

    const startCamera = async () => {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'user', width: { ideal: 1920 }, height: { ideal: 1080 } },
                audio: false
            });

            streamRef.current = stream;
            if (videoRef.current) {
                videoRef.current.srcObject = stream;
                videoRef.current.onloadedmetadata = () => {
                    videoRef.current.play();
                };
            }
            setCameraActive(true);
        } catch (err) {
            setErrorMessage('Camera access denied');
            console.error('Camera error:', err);
        }
    };

    const stopCamera = () => {
        if (streamRef.current) {
            streamRef.current.getTracks().forEach(track => track.stop());
            setCameraActive(false);
            setFaceDetected(false);
        }
    };

    const captureAndEnroll = async () => {
        if (!userId.trim() || !userName.trim()) {
            setErrorMessage('Please enter User ID and Name');
            return;
        }

        if (!videoRef.current || !canvasRef.current) {
            setErrorMessage('Camera not ready');
            return;
        }

        try {
            setIsEnrolling(true);
            setEnrollmentStatus('📸 Capturing face...');

            const context = canvasRef.current.getContext('2d');
            canvasRef.current.width = videoRef.current.videoWidth;
            canvasRef.current.height = videoRef.current.videoHeight;
            context.drawImage(videoRef.current, 0, 0);

            const imageData = canvasRef.current.toDataURL('image/jpeg', 0.85);

            setEnrollmentStatus('🔄 Processing enrollment...');

            const response = await axios.post(`${API_URL}/api/enroll`, {
                user_id: userId,
                name: userName,
                image: imageData
            });

            const result = response.data;

            if (result.success) {
                setSuccessMessage(`✅ ${result.message}`);
                setErrorMessage(null);
                setEnrollmentStatus(`✨ ${result.name} enrolled with confidence: ${(result.confidence * 100).toFixed(1)}%`);
                
                // Clear form
                setUserId('');
                setUserName('');
                
                // Reload users list
                setTimeout(() => {
                    loadEnrolledUsers();
                    setSuccessMessage(null);
                    setEnrollmentStatus('');
                }, 2000);
            } else {
                setErrorMessage(`❌ Enrollment failed: ${result.message}`);
                setEnrollmentStatus('');
            }
        } catch (err) {
            setErrorMessage(`❌ Error: ${err.response?.data?.detail || err.message}`);
            setEnrollmentStatus('');
        } finally {
            setIsEnrolling(false);
        }
    };

    const loadEnrolledUsers = async () => {
        try {
            const response = await axios.get(`${API_URL}/api/enrolled-users`);
            setEnrolledUsers(response.data.users);
        } catch (err) {
            console.error('Error loading users:', err);
        }
    };

    return (
        <div className="enrollment-container">
            <div className="enrollment-header">
                <h1>👤 Face Enrollment System</h1>
                <div className="enrollment-tabs">
                    <button
                        className={`tab-btn ${mode === 'enroll' ? 'active' : ''}`}
                        onClick={() => setMode('enroll')}
                    >
                        📝 Enroll New Face
                    </button>
                    <button
                        className={`tab-btn ${mode === 'view' ? 'active' : ''}`}
                        onClick={() => setMode('view')}
                    >
                        👥 View Enrolled ({enrolledUsers.length})
                    </button>
                </div>
            </div>

            {successMessage && (
                <div className="alert alert-success alert-dismissible fade show" role="alert">
                    {successMessage}
                    <button type="button" className="btn-close" onClick={() => setSuccessMessage(null)}></button>
                </div>
            )}

            {errorMessage && (
                <div className="alert alert-danger alert-dismissible fade show" role="alert">
                    {errorMessage}
                    <button type="button" className="btn-close" onClick={() => setErrorMessage(null)}></button>
                </div>
            )}

            {mode === 'enroll' && (
                <div className="enrollment-section">
                    <div className="row">
                        <div className="col-md-6">
                            <div className="camera-container">
                                <video
                                    ref={videoRef}
                                    className="camera-feed"
                                    autoPlay
                                    playsInline
                                ></video>
                                <canvas
                                    ref={canvasRef}
                                    style={{ display: 'none' }}
                                ></canvas>
                                
                                {cameraActive && (
                                    <div className="face-indicator">
                                        <div className={`face-box ${faceDetected ? 'detected' : ''}`}></div>
                                    </div>
                                )}
                            </div>

                            <div className="camera-controls mt-3">
                                {!cameraActive ? (
                                    <button
                                        className="btn btn-primary btn-lg w-100"
                                        onClick={startCamera}
                                    >
                                        📷 Start Camera
                                    </button>
                                ) : (
                                    <button
                                        className="btn btn-danger btn-lg w-100"
                                        onClick={stopCamera}
                                    >
                                        ⏹️ Stop Camera
                                    </button>
                                )}
                            </div>
                        </div>

                        <div className="col-md-6">
                            <div className="enrollment-form">
                                <h3>📋 Enrollment Details</h3>

                                <div className="mb-3">
                                    <label className="form-label">User ID *</label>
                                    <input
                                        type="text"
                                        className="form-control form-control-lg"
                                        placeholder="e.g., 001, user_123"
                                        value={userId}
                                        onChange={(e) => setUserId(e.target.value)}
                                        disabled={isEnrolling}
                                    />
                                </div>

                                <div className="mb-3">
                                    <label className="form-label">Full Name *</label>
                                    <input
                                        type="text"
                                        className="form-control form-control-lg"
                                        placeholder="e.g., John Doe"
                                        value={userName}
                                        onChange={(e) => setUserName(e.target.value)}
                                        disabled={isEnrolling}
                                    />
                                </div>

                                <div className="enrollment-instructions">
                                    <h5>📸 Enrollment Tips:</h5>
                                    <ul>
                                        <li>✓ Good lighting recommended</li>
                                        <li>✓ Look directly at camera</li>
                                        <li>✓ Face should be clearly visible</li>
                                        <li>✓ Multiple attempts for better accuracy</li>
                                    </ul>
                                </div>

                                {enrollmentStatus && (
                                    <div className="enrollment-status-box">
                                        {enrollmentStatus}
                                    </div>
                                )}

                                <button
                                    className="btn btn-success btn-lg w-100 mt-4"
                                    onClick={captureAndEnroll}
                                    disabled={!cameraActive || isEnrolling}
                                >
                                    {isEnrolling ? '⏳ Enrolling...' : '✅ Capture & Enroll'}
                                </button>
                            </div>
                        </div>
                    </div>
                </div>
            )}

            {mode === 'view' && (
                <div className="enrollment-section">
                    <div className="enrolled-users-container">
                        <h3>Enrolled Users ({enrolledUsers.length})</h3>
                        
                        {enrolledUsers.length === 0 ? (
                            <div className="alert alert-info">
                                No users enrolled yet. Start by enrolling new faces!
                            </div>
                        ) : (
                            <div className="users-grid">
                                {enrolledUsers.map((user, idx) => (
                                    <div key={idx} className="user-card">
                                        <div className="user-number">{idx + 1}</div>
                                        <div className="user-id">{user.user_id}</div>
                                        <div className="user-name">{user.name}</div>
                                        <div className="user-status">✅ Ready</div>
                                    </div>
                                ))}
                            </div>
                        )}

                        <button
                            className="btn btn-primary btn-lg mt-4 w-100"
                            onClick={() => {
                                stopCamera();
                                setMode('enroll');
                            }}
                        >
                            ➕ Enroll More Faces
                        </button>
                    </div>
                </div>
            )}
        </div>
    );
};

export default EnrollmentPage;
