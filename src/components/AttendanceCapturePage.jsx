import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import 'bootstrap/dist/css/bootstrap.min.css';
import './AttendanceCapturePage.css';

const AttendanceCapturePage = () => {
    const [cameraActive, setCameraActive] = useState(false);
    const [selectedAction, setSelectedAction] = useState('ENTRY');
    const [faceDetected, setFaceDetected] = useState(false);
    const [gestureDetected, setGestureDetected] = useState(null);
    const [recordedPeople, setRecordedPeople] = useState([]);
    const [successMessage, setSuccessMessage] = useState(null);
    const [statusMessage, setStatusMessage] = useState('');
    const [liveTime, setLiveTime] = useState(new Date());
    const [classInfo, setClassInfo] = useState(null);
    const [backendStatus, setBackendStatus] = useState('checking');
    
    const videoRef = useRef(null);
    const canvasRef = useRef(null);
    const streamRef = useRef(null);
    const detectionIntervalRef = useRef(null);
    const lastSubmitTimeRef = useRef({});

    const API_URL = '/api';

    const ACTIONS = {
        'ENTRY': { name: 'ENTRY', color: '#28a745', icon: '🚪', gesture: 'No gesture required' },
        'BREAK OUT': { name: 'BREAK OUT', color: '#ffc107', icon: '✌️', gesture: 'Peace sign' },
        'BREAK IN': { name: 'BREAK IN', color: '#17a2b8', icon: '👍', gesture: 'Thumbs up' },
        'EXIT': { name: 'EXIT', color: '#dc3545', icon: '✋', gesture: 'Open palm' }
    };

    useEffect(() => {
        checkBackendStatus();
        const statusInterval = setInterval(checkBackendStatus, 10000);
        return () => clearInterval(statusInterval);
    }, []);

    const checkBackendStatus = async () => {
        try {
            const response = await axios.get('http://localhost:5000/health');
            if (response.data.status === 'healthy') {
                setBackendStatus('online');
            }
        } catch (err) {
            setBackendStatus('offline');
        }
    };

    useEffect(() => {
        const params = new URLSearchParams(window.location.search);
        const classId = params.get('classId');
        const className = params.get('className');
        
        if (className) {
            setClassInfo({ classId, className });
        }

        startCamera();

        const clockInterval = setInterval(() => {
            setLiveTime(new Date());
        }, 1000);

        return () => {
            clearInterval(clockInterval);
            if (detectionIntervalRef.current) {
                clearInterval(detectionIntervalRef.current);
            }
            if (streamRef.current) {
                streamRef.current.getTracks().forEach(track => track.stop());
            }
        };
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
            startDetection();
        } catch (err) {
            console.error('Camera error:', err);
            setStatusMessage('Camera access denied');
        }
    };

    const startDetection = () => {
        detectionIntervalRef.current = setInterval(() => {
            if (videoRef.current && canvasRef.current) {
                detectAndRecord();
            }
        }, 1500);
    };

    const detectAndRecord = async () => {
        try {
            if (!videoRef.current || !canvasRef.current) return;

            const context = canvasRef.current.getContext('2d');
            canvasRef.current.width = videoRef.current.videoWidth;
            canvasRef.current.height = videoRef.current.videoHeight;
            context.drawImage(videoRef.current, 0, 0);
            
            const imageData = canvasRef.current.toDataURL('image/jpeg', 0.85);

            const response = await axios.post(`${API_URL}/record-attendance`, {
                image: imageData,
                action: selectedAction,
                class_id: classInfo?.classId
            });

            const result = response.data;

            if (result.success) {
                const userId = result.user_id;
                const now = Date.now();
                const lastSubmit = lastSubmitTimeRef.current[userId] || 0;
                
                if (now - lastSubmit < 10000) return;
                lastSubmitTimeRef.current[userId] = now;

                const newRecord = {
                    id: userId,
                    name: result.name,
                    action: result.action,
                    gesture: result.gesture || 'None',
                    timestamp: new Date().toLocaleTimeString(),
                    confidence: (result.confidence * 100).toFixed(1)
                };
                
                setRecordedPeople(prev => [newRecord, ...prev]);
                setFaceDetected(true);
                setGestureDetected(result.gesture);
                setSuccessMessage(result.message);

                setTimeout(() => {
                    setSuccessMessage(null);
                    setFaceDetected(false);
                    setGestureDetected(null);
                }, 3000);
            } else {
                setStatusMessage(result.message);
                setTimeout(() => setStatusMessage(''), 3000);
            }
        } catch (err) {
            // Silent
        }
    };

    const formatTime = (date) => {
        return date.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    };

    const getActionColor = (action) => ACTIONS[action]?.color || '#6c757d';
    const getActionIcon = (action) => ACTIONS[action]?.icon || '•';

    return (
        <div className="frames-container">
            <nav className="navbar bg-dark text-white">
                <div className="container-fluid d-flex justify-content-between align-items-center px-5">
                    <h1 className="navbar-brand mb-0 fs-2 fw-bold">FRAMES</h1>
                    <div className="d-flex align-items-center gap-4">
                        <span className="badge bg-secondary d-flex align-items-center gap-2">
                            <i className="fas fa-hand-paper"></i> Gesture-Based System
                            {backendStatus === 'online' && <span className="badge bg-success">●</span>}
                        </span>
                        <div className="frames-header-time">
                            <p className="mb-0 fw-semibold">{formatTime(liveTime)}</p>
                        </div>
                    </div>
                </div>
            </nav>

            <div className="bg-white border-bottom py-4 px-5">
                <div className="d-flex gap-3 justify-content-center flex-wrap">
                    {Object.values(ACTIONS).map(action => (
                        <button
                            key={action.name}
                            onClick={() => setSelectedAction(action.name)}
                            className={`btn action-btn ${selectedAction === action.name ? 'action-btn-active' : ''}`}
                            style={{
                                borderColor: action.color,
                                '--action-color': action.color
                            }}
                        >
                            <div className="fs-2 mb-2">{action.icon}</div>
                            <div className="fw-bold fs-6 mb-1 text-dark">
                                {action.name}
                            </div>
                            <div className="small text-muted">{action.gesture}</div>
                        </button>
                    ))}
                </div>
            </div>

            <div className="container-fluid px-5 py-4">
                <div className="row g-4">
                    <div className="col-lg-8">
                        <div className="card shadow-sm border-0">
                            <div className="card-body p-0">
                                <div className="camera-container-large position-relative">
                                    {cameraActive && (
                                        <>
                                            <video ref={videoRef} className="camera-feed-large w-100" autoPlay playsInline />
                                            {faceDetected && (
                                                <div className="face-detection-overlay">
                                                    <div className="detection-pulse"></div>
                                                    <span className="detection-text">RECORDING...</span>
                                                </div>
                                            )}
                                        </>
                                    )}
                                    {!cameraActive && (
                                        <div className="camera-loading d-flex flex-column align-items-center justify-content-center">
                                            <i className="fas fa-spinner fa-spin fs-1 mb-3"></i>
                                            <p className="text-muted">Initializing...</p>
                                        </div>
                                    )}
                                </div>

                                <div className="bg-info text-white p-4 mt-3 rounded-3 shadow-sm" style={{backgroundColor: getActionColor(selectedAction)}}>
                                    <div className="d-flex align-items-center justify-content-center flex-column">
                                        <span className="fs-2 mb-2">{getActionIcon(selectedAction)}</span>
                                        <h5 className="mb-2">Selected: {selectedAction}</h5>
                                        <small className="opacity-75 text-center">
                                            {ACTIONS[selectedAction]?.gesture}
                                        </small>
                                    </div>
                                </div>

                                {statusMessage && (
                                    <div className="alert alert-warning mt-3 mb-0 rounded-3">
                                        <div className="d-flex align-items-center gap-2">
                                            <i className="fas fa-exclamation-circle"></i>
                                            <span>{statusMessage}</span>
                                        </div>
                                    </div>
                                )}
                            </div>
                        </div>
                    </div>

                    <div className="col-lg-4">
                        <div className="card shadow-sm border-0 h-100">
                            <div className="card-header bg-primary text-white border-0">
                                <h5 className="mb-0">
                                    <i className="fas fa-clipboard-list me-2"></i>Attendance Log
                                </h5>
                            </div>
                            <div className="card-body">
                                {successMessage && (
                                    <div className="alert alert-success d-flex align-items-center gap-2 mb-3">
                                        <i className="fas fa-check-circle"></i>
                                        <span>{successMessage}</span>
                                    </div>
                                )}

                                {recordedPeople.length > 0 ? (
                                    <>
                                        <div className="d-flex justify-content-between align-items-center mb-3">
                                            <h6 className="mb-0">
                                                <i className="fas fa-check-double me-2"></i>Recorded Today
                                            </h6>
                                            <span className="badge bg-primary fs-6">{recordedPeople.length}</span>
                                        </div>
                                        <div className="attendance-list">
                                            {recordedPeople.map((person, index) => (
                                                <div key={index} className="d-flex align-items-center gap-3 p-2 border-bottom">
                                                    <div className="badge bg-secondary rounded-circle d-flex align-items-center justify-content-center" style={{width: '32px', height: '32px'}}>
                                                        {index + 1}
                                                    </div>
                                                    <div className="flex-grow-1">
                                                        <div className="fw-semibold text-dark">{person.name}</div>
                                                        <div className="small text-muted d-flex align-items-center gap-2">
                                                            <i className="fas fa-clock"></i>
                                                            {person.timestamp}
                                                            <span className="badge ms-2" style={{backgroundColor: getActionColor(person.action)}}>
                                                                {person.action}
                                                            </span>
                                                        </div>
                                                    </div>
                                                    <div>
                                                        <i className="fas fa-check-circle text-success"></i>
                                                    </div>
                                                </div>
                                            ))}
                                        </div>
                                    </>
                                ) : (
                                    <div className="text-center py-5">
                                        <i className="fas fa-inbox fs-1 text-muted mb-3 d-block"></i>
                                        <p className="text-muted fw-semibold">Waiting for attendance...</p>
                                        <p className="small text-muted">Select action and stand in front of camera</p>
                                    </div>
                                )}
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <footer className="bg-dark text-white text-center py-3 mt-5 border-top">
                <p className="mb-0 small">FRAMES - Gesture-Based Attendance | TFLite + MediaPipe</p>
            </footer>

            <canvas ref={canvasRef} style={{ display: 'none' }} />
        </div>
    );
};

export default AttendanceCapturePage;
