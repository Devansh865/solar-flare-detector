import React, { useState, useEffect, useRef } from 'react';
import { 
  Activity, 
  AlertTriangle, 
  Database, 
  Download, 
  Play, 
  Pause, 
  RotateCcw, 
  Upload, 
  Cpu, 
  TrendingUp, 
  Zap,
  Info
} from 'lucide-react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
  Filler
} from 'chart.js';
import { Line } from 'react-chartjs-2';
import confetti from 'canvas-confetti';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
  Filler
);

export default function App() {
  // Simulator connection and state
  const [isConnected, setIsConnected] = useState(false);
  const [simulatorStatus, setSimulatorStatus] = useState({
    model_trained: false,
    metrics: { validation_auc: 0, optimal_threshold: 0.5, avg_lead_time_ticks: 0 },
    simulator_running: false,
    simulator_speed: 1.0
  });
  
  // Real-time and historic data lists
  const [telemetry, setTelemetry] = useState([]);
  const [catalogue, setCatalogue] = useState([]);
  const [selectedClass, setSelectedClass] = useState('ALL');
  
  // Upload and parsing state
  const [isUploading, setIsUploading] = useState(false);
  const [fitsUploadResult, setFitsUploadResult] = useState(null);
  
  // UI States
  const [activeTab, setActiveTab] = useState('telemetry');
  const [showFITSModal, setShowFITSModal] = useState(false);
  const [fileSolexs, setFileSolexs] = useState(null);
  const [fileHel1os, setFileHel1os] = useState(null);
  
  // Latest values for widgets
  const [latestPoint, setLatestPoint] = useState({
    solexs: 100,
    hel1os: 10,
    hardness_ratio: 0.1,
    forecast_prob: 0.05,
    forecast_warning: false,
    nowcast_active: false,
    nowcast_class: "None"
  });

  const ws = useRef(null);
  const maxDataPoints = 150; // scrolling window limit

  // Web Audio synth alert
  const playAlarmSound = (frequency = 660, duration = 0.25, type = 'sine') => {
    try {
      const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const oscillator = audioCtx.createOscillator();
      const gainNode = audioCtx.createGain();
      
      oscillator.connect(gainNode);
      gainNode.connect(audioCtx.destination);
      
      oscillator.type = type;
      oscillator.frequency.setValueAtTime(frequency, audioCtx.currentTime);
      
      gainNode.gain.setValueAtTime(0.25, audioCtx.currentTime);
      gainNode.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + duration);
      
      oscillator.start(audioCtx.currentTime);
      oscillator.stop(audioCtx.currentTime + duration);
    } catch (e) {
      console.warn("Audio Context blocked by browser safety policy or unsupported.", e);
    }
  };

  // Connect WebSockets and fetch initial setup data
  useEffect(() => {
    fetchInitialData();
    connectWebSocket();
    
    // Poll API status every 3 seconds to keep sync
    const statusInterval = setInterval(fetchStatus, 3000);
    return () => {
      clearInterval(statusInterval);
      if (ws.current) ws.current.close();
    };
  }, []);

  // Play warning sounds on status changes
  const prevWarningRef = useRef(false);
  const prevNowcastActiveRef = useRef(false);
  
  useEffect(() => {
    if (latestPoint.forecast_warning && !prevWarningRef.current) {
      // Precursor warning beep (impulsive alert)
      playAlarmSound(587.33, 0.4, 'triangle'); // D5 note
      setTimeout(() => playAlarmSound(587.33, 0.4, 'triangle'), 150);
    }
    prevWarningRef.current = latestPoint.forecast_warning;
  }, [latestPoint.forecast_warning]);

  useEffect(() => {
    if (latestPoint.nowcast_active && !prevNowcastActiveRef.current) {
      // Flare started nowcasting alarm (urgent warning sirens)
      playAlarmSound(880, 0.5, 'sawtooth');
      setTimeout(() => playAlarmSound(1046.5, 0.5, 'sawtooth'), 200);
      
      // If it's a major flare (M or X-class), launch confetti!
      if (latestPoint.nowcast_class === 'M' || latestPoint.nowcast_class === 'X') {
        confetti({
          particleCount: 80,
          spread: 70,
          origin: { y: 0.6 },
          colors: ['#ff6b00', '#ff0055', '#ffd600', '#00f0ff']
        });
      }
    }
    prevNowcastActiveRef.current = latestPoint.nowcast_active;
  }, [latestPoint.nowcast_active, latestPoint.nowcast_class]);

  const fetchStatus = () => {
    fetch('http://127.0.0.1:8000/api/status')
      .then(res => res.json())
      .then(data => setSimulatorStatus(data))
      .catch(err => console.error("Error reading backend status:", err));
  };

  const fetchInitialData = () => {
    // 1. Fetch historical database events
    fetch('http://127.0.0.1:8000/api/catalogue')
      .then(res => res.json())
      .then(data => setCatalogue(data))
      .catch(err => console.error("Error loading catalogue:", err));

    // 2. Fetch trailing telemetry to pre-fill graphs
    fetch('http://127.0.0.1:8000/api/history?limit=150')
      .then(res => res.json())
      .then(data => {
        if (data && data.length > 0) {
          setTelemetry(data);
          const last = data[data.length - 1];
          setLatestPoint(last);
        }
      })
      .catch(err => console.error("Error loading initial telemetry:", err));
  };

  const connectWebSocket = () => {
    ws.current = new WebSocket('ws://127.0.0.1:8000/ws');
    
    ws.current.onopen = () => {
      setIsConnected(true);
      console.log("WebSocket connected to Aditya-L1 stream server.");
    };

    ws.current.onmessage = (event) => {
      const packet = JSON.parse(event.data);
      if (packet.type === 'telemetry') {
        setTelemetry(prev => {
          const updated = [...prev, packet.data];
          if (updated.length > maxDataPoints) {
            updated.shift();
          }
          return updated;
        });
        setLatestPoint(packet.data);
      } else if (packet.type === 'new_flare') {
        // Append completed flare event to our catalogue database
        setCatalogue(prev => [packet.data, ...prev]);
        // Refresh catalog to keep in sync
        fetchInitialData();
      }
    };

    ws.current.onclose = () => {
      setIsConnected(false);
      console.log("WebSocket disconnected. Retrying in 4s...");
      setTimeout(connectWebSocket, 4000);
    };
  };

  // Controller APIs
  const startSimulator = () => {
    fetch('http://127.0.0.1:8000/api/simulator/control?action=start&speed=1.0', { method: 'POST' })
      .then(fetchStatus);
  };

  const stopSimulator = () => {
    fetch('http://127.0.0.1:8000/api/simulator/control?action=stop', { method: 'POST' })
      .then(fetchStatus);
  };

  const resetSimulator = () => {
    fetch('http://127.0.0.1:8000/api/simulator/control?action=reset', { method: 'POST' })
      .then(() => {
        setTelemetry([]);
        setCatalogue([]);
        setLatestPoint({
          solexs: 100,
          hel1os: 10,
          hardness_ratio: 0.1,
          forecast_prob: 0.05,
          forecast_warning: false,
          nowcast_active: false,
          nowcast_class: "None"
        });
        fetchInitialData();
        fetchStatus();
      });
  };

  const handleSpeedChange = (speed) => {
    fetch(`http://127.0.0.1:8000/api/simulator/control?action=speed&speed=${speed}`, { method: 'POST' })
      .then(fetchStatus);
  };

  // FITS file parser upload handler
  const handleFITSUpload = (e) => {
    e.preventDefault();
    if (!fileSolexs || !fileHel1os) return;
    
    setIsUploading(true);
    const formData = new FormData();
    formData.append('solexs_file', fileSolexs);
    formData.append('hel1os_file', fileHel1os);

    fetch('http://127.0.0.1:8000/api/upload-fits', {
      method: 'POST',
      body: formData
    })
      .then(res => {
        if (!res.ok) throw new Error("FITS Parsing error");
        return res.json();
      })
      .then(data => {
        setFitsUploadResult(data);
        // Load the parsed historical files onto our timeline view
        setTelemetry(data.time_series);
        setCatalogue(data.catalogue);
        setIsUploading(false);
        setShowFITSModal(false);
        setActiveTab('telemetry');
        // Play notification
        playAlarmSound(523.25, 0.3, 'sine');
      })
      .catch(err => {
        alert("FITS Upload Failed: Make sure files are valid Aditya-L1 Level-1 format.");
        setIsUploading(false);
      });
  };

  const exportCatalogueCSV = () => {
    if (catalogue.length === 0) return;
    const headers = ["Flare ID", "Start Time", "Peak Time (Soft)", "Peak Time (Hard)", "End Time", "Duration (s)", "Class", "Peak Flux Soft", "Peak Flux Hard", "Neupert Correlation"];
    const rows = catalogue.map(f => [
      f.flare_id,
      new Date(f.start_time * 1000).toISOString(),
      new Date(f.peak_time_soft * 1000).toISOString(),
      f.peak_time_hard ? new Date(f.peak_time_hard * 1000).toISOString() : 'N/A',
      new Date(f.end_time * 1000).toISOString(),
      f.duration_seconds,
      f.class,
      f.peak_flux_soft,
      f.peak_flux_hard,
      f.neupert_correlated ? "True" : "False"
    ]);
    
    const csvContent = "data:text/csv;charset=utf-8," 
      + [headers.join(","), ...rows.map(e => e.join(","))].join("\n");
      
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `Aditya-L1_Flare_Catalogue_${new Date().toISOString().slice(0,10)}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Chart configs
  const chartData = {
    labels: telemetry.map(pt => {
      const date = new Date(pt.time * 1000);
      return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    }),
    datasets: [
      {
        label: 'SoLEXS (Soft X-ray 1-22 keV)',
        data: telemetry.map(pt => pt.solexs),
        borderColor: '#00f0ff',
        backgroundColor: 'rgba(0, 240, 255, 0.03)',
        borderWidth: 2,
        yAxisID: 'y1',
        pointRadius: 0,
        fill: true,
      },
      {
        label: 'HEL1OS (Hard X-ray 10-150 keV)',
        data: telemetry.map(pt => pt.hel1os),
        borderColor: '#ff6b00',
        backgroundColor: 'rgba(255, 107, 0, 0.02)',
        borderWidth: 1.5,
        yAxisID: 'y2',
        pointRadius: 0,
        fill: false,
      }
    ]
  };

  const chartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    interaction: {
      mode: 'index',
      intersect: false,
    },
    plugins: {
      legend: {
        labels: {
          color: '#8a99ad',
          font: { family: 'Orbitron', size: 10 }
        }
      },
      tooltip: {
        backgroundColor: 'rgba(13, 18, 29, 0.95)',
        titleColor: '#00f0ff',
        bodyColor: '#f1f3f9',
        titleFont: { family: 'Orbitron' },
        bodyFont: { family: 'Inter' },
        borderColor: 'rgba(0, 240, 255, 0.2)',
        borderWidth: 1
      }
    },
    scales: {
      x: {
        grid: { color: 'rgba(255, 255, 255, 0.02)' },
        ticks: { color: '#8a99ad', font: { size: 9 }, maxTicksLimit: 8 }
      },
      y1: {
        type: 'linear',
        display: true,
        position: 'left',
        title: { display: true, text: 'Soft X-Ray Flux (Counts/s)', color: '#00f0ff', font: { family: 'Orbitron', size: 10 } },
        ticks: { color: '#8a99ad' },
        grid: { color: 'rgba(255, 255, 255, 0.02)' }
      },
      y2: {
        type: 'linear',
        display: true,
        position: 'right',
        title: { display: true, text: 'Hard X-Ray Flux (Counts/s)', color: '#ff6b00', font: { family: 'Orbitron', size: 10 } },
        ticks: { color: '#8a99ad' },
        grid: { drawOnChartArea: false }
      }
    }
  };

  // Forecast Probability chart dataset
  const probabilityChartData = {
    labels: telemetry.map(pt => {
      const date = new Date(pt.time * 1000);
      return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    }),
    datasets: [
      {
        label: 'Precursor Flare Probability (%)',
        data: telemetry.map(pt => pt.forecast_prob * 100),
        borderColor: '#ffd600',
        backgroundColor: 'rgba(255, 214, 0, 0.05)',
        borderWidth: 2,
        fill: true,
        pointRadius: 0,
      }
    ]
  };

  const probabilityChartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { display: false }
    },
    scales: {
      x: {
        grid: { color: 'rgba(255, 255, 255, 0.02)' },
        ticks: { color: '#8a99ad', font: { size: 9 }, maxTicksLimit: 8 }
      },
      y: {
        min: 0,
        max: 100,
        ticks: { color: '#8a99ad' },
        grid: { color: 'rgba(255, 255, 255, 0.02)' },
        title: { display: true, text: 'Forecast Probability (%)', color: '#ffd600', font: { family: 'Orbitron', size: 10 } }
      }
    }
  };

  // Filter catalogue
  const filteredCatalogue = catalogue.filter(f => selectedClass === 'ALL' || f.class === selectedClass);

  return (
    <div style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
      {/* 1. FLashing screen borders on warning thresholds */}
      <div className={`flare-flash-overlay ${
        latestPoint.nowcast_active 
          ? (latestPoint.nowcast_class === 'X' ? 'flare-flash-active-X' : 'flare-flash-active-M') 
          : (latestPoint.forecast_warning ? 'flare-flash-active-M' : '')
      }`} />

      {/* Header Panel */}
      <header className="app-header">
        <div className="app-title-container">
          <Activity size={28} className="text-neon-cyan" style={{ color: '#00f0ff' }} />
          <div>
            <h1 className="app-title">Aditya-L1 Solar Flare Observatory</h1>
            <p className="app-subtitle">SoLEXS & HEL1OS Space Telemetry Control</p>
          </div>
        </div>

        {/* Telemetry Status and Controls */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '20px' }}>
          {/* AI engine status */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }} className="glass-panel" style={{ padding: '6px 14px', borderRadius: '6px', border: '1px solid var(--panel-border)', display: 'flex', gap: '8px', fontSize: '12px' }}>
            <Cpu size={14} style={{ color: simulatorStatus.model_trained ? '#00e676' : '#ffd600' }} />
            <span style={{ color: '#8a99ad' }}>Predictive Engine:</span>
            <span style={{ fontWeight: 'bold', color: simulatorStatus.model_trained ? '#00e676' : '#ffd600' }}>
              {simulatorStatus.model_trained ? 'ONLINE' : 'TRAINING...'}
            </span>
          </div>

          <div className={`status-pill ${isConnected ? 'status-live' : 'status-danger'}`}>
            <span style={{ width: '6px', height: '6px', borderRadius: '50%', background: isConnected ? '#00e676' : '#ff0055', marginRight: '4px', display: 'inline-block' }}></span>
            {isConnected ? 'STREAM CONNECTED' : 'SERVER DISCONNECTED'}
          </div>

          {/* Simulator actions */}
          <div style={{ display: 'flex', gap: '8px' }}>
            {!simulatorStatus.simulator_running ? (
              <button onClick={startSimulator} className="sci-fi-btn">
                <Play size={12} /> Live Stream
              </button>
            ) : (
              <button onClick={stopSimulator} className="sci-fi-btn sci-fi-btn-orange">
                <Pause size={12} /> Pause Stream
              </button>
            )}
            
            <button onClick={resetSimulator} className="sci-fi-btn" style={{ border: '1px solid rgba(255,255,255,0.1)' }}>
              <RotateCcw size={12} /> Reset
            </button>
            
            <button onClick={() => setShowFITSModal(true)} className="sci-fi-btn" style={{ borderColor: '#ffd600', color: '#ffd600' }}>
              <Upload size={12} /> Ingest FITS
            </button>
          </div>
        </div>
      </header>

      {/* Main Grid Layout */}
      <main className="dashboard-grid" style={{ flex: 1 }}>
        {/* Left Side: Graphs */}
        <section style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
          
          {/* Main Visualizer Panel */}
          <div className="glass-panel" style={{ flex: 1, display: 'flex', flexDirection: 'column', minHeight: '400px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
              <h2 className="widget-title" style={{ margin: 0 }}>
                <TrendingUp size={16} /> Multi-Channel X-Ray Light Curves
              </h2>
              <div style={{ display: 'flex', gap: '8px' }}>
                <button 
                  onClick={() => setActiveTab('telemetry')} 
                  className={`sci-fi-btn ${activeTab === 'telemetry' ? '' : 'sci-fi-btn-disabled'}`}
                  style={{ opacity: activeTab === 'telemetry' ? 1 : 0.5 }}
                >
                  X-Ray Intensity
                </button>
                <button 
                  onClick={() => setActiveTab('forecast')} 
                  className={`sci-fi-btn ${activeTab === 'forecast' ? '' : 'sci-fi-btn-disabled'}`}
                  style={{ opacity: activeTab === 'forecast' ? 1 : 0.5, borderColor: '#ffd600', color: '#ffd600' }}
                >
                  Flare Probability Timeline
                </button>
              </div>
            </div>

            {/* Render selected tab chart */}
            <div style={{ flex: 1, position: 'relative', height: '350px' }}>
              {activeTab === 'telemetry' ? (
                <Line data={chartData} options={chartOptions} />
              ) : (
                <Line data={probabilityChartData} options={probabilityChartOptions} />
              )}
            </div>
          </div>

          {/* Database Flare Catalog */}
          <div className="glass-panel" style={{ display: 'flex', flexDirection: 'column' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
              <h2 className="widget-title" style={{ margin: 0 }}>
                <Database size={16} /> Master Catalog Database (Aditya-L1 Nowcasted flares)
              </h2>
              
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                {/* Filter */}
                <select 
                  value={selectedClass} 
                  onChange={(e) => setSelectedClass(e.target.value)}
                  style={{ background: '#0d121d', color: '#f1f3f9', border: '1px solid var(--panel-border)', padding: '6px 12px', borderRadius: '4px', outline: 'none', fontFamily: 'Orbitron', fontSize: '11px' }}
                >
                  <option value="ALL">ALL CLASSES</option>
                  <option value="X">X-CLASS ONLY</option>
                  <option value="M">M-CLASS ONLY</option>
                  <option value="C">C-CLASS ONLY</option>
                  <option value="B">B-CLASS ONLY</option>
                </select>

                <button onClick={exportCatalogueCSV} className="sci-fi-btn" style={{ borderColor: '#00e676', color: '#00e676' }}>
                  <Download size={12} /> Export CSV
                </button>
              </div>
            </div>

            {/* Catalogue Scroll Panel */}
            <div style={{ maxHeight: '240px', overflowY: 'auto', border: '1px solid var(--panel-border)', borderRadius: '6px' }}>
              <table className="custom-table">
                <thead>
                  <tr>
                    <th>Event ID</th>
                    <th>Class</th>
                    <th>Start Time</th>
                    <th>Peak Time (Soft)</th>
                    <th>Peak Time (Hard)</th>
                    <th>Duration</th>
                    <th>SoLEXS Peak (c/s)</th>
                    <th>HEL1OS Peak (c/s)</th>
                    <th>Neupert Effect</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredCatalogue.length === 0 ? (
                    <tr>
                      <td colSpan={9} style={{ textAlign: 'center', color: '#8a99ad', padding: '24px' }}>
                        No flare events catalogued yet.
                      </td>
                    </tr>
                  ) : (
                    filteredCatalogue.map((event, idx) => (
                      <tr key={idx}>
                        <td style={{ fontFamily: 'Orbitron', color: '#00f0ff', fontWeight: 'bold' }}>{event.flare_id}</td>
                        <td>
                          <span className={`flare-class-pill class-${event.class}`}>
                            {event.class}-Class
                          </span>
                        </td>
                        <td>{new Date(event.start_time * 1000).toLocaleTimeString()}</td>
                        <td>{new Date(event.peak_time_soft * 1000).toLocaleTimeString()}</td>
                        <td>{event.peak_time_hard ? new Date(event.peak_time_hard * 1000).toLocaleTimeString() : 'N/A'}</td>
                        <td>{event.duration_seconds}s</td>
                        <td>{event.peak_flux_soft}</td>
                        <td>{event.peak_flux_hard}</td>
                        <td style={{ color: event.neupert_correlated ? '#00e676' : '#8a99ad' }}>
                          {event.neupert_correlated ? 'CORRELATED (dt<0)' : 'UNSTABLE'}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* Right Side: Prediction Gauge & Live Stats */}
        <section style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
          
          {/* Flare Warning Alert Banner */}
          {(latestPoint.nowcast_active || latestPoint.forecast_warning) && (
            <div className="glass-panel" style={{ 
              borderColor: latestPoint.nowcast_active ? '#ff0055' : '#ff6b00', 
              background: latestPoint.nowcast_active ? 'rgba(255, 0, 87, 0.08)' : 'rgba(255, 107, 0, 0.08)',
              animation: 'pulse-danger 2s infinite'
            }}>
              <div style={{ display: 'flex', gap: '12px' }}>
                <AlertTriangle size={24} style={{ color: latestPoint.nowcast_active ? '#ff0055' : '#ff6b00', flexShrink: 0 }} />
                <div>
                  <h3 style={{ 
                    fontFamily: 'Orbitron', 
                    fontSize: '14px', 
                    color: latestPoint.nowcast_active ? '#ff0055' : '#ff6b00',
                    textTransform: 'uppercase',
                    fontWeight: 'bold',
                    letterSpacing: '1px'
                  }}>
                    {latestPoint.nowcast_active ? 'ACTIVE SOLAR FLARE DETECTED' : 'SOLAR PRECURSOR ALERT'}
                  </h3>
                  <p style={{ fontSize: '12px', marginTop: '4px', color: '#f1f3f9' }}>
                    {latestPoint.nowcast_active 
                      ? `Nowcasting active ${latestPoint.nowcast_class}-Class Solar Flare. SoLEXS Flux peak is tracking at ${latestPoint.solexs} counts/s.` 
                      : `A predictive precursor signature is detected! High probability of a C/M/X class flare occurring within the next 15 minutes.`}
                  </p>
                </div>
              </div>
            </div>
          )}

          {/* Forecasting Probability Gauge */}
          <div className="glass-panel" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', textAlign: 'center' }}>
            <h2 className="widget-title" style={{ alignSelf: 'flex-start', width: '100%' }}>
              <Zap size={14} /> Predictive Forecasting
            </h2>

            {/* Circular Gauge */}
            <div style={{ position: 'relative', width: '180px', height: '180px', margin: '20px 0' }}>
              {/* SVG Gauge */}
              <svg width="180" height="180" viewBox="0 0 180 180">
                {/* Background Ring */}
                <circle cx="90" cy="90" r="75" fill="none" stroke="#0e1423" strokeWidth="12" />
                {/* Colored Ring */}
                <circle 
                  cx="90" 
                  cy="90" 
                  r="75" 
                  fill="none" 
                  stroke={
                    latestPoint.forecast_prob >= 0.70 ? '#ff0055' : 
                    latestPoint.forecast_prob >= 0.35 ? '#ff6b00' : '#00e676'
                  } 
                  strokeWidth="12" 
                  strokeDasharray="471.2" // 2 * pi * 75
                  strokeDashoffset={471.2 * (1 - latestPoint.forecast_prob)}
                  strokeLinecap="round"
                  transform="rotate(-90 90 90)"
                  style={{ transition: 'stroke-dashoffset 0.5s ease' }}
                />
              </svg>
              
              {/* Inner Text */}
              <div style={{ position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%, -50%)', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                <span style={{ fontFamily: 'Orbitron', fontSize: '32px', fontWeight: '900', color: latestPoint.forecast_prob >= 0.7 ? '#ff0055' : latestPoint.forecast_prob >= 0.35 ? '#ff6b00' : '#f1f3f9' }}>
                  {Math.round(latestPoint.forecast_prob * 100)}%
                </span>
                <span style={{ fontSize: '9px', color: '#8a99ad', letterSpacing: '1px', textTransform: 'uppercase', marginTop: '2px' }}>
                  Probability
                </span>
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', width: '100%', borderTop: '1px solid var(--panel-border)', paddingTop: '16px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px' }}>
                <span style={{ color: '#8a99ad' }}>Precursor Warning:</span>
                <span style={{ fontWeight: 'bold', color: latestPoint.forecast_warning ? '#ff6b00' : '#8a99ad' }}>
                  {latestPoint.forecast_warning ? 'TRIGGERED' : 'NORMAL'}
                </span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px' }}>
                <span style={{ color: '#8a99ad' }}>Quantifiable Lead Time:</span>
                <span style={{ fontWeight: 'bold', color: '#ffd600', fontFamily: 'Orbitron' }}>
                  ~ {simulatorStatus.metrics.avg_lead_time_ticks} seconds
                </span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px' }}>
                <span style={{ color: '#8a99ad' }}>ML Model ROC-AUC:</span>
                <span style={{ fontWeight: 'bold', color: '#00e676', fontFamily: 'Orbitron' }}>
                  {simulatorStatus.metrics.validation_auc}
                </span>
              </div>
            </div>
          </div>

          {/* Real-time Physical Telemetry Stats */}
          <div className="glass-panel" style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            <h2 className="widget-title">Live Telemetry Details</h2>
            
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px' }}>
              <div style={{ background: '#090e18', padding: '12px', borderRadius: '6px', border: '1px solid var(--panel-border)' }}>
                <span style={{ fontSize: '10px', color: '#8a99ad', letterSpacing: '0.5px', textTransform: 'uppercase' }}>SoLEXS Flux</span>
                <h4 style={{ fontFamily: 'Orbitron', fontSize: '18px', fontWeight: 'bold', color: '#00f0ff', marginTop: '4px' }}>
                  {latestPoint.solexs} <span style={{ fontSize: '10px', fontWeight: 'normal' }}>c/s</span>
                </h4>
              </div>
              
              <div style={{ background: '#090e18', padding: '12px', borderRadius: '6px', border: '1px solid var(--panel-border)' }}>
                <span style={{ fontSize: '10px', color: '#8a99ad', letterSpacing: '0.5px', textTransform: 'uppercase' }}>HEL1OS Flux</span>
                <h4 style={{ fontFamily: 'Orbitron', fontSize: '18px', fontWeight: 'bold', color: '#ff6b00', marginTop: '4px' }}>
                  {latestPoint.hel1os} <span style={{ fontSize: '10px', fontWeight: 'normal' }}>c/s</span>
                </h4>
              </div>
            </div>

            <div style={{ background: '#090e18', padding: '12px', borderRadius: '6px', border: '1px solid var(--panel-border)', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div>
                <span style={{ fontSize: '10px', color: '#8a99ad', letterSpacing: '0.5px', textTransform: 'uppercase' }}>Spectral Hardness Ratio</span>
                <p style={{ fontSize: '11px', color: '#8a99ad', marginTop: '2px' }}>HEL1OS / SoLEXS ratio</p>
              </div>
              <h4 style={{ fontFamily: 'Orbitron', fontSize: '18px', fontWeight: 'bold', color: '#ffd600' }}>
                {latestPoint.hardness_ratio}
              </h4>
            </div>

            {/* Physics explanation info panel */}
            <div style={{ background: 'rgba(0, 240, 255, 0.02)', padding: '12px', borderRadius: '6px', border: '1px dashed rgba(0, 240, 255, 0.15)', fontSize: '11px', color: '#8a99ad', lineHeight: '1.4', display: 'flex', gap: '8px' }}>
              <Info size={16} style={{ color: '#00f0ff', flexShrink: 0 }} />
              <span>
                <strong>Neupert Effect Correlation:</strong> Hard X-rays peak during the steepest rise phase of Soft X-rays, representing the non-thermal electron acceleration preceding the thermal plasma heating.
              </span>
            </div>
          </div>
        </section>
      </main>

      {/* FITS Upload Modal */}
      {showFITSModal && (
        <div style={{ position: 'fixed', top: 0, left: 0, right: 0, bottom: 0, background: 'rgba(0,0,0,0.8)', display: 'flex', justifyContent: 'center', alignItems: 'center', zIndex: 1000, padding: '20px' }}>
          <div className="glass-panel" style={{ width: '100%', maxWidth: '480px', display: 'flex', flexDirection: 'column', gap: '20px' }}>
            <h2 className="widget-title" style={{ margin: 0 }}>
              Ingest Aditya-L1 Level-1 FITS Data
            </h2>
            <p style={{ fontSize: '13px', color: '#8a99ad', lineHeight: '1.4' }}>
              Upload Level-1 spectral files for SoLEXS (Soft X-rays) and HEL1OS (Hard X-rays). The pipeline will parse them, perform temporal alignment, and generate a Master Catalogue.
            </p>

            <form onSubmit={handleFITSUpload} style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                <label style={{ fontSize: '11px', color: '#8a99ad', textTransform: 'uppercase', letterSpacing: '0.5px' }}>SoLEXS Data File (.fits, .lc)</label>
                <input 
                  type="file" 
                  accept=".fits,.lc" 
                  required
                  onChange={(e) => setFileSolexs(e.target.files[0])}
                  style={{ background: '#090e18', border: '1px solid var(--panel-border)', padding: '8px', borderRadius: '4px', color: '#f1f3f9', fontSize: '12px' }}
                />
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                <label style={{ fontSize: '11px', color: '#8a99ad', textTransform: 'uppercase', letterSpacing: '0.5px' }}>HEL1OS Data File (.fits, .lc)</label>
                <input 
                  type="file" 
                  accept=".fits,.lc" 
                  required
                  onChange={(e) => setFileHel1os(e.target.files[0])}
                  style={{ background: '#090e18', border: '1px solid var(--panel-border)', padding: '8px', borderRadius: '4px', color: '#f1f3f9', fontSize: '12px' }}
                />
              </div>

              <div style={{ display: 'flex', gap: '10px', marginTop: '10px', justifyContent: 'flex-end' }}>
                <button 
                  type="button" 
                  onClick={() => setShowFITSModal(false)} 
                  className="sci-fi-btn" 
                  style={{ border: '1px solid rgba(255,255,255,0.1)', opacity: 0.8 }}
                >
                  Cancel
                </button>
                <button 
                  type="submit" 
                  disabled={isUploading}
                  className="sci-fi-btn" 
                  style={{ borderColor: '#00e676', color: '#00e676', opacity: isUploading ? 0.5 : 1 }}
                >
                  {isUploading ? 'Aligning & Cataloguing...' : 'Process Pipeline'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
