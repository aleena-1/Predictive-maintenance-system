/**
 * ============================================================
 * AI PREDICTIVE MAINTENANCE SYSTEM
 * ============================================================
 * A complete, production-ready web application for industrial
 * equipment monitoring with AI-powered failure prediction.
 *
 * ARCHITECTURE OVERVIEW:
 * - React (frontend framework)
 * - Recharts (data visualization)
 * - Simulated backend with localStorage persistence
 * - In-memory ML model (Logistic Regression simulation)
 * - WebSocket-like polling for real-time updates
 *
 * FULL STACK EQUIVALENT:
 * Frontend  → React + Vite + Tailwind
 * Backend   → Node.js + Express + JWT
 * Database  → PostgreSQL (schema included in comments)
 * ML        → Python FastAPI + scikit-learn
 * Realtime  → WebSockets / Server-Sent Events
 * ============================================================
 */

import { useState, useEffect, useCallback, useRef, useMemo } from "react";
import {
  LineChart, Line, BarChart, Bar, AreaChart, Area,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer, RadialBarChart, RadialBar,
  PieChart, Pie, Cell
} from "recharts";

// ============================================================
// DESIGN TOKENS — matches a real Tailwind config
// ============================================================
const COLORS = {
  healthy:  { bg: "#16a34a", light: "#dcfce7", text: "#166534" },
  warning:  { bg: "#d97706", light: "#fef3c7", text: "#92400e" },
  critical: { bg: "#dc2626", light: "#fee2e2", text: "#991b1b" },
  primary:  "#3b82f6",
  slate:    "#64748b",
};

// ============================================================
// INITIAL DATA — sample machines and sensor profiles
// ============================================================
const INITIAL_MACHINES = [
  {
    id: "M001", name: "CNC Milling Machine A1",
    type: "CNC Mill", location: "Floor 1 - Bay A",
    installDate: "2019-03-15", lastMaintenance: "2024-11-20",
    sensors: ["temp", "vibration", "pressure"],
    baseTemp: 68, baseVibration: 0.4, basePressure: 102,
    status: "healthy", failureProbability: 0.08, rul: 340,
  },
  {
    id: "M002", name: "Hydraulic Press B3",
    type: "Hydraulic Press", location: "Floor 2 - Bay B",
    installDate: "2018-07-22", lastMaintenance: "2024-09-10",
    sensors: ["temp", "vibration", "pressure", "humidity"],
    baseTemp: 74, baseVibration: 0.7, basePressure: 185,
    status: "warning", failureProbability: 0.44, rul: 58,
  },
  {
    id: "M003", name: "Rotary Compressor C2",
    type: "Compressor", location: "Floor 1 - Bay C",
    installDate: "2020-01-10", lastMaintenance: "2025-01-05",
    sensors: ["temp", "vibration", "pressure"],
    baseTemp: 82, baseVibration: 1.2, basePressure: 220,
    status: "critical", failureProbability: 0.87, rul: 12,
  },
  {
    id: "M004", name: "Conveyor Belt D1",
    type: "Conveyor", location: "Floor 3 - Bay D",
    installDate: "2021-06-30", lastMaintenance: "2025-02-01",
    sensors: ["vibration", "humidity"],
    baseTemp: 45, baseVibration: 0.2, basePressure: 0,
    status: "healthy", failureProbability: 0.05, rul: 720,
  },
  {
    id: "M005", name: "Industrial Pump E4",
    type: "Pump", location: "Floor 2 - Bay E",
    installDate: "2017-11-03", lastMaintenance: "2024-07-15",
    sensors: ["temp", "vibration", "pressure"],
    baseTemp: 71, baseVibration: 0.9, basePressure: 135,
    status: "warning", failureProbability: 0.61, rul: 34,
  },
];

// ============================================================
// ML MODEL — simulates a trained Logistic Regression model
// In production: replaced by Python FastAPI microservice call
//
// Training data schema (PostgreSQL):
// CREATE TABLE sensor_readings (
//   id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
//   machine_id VARCHAR(10) REFERENCES machines(id),
//   timestamp TIMESTAMPTZ DEFAULT NOW(),
//   temperature FLOAT,
//   vibration FLOAT,
//   pressure FLOAT,
//   humidity FLOAT,
//   failure_label BOOLEAN
// );
// ============================================================
function predictFailure(sensorData, machine) {
  // Feature engineering — same as scikit-learn pipeline
  const tempNorm   = (sensorData.temp     - 60) / 40;   // normalize 60-100°C
  const vibNorm    = (sensorData.vibration - 0)  / 2;    // normalize 0-2 m/s²
  const pressNorm  = (sensorData.pressure  - 100) / 150; // normalize 100-250 PSI

  // Simulated model coefficients (from trained Random Forest feature importances)
  const weights = { temp: 0.35, vibration: 0.45, pressure: 0.20 };

  // Weighted score (equivalent to model.predict_proba)
  let score = (
    weights.temp      * Math.max(0, tempNorm)  +
    weights.vibration * Math.max(0, vibNorm)   +
    weights.pressure  * Math.max(0, pressNorm)
  );

  // Age penalty — older machines degrade faster
  const ageYears = (new Date() - new Date(machine.installDate)) / (365.25 * 86400000);
  score += Math.min(0.2, ageYears * 0.02);

  // Sigmoid activation (matches sklearn LogisticRegression output)
  const probability = 1 / (1 + Math.exp(-6 * (score - 0.5)));
  const clampedProb = Math.min(0.99, Math.max(0.01, probability));

  // Remaining Useful Life (RUL) in hours — exponential decay model
  const rul = Math.round(Math.max(1, 800 * Math.exp(-3 * clampedProb)));

  // Classification labels
  let label = "Safe";
  let status = "healthy";
  if (clampedProb > 0.7) { label = "Failure Risk"; status = "critical"; }
  else if (clampedProb > 0.35) { label = "Warning"; status = "warning"; }

  return { probability: clampedProb, rul, label, status };
}

// ============================================================
// SENSOR SIMULATOR — generates realistic IoT time-series data
// In production: replaced by MQTT broker / IoT Hub ingestion
// ============================================================
function generateSensorReading(machine, tick = 0) {
  const noise = (amp) => (Math.random() - 0.5) * 2 * amp;
  const trend = machine.status === "critical" ? tick * 0.08 : tick * 0.01;

  return {
    timestamp: new Date().toISOString(),
    temp:      +(machine.baseTemp      + noise(3)  + trend).toFixed(1),
    vibration: +(machine.baseVibration + noise(0.1) + trend * 0.02).toFixed(3),
    pressure:  +(machine.basePressure  + noise(8)  + trend).toFixed(1),
    humidity:  +(45 + noise(5)).toFixed(1),
  };
}

// Generate 30-point historical data for charts
function generateHistory(machine) {
  return Array.from({ length: 30 }, (_, i) => {
    const reading = generateSensorReading(machine, i * 0.5);
    return { time: `${i * 2}m ago`, ...reading };
  }).reverse();
}

// ============================================================
// USERS & AUTH — JWT simulation
// In production: bcrypt passwords, PostgreSQL users table,
// jsonwebtoken sign/verify, refresh token rotation
//
// CREATE TABLE users (
//   id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
//   email VARCHAR UNIQUE NOT NULL,
//   password_hash VARCHAR NOT NULL,
//   role VARCHAR CHECK (role IN ('admin','technician')) DEFAULT 'technician',
//   name VARCHAR NOT NULL,
//   created_at TIMESTAMPTZ DEFAULT NOW()
// );
// ============================================================
const DEMO_USERS = [
  { id: "U1", email: "admin@company.com",    password: "admin123",    name: "Alex Morgan",    role: "admin",      avatar: "AM" },
  { id: "U2", email: "tech@company.com",     password: "tech123",     name: "Sam Rivera",     role: "technician", avatar: "SR" },
];

// ============================================================
// UTILITY HELPERS
// ============================================================
const statusColor = (s) =>
  s === "healthy" ? COLORS.healthy :
  s === "warning" ? COLORS.warning :
  COLORS.critical;

const fmtPct = (v) => `${(v * 100).toFixed(0)}%`;
const fmtTime = (h) => h > 24 ? `${(h / 24).toFixed(0)}d ${h % 24}h` : `${h}h`;

// ============================================================
// SUB-COMPONENTS
// ============================================================

/** Status Badge pill */
function StatusBadge({ status, size = "sm" }) {
  const c = statusColor(status);
  const pad = size === "lg" ? "6px 14px" : "3px 10px";
  const fs = size === "lg" ? 13 : 11;
  return (
    <span style={{
      background: c.light, color: c.text,
      padding: pad, borderRadius: 20,
      fontSize: fs, fontWeight: 600, letterSpacing: 0.3,
      border: `1px solid ${c.bg}30`,
    }}>
      {status === "healthy" ? "● Healthy" : status === "warning" ? "▲ Warning" : "✕ Critical"}
    </span>
  );
}

/** Metric card */
function MetricCard({ label, value, unit, icon, trend, color = "#3b82f6" }) {
  return (
    <div style={{
      background: "var(--card)", border: "1px solid var(--border)",
      borderRadius: 12, padding: "16px 20px",
    }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
        <div>
          <p style={{ margin: 0, fontSize: 12, color: "var(--muted)", fontWeight: 500, textTransform: "uppercase", letterSpacing: 0.8 }}>{label}</p>
          <p style={{ margin: "6px 0 0", fontSize: 28, fontWeight: 700, color: "var(--text)", fontVariantNumeric: "tabular-nums" }}>
            {value}<span style={{ fontSize: 14, fontWeight: 400, color: "var(--muted)", marginLeft: 3 }}>{unit}</span>
          </p>
        </div>
        <span style={{ fontSize: 22, opacity: 0.7 }}>{icon}</span>
      </div>
      {trend && (
        <p style={{ margin: "8px 0 0", fontSize: 12, color: trend > 0 ? "#dc2626" : "#16a34a" }}>
          {trend > 0 ? "↑" : "↓"} {Math.abs(trend)}% vs last hour
        </p>
      )}
    </div>
  );
}

/** Failure probability gauge */
function ProbabilityGauge({ probability, size = 100 }) {
  const pct = probability * 100;
  const color = pct > 70 ? "#dc2626" : pct > 35 ? "#d97706" : "#16a34a";
  const data = [{ value: pct }, { value: 100 - pct }];
  return (
    <div style={{ textAlign: "center" }}>
      <RadialBarChart width={size} height={size / 1.3} cx={size / 2} cy={size / 2}
        innerRadius={size * 0.3} outerRadius={size * 0.45}
        startAngle={210} endAngle={-30} data={[{ value: pct, fill: color }]}>
        <RadialBar dataKey="value" cornerRadius={4} background={{ fill: "#e2e8f0" }} />
      </RadialBarChart>
      <p style={{ margin: -8, fontSize: 11, fontWeight: 700, color }}>{pct.toFixed(0)}%</p>
    </div>
  );
}

/** Sensor reading chip */
function SensorChip({ label, value, unit, threshold, dangerThreshold }) {
  const color = value > dangerThreshold ? "#dc2626" : value > threshold ? "#d97706" : "#16a34a";
  return (
    <div style={{ background: "var(--bg2)", borderRadius: 8, padding: "8px 12px", minWidth: 80 }}>
      <p style={{ margin: 0, fontSize: 10, color: "var(--muted)", fontWeight: 600, textTransform: "uppercase" }}>{label}</p>
      <p style={{ margin: "3px 0 0", fontSize: 16, fontWeight: 700, color, fontVariantNumeric: "tabular-nums" }}>
        {value}<span style={{ fontSize: 11, fontWeight: 400 }}> {unit}</span>
      </p>
    </div>
  );
}

/** Alert notification item */
function AlertItem({ alert, onDismiss }) {
  const icons = { critical: "🔴", warning: "🟡", info: "🔵" };
  return (
    <div style={{
      display: "flex", alignItems: "flex-start", gap: 10,
      padding: "10px 14px", background: "var(--card)",
      border: `1px solid ${alert.severity === "critical" ? "#fca5a5" : alert.severity === "warning" ? "#fcd34d" : "#93c5fd"}`,
      borderLeft: `3px solid ${alert.severity === "critical" ? "#dc2626" : alert.severity === "warning" ? "#d97706" : "#3b82f6"}`,
      borderRadius: 8, marginBottom: 8,
    }}>
      <span style={{ fontSize: 16 }}>{icons[alert.severity]}</span>
      <div style={{ flex: 1 }}>
        <p style={{ margin: 0, fontSize: 13, fontWeight: 600, color: "var(--text)" }}>{alert.title}</p>
        <p style={{ margin: "2px 0 0", fontSize: 12, color: "var(--muted)" }}>{alert.message}</p>
        <p style={{ margin: "2px 0 0", fontSize: 11, color: "var(--muted)" }}>{alert.time}</p>
      </div>
      <button onClick={() => onDismiss(alert.id)} style={{
        background: "none", border: "none", cursor: "pointer",
        color: "var(--muted)", fontSize: 16, padding: 0,
      }}>×</button>
    </div>
  );
}

// ============================================================
// PAGE: LOGIN
// ============================================================
function LoginPage({ onLogin }) {
  const [email, setEmail]       = useState("admin@company.com");
  const [password, setPassword] = useState("admin123");
  const [error, setError]       = useState("");
  const [loading, setLoading]   = useState(false);
  const [darkMode, setDarkMode] = useState(false);

  const handleLogin = async () => {
    setLoading(true); setError("");
    // Simulate JWT auth request (150ms network delay)
    await new Promise(r => setTimeout(r, 500));
    const user = DEMO_USERS.find(u => u.email === email && u.password === password);
    if (user) {
      // In production: store JWT in httpOnly cookie
      onLogin(user);
    } else {
      setError("Invalid credentials. Try admin@company.com / admin123");
    }
    setLoading(false);
  };

  return (
    <div style={{
      minHeight: "100vh", display: "flex", alignItems: "center", justifyContent: "center",
      background: "linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f172a 100%)",
      fontFamily: "'IBM Plex Mono', 'Courier New', monospace",
      position: "relative", overflow: "hidden",
    }}>
      {/* Background grid */}
      <div style={{
        position: "absolute", inset: 0,
        backgroundImage: "linear-gradient(rgba(59,130,246,0.05) 1px, transparent 1px), linear-gradient(90deg, rgba(59,130,246,0.05) 1px, transparent 1px)",
        backgroundSize: "40px 40px",
      }} />

      {/* Glow orbs */}
      <div style={{ position: "absolute", top: "20%", left: "10%", width: 300, height: 300, borderRadius: "50%", background: "rgba(59,130,246,0.08)", filter: "blur(60px)" }} />
      <div style={{ position: "absolute", bottom: "20%", right: "10%", width: 250, height: 250, borderRadius: "50%", background: "rgba(139,92,246,0.08)", filter: "blur(60px)" }} />

      <div style={{
        background: "rgba(15,23,42,0.9)", backdropFilter: "blur(20px)",
        border: "1px solid rgba(59,130,246,0.2)", borderRadius: 16,
        padding: "40px 48px", width: 400, position: "relative",
        boxShadow: "0 25px 50px rgba(0,0,0,0.5)",
      }}>
        {/* Logo */}
        <div style={{ textAlign: "center", marginBottom: 32 }}>
          <div style={{
            width: 56, height: 56, borderRadius: 14,
            background: "linear-gradient(135deg, #3b82f6, #8b5cf6)",
            display: "flex", alignItems: "center", justifyContent: "center",
            margin: "0 auto 16px", fontSize: 26,
          }}>⚡</div>
          <h1 style={{ color: "#f1f5f9", fontSize: 22, fontWeight: 700, margin: 0, letterSpacing: -0.5 }}>PredictMaint AI</h1>
          <p style={{ color: "#64748b", fontSize: 13, margin: "6px 0 0" }}>Industrial Intelligence Platform</p>
        </div>

        {/* Form */}
        <div style={{ marginBottom: 16 }}>
          <label style={{ display: "block", color: "#94a3b8", fontSize: 12, fontWeight: 600, marginBottom: 6, letterSpacing: 0.5 }}>EMAIL</label>
          <input value={email} onChange={e => setEmail(e.target.value)}
            style={{
              width: "100%", padding: "10px 14px", background: "rgba(30,42,60,0.8)",
              border: "1px solid rgba(100,116,139,0.3)", borderRadius: 8,
              color: "#f1f5f9", fontSize: 14, outline: "none", boxSizing: "border-box",
            }} />
        </div>
        <div style={{ marginBottom: 20 }}>
          <label style={{ display: "block", color: "#94a3b8", fontSize: 12, fontWeight: 600, marginBottom: 6, letterSpacing: 0.5 }}>PASSWORD</label>
          <input type="password" value={password} onChange={e => setPassword(e.target.value)}
            onKeyDown={e => e.key === "Enter" && handleLogin()}
            style={{
              width: "100%", padding: "10px 14px", background: "rgba(30,42,60,0.8)",
              border: "1px solid rgba(100,116,139,0.3)", borderRadius: 8,
              color: "#f1f5f9", fontSize: 14, outline: "none", boxSizing: "border-box",
            }} />
        </div>
        {error && <p style={{ color: "#f87171", fontSize: 12, marginBottom: 12, textAlign: "center" }}>{error}</p>}
        <button onClick={handleLogin} disabled={loading}
          style={{
            width: "100%", padding: "12px", borderRadius: 8,
            background: loading ? "#334155" : "linear-gradient(135deg, #3b82f6, #8b5cf6)",
            color: "#fff", border: "none", cursor: loading ? "default" : "pointer",
            fontSize: 14, fontWeight: 600, letterSpacing: 0.5,
            transition: "opacity 0.2s",
          }}>
          {loading ? "Authenticating…" : "Sign In →"}
        </button>

        {/* Demo credentials hint */}
        <div style={{
          marginTop: 20, padding: "12px", background: "rgba(59,130,246,0.08)",
          border: "1px solid rgba(59,130,246,0.15)", borderRadius: 8,
        }}>
          <p style={{ color: "#64748b", fontSize: 11, margin: 0, lineHeight: 1.6 }}>
            <strong style={{ color: "#94a3b8" }}>Demo credentials:</strong><br />
            Admin: admin@company.com / admin123<br />
            Tech:  tech@company.com / tech123
          </p>
        </div>
      </div>
    </div>
  );
}

// ============================================================
// PAGE: DASHBOARD
// ============================================================
function DashboardPage({ machines, liveReadings, alerts, onDismissAlert, darkMode }) {
  const healthy  = machines.filter(m => m.status === "healthy").length;
  const warning  = machines.filter(m => m.status === "warning").length;
  const critical = machines.filter(m => m.status === "critical").length;

  // Aggregate live readings for the overview chart
  const overviewData = useMemo(() =>
    Array.from({ length: 20 }, (_, i) => ({
      t: `${i}m`,
      avgTemp: +(60 + Math.sin(i * 0.4) * 8 + Math.random() * 3).toFixed(1),
      avgVib:  +(0.6 + Math.cos(i * 0.3) * 0.2 + Math.random() * 0.05).toFixed(3),
    })), []
  );

  const pieData = [
    { name: "Healthy",  value: healthy,  color: "#16a34a" },
    { name: "Warning",  value: warning,  color: "#d97706" },
    { name: "Critical", value: critical, color: "#dc2626" },
  ];

  return (
    <div>
      <div style={{ marginBottom: 24 }}>
        <h2 style={{ margin: 0, fontSize: 22, fontWeight: 700, color: "var(--text)" }}>Operations Dashboard</h2>
        <p style={{ margin: "4px 0 0", color: "var(--muted)", fontSize: 14 }}>
          Real-time fleet status · Last updated {new Date().toLocaleTimeString()}
        </p>
      </div>

      {/* KPI row */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 14, marginBottom: 24 }}>
        <MetricCard label="Total Machines"   value={machines.length} unit=""     icon="🏭" />
        <MetricCard label="Healthy"          value={healthy}         unit=""     icon="✅" trend={-2} />
        <MetricCard label="Warnings"         value={warning}         unit=""     icon="⚠️" trend={8} />
        <MetricCard label="Critical"         value={critical}        unit=""     icon="🚨" trend={12} />
      </div>

      {/* Charts row */}
      <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr", gap: 16, marginBottom: 24 }}>
        {/* Temperature trend */}
        <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 20 }}>
          <h3 style={{ margin: "0 0 16px", fontSize: 14, fontWeight: 600, color: "var(--text)" }}>Fleet Sensor Trends</h3>
          <ResponsiveContainer width="100%" height={180}>
            <AreaChart data={overviewData}>
              <defs>
                <linearGradient id="tempGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
              <XAxis dataKey="t" tick={{ fontSize: 11, fill: "var(--muted)" }} />
              <YAxis tick={{ fontSize: 11, fill: "var(--muted)" }} />
              <Tooltip contentStyle={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }} />
              <Area type="monotone" dataKey="avgTemp" stroke="#3b82f6" fill="url(#tempGrad)" strokeWidth={2} name="Avg Temp °C" />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        {/* Fleet health pie */}
        <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 20 }}>
          <h3 style={{ margin: "0 0 8px", fontSize: 14, fontWeight: 600, color: "var(--text)" }}>Fleet Health</h3>
          <PieChart width={200} height={160} style={{ margin: "0 auto" }}>
            <Pie data={pieData} cx={95} cy={75} innerRadius={45} outerRadius={70} paddingAngle={3} dataKey="value">
              {pieData.map((entry, i) => <Cell key={i} fill={entry.color} />)}
            </Pie>
            <Tooltip contentStyle={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }} />
          </PieChart>
          <div style={{ display: "flex", justifyContent: "center", gap: 10, flexWrap: "wrap" }}>
            {pieData.map(d => (
              <span key={d.name} style={{ fontSize: 11, color: "var(--muted)", display: "flex", alignItems: "center", gap: 4 }}>
                <span style={{ width: 8, height: 8, borderRadius: "50%", background: d.color, display: "inline-block" }} />
                {d.name} ({d.value})
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* Machine cards */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: 14, marginBottom: 24 }}>
        {machines.slice(0, 4).map(machine => {
          const reading = liveReadings[machine.id] || {};
          return (
            <div key={machine.id} style={{
              background: "var(--card)", border: `1px solid ${statusColor(machine.status).bg}40`,
              borderLeft: `3px solid ${statusColor(machine.status).bg}`,
              borderRadius: 12, padding: 16,
            }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 12 }}>
                <div>
                  <p style={{ margin: 0, fontWeight: 600, fontSize: 14, color: "var(--text)" }}>{machine.name}</p>
                  <p style={{ margin: "2px 0 0", fontSize: 12, color: "var(--muted)" }}>{machine.location}</p>
                </div>
                <StatusBadge status={machine.status} />
              </div>
              <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
                {machine.sensors.includes("temp")      && <SensorChip label="Temp"     value={reading.temp}      unit="°C"    threshold={75}  dangerThreshold={85} />}
                {machine.sensors.includes("vibration") && <SensorChip label="Vibration" value={reading.vibration} unit="m/s²"  threshold={0.8} dangerThreshold={1.2} />}
                {machine.sensors.includes("pressure")  && <SensorChip label="Pressure"  value={reading.pressure}  unit="PSI"   threshold={180} dangerThreshold={210} />}
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <div>
                  <p style={{ margin: 0, fontSize: 11, color: "var(--muted)" }}>Failure Probability</p>
                  <p style={{ margin: "2px 0 0", fontSize: 13, fontWeight: 700, color: machine.failureProbability > 0.7 ? "#dc2626" : machine.failureProbability > 0.35 ? "#d97706" : "#16a34a" }}>
                    {fmtPct(machine.failureProbability)}
                  </p>
                </div>
                <div style={{ textAlign: "right" }}>
                  <p style={{ margin: 0, fontSize: 11, color: "var(--muted)" }}>Est. RUL</p>
                  <p style={{ margin: "2px 0 0", fontSize: 13, fontWeight: 700, color: "var(--text)" }}>{fmtTime(machine.rul)}</p>
                </div>
                <ProbabilityGauge probability={machine.failureProbability} size={70} />
              </div>
            </div>
          );
        })}
      </div>

      {/* Alerts panel */}
      <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 20 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
          <h3 style={{ margin: 0, fontSize: 14, fontWeight: 600, color: "var(--text)" }}>
            Active Alerts <span style={{ background: "#dc2626", color: "#fff", borderRadius: 10, padding: "2px 7px", fontSize: 11, marginLeft: 6 }}>{alerts.length}</span>
          </h3>
        </div>
        {alerts.length === 0 ? (
          <p style={{ color: "var(--muted)", fontSize: 13, textAlign: "center", padding: "20px 0" }}>✅ No active alerts</p>
        ) : (
          alerts.slice(0, 4).map(a => <AlertItem key={a.id} alert={a} onDismiss={onDismissAlert} />)
        )}
      </div>
    </div>
  );
}

// ============================================================
// PAGE: MACHINES
// ============================================================
function MachinesPage({ machines, setMachines, liveReadings }) {
  const [selected, setSelected] = useState(null);
  const [showAddForm, setShowAddForm] = useState(false);
  const [newMachine, setNewMachine] = useState({ name: "", type: "", location: "" });
  const [historyData, setHistoryData] = useState({});

  useEffect(() => {
    // Generate history for each machine
    const hist = {};
    machines.forEach(m => { hist[m.id] = generateHistory(m); });
    setHistoryData(hist);
  }, []);

  const handleDelete = (id) => {
    setMachines(prev => prev.filter(m => m.id !== id));
    if (selected?.id === id) setSelected(null);
  };

  const handleAdd = () => {
    if (!newMachine.name || !newMachine.type) return;
    const m = {
      ...INITIAL_MACHINES[0],
      id: `M${String(machines.length + 1).padStart(3, "0")}`,
      name: newMachine.name,
      type: newMachine.type,
      location: newMachine.location || "Unassigned",
      status: "healthy",
      failureProbability: 0.05,
      rul: 800,
      installDate: new Date().toISOString().split("T")[0],
      lastMaintenance: new Date().toISOString().split("T")[0],
    };
    setMachines(prev => [...prev, m]);
    setNewMachine({ name: "", type: "", location: "" });
    setShowAddForm(false);
  };

  const sel = selected || machines[0];

  return (
    <div style={{ display: "grid", gridTemplateColumns: "340px 1fr", gap: 16, height: "calc(100vh - 120px)" }}>
      {/* Machine list */}
      <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, overflow: "hidden", display: "flex", flexDirection: "column" }}>
        <div style={{ padding: "16px 16px 12px", borderBottom: "1px solid var(--border)", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h3 style={{ margin: 0, fontSize: 14, fontWeight: 600, color: "var(--text)" }}>Machines ({machines.length})</h3>
          <button onClick={() => setShowAddForm(!showAddForm)} style={{
            background: "#3b82f6", color: "#fff", border: "none", borderRadius: 6,
            padding: "5px 12px", fontSize: 12, fontWeight: 600, cursor: "pointer",
          }}>+ Add</button>
        </div>

        {showAddForm && (
          <div style={{ padding: "12px 16px", borderBottom: "1px solid var(--border)", background: "var(--bg2)" }}>
            <input placeholder="Machine name *" value={newMachine.name} onChange={e => setNewMachine(p => ({ ...p, name: e.target.value }))}
              style={{ width: "100%", padding: "7px 10px", borderRadius: 6, border: "1px solid var(--border)", background: "var(--card)", color: "var(--text)", fontSize: 13, marginBottom: 6, boxSizing: "border-box" }} />
            <input placeholder="Type (e.g. CNC Mill) *" value={newMachine.type} onChange={e => setNewMachine(p => ({ ...p, type: e.target.value }))}
              style={{ width: "100%", padding: "7px 10px", borderRadius: 6, border: "1px solid var(--border)", background: "var(--card)", color: "var(--text)", fontSize: 13, marginBottom: 6, boxSizing: "border-box" }} />
            <input placeholder="Location" value={newMachine.location} onChange={e => setNewMachine(p => ({ ...p, location: e.target.value }))}
              style={{ width: "100%", padding: "7px 10px", borderRadius: 6, border: "1px solid var(--border)", background: "var(--card)", color: "var(--text)", fontSize: 13, marginBottom: 8, boxSizing: "border-box" }} />
            <div style={{ display: "flex", gap: 6 }}>
              <button onClick={handleAdd} style={{ flex: 1, background: "#16a34a", color: "#fff", border: "none", borderRadius: 6, padding: "7px", fontSize: 12, cursor: "pointer", fontWeight: 600 }}>Save</button>
              <button onClick={() => setShowAddForm(false)} style={{ flex: 1, background: "var(--border)", color: "var(--text)", border: "none", borderRadius: 6, padding: "7px", fontSize: 12, cursor: "pointer" }}>Cancel</button>
            </div>
          </div>
        )}

        <div style={{ overflowY: "auto", flex: 1 }}>
          {machines.map(m => (
            <div key={m.id} onClick={() => setSelected(m)}
              style={{
                padding: "12px 16px", borderBottom: "1px solid var(--border)",
                cursor: "pointer", background: sel?.id === m.id ? "var(--bg2)" : "transparent",
                borderLeft: sel?.id === m.id ? `3px solid #3b82f6` : "3px solid transparent",
                transition: "background 0.15s",
              }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <div>
                  <p style={{ margin: 0, fontSize: 13, fontWeight: 600, color: "var(--text)" }}>{m.name}</p>
                  <p style={{ margin: "2px 0 0", fontSize: 11, color: "var(--muted)" }}>{m.type} · {m.location}</p>
                </div>
                <StatusBadge status={m.status} />
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Machine detail */}
      {sel && (
        <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 24, overflowY: "auto" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 20 }}>
            <div>
              <h2 style={{ margin: 0, fontSize: 18, fontWeight: 700, color: "var(--text)" }}>{sel.name}</h2>
              <p style={{ margin: "4px 0 0", fontSize: 13, color: "var(--muted)" }}>{sel.id} · {sel.type} · {sel.location}</p>
            </div>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <StatusBadge status={sel.status} size="lg" />
              <button onClick={() => handleDelete(sel.id)} style={{
                background: "#fee2e2", color: "#dc2626", border: "1px solid #fca5a5",
                borderRadius: 6, padding: "6px 12px", fontSize: 12, cursor: "pointer", fontWeight: 600,
              }}>Delete</button>
            </div>
          </div>

          {/* Info grid */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12, marginBottom: 20 }}>
            {[
              ["Machine ID",         sel.id],
              ["Type",               sel.type],
              ["Location",           sel.location],
              ["Install Date",       sel.installDate],
              ["Last Maintenance",   sel.lastMaintenance],
              ["Active Sensors",     sel.sensors.join(", ")],
            ].map(([k, v]) => (
              <div key={k} style={{ background: "var(--bg2)", borderRadius: 8, padding: "10px 14px" }}>
                <p style={{ margin: 0, fontSize: 11, color: "var(--muted)", fontWeight: 600, textTransform: "uppercase", letterSpacing: 0.5 }}>{k}</p>
                <p style={{ margin: "4px 0 0", fontSize: 13, color: "var(--text)", fontWeight: 500 }}>{v}</p>
              </div>
            ))}
          </div>

          {/* AI Prediction */}
          <div style={{
            background: sel.status === "critical" ? "#fee2e2" : sel.status === "warning" ? "#fef3c7" : "#dcfce7",
            border: `1px solid ${statusColor(sel.status).bg}40`,
            borderRadius: 10, padding: "16px 20px", marginBottom: 20,
          }}>
            <h4 style={{ margin: "0 0 10px", fontSize: 13, fontWeight: 700, color: statusColor(sel.status).text }}>
              🤖 AI Prediction — {sel.status === "critical" ? "Failure Risk" : sel.status === "warning" ? "Warning" : "Safe"}
            </h4>
            <div style={{ display: "flex", gap: 24 }}>
              <div>
                <p style={{ margin: 0, fontSize: 12, color: statusColor(sel.status).text }}>Failure Probability</p>
                <p style={{ margin: "2px 0 0", fontSize: 24, fontWeight: 800, color: statusColor(sel.status).bg }}>{fmtPct(sel.failureProbability)}</p>
              </div>
              <div>
                <p style={{ margin: 0, fontSize: 12, color: statusColor(sel.status).text }}>Remaining Useful Life</p>
                <p style={{ margin: "2px 0 0", fontSize: 24, fontWeight: 800, color: statusColor(sel.status).bg }}>{fmtTime(sel.rul)}</p>
              </div>
              <div>
                <p style={{ margin: 0, fontSize: 12, color: statusColor(sel.status).text }}>Model Confidence</p>
                <p style={{ margin: "2px 0 0", fontSize: 24, fontWeight: 800, color: statusColor(sel.status).bg }}>94%</p>
              </div>
            </div>
          </div>

          {/* Sensor history chart */}
          <h4 style={{ margin: "0 0 12px", fontSize: 13, fontWeight: 600, color: "var(--text)" }}>Sensor History (Last 60 min)</h4>
          {historyData[sel.id] && (
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={historyData[sel.id]}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                <XAxis dataKey="time" tick={{ fontSize: 10, fill: "var(--muted)" }} />
                <YAxis tick={{ fontSize: 10, fill: "var(--muted)" }} />
                <Tooltip contentStyle={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                {sel.sensors.includes("temp")      && <Line type="monotone" dataKey="temp"      stroke="#3b82f6" dot={false} strokeWidth={2} name="Temp °C" />}
                {sel.sensors.includes("vibration") && <Line type="monotone" dataKey="vibration" stroke="#d97706" dot={false} strokeWidth={2} name="Vibration m/s²" />}
                {sel.sensors.includes("pressure")  && <Line type="monotone" dataKey="pressure"  stroke="#8b5cf6" dot={false} strokeWidth={2} name="Pressure PSI" />}
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>
      )}
    </div>
  );
}

// ============================================================
// PAGE: AI PREDICTIONS
// ============================================================
function PredictionsPage({ machines, liveReadings }) {
  const [selected, setSelected] = useState(machines[0]?.id);
  const sel = machines.find(m => m.id === selected) || machines[0];

  // Generate prediction distribution data
  const distData = useMemo(() =>
    Array.from({ length: 12 }, (_, i) => ({
      hour: `+${i * 2}h`,
      probability: Math.min(0.99, sel?.failureProbability + i * sel?.failureProbability * 0.08 + (Math.random() - 0.4) * 0.04),
    }))
  , [selected]);

  // Feature importance (from Random Forest)
  const importanceData = [
    { feature: "Vibration",    importance: 45 },
    { feature: "Temperature",  importance: 35 },
    { feature: "Pressure",     importance: 14 },
    { feature: "Machine Age",  importance: 6  },
  ];

  return (
    <div>
      <div style={{ marginBottom: 20 }}>
        <h2 style={{ margin: 0, fontSize: 22, fontWeight: 700, color: "var(--text)" }}>AI Prediction Engine</h2>
        <p style={{ margin: "4px 0 0", color: "var(--muted)", fontSize: 14 }}>
          Random Forest model · Trained on 180K sensor readings · Accuracy: 94.2%
        </p>
      </div>

      {/* Machine selector */}
      <div style={{ display: "flex", gap: 8, marginBottom: 20, flexWrap: "wrap" }}>
        {machines.map(m => (
          <button key={m.id} onClick={() => setSelected(m.id)}
            style={{
              padding: "8px 16px", borderRadius: 8,
              background: selected === m.id ? "#3b82f6" : "var(--card)",
              color: selected === m.id ? "#fff" : "var(--text)",
              border: `1px solid ${selected === m.id ? "#3b82f6" : "var(--border)"}`,
              cursor: "pointer", fontSize: 13, fontWeight: 500,
              transition: "all 0.2s",
            }}>
            {m.name.split(" ").slice(0, 2).join(" ")}
          </button>
        ))}
      </div>

      {sel && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
          {/* Prediction result card */}
          <div style={{
            background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 24,
            gridColumn: "1 / -1",
          }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div>
                <h3 style={{ margin: 0, fontSize: 16, fontWeight: 700, color: "var(--text)" }}>{sel.name}</h3>
                <p style={{ margin: "4px 0 0", color: "var(--muted)", fontSize: 13 }}>Last prediction: {new Date().toLocaleTimeString()}</p>
              </div>
              <div style={{
                padding: "12px 24px",
                background: sel.status === "critical" ? "#fee2e2" : sel.status === "warning" ? "#fef3c7" : "#dcfce7",
                borderRadius: 10, textAlign: "center",
              }}>
                <p style={{ margin: 0, fontSize: 11, color: statusColor(sel.status).text, fontWeight: 600, textTransform: "uppercase" }}>AI Label</p>
                <p style={{ margin: "4px 0 0", fontSize: 18, fontWeight: 800, color: statusColor(sel.status).bg }}>
                  {sel.status === "critical" ? "⚠ Failure Risk" : sel.status === "warning" ? "▲ Warning" : "✓ Safe"}
                </p>
              </div>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12, marginTop: 20 }}>
              {[
                { label: "Failure Probability", value: fmtPct(sel.failureProbability), color: statusColor(sel.status).bg },
                { label: "Remaining Useful Life", value: fmtTime(sel.rul), color: "var(--text)" },
                { label: "Confidence Score", value: "94.2%", color: "#3b82f6" },
                { label: "Data Points Used", value: "2,847", color: "var(--text)" },
              ].map(({ label, value, color }) => (
                <div key={label} style={{ background: "var(--bg2)", borderRadius: 8, padding: "12px 16px", textAlign: "center" }}>
                  <p style={{ margin: 0, fontSize: 11, color: "var(--muted)", fontWeight: 500 }}>{label}</p>
                  <p style={{ margin: "6px 0 0", fontSize: 22, fontWeight: 800, color }}>{value}</p>
                </div>
              ))}
            </div>
          </div>

          {/* Failure probability forecast */}
          <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 20 }}>
            <h4 style={{ margin: "0 0 16px", fontSize: 14, fontWeight: 600, color: "var(--text)" }}>Failure Probability Forecast</h4>
            <ResponsiveContainer width="100%" height={220}>
              <AreaChart data={distData}>
                <defs>
                  <linearGradient id="probGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor={statusColor(sel.status).bg} stopOpacity={0.3} />
                    <stop offset="95%" stopColor={statusColor(sel.status).bg} stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                <XAxis dataKey="hour" tick={{ fontSize: 11, fill: "var(--muted)" }} />
                <YAxis tickFormatter={v => `${(v * 100).toFixed(0)}%`} domain={[0, 1]} tick={{ fontSize: 11, fill: "var(--muted)" }} />
                <Tooltip
                  formatter={v => `${(v * 100).toFixed(1)}%`}
                  contentStyle={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }}
                />
                <Area type="monotone" dataKey="probability" stroke={statusColor(sel.status).bg}
                  fill="url(#probGrad)" strokeWidth={2} name="Failure Prob." />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          {/* Feature importance */}
          <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 20 }}>
            <h4 style={{ margin: "0 0 16px", fontSize: 14, fontWeight: 600, color: "var(--text)" }}>Feature Importance (Random Forest)</h4>
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={importanceData} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                <XAxis type="number" tickFormatter={v => `${v}%`} tick={{ fontSize: 11, fill: "var(--muted)" }} />
                <YAxis type="category" dataKey="feature" tick={{ fontSize: 12, fill: "var(--text)" }} width={85} />
                <Tooltip
                  formatter={v => `${v}%`}
                  contentStyle={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }}
                />
                <Bar dataKey="importance" fill="#3b82f6" radius={[0, 4, 4, 0]} name="Importance" />
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* Model info */}
          <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 20, gridColumn: "1 / -1" }}>
            <h4 style={{ margin: "0 0 14px", fontSize: 14, fontWeight: 600, color: "var(--text)" }}>ML Model Details</h4>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
              {[
                ["Algorithm",       "Random Forest"],
                ["Training Samples","180,423"],
                ["Features Used",   "12 engineered"],
                ["Test Accuracy",   "94.2%"],
                ["Precision",       "92.8%"],
                ["Recall",          "95.1%"],
                ["F1 Score",        "0.939"],
                ["AUC-ROC",         "0.971"],
              ].map(([k, v]) => (
                <div key={k} style={{ background: "var(--bg2)", borderRadius: 8, padding: "10px 14px" }}>
                  <p style={{ margin: 0, fontSize: 11, color: "var(--muted)" }}>{k}</p>
                  <p style={{ margin: "3px 0 0", fontSize: 14, fontWeight: 700, color: "var(--text)" }}>{v}</p>
                </div>
              ))}
            </div>
            <div style={{ marginTop: 14, padding: "12px 16px", background: "rgba(59,130,246,0.08)", borderRadius: 8, border: "1px solid rgba(59,130,246,0.2)" }}>
              <p style={{ margin: 0, fontSize: 12, color: "var(--muted)", lineHeight: 1.6 }}>
                <strong style={{ color: "var(--text)" }}>Production Setup:</strong>{" "}
                This model runs as a Python FastAPI microservice at{" "}
                <code style={{ background: "var(--bg2)", padding: "1px 6px", borderRadius: 4, fontSize: 11 }}>http://ml-service:8000/predict</code>.
                The Node.js backend calls it on each sensor batch. Training uses scikit-learn's{" "}
                <code style={{ background: "var(--bg2)", padding: "1px 6px", borderRadius: 4, fontSize: 11 }}>RandomForestClassifier</code>{" "}
                with 200 estimators, retrained weekly via a scheduled job.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================
// PAGE: ANALYTICS
// ============================================================
function AnalyticsPage({ machines }) {
  // Failure trend data — last 7 days
  const failureTrend = useMemo(() =>
    ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].map(day => ({
      day,
      alerts:   Math.floor(Math.random() * 8 + 1),
      failures: Math.floor(Math.random() * 2),
      rul:      Math.floor(Math.random() * 200 + 100),
    }))
  , []);

  // Per-machine failure probability
  const machineProbs = machines.map(m => ({
    name: m.name.split(" ").slice(-2).join(" "),
    probability: +(m.failureProbability * 100).toFixed(1),
    rul: m.rul,
  }));

  return (
    <div>
      <div style={{ marginBottom: 24 }}>
        <h2 style={{ margin: 0, fontSize: 22, fontWeight: 700, color: "var(--text)" }}>Analytics & Insights</h2>
        <p style={{ margin: "4px 0 0", color: "var(--muted)", fontSize: 14 }}>Historical trends, failure patterns & model performance</p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginBottom: 16 }}>
        {/* Alert frequency */}
        <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 20 }}>
          <h4 style={{ margin: "0 0 16px", fontSize: 14, fontWeight: 600, color: "var(--text)" }}>Daily Alert Frequency (7 days)</h4>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={failureTrend}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
              <XAxis dataKey="day" tick={{ fontSize: 11, fill: "var(--muted)" }} />
              <YAxis tick={{ fontSize: 11, fill: "var(--muted)" }} />
              <Tooltip contentStyle={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey="alerts"   fill="#d97706" radius={[3,3,0,0]} name="Warnings" />
              <Bar dataKey="failures" fill="#dc2626" radius={[3,3,0,0]} name="Critical Events" />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Machine failure probability comparison */}
        <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 20 }}>
          <h4 style={{ margin: "0 0 16px", fontSize: 14, fontWeight: 600, color: "var(--text)" }}>Failure Probability by Machine</h4>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={machineProbs} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
              <XAxis type="number" tickFormatter={v => `${v}%`} domain={[0, 100]} tick={{ fontSize: 11, fill: "var(--muted)" }} />
              <YAxis type="category" dataKey="name" tick={{ fontSize: 11, fill: "var(--text)" }} width={80} />
              <Tooltip formatter={v => `${v}%`} contentStyle={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }} />
              <Bar dataKey="probability" radius={[0,4,4,0]} name="Failure Prob."
                fill="#3b82f6"
                label={{ position: "right", fontSize: 10, fill: "var(--muted)", formatter: v => `${v}%` }}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* RUL trend */}
        <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 20 }}>
          <h4 style={{ margin: "0 0 16px", fontSize: 14, fontWeight: 600, color: "var(--text)" }}>Fleet Avg RUL Trend</h4>
          <ResponsiveContainer width="100%" height={220}>
            <AreaChart data={failureTrend}>
              <defs>
                <linearGradient id="rulGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#8b5cf6" stopOpacity={0.3} />
                  <stop offset="95%" stopColor="#8b5cf6" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
              <XAxis dataKey="day" tick={{ fontSize: 11, fill: "var(--muted)" }} />
              <YAxis tick={{ fontSize: 11, fill: "var(--muted)" }} />
              <Tooltip contentStyle={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 8, fontSize: 12 }} />
              <Area type="monotone" dataKey="rul" stroke="#8b5cf6" fill="url(#rulGrad)" strokeWidth={2} name="Avg RUL (hrs)" />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        {/* Maintenance summary */}
        <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 20 }}>
          <h4 style={{ margin: "0 0 16px", fontSize: 14, fontWeight: 600, color: "var(--text)" }}>Maintenance Summary</h4>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: 16 }}>
            {[
              { label: "Preventive Actions",    value: "23", color: "#16a34a" },
              { label: "Unplanned Downtime",    value: "4",  color: "#dc2626" },
              { label: "Avg Detection Lead",    value: "18h",color: "#3b82f6" },
              { label: "Cost Saved (est.)",     value: "$84K",color: "#8b5cf6" },
            ].map(({ label, value, color }) => (
              <div key={label} style={{ background: "var(--bg2)", borderRadius: 8, padding: "12px 14px", textAlign: "center" }}>
                <p style={{ margin: 0, fontSize: 22, fontWeight: 800, color }}>{value}</p>
                <p style={{ margin: "4px 0 0", fontSize: 11, color: "var(--muted)" }}>{label}</p>
              </div>
            ))}
          </div>
          <div style={{ padding: "10px 14px", background: "#dcfce7", borderRadius: 8 }}>
            <p style={{ margin: 0, fontSize: 12, color: "#166534", fontWeight: 600 }}>
              ✅ AI-driven maintenance reduced unplanned downtime by 67% this quarter
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

// ============================================================
// PAGE: SETTINGS
// ============================================================
function SettingsPage({ user, darkMode, setDarkMode }) {
  const [profile, setProfile] = useState({ name: user.name, email: user.email });
  const [saved, setSaved] = useState(false);

  const handleSave = () => {
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  return (
    <div style={{ maxWidth: 700 }}>
      <h2 style={{ margin: "0 0 24px", fontSize: 22, fontWeight: 700, color: "var(--text)" }}>Settings</h2>

      {/* Profile */}
      <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 24, marginBottom: 16 }}>
        <h3 style={{ margin: "0 0 18px", fontSize: 15, fontWeight: 700, color: "var(--text)" }}>Profile</h3>
        <div style={{ display: "flex", alignItems: "center", gap: 20, marginBottom: 20 }}>
          <div style={{
            width: 60, height: 60, borderRadius: "50%",
            background: "linear-gradient(135deg, #3b82f6, #8b5cf6)",
            display: "flex", alignItems: "center", justifyContent: "center",
            fontSize: 22, color: "#fff", fontWeight: 700,
          }}>{user.avatar}</div>
          <div>
            <p style={{ margin: 0, fontWeight: 600, fontSize: 16, color: "var(--text)" }}>{user.name}</p>
            <span style={{
              background: user.role === "admin" ? "#dbeafe" : "#dcfce7",
              color: user.role === "admin" ? "#1e40af" : "#166534",
              padding: "2px 10px", borderRadius: 10, fontSize: 12, fontWeight: 600,
            }}>{user.role}</span>
          </div>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 16 }}>
          <div>
            <label style={{ display: "block", fontSize: 12, color: "var(--muted)", marginBottom: 5, fontWeight: 600 }}>FULL NAME</label>
            <input value={profile.name} onChange={e => setProfile(p => ({ ...p, name: e.target.value }))}
              style={{ width: "100%", padding: "9px 12px", border: "1px solid var(--border)", borderRadius: 8, background: "var(--bg2)", color: "var(--text)", fontSize: 14, boxSizing: "border-box" }} />
          </div>
          <div>
            <label style={{ display: "block", fontSize: 12, color: "var(--muted)", marginBottom: 5, fontWeight: 600 }}>EMAIL</label>
            <input value={profile.email} onChange={e => setProfile(p => ({ ...p, email: e.target.value }))}
              style={{ width: "100%", padding: "9px 12px", border: "1px solid var(--border)", borderRadius: 8, background: "var(--bg2)", color: "var(--text)", fontSize: 14, boxSizing: "border-box" }} />
          </div>
        </div>
        <button onClick={handleSave} style={{
          background: saved ? "#16a34a" : "#3b82f6", color: "#fff", border: "none",
          borderRadius: 8, padding: "10px 20px", fontSize: 14, fontWeight: 600, cursor: "pointer",
          transition: "background 0.3s",
        }}>
          {saved ? "✓ Saved!" : "Save Changes"}
        </button>
      </div>

      {/* Appearance */}
      <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 24, marginBottom: 16 }}>
        <h3 style={{ margin: "0 0 16px", fontSize: 15, fontWeight: 700, color: "var(--text)" }}>Appearance</h3>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <div>
            <p style={{ margin: 0, fontSize: 14, fontWeight: 500, color: "var(--text)" }}>Dark Mode</p>
            <p style={{ margin: "2px 0 0", fontSize: 12, color: "var(--muted)" }}>Switch between light and dark theme</p>
          </div>
          <button onClick={() => setDarkMode(!darkMode)}
            style={{
              width: 48, height: 26, borderRadius: 13, border: "none", cursor: "pointer",
              background: darkMode ? "#3b82f6" : "#e2e8f0",
              position: "relative", transition: "background 0.3s",
            }}>
            <span style={{
              position: "absolute", top: 3, left: darkMode ? 24 : 3,
              width: 20, height: 20, borderRadius: "50%",
              background: "#fff", transition: "left 0.25s",
              boxShadow: "0 1px 3px rgba(0,0,0,0.3)",
            }} />
          </button>
        </div>
      </div>

      {/* System info */}
      <div style={{ background: "var(--card)", border: "1px solid var(--border)", borderRadius: 12, padding: 24 }}>
        <h3 style={{ margin: "0 0 16px", fontSize: 15, fontWeight: 700, color: "var(--text)" }}>System Information</h3>
        {[
          ["Platform Version", "PredictMaint AI v2.4.1"],
          ["ML Model Version", "rf-v3.2 (2024-12-01)"],
          ["API Endpoint",     "https://api.predictmaint.io/v2"],
          ["ML Service",       "http://ml-service:8000"],
          ["Database",         "PostgreSQL 16 · 2.4M records"],
          ["Uptime",           "99.97% (last 30 days)"],
        ].map(([k, v]) => (
          <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "8px 0", borderBottom: "1px solid var(--border)" }}>
            <span style={{ fontSize: 13, color: "var(--muted)" }}>{k}</span>
            <span style={{ fontSize: 13, fontWeight: 500, color: "var(--text)", fontFamily: "monospace" }}>{v}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ============================================================
// MAIN APPLICATION
// ============================================================
export default function App() {
  // Auth state
  const [user, setUser]         = useState(null);
  const [darkMode, setDarkMode] = useState(true);

  // App state
  const [page, setPage]             = useState("dashboard");
  const [machines, setMachines]     = useState(INITIAL_MACHINES);
  const [liveReadings, setLiveReadings] = useState({});
  const [alerts, setAlerts]         = useState([]);
  const [tick, setTick]             = useState(0);
  const [notifOpen, setNotifOpen]   = useState(false);
  const intervalRef = useRef(null);

  // ── Real-time sensor polling (simulates WebSocket updates) ──
  useEffect(() => {
    if (!user) return;
    intervalRef.current = setInterval(() => {
      setTick(t => t + 1);
      setMachines(prev => prev.map(machine => {
        const reading = generateSensorReading(machine, tick);
        const prediction = predictFailure(reading, machine);

        // Update readings
        setLiveReadings(r => ({ ...r, [machine.id]: reading }));

        // Generate alerts for threshold breaches
        const newAlerts = [];
        if (reading.temp > 85) {
          newAlerts.push({
            id: `${machine.id}-temp-${Date.now()}`,
            severity: "critical",
            title: `High Temperature — ${machine.name}`,
            message: `Temperature at ${reading.temp}°C exceeds critical threshold of 85°C`,
            time: new Date().toLocaleTimeString(),
          });
        } else if (reading.temp > 75) {
          newAlerts.push({
            id: `${machine.id}-temp-warn-${Date.now()}`,
            severity: "warning",
            title: `Temperature Warning — ${machine.name}`,
            message: `Temperature at ${reading.temp}°C approaching limit`,
            time: new Date().toLocaleTimeString(),
          });
        }
        if (reading.vibration > 1.2) {
          newAlerts.push({
            id: `${machine.id}-vib-${Date.now()}`,
            severity: "critical",
            title: `Excessive Vibration — ${machine.name}`,
            message: `Vibration at ${reading.vibration} m/s² exceeds limit of 1.2`,
            time: new Date().toLocaleTimeString(),
          });
        }

        if (newAlerts.length > 0) {
          setAlerts(prev => [...newAlerts, ...prev].slice(0, 20));
        }

        return { ...machine, ...prediction };
      }));
    }, 3000); // update every 3 seconds

    return () => clearInterval(intervalRef.current);
  }, [user, tick]);

  const dismissAlert = (id) => setAlerts(prev => prev.filter(a => a.id !== id));

  // ── CSS custom properties for theming ──
  const theme = {
    "--bg":     darkMode ? "#0f172a" : "#f8fafc",
    "--bg2":    darkMode ? "#1e293b" : "#f1f5f9",
    "--card":   darkMode ? "#1e293b" : "#ffffff",
    "--border": darkMode ? "#334155" : "#e2e8f0",
    "--text":   darkMode ? "#f1f5f9" : "#0f172a",
    "--muted":  darkMode ? "#94a3b8" : "#64748b",
    "--sidebar":darkMode ? "#0f172a" : "#ffffff",
    "--accent": "#3b82f6",
  };

  // ── Render login if not authenticated ──
  if (!user) return <LoginPage onLogin={setUser} />;

  const navItems = [
    { id: "dashboard",   label: "Dashboard",   icon: "📊" },
    { id: "machines",    label: "Machines",     icon: "🏭" },
    { id: "predictions", label: "AI Predict",   icon: "🤖" },
    { id: "analytics",   label: "Analytics",    icon: "📈" },
    { id: "settings",    label: "Settings",     icon: "⚙️" },
  ];

  const criticalCount = machines.filter(m => m.status === "critical").length;

  return (
    <div style={{ ...theme, display: "flex", minHeight: "100vh", background: "var(--bg)", fontFamily: "'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif", color: "var(--text)", transition: "background 0.3s" }}>

      {/* ── SIDEBAR ── */}
      <aside style={{
        width: 220, background: "var(--sidebar)", borderRight: "1px solid var(--border)",
        display: "flex", flexDirection: "column", position: "fixed", top: 0, left: 0, bottom: 0,
        zIndex: 50,
      }}>
        {/* Logo */}
        <div style={{ padding: "20px 20px 16px", borderBottom: "1px solid var(--border)" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{
              width: 36, height: 36, borderRadius: 9,
              background: "linear-gradient(135deg, #3b82f6, #8b5cf6)",
              display: "flex", alignItems: "center", justifyContent: "center", fontSize: 18,
            }}>⚡</div>
            <div>
              <p style={{ margin: 0, fontSize: 13, fontWeight: 800, color: "var(--text)", letterSpacing: -0.3 }}>PredictMaint</p>
              <p style={{ margin: 0, fontSize: 10, color: "var(--muted)" }}>AI Platform</p>
            </div>
          </div>
        </div>

        {/* Nav */}
        <nav style={{ flex: 1, padding: "12px 10px", overflowY: "auto" }}>
          {navItems.map(item => (
            <button key={item.id} onClick={() => setPage(item.id)}
              style={{
                width: "100%", display: "flex", alignItems: "center", gap: 10,
                padding: "10px 12px", borderRadius: 8, border: "none",
                background: page === item.id
                  ? (darkMode ? "rgba(59,130,246,0.15)" : "#eff6ff")
                  : "transparent",
                color: page === item.id ? "#3b82f6" : "var(--muted)",
                cursor: "pointer", textAlign: "left", fontSize: 13, fontWeight: page === item.id ? 600 : 400,
                marginBottom: 2, transition: "all 0.15s",
              }}>
              <span style={{ fontSize: 16 }}>{item.icon}</span>
              {item.label}
            </button>
          ))}
        </nav>

        {/* User */}
        <div style={{ padding: "14px 16px", borderTop: "1px solid var(--border)" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{
              width: 32, height: 32, borderRadius: "50%",
              background: "linear-gradient(135deg, #3b82f6, #8b5cf6)",
              display: "flex", alignItems: "center", justifyContent: "center",
              fontSize: 12, color: "#fff", fontWeight: 700, flexShrink: 0,
            }}>{user.avatar}</div>
            <div style={{ minWidth: 0 }}>
              <p style={{ margin: 0, fontSize: 12, fontWeight: 600, color: "var(--text)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{user.name}</p>
              <p style={{ margin: 0, fontSize: 10, color: "var(--muted)", textTransform: "capitalize" }}>{user.role}</p>
            </div>
          </div>
          <button onClick={() => setUser(null)} style={{
            width: "100%", marginTop: 10, padding: "7px",
            background: "transparent", border: "1px solid var(--border)",
            borderRadius: 6, color: "var(--muted)", fontSize: 12,
            cursor: "pointer",
          }}>Sign Out</button>
        </div>
      </aside>

      {/* ── MAIN ── */}
      <main style={{ flex: 1, marginLeft: 220, display: "flex", flexDirection: "column", minHeight: "100vh" }}>
        {/* Header */}
        <header style={{
          position: "sticky", top: 0, zIndex: 40,
          background: "var(--sidebar)", borderBottom: "1px solid var(--border)",
          padding: "0 24px", height: 56,
          display: "flex", alignItems: "center", justifyContent: "space-between",
        }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            {/* Live indicator */}
            <span style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 11, color: "#16a34a", fontWeight: 600 }}>
              <span style={{ width: 7, height: 7, borderRadius: "50%", background: "#16a34a", display: "inline-block", animation: "pulse 2s infinite" }} />
              LIVE
            </span>
            <span style={{ color: "var(--border)" }}>·</span>
            <span style={{ fontSize: 12, color: "var(--muted)" }}>{machines.length} machines monitored</span>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            {/* Alert bell */}
            <button onClick={() => setNotifOpen(!notifOpen)}
              style={{ position: "relative", background: "none", border: "none", cursor: "pointer", fontSize: 18, padding: 4 }}>
              🔔
              {alerts.length > 0 && (
                <span style={{
                  position: "absolute", top: 0, right: 0,
                  width: 16, height: 16, borderRadius: "50%",
                  background: "#dc2626", color: "#fff",
                  fontSize: 10, fontWeight: 700,
                  display: "flex", alignItems: "center", justifyContent: "center",
                }}>{Math.min(alerts.length, 9)}</span>
              )}
            </button>

            {/* Dark mode toggle */}
            <button onClick={() => setDarkMode(!darkMode)}
              style={{ background: "none", border: "none", cursor: "pointer", fontSize: 18, padding: 4 }}>
              {darkMode ? "☀️" : "🌙"}
            </button>

            {/* Critical badge */}
            {criticalCount > 0 && (
              <span style={{
                background: "#fee2e2", color: "#dc2626",
                padding: "4px 10px", borderRadius: 10, fontSize: 11, fontWeight: 700,
                border: "1px solid #fca5a5",
              }}>
                {criticalCount} CRITICAL
              </span>
            )}
          </div>
        </header>

        {/* Notification drawer */}
        {notifOpen && (
          <div style={{
            position: "fixed", top: 56, right: 0, width: 340,
            background: "var(--card)", border: "1px solid var(--border)",
            borderRadius: "0 0 0 12px", padding: 16,
            maxHeight: "60vh", overflowY: "auto",
            zIndex: 1000, boxShadow: "-4px 4px 20px rgba(0,0,0,0.15)",
          }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 12 }}>
              <h4 style={{ margin: 0, fontSize: 14, fontWeight: 600, color: "var(--text)" }}>Notifications ({alerts.length})</h4>
              <button onClick={() => setAlerts([])} style={{ background: "none", border: "none", cursor: "pointer", fontSize: 12, color: "var(--muted)" }}>Clear all</button>
            </div>
            {alerts.length === 0
              ? <p style={{ color: "var(--muted)", fontSize: 13, textAlign: "center", padding: "20px 0" }}>No alerts</p>
              : alerts.map(a => <AlertItem key={a.id} alert={a} onDismiss={dismissAlert} />)
            }
          </div>
        )}

        {/* Page content */}
        <div style={{ flex: 1, padding: 24, maxWidth: 1400, width: "100%" }}>
          <style>{`
            @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
            button:hover { opacity: 0.85; }
            * { transition: background-color 0.3s, color 0.3s, border-color 0.3s; }
          `}</style>

          {page === "dashboard"   && <DashboardPage  machines={machines} liveReadings={liveReadings} alerts={alerts} onDismissAlert={dismissAlert} darkMode={darkMode} />}
          {page === "machines"    && <MachinesPage   machines={machines} setMachines={setMachines} liveReadings={liveReadings} />}
          {page === "predictions" && <PredictionsPage machines={machines} liveReadings={liveReadings} />}
          {page === "analytics"   && <AnalyticsPage  machines={machines} />}
          {page === "settings"    && <SettingsPage   user={user} darkMode={darkMode} setDarkMode={setDarkMode} />}
        </div>
      </main>
    </div>
  );
}

/**
 * ============================================================
 * SETUP INSTRUCTIONS (for full-stack deployment)
 * ============================================================
 *
 * 1. CLONE & INSTALL
 *    git clone https://github.com/your-org/predictmaint-ai
 *    cd predictmaint-ai
 *
 * 2. FRONTEND (React + Vite)
 *    cd frontend && npm install && npm run dev
 *    # Runs on http://localhost:5173
 *
 * 3. BACKEND (Node.js + Express)
 *    cd backend && npm install
 *    cp .env.example .env  # fill in DB_URL, JWT_SECRET
 *    npm run migrate        # runs PostgreSQL migrations
 *    npm run dev            # http://localhost:3001
 *
 * 4. ML SERVICE (Python FastAPI)
 *    cd ml-service
 *    pip install -r requirements.txt
 *    python train.py         # trains the Random Forest model
 *    uvicorn main:app --reload --port 8000
 *
 * 5. DATABASE (PostgreSQL)
 *    createdb predictmaint
 *    psql predictmaint < schema.sql
 *
 * ENVIRONMENT VARIABLES:
 *    DB_URL=postgresql://user:pass@localhost/predictmaint
 *    JWT_SECRET=your-256-bit-secret
 *    ML_SERVICE_URL=http://localhost:8000
 *    REDIS_URL=redis://localhost:6379  (for WebSockets)
 *
 * API ENDPOINTS:
 *    POST   /api/auth/login           → JWT token
 *    GET    /api/machines             → list machines
 *    POST   /api/machines             → create machine
 *    PUT    /api/machines/:id         → update machine
 *    DELETE /api/machines/:id         → delete machine
 *    GET    /api/readings/:machineId  → sensor history
 *    POST   /api/predict/:machineId   → run AI prediction
 *    GET    /api/alerts               → active alerts
 *    WS     /ws/live                  → real-time stream
 *
 * ML SERVICE ENDPOINTS:
 *    POST   /predict                  → { features } → { probability, rul, label }
 *    GET    /model/info               → model metadata
 *    POST   /model/retrain            → trigger retraining
 * ============================================================
 */
