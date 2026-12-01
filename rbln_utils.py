import streamlit as st

#rbln_utils.py

import threading, time, subprocess, json
import numpy as np

def get_rbln_utilization(device_ids=(0,)):
    try:
        result = subprocess.run(["rbln-smi", "-j"], capture_output=True, text=True, timeout=5, check=True)
        devices = json.loads(result.stdout)["devices"]
        selected = [d for d in devices if int(d["npu"]) in device_ids]
        if len(selected) != len(device_ids): return None

        def watts(value):
            s = str(value).strip()
            if s.endswith("uW"): return float(s[:-2]) / 1e6
            if s.endswith("W"): return float(s[:-1])
            raise ValueError(f"Unknown power unit: {s}")

        powers = [watts(d["card_power"]) for d in selected]
        utils = [float(d["util"]) for d in selected]
        return float(np.mean(utils)), float(sum(powers))
    except Exception as e:
        print(f"RBLN monitoring error: {e}")
        return None

class RBLNPowerMonitor:
    def __init__(self, interval=1.0, device_ids=(0,)):
        self.interval, self.device_ids = interval, device_ids
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = None

    def _monitor(self):
        while not self.stop_event.is_set():
            result = get_rbln_utilization(self.device_ids)
            if result is not None:
                util, power = result
                self.samples.append((time.perf_counter(), util, power))
            self.stop_event.wait(self.interval)

    def start(self):
        self.samples = []
        self.stop_event.clear()
        self.t0 = time.perf_counter()
        self.thread = threading.Thread(target=self._monitor, daemon=True)
        self.thread.start()

    def stop(self):
        self.t1 = time.perf_counter()
        self.stop_event.set()
        if self.thread is not None: self.thread.join()

    def summary(self, n_images):
        #samples = [(t, u, p) for t, u, p in self.samples if self.t0 <= t <= self.t1]
        duration = self.t1 - self.t0
        if not self.samples: return None

        avg_power = float(np.mean([p for t, u, p in self.samples]))
        avg_util = float(np.mean([u for t, u, p in self.samples]))
        energy = avg_power * duration
        
        return {
            "avg_power_w": avg_power,
            "avg_util_pct": avg_util,
            "energy_j": energy,
            "joules_per_image": energy / n_images if n_images else float("nan"),
            "images_per_joule": n_images / energy if energy > 0 else float("nan"),
            "power_samples": len(self.samples)
        }
def npu_run(mod, arr):
    """Unified call adapter for different SDK shapes."""
    # Create the dictionary wrapper using the global INPUT_NAME or find it dynamically
    input_name = getattr(mod, "_index_to_input_name", [None])[0] or "input"
    
    try:
        # Most Rebellions RBLN runtimes expect the mapped dictionary setup
        return mod.run({input_name: arr})
    except Exception:
        # Fallback to direct array if dictionary mapping fails
        try:
            return mod.run(arr)
        except Exception:
            return mod(arr)

def inject_app_theme():
    st.markdown("""
    <style>
    .stApp { background: #0b1220; color: #e5e7eb; }
    .block-container { padding-top: 1.0rem; padding-bottom: 1.2rem; max-width: 1500px; }
    h1,h2,h3,h4 { color: #f8fafc; letter-spacing: -0.02em; }
    .app-hero {
        background: linear-gradient(135deg,#0f172a 0%,#111827 45%,#0b1220 100%);
        border: 1px solid rgba(148,163,184,.18);
        border-radius: 18px; padding: 14px 18px 10px 18px; margin-bottom: 12px;
        box-shadow: 0 12px 32px rgba(0,0,0,.20);
    }
    .app-title { font-size: 2.05rem; font-weight: 800; color: #f8fafc; line-height: 1.15; margin: 0 0 4px 0; }
    .app-subtitle { color: #94a3b8; font-size: .95rem; margin: 0; }
    .panel {
        background: linear-gradient(180deg,rgba(30,41,59,.78),rgba(15,23,42,.78));
        border: 1px solid rgba(148,163,184,.16);
        border-radius: 16px; padding: 12px 14px 10px 14px; margin: 10px 0 12px 0;
        box-shadow: 0 10px 28px rgba(0,0,0,.16);
    }
    .subpanel {
        background: rgba(255,255,255,.03);
        border: 1px solid rgba(148,163,184,.12);
        border-radius: 14px; padding: 10px 12px; min-height: 108px;
    }
    .panel-title { font-size: 1.18rem; font-weight: 750; color: #f8fafc; margin: 0 0 10px 0; }
    .tiny { color: #94a3b8; font-size: .88rem; }
    .kv { display:flex; justify-content:space-between; gap:12px; font-size:.93rem; padding:2px 0; }
    .kv .k { color:#94a3b8; } .kv .v { color:#f8fafc; font-weight:600; text-align:right; }
    .badge {
        display:inline-flex; align-items:center; gap:8px; border-radius:999px; padding:4px 10px;
        font-size:.85rem; font-weight:650; border:1px solid transparent;
    }
    .badge.ok { background:rgba(34,197,94,.12); color:#86efac; border-color:rgba(34,197,94,.22); }
    .badge.warn { background:rgba(245,158,11,.12); color:#fcd34d; border-color:rgba(245,158,11,.22); }
    .badge.err { background:rgba(239,68,68,.12); color:#fca5a5; border-color:rgba(239,68,68,.22); }
    .dot { width:8px; height:8px; border-radius:50%; background:currentColor; display:inline-block; }
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { background:#111827; border-color:rgba(148,163,184,.18); }
    .stTextInput input, .stNumberInput input { background:#111827; color:#f8fafc; }
    .stRadio label, .stCheckbox label, .stSelectbox label, .stSlider label { color:#e5e7eb !important; }
    .stButton > button {
        background: linear-gradient(180deg,#2563eb,#1d4ed8); color:white; border:none; border-radius:12px;
        font-weight:700; padding:.5rem .95rem; box-shadow: 0 8px 18px rgba(37,99,235,.22);
    }
    .stButton > button:hover { background: linear-gradient(180deg,#3b82f6,#2563eb); }
    .stTabs [data-baseweb="tab-list"] { gap:8px; }
    .stTabs [data-baseweb="tab"] {
        background:#111827; border:1px solid rgba(148,163,184,.14); border-radius:12px 12px 0 0;
        padding:.55rem .95rem; color:#cbd5e1;
    }
    .stTabs [aria-selected="true"] { background:#0f172a; color:#f8fafc; }
    .stDataFrame, div[data-testid="stMetric"] { border-radius: 12px; }
   
    /* Long multiselect model-name tags */
    div[data-baseweb="tag"] {
        width: auto !important;
        max-width: none !important;
        flex: 0 0 auto !important;
    }
    
    div[data-baseweb="tag"] > span {
        width: auto !important;
        max-width: none !important;
    }
    
    div[data-baseweb="tag"] span[title] {
        width: auto !important;
        max-width: none !important;
        overflow: visible !important;
        text-overflow: unset !important;
        white-space: nowrap !important;
    }
    </style>
    """, unsafe_allow_html=True)

def hero(title, subtitle=""):
    st.markdown(f"""
    <div class="app-hero">
      <div class="app-title">{title}</div>
      <div class="app-subtitle">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)

def panel_begin(title, icon=""):
    st.markdown(f'<div class="panel"><div class="panel-title">{icon} {title}</div>', unsafe_allow_html=True)

def panel_end():
    st.markdown('</div>', unsafe_allow_html=True)

def subpanel_begin():
    st.markdown('<div class="subpanel">', unsafe_allow_html=True)

def subpanel_end():
    st.markdown('</div>', unsafe_allow_html=True)

def kv(label, value):
    st.markdown(f'<div class="kv"><span class="k">{label}</span><span class="v">{value}</span></div>', unsafe_allow_html=True)

def status_badge(text, kind="ok"):
    st.markdown(f'<span class="badge {kind}"><span class="dot"></span>{text}</span>', unsafe_allow_html=True)


# Test block
#print(get_rbln_utilization((0,)))

#m = RBLNPowerMonitor(interval=1.0, device_ids=(0,))
#m.start()
#time.sleep(5)
#m.stop()

#print(m.samples)
#print(m.summary(100))