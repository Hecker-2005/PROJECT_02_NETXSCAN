# P5_Linux_Runtime/processes/logger.py
import os
import sys
import time
import queue
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

# ANSI Color Codes
RESET = "\033[0m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
GREEN = "\033[92m"   # Added Green for safe traffic!
BOLD = "\033[1m"

def run(alerts_to_logger, shutdown_event):
    print(f"{CYAN}[LOGGER] Engine online. Monitoring threat queues...{RESET}")

    last_print_time = 0.0
    last_severity = None

    while not shutdown_event.is_set():
        try:
            alert = alerts_to_logger.get(timeout=0.5)
        except queue.Empty:
            continue

        sys_state = alert.get("system_state", {})
        inf_state = alert.get("inference", {})

        severity = sys_state.get("severity", "CLEAN")
        score = sys_state.get("threat_score", 0.0)
        trend = sys_state.get("trend", "stable")
        
        flow_state = inf_state.get("flow_state", "BENIGN")
        error = inf_state.get("reconstruction_error", 0.0)

        ts = alert.get("timestamp", time.time())
        if ts > 1e11:  
            ts = ts / 1000.0
            
        current_time = time.time()
        severity_changed = (severity != last_severity)
        
        # --- THE RATE LIMITER ---
        # Print IF the severity just escalated/de-escalated, OR if 0.5 seconds have passed
        if severity_changed or (current_time - last_print_time >= 0.5):
            
            dt_str = datetime.fromtimestamp(ts).strftime('%H:%M:%S.%f')[:-3]
            
            if severity == "ATTACK":
                print(f"{RED}{BOLD}[ {dt_str} ] 🚨 THREAT: ATTACK 🚨 | Score: {score:.2f} ({trend}) | Error: {error:.4f}{RESET}")
            
            elif severity == "ELEVATED":
                print(f"{YELLOW}[ {dt_str} ] ⚠️ SYSTEM ELEVATED ⚠️ | Score: {score:.2f} | Error: {error:.4f}{RESET}")
            
            elif flow_state in ["SUSPICIOUS", "ANOMALOUS"]:
                print(f"{CYAN}[ {dt_str} ] 💧 Flow {flow_state} | Error: {error:.4f} | Bucket Score: {score:.2f}{RESET}")
            
            else:
                # Flow is BENIGN and System is CLEAN
                print(f"{GREEN}[ {dt_str} ] ✅ Flow BENIGN | Error: {error:.4f} | Bucket Score: {score:.2f}{RESET}")

            # Reset the timers and state trackers
            last_print_time = current_time
            last_severity = severity