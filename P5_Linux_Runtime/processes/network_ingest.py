# P5_Linux_Runtime/processes/network_ingest.py

import os
import sys
import time
import queue
import subprocess
import re

from nfstream import NFStreamer, NFPlugin

# ---- project root fix (MANDATORY, same as Phase 4) ----
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

def interactive_interface_selection():
    """
    Scans the system for network interfaces, determines their link state,
    and presents an interactive CLI menu to the user.
    """
    print("\n[+] Scanning network interfaces...")
    try:
        # Ask the Linux kernel for all interfaces and their states
        output = subprocess.check_output(["ip", "-o", "link", "show"], text=True)
        interfaces = []
        
        for line in output.splitlines():
            # Extract interface name (e.g., "1: lo: <...")
            parts = line.split(":")
            if len(parts) < 2:
                continue
            iface = parts[1].strip()
            
            # Extract operational state (UP/DOWN/UNKNOWN)
            state_match = re.search(r'state\s+([^\s]+)', line)
            state = state_match.group(1) if state_match else "DOWN"
            
            # Format the display status cleanly
            if iface == "lo":
                status = "active (loopback)"
            elif state == "UP":
                status = "active"
            else:
                status = "not connected / not active"
                
            interfaces.append({"name": iface, "status": status})
            
    except Exception as e:
        print(f"[!] Error reading interfaces: {e}")
        return "lo"  # Safe fallback if the ip command fails

    print("\nWhich interface to select:")
    for idx, iface in enumerate(interfaces, 1):
        print(f"  {idx}) {iface['name']} ({iface['status']})")

    # Interactive Loop
    while True:
        choice = input(f"\nChoose interface (1-{len(interfaces)}): ").strip()
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(interfaces):
                selected = interfaces[idx]["name"]
                print(f"[*] Selected: {selected}\n")
                return selected
            else:
                print(f"[-] Please select a number between 1 and {len(interfaces)}.")
        except ValueError:
            print("[-] Invalid input. Please enter a number.")


# ---------------- CONFIG ----------------

# If a script passes the interface via environment variable, use it silently.
# Otherwise, trigger the interactive menu.
CAPTURE_INTERFACE = os.getenv("NIDS_INTERFACE")

if not CAPTURE_INTERFACE:
    CAPTURE_INTERFACE = interactive_interface_selection()

ACTIVE_TIMEOUT = 60            # seconds
IDLE_TIMEOUT = 30              # seconds
MAX_PACKETS = 1000             # hard safety cap per flow
QUEUE_PUT_TIMEOUT = 0.01       # seconds

print(f"[INGEST] Capturing on interface: {CAPTURE_INTERFACE}", flush=True)

# ---------------------------------------

class RawDataCollector(NFPlugin):
    """
    Storage-only NFStream plugin.
    Collects RAW packet metadata for Phase 5.3 feature reconstruction.
    NO feature computation is performed here.
    """

    def on_init(self, packet, flow):
        flow.udps.packet_timestamps = []
        flow.udps.packet_sizes = []
        flow.udps.packet_dirs = []
        flow.udps.packet_flags = []

        self._append_packet(packet, flow)

    def on_update(self, packet, flow):
        self._append_packet(packet, flow)

    def _append_packet(self, packet, flow):
        # Enforce hard cap to prevent memory blowups (DDoS safety)
        if len(flow.udps.packet_sizes) >= MAX_PACKETS:
            return

        flow.udps.packet_timestamps.append(packet.time)
        flow.udps.packet_sizes.append(packet.raw_size)
        flow.udps.packet_dirs.append(packet.direction)

        # TCP flag bitmask (Strict alignment with feature_extractor.py)
        # 1 = FIN, 2 = SYN, 4 = RST, 8 = PSH, 16 = ACK, 32 = URG
        flags = 0
        flags |= int(packet.fin) << 0
        flags |= int(packet.syn) << 1
        flags |= int(packet.rst) << 2
        flags |= int(packet.psh) << 3
        flags |= int(packet.ack) << 4
        flags |= int(packet.urg) << 5
        flow.udps.packet_flags.append(flags)
        

def run(network_to_inference, shutdown_event):
    """
    Phase 5.2 ingestion process.
    """

    streamer = NFStreamer(
        source=CAPTURE_INTERFACE,
        promiscuous_mode=True,
        snapshot_length=1536,
        idle_timeout=IDLE_TIMEOUT,
        active_timeout=ACTIVE_TIMEOUT,
        accounting_mode=1,
        n_dissections=20,
        statistical_analysis=False,
        splt_analysis=0,
        udps=[RawDataCollector()],
    )

    stream_iter = iter(streamer)

    try:
        while not shutdown_event.is_set():
            try:
                flow = next(stream_iter)
            except StopIteration:
                break
            except Exception:
                continue

            payload = {
                # --- keys aligned to feature_extractor ---
                "ts_list": flow.udps.packet_timestamps,
                "len_list": flow.udps.packet_sizes,
                "dir_list": flow.udps.packet_dirs,
                "flag_list": flow.udps.packet_flags,
            }

            try:
                network_to_inference.put(payload, timeout=QUEUE_PUT_TIMEOUT)
            except queue.Full:
                continue

    finally:
        # Clean shutdown, ONCE
        del streamer
        time.sleep(0.1)