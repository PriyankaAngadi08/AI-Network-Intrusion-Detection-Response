
import threading
import time
from datetime import datetime, timezone

from scapy.all import sniff, IP, TCP, UDP


class LiveCapture:
    def __init__(self):
        self.interface = "Wi-Fi"
        self.running = False
        self.packet_count = 0
        self.total_bytes = 0
        self.flows = {}
        self.error = None

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None

        self.max_flows = 1000

    def _process_packet(self, packet):
        if IP not in packet:
            return

        ip = packet[IP]
        protocol = ip.proto
        src_port = 0
        dst_port = 0

        if TCP in packet:
            src_port = packet[TCP].sport
            dst_port = packet[TCP].dport
            protocol_name = "TCP"
        elif UDP in packet:
            src_port = packet[UDP].sport
            dst_port = packet[UDP].dport
            protocol_name = "UDP"
        else:
            protocol_name = str(protocol)

        source = (ip.src, src_port)
        destination = (ip.dst, dst_port)

        # Keep both directions of a connection in one flow.
        endpoints = tuple(sorted((source, destination)))
        flow_key = (protocol, endpoints)

        packet_size = len(packet)
        packet_time = float(packet.time)

        with self._lock:
            self.packet_count += 1
            self.total_bytes += packet_size

            if flow_key not in self.flows:
                if len(self.flows) >= self.max_flows:
                    oldest = next(iter(self.flows))
                    del self.flows[oldest]

                self.flows[flow_key] = {
                    "source_ip": ip.src,
                    "destination_ip": ip.dst,
                    "source_port": src_port,
                    "destination_port": dst_port,
                    "protocol": protocol_name,
                    "packets": 0,
                    "bytes": 0,
                    "first_seen": packet_time,
                    "last_seen": packet_time,
                    "min_packet_size": packet_size,
                    "max_packet_size": packet_size,
                }

            flow = self.flows[flow_key]
            flow["packets"] += 1
            flow["bytes"] += packet_size
            flow["last_seen"] = packet_time
            flow["min_packet_size"] = min(
                flow["min_packet_size"], packet_size
            )
            flow["max_packet_size"] = max(
                flow["max_packet_size"], packet_size
            )

    def _capture_loop(self):
        try:
            while not self._stop_event.is_set():
                sniff(
                    iface=self.interface,
                    filter="ip",
                    timeout=1,
                    store=False,
                    prn=self._process_packet,
                )
        except Exception as exc:
            with self._lock:
                self.error = str(exc)
        finally:
            with self._lock:
                self.running = False

    def start(self):
        with self._lock:
            if self.running:
                return {"message": "Capture is already running"}

            self.packet_count = 0
            self.total_bytes = 0
            self.flows.clear()
            self.error = None
            self._stop_event.clear()
            self.running = True

            self._thread = threading.Thread(
                target=self._capture_loop,
                daemon=True,
            )
            self._thread.start()

        return {
            "message": "Live capture started",
            "interface": self.interface,
        }

    def stop(self):
        self._stop_event.set()

        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=3)

        with self._lock:
            self.running = False

        return {"message": "Live capture stopped"}

    def status(self):
        with self._lock:
            flow_list = []

            for key, flow in self.flows.items():
                duration = max(
                    0.0, flow["last_seen"] - flow["first_seen"]
                )

                flow_list.append({
                    **flow,
                    "duration_seconds": round(duration, 4),
                    "first_seen": datetime.fromtimestamp(
                        flow["first_seen"], timezone.utc
                    ).isoformat(),
                    "last_seen": datetime.fromtimestamp(
                        flow["last_seen"], timezone.utc
                    ).isoformat(),
                })

            return {
                "running": self.running,
                "interface": self.interface,
                "packet_count": self.packet_count,
                "total_bytes": self.total_bytes,
                "flow_count": len(self.flows),
                "flows": flow_list[-100:],
                "error": self.error,
                "model_predictions_enabled": False,
            }


live_capture = LiveCapture()
