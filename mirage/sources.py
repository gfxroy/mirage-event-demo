"""sources.py - where samples come from.

  HardwareHub  : serial auto-detect (/dev/cu.usbmodem*, /dev/cu.usbserial*) + optional UDP 8773 listener, with
                 hot-plug re-scan.  Runs in background threads; pull() drains what has arrived.
  SimSource    : physics simulator -> real bench2ch frame bytes -> the SAME Parser/BenchDecoder as hardware.
  Orientation  : complementary filter (pitch/roll) - design from semg-sw/host/imu.py (ImuProcessor.update, alpha 0.98,
                 accel pitch = atan2(ay, sqrt(ax^2+az^2)), roll = atan2(-ax, az), gyro gx->pitch, gy->roll).

Chunk (what pull() returns): dict(emg_mV [N,2] float32 | None, imu [M,6] (g, deg/s) | None, imu_fs, pose|None, truth|None)

BLE: NOT supported.  The wristband's BLE service only carries 16 B IMU telemetry and a 10 B mouse packet
(SCAN_NOTES.md); raw EMG is never sent over BLE, so there is nothing for this pipeline to consume.
"""
from __future__ import annotations
import glob
import math
import socket
import threading
import time
import numpy as np

from . import protocol as P
from .config import FS, GAINS, SERIAL_GLOBS, SERIAL_BAUD, UDP_PORT, BAND_PORT, DC_MV


# =============================================================== orientation
class Orientation:
    """Complementary filter.  update(acc_g[M,3], gyr_dps[M,3], dt) -> (pitch_deg, roll_deg)."""

    def __init__(self, alpha=0.98):
        self.alpha = alpha
        self.pitch = 0.0
        self.roll = 0.0
        self.init = False

    def reset(self):
        self.pitch = self.roll = 0.0
        self.init = False

    def update(self, acc, gyr, dt):
        for a, g in zip(np.asarray(acc, float), np.asarray(gyr, float)):
            ax, ay, az = a
            n = math.sqrt(ax * ax + ay * ay + az * az)
            ok = n > 0.5                                   # no usable gravity vector -> gyro only
            ap = math.degrees(math.atan2(ay, max(1e-4, math.sqrt(ax * ax + az * az))))
            ar = math.degrees(math.atan2(-ax, az if abs(az) > 1e-4 else 1e-4))
            if not self.init and ok:
                self.pitch, self.roll, self.init = ap, ar, True
                continue
            self.pitch += g[0] * dt
            self.roll += g[1] * dt
            if ok:
                self.pitch = self.alpha * self.pitch + (1 - self.alpha) * ap
                self.roll = self.alpha * self.roll + (1 - self.alpha) * ar
        return self.pitch, self.roll


# =============================================================== hardware
def list_serial_ports():
    out = []
    for g in SERIAL_GLOBS:
        out += glob.glob(g)
    return sorted(set(out))


class HardwareHub:
    """Serial (bench2ch or production text) + UDP.  Thread-safe; start() once, pull() often."""

    PROBE_S = 1.3
    STALE_S = 3.0
    RETRY_S = 8.0

    def __init__(self, enable_udp=True, port_lister=list_serial_ports, serial_mod=None, udp_port=UDP_PORT):
        self._lock = threading.Lock()
        self._emg: list = []
        self._imu: list = []
        self._imu_fs = 50.0
        self._stop = threading.Event()
        self._threads: list = []
        self.port_lister = port_lister
        self._serial_mod = serial_mod
        self.enable_udp = enable_udp
        self.udp_port = udp_port
        self.serial_state = dict(mode="none", port=None, status="no device (plug in the wristband)")
        self.udp_state = dict(active=False, status="udp off", band_ip=None, last_rx=0.0)
        self._bad_until: dict = {}
        self.stats = dict(frames=0, lost_frames=0, bad_crc=0, rx_bytes=0, reconnects=0)
        self.paused = False        # while True, incoming data is discarded (sim has the screen)

    # ------------------------------------------------ lifecycle
    def start(self):
        t = threading.Thread(target=self._serial_loop, name="serial-scan", daemon=True)
        t.start()
        self._threads.append(t)
        if self.enable_udp:
            u = threading.Thread(target=self._udp_loop, name="udp-rx", daemon=True)
            u.start()
            self._threads.append(u)

    def close(self):
        self._stop.set()
        for t in self._threads:
            t.join(timeout=2.0)

    # ------------------------------------------------ public
    def pull(self):
        with self._lock:
            emg, imu = self._emg, self._imu
            self._emg, self._imu = [], []
        return dict(emg_mV=np.concatenate(emg).astype(np.float32) if emg else None,
                    imu=np.vstack(imu).astype(np.float32) if imu else None,
                    imu_fs=self._imu_fs, pose=None, truth=None)

    def device(self):
        """-> dict(mode='serial'|'udp'|'none', port, status)"""
        s = self.serial_state
        if s["mode"] != "none":
            return dict(mode="serial" if s["mode"] in ("bench2ch", "production") else s["mode"], port=s["port"], status=s["status"])
        u = self.udp_state
        if u["active"] and time.time() - u["last_rx"] < self.STALE_S:
            return dict(mode="udp", port="udp:%d" % self.udp_port, status="receiving from %s" % u["band_ip"])
        return dict(mode="none", port=None, status=s["status"])

    def has_emg(self):
        d = self.device()
        return d["mode"] != "none" and not (d["mode"] == "serial" and self.serial_state["mode"] == "production")

    def reset_buffers(self):
        with self._lock:
            self._emg, self._imu = [], []

    # ------------------------------------------------ internals
    def _put(self, emg=None, imu=None, imu_fs=None):
        if self.paused:
            return
        with self._lock:
            if emg is not None and len(emg):
                self._emg.append(emg)
            if imu is not None and len(imu):
                self._imu.append(np.asarray(imu, np.float32).reshape(-1, 6))
            if imu_fs:
                self._imu_fs = imu_fs

    def _serial(self):
        if self._serial_mod is None:
            try:
                import serial
                self._serial_mod = serial
            except ImportError:
                self._serial_mod = False
        return self._serial_mod

    def _set(self, **kw):
        self.serial_state.update(kw)

    def _serial_loop(self):
        ser_mod = self._serial()
        if not ser_mod:
            self._set(mode="none", status="pyserial missing: .venv/bin/pip install pyserial")
            return
        while not self._stop.is_set():
            ports = [p for p in self.port_lister() if self._bad_until.get(p, 0) < time.time()]
            if not ports:
                self._set(mode="none", port=None, status="no device (plug in the wristband)")
                self._stop.wait(1.0)
                continue
            for port in ports:
                if self._stop.is_set():
                    break
                try:
                    self._probe_and_stream(ser_mod, port)
                except Exception as e:                       # port vanished, busy, permission, ...
                    self._set(mode="none", port=None, status="port %s: %s" % (port.rsplit("/", 1)[-1], type(e).__name__))
                    self._bad_until[port] = time.time() + 3.0
            self._stop.wait(0.5)

    def _probe_and_stream(self, ser_mod, port):
        self._set(mode="none", port=port, status="probing %s ..." % port.rsplit("/", 1)[-1])
        ser = ser_mod.Serial(port, SERIAL_BAUD, timeout=0.02)
        try:
            self._stop.wait(1.5 if not getattr(ser, "_fake", False) else 0.05)   # ESP32-S3 may reset on open
            ser.reset_input_buffer()
            dec = P.BenchDecoder()
            text = bytearray()
            ser.write(b"P\n")                              # bench2ch ping (ignored by the production firmware)
            t0 = time.monotonic()
            kind, buf0 = None, b""
            while time.monotonic() - t0 < self.PROBE_S and kind is None:
                data = ser.read(4096)
                if not data:
                    continue
                buf0 += data
                _, infos = dec.feed(data)
                if any("pong bench2ch" in s for s in infos):
                    kind = "bench2ch"
                    break
                text += data
                if text.count(b"\n") >= 2:
                    for ln in bytes(text).split(b"\n")[1:-1]:
                        if P.is_imu_line(P.parse_line(ln.decode("ascii", "ignore"))):
                            kind = "production"
                            break
            if kind is None:
                self._bad_until[port] = time.time() + self.RETRY_S
                self._set(mode="none", port=None, status="no Mirage device on %s (retrying)" % port.rsplit("/", 1)[-1])
                return
            self.stats["reconnects"] += 1
            if kind == "bench2ch":
                self._stream_bench(ser, port, dec)
            else:
                self._stream_text(ser, port)
        finally:
            try:
                ser.close()
            except Exception:
                pass
            if self.serial_state["mode"] != "none":
                self._set(mode="none", port=None, status="disconnected - scanning")

    def _stream_bench(self, ser, port, dec):
        dec.reset()
        ser.write(b"G\n")
        self._set(mode="bench2ch", port=port, status="bench2ch streaming (2 ch, 2000 Hz)")
        last = time.monotonic()
        try:
            while not self._stop.is_set():
                data = ser.read(8192)
                if data:
                    last = time.monotonic()
                    self.stats["rx_bytes"] += len(data)
                    emg, _ = dec.feed(data)
                    self.stats.update(frames=dec.frames, lost_frames=dec.lost_frames, bad_crc=dec.bad_crc)
                    self._put(emg=emg)
                elif time.monotonic() - last > self.STALE_S:
                    self._set(status="no data for %.0f s - re-scanning" % self.STALE_S)
                    return
        finally:
            try:
                ser.write(b"X\n")
            except Exception:
                pass

    def _stream_text(self, ser, port):
        self._set(mode="production", port=port, status="production text lines (IMU only: emg= is RMS counts, not raw EMG)")
        self._imu_fs = 50.0
        buf = bytearray()
        last = time.monotonic()
        while not self._stop.is_set():
            data = ser.read(4096)
            if data:
                last = time.monotonic()
                buf += data
                rows = []
                while b"\n" in buf:
                    ln, _, rest = bytes(buf).partition(b"\n")
                    buf = bytearray(rest)
                    d = P.parse_line(ln.decode("ascii", "ignore"))
                    if P.is_imu_line(d):
                        rows.append([d["ax"], d["ay"], d["az"], d["gx"], d["gy"], d["gz"]])
                if len(buf) > 4096:
                    buf.clear()
                if rows:
                    self._put(imu=np.array(rows, np.float32), imu_fs=50.0)
            elif time.monotonic() - last > self.STALE_S:
                self._set(status="no data for %.0f s - re-scanning" % self.STALE_S)
                return

    # ------------------------------------------------ UDP (supreme_stream.ino, port 8773)
    def _udp_loop(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
            sock.bind(("0.0.0.0", self.udp_port))
        except OSError as e:
            self.udp_state.update(active=False, status="udp %d not available (%s)" % (self.udp_port, type(e).__name__))
            sock.close()
            return
        sock.settimeout(0.3)
        self.udp_state.update(status="listening on udp %d" % self.udp_port)
        last_reg, prev_end, frac = 0.0, None, 0.0
        prev_adc = None
        while not self._stop.is_set():
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            pk = P.parse_udp_packet(data)
            if pk is None:
                continue
            now = time.time()
            self.udp_state.update(active=True, last_rx=now, band_ip=addr[0], status="receiving")
            if now - last_reg > 5.0:                       # like recorder/collector.py: tell the band where to send
                try:
                    sock.sendto(b"SV1R", (addr[0], BAND_PORT))
                except OSError:
                    pass
                last_reg = now
            if self.serial_state["mode"] in ("bench2ch", "production"):
                continue                                   # serial has priority
            # Raw ADC counts @1 kHz -> approx mV (3300/4095, NOT factory-calibrated like bench2ch's analogReadMilliVolts)
            # -> linear 2x upsample to the pipeline's 2000 Hz.
            mv = pk["adc"] * (3300.0 / 4095.0)
            if prev_adc is None or pk["first_idx"] != prev_end:
                prev_adc = mv[0]
            seq = np.vstack([prev_adc, mv])
            mid = (seq[:-1] + seq[1:]) / 2
            up = np.empty((2 * len(mv), 2))
            up[0::2], up[1::2] = mid, mv
            prev_adc, prev_end = mv[-1], pk["first_idx"] + pk["n"]
            self._put(emg=up.astype(np.float32), imu=pk["imu"][None, :], imu_fs=50.0)
        sock.close()


# =============================================================== simulator
class SimSource:
    """sim -> bench2ch frame bytes -> protocol.BenchDecoder (the same class the serial reader uses) -> emg_mV.

    `streamer` is mirage.simsrc.SimStreamer (Agent B); `framer` turns float mV into real frames.  Uses
    simsrc.frames_as_bench2ch if given as `framer_fn` (callable(emg_mV)->bytes), else protocol.BenchFramer
    (which uses the same bench_check-compatible encode_data).
    """

    def __init__(self, streamer=None, framer_fn=None):
        if streamer is None:
            from . import simsrc
            streamer = simsrc.SimStreamer()
        self.streamer = streamer
        self.framer = self._new_framer()
        self.framer_fn = framer_fn
        self.decoder = P.BenchDecoder()
        self.running = False
        self.gesture = "auto"
        self.t = 0.0
        self.frame_bytes = 0

    @staticmethod
    def _new_framer():
        """simsrc.Bench2chEncoder (Agent B, uses the real bench_check.encode_data) if present, else protocol.BenchFramer."""
        try:
            from . import simsrc
            e = simsrc.Bench2chEncoder()
            return e
        except Exception:
            return P.BenchFramer(FS)

    def start(self, gesture="auto"):
        self.gesture = gesture
        self.framer = self._new_framer()
        self.decoder = P.BenchDecoder()
        self.streamer.start(gesture)
        self.running = True

    def stop(self):
        self.streamer.stop()
        self.running = False

    def set_gesture(self, g):
        self.gesture = g
        self.streamer.set_gesture(g)

    def reset(self):
        was, g = self.running, self.gesture
        try:
            self.streamer.stop()
        except Exception:
            pass
        self.framer = self._new_framer()
        self.decoder = P.BenchDecoder()
        self.t = 0.0
        if was:
            self.streamer.start(g)

    def pull(self, dt):
        if not self.running:
            return None
        d = self.streamer.pull(dt)
        if d is None:
            return None
        raw_bytes = (self.framer_fn(d["emg_mV"]) if self.framer_fn else self.framer.push(d["emg_mV"]))
        self.frame_bytes += len(raw_bytes)
        emg, _ = self.decoder.feed(raw_bytes)              # THE SAME decode path as the serial reader
        self.t = d.get("t_end", d.get("t", self.t) + dt)
        pose = d.get("pose")
        return dict(emg_mV=emg if len(emg) else None, imu=d.get("imu"), imu_fs=100.0, pose=pose,
                    truth=d.get("truth_label"), t=self.t)
