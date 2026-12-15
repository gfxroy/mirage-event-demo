"""protocol.py - wire formats the Mirage app understands.

1. bench2ch binary frames (USB-CDC).  COPIED from v3/bench2ch/bench_check.py (crc16 :44, encode_frame :49,
   encode_data :52, Parser :54, decode_data :72) and byte layout documented in v3/bench2ch/bench2ch/bench2ch.ino
   (header comment).  tests/test_protocol.py checks this copy against the real bench_check byte for byte.
     frame = A5 5A | type u8 | len u16 LE | payload | crc16 LE   (CRC-16/CCITT-FALSE over type,len,payload)
     type 1 DATA   = seq u32 | t_us u32 | missed u32 | flags u8 | n u8 | n x (ch1_mV u16, ch2_mV u16)   (n=50, 2000 Hz)
     type 2 STATUS = uptime_ms u32 | samples u32 | missed u32 | dropped u32 | rate u16 | selftest u16 | streaming u8 | fw u8 | pin1 u8 | pin2 u8
     type 3 INFO   = ASCII ("pong bench2ch fw1 ch1=GPIO1 ch2=GPIO2 2000Hz")
2. Production "Supreme V1" text line (50 Hz): regex copied from supreme_v1/visualizer/server.py:75 (KV, parse_line).
   Values: ax/ay/az in g, gx/gy/gz in deg/s, emg/emg2 = RMS counts (NOT raw EMG).
3. supreme_stream UDP 'EM' packet (optional): header '<2sBBIHBBI' from idea-sim/recorder/collector.py:21,
   firmware/supreme_stream/supreme_stream.ino:509.  1 kHz raw 12-bit ADC counts + 1 IMU sample per packet.
"""
from __future__ import annotations
import json
import re
import struct
import numpy as np

SYNC = b"\xA5\x5A"
T_DATA, T_STATUS, T_INFO = 1, 2, 3
NPF = 50                      # samples per DATA frame


# ---------------------------------------------------------------- bench2ch frames (copy of bench_check.py)
def crc16(data, c=0xFFFF):
    for b in data:
        c ^= b << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c


def encode_frame(typ, payload):
    h = struct.pack("<BH", typ, len(payload))
    c = crc16(payload, crc16(h))
    return SYNC + h + payload + struct.pack("<H", c)


def encode_data(seq, t_us, missed, flags, samples):
    s = np.asarray(samples, "<u2")
    return encode_frame(T_DATA, struct.pack("<IIIBB", seq, t_us & 0xFFFFFFFF, missed, flags, len(s)) + s.tobytes())


class Parser:
    """Byte-stream -> [(type, payload)].  Resyncs on the next A5 5A after a bad CRC (same as bench_check.Parser)."""

    def __init__(s):
        s.buf = bytearray()
        s.bad_crc = 0
        s.junk = 0

    def feed(s, data):
        s.buf += data
        out = []
        while True:
            i = s.buf.find(SYNC)
            if i < 0:
                if len(s.buf) > 1:
                    s.junk += len(s.buf) - 1
                    del s.buf[:-1]
                break
            if i > 0:
                s.junk += i
                del s.buf[:i]
            if len(s.buf) < 5:
                break
            typ, ln = struct.unpack_from("<BH", s.buf, 2)
            if ln > 1024:
                s.junk += 1
                del s.buf[:2]
                continue
            if len(s.buf) < 5 + ln + 2:
                break
            payload = bytes(s.buf[5:5 + ln])
            (crc,) = struct.unpack_from("<H", s.buf, 5 + ln)
            if crc == crc16(payload, crc16(bytes(s.buf[2:5]))):
                out.append((typ, payload))
                del s.buf[:5 + ln + 2]
            else:
                s.bad_crc += 1
                del s.buf[:2]
        return out


def decode_data(p):
    seq, t_us, missed, flags, n = struct.unpack_from("<IIIBB", p, 0)
    if len(p) < 14 + 4 * n:
        raise ValueError("short DATA payload")
    return dict(seq=seq, t_us=t_us, missed=missed, flags=flags, n=n,
                s=np.frombuffer(p, "<u2", 2 * n, 14).reshape(n, 2).astype(float))


def decode_status(p):
    if len(p) < 24:
        raise ValueError("short STATUS payload")
    up, tot, miss, drop, rate, st, streaming, fw, p1, p2 = struct.unpack_from("<IIIIHHBBBB", p, 0)
    return dict(uptime_ms=up, samples=tot, missed_ticks=miss, dropped_frames=drop, rate_hz=rate,
                selftest_hz=st, streaming=bool(streaming), fw=fw, pin1=p1, pin2=p2)


class BenchDecoder:
    """Parser + DATA decoding + sequence bookkeeping.  feed(bytes) -> (emg_mV [N,2] float32, [info strings]).
    Duplicate frames (same seq) are dropped; a smaller seq is treated as a restart ('G' re-sent)."""

    def __init__(self):
        self.parser = Parser()
        self.last_seq = None
        self.frames = 0
        self.lost_frames = 0
        self.last_missed = 0
        self.info: list[str] = []

    @property
    def bad_crc(self):
        return self.parser.bad_crc

    def reset(self):
        self.last_seq = None

    def feed(self, data):
        chunks, infos = [], []
        for typ, pl in self.parser.feed(data):
            if typ == T_DATA:
                try:
                    d = decode_data(pl)
                except (ValueError, struct.error):
                    continue
                if self.last_seq is not None:
                    if d["seq"] == self.last_seq:
                        continue                                    # duplicate
                    if d["seq"] > self.last_seq:
                        self.lost_frames += d["seq"] - self.last_seq - 1
                self.last_seq = d["seq"]
                self.last_missed = d["missed"]
                self.frames += 1
                chunks.append(d["s"])
            elif typ == T_INFO:
                infos.append(pl.decode("ascii", "ignore"))
        self.info += infos
        emg = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros((0, 2), np.float32)
        return emg, infos


class BenchFramer:
    """Inverse of BenchDecoder: float mV [N,2] -> real bench2ch DATA frame bytes (50 samples per frame, seq/t_us/missed
    like the firmware).  Keeps a remainder so any chunk size works.  Values are rounded/clipped to u16 mV like the ADC."""

    def __init__(self, fs=2000):
        self.fs = fs
        self.seq = 0
        self.n_sent = 0
        self.rest = np.zeros((0, 2))

    def push(self, emg_mV):
        x = np.vstack([self.rest, np.asarray(emg_mV, float).reshape(-1, 2)])
        out = bytearray()
        while len(x) >= NPF:
            blk = np.clip(np.rint(x[:NPF]), 0, 65535)
            t_us = int(self.n_sent * 1e6 / self.fs)
            out += encode_data(self.seq, t_us, 0, 0, blk)
            self.seq += 1
            self.n_sent += NPF
            x = x[NPF:]
        self.rest = x
        return bytes(out)


# ---------------------------------------------------------------- production text line (supreme_v1/visualizer/server.py:75)
KEYS = ("ax", "ay", "az", "gx", "gy", "gz", "emg", "emg2", "pinch", "gv", "touch", "target")
# emg2 before emg: the shorter key must not consume the prefix of emg2.
KV = re.compile(r"\b(ax|ay|az|gx|gy|gz|emg2|emg|pinch|gv|touch|target)\s*=\s*(-?\d+(?:\.\d+)?)")


def parse_line(line):
    """-> dict of floats (ax..az in g, gx..gz in deg/s, emg/emg2 RMS counts, ...) or None."""
    line = line.strip()
    if not line:
        return None
    if line.startswith("{"):
        try:
            d = json.loads(line)
        except Exception:
            return None
        out = {k: float(d[k]) for k in KEYS if k in d and isinstance(d[k], (int, float))}
    else:
        out = {k: float(v) for k, v in KV.findall(line)}
    if not any(k in out for k in ("ax", "gx", "emg", "emg2")):
        return None
    out.setdefault("emg2", None)
    return out


def is_imu_line(d):
    return d is not None and all(k in d for k in ("ax", "ay", "az", "gx", "gy", "gz"))


# ---------------------------------------------------------------- supreme_stream UDP 'EM' packet
HDR = struct.Struct("<2sBBIHBBI")          # 'EM', ver, flags, first_idx, n, target, pad, dropped  (16 bytes)
SAMP = np.dtype([("e1", "<u2"), ("e2", "<u2"), ("g", "u1")])      # 5 bytes per sample
UDP_ADC_FS = 1000                          # supreme_stream samples 1 kHz (idea-sim/recorder/collector.py: fs_emg=1000)
IMU_LSB_G, IMU_LSB_DPS = 16384.0, 131.0    # collector.py disk notes


def parse_udp_packet(data):
    """-> dict(first_idx,n,flags,target,dropped, adc [n,2] raw counts, glove [n], imu [6] g/dps) or None if invalid."""
    if len(data) < HDR.size or data[:2] != b"EM":
        return None
    _, ver, flags, first, n, target, _pad, dropped = HDR.unpack_from(data, 0)
    if len(data) < HDR.size + 5 * n + 12:
        return None
    s = np.frombuffer(data, SAMP, n, HDR.size)
    v = np.frombuffer(data, "<i2", 6, HDR.size + 5 * n).astype(float)
    imu = np.array([v[0] / IMU_LSB_G, v[1] / IMU_LSB_G, v[2] / IMU_LSB_G,
                    v[3] / IMU_LSB_DPS, v[4] / IMU_LSB_DPS, v[5] / IMU_LSB_DPS], np.float32)
    return dict(ver=ver, flags=flags, first_idx=first, n=n, target=target, dropped=dropped,
                adc=np.stack([s["e1"], s["e2"]], 1).astype(np.float64), glove=(s["g"] & 1).astype(np.uint8), imu=imu)


def encode_udp_packet(first_idx, adc, glove=None, imu_raw=(0, 0, 0, 0, 0, 0), flags=0, target=0, dropped=0):
    """Test helper (mirrors supreme_stream.ino layout)."""
    adc = np.asarray(adc, "<u2").reshape(-1, 2)
    n = len(adc)
    rec = np.zeros(n, SAMP)
    rec["e1"], rec["e2"] = adc[:, 0], adc[:, 1]
    if glove is not None:
        rec["g"] = glove
    return HDR.pack(b"EM", 1, flags, first_idx, n, target, 0, dropped) + rec.tobytes() + np.asarray(imu_raw, "<i2").tobytes()
