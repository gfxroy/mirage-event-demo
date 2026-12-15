"""Hardware path against fake serial devices on pseudo-terminals (no real hardware): auto-detect, ping/pong, G, hot-plug."""
import os, pty, select, threading, time, tty
import numpy as np
from mirage import protocol as P
from mirage.sources import HardwareHub, Orientation


class FakeDevice:
    def __init__(self, kind="bench"):
        self.m, s = pty.openpty()
        tty.setraw(self.m); tty.setraw(s)
        self.name = os.ttyname(s)
        self._slave = s
        self.kind, self.stop, self.cmds = kind, False, []
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()

    def run(self):
        streaming, seq, nxt, buf, t0, i = False, 0, 0, b"", time.monotonic(), 0
        while not self.stop:
            if self.kind == "bench" and streaming and time.monotonic() >= nxt:
                x = np.stack([1650 + 5 * np.random.randn(50), 1650 + 5 * np.random.randn(50)], 1).round()
                os.write(self.m, P.encode_data(seq, int((time.monotonic() - t0) * 1e6), 0, 0, x)); seq += 1; nxt += 0.025
            if self.kind == "text" and time.monotonic() >= nxt:
                os.write(self.m, b"ax=0.01 ay=0.02 az=0.99 g | gx=1.0 gy=2.0 gz=3.0 dps | emg=10 emg2=11 pinch=0 gv=0 touch=0 target=1\n"); nxt = time.monotonic() + 0.02
            if select.select([self.m], [], [], 0.002)[0]:
                buf += os.read(self.m, 64)
                while b"\n" in buf:
                    c, buf = buf.split(b"\n", 1)
                    self.cmds.append(c)
                    if self.kind == "bench" and c == b"P":
                        os.write(self.m, P.encode_frame(3, b"pong bench2ch fw1 ch1=GPIO1 ch2=GPIO2 2000Hz"))
                    if self.kind == "bench" and c == b"G":
                        streaming, seq, nxt, t0 = True, 0, time.monotonic(), time.monotonic()
                    if self.kind == "bench" and c == b"X":
                        streaming = False

    def close(self):
        self.stop = True
        self.th.join(1)
        os.close(self.m); os.close(self._slave)


def wait(cond, to=8.0):
    t = time.time()
    while time.time() - t < to:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_bench2ch_autodetect_stream_hotplug():
    dev = FakeDevice("bench")
    ports = [dev.name]
    hub = HardwareHub(enable_udp=False, port_lister=lambda: list(ports))
    hub.STALE_S = 1.0
    hub.start()
    try:
        assert wait(lambda: hub.device()["mode"] == "serial"), hub.serial_state
        assert hub.serial_state["mode"] == "bench2ch" and hub.has_emg()
        time.sleep(1.0)
        got = hub.pull()["emg_mV"]
        assert 1500 < len(got) < 2600, len(got)                       # ~1 s at 2000 Hz
        assert abs(got[:, 0].mean() - 1650) < 3
        assert b"P" in dev.cmds and b"G" in dev.cmds
        # unplug: no data -> re-scan, mode none
        ports.clear()
        dev.close()
        assert wait(lambda: hub.device()["mode"] == "none", 10)
        # plug in a NEW device -> picked up again
        dev2 = FakeDevice("bench")
        ports.append(dev2.name)
        assert wait(lambda: hub.device()["mode"] == "serial", 10), hub.serial_state
        assert hub.stats["reconnects"] >= 2
        dev2.close()
    finally:
        hub.close()


def test_production_text_device_imu_only():
    dev = FakeDevice("text")
    hub = HardwareHub(enable_udp=False, port_lister=lambda: [dev.name])
    hub.start()
    try:
        assert wait(lambda: hub.serial_state["mode"] == "production"), hub.serial_state
        assert not hub.has_emg()
        time.sleep(0.6)
        imu = hub.pull()["imu"]
        assert imu is not None and len(imu) >= 10 and np.allclose(imu[0], [0.01, 0.02, 0.99, 1, 2, 3], atol=1e-4)
    finally:
        hub.close(); dev.close()


def test_silent_port_not_a_mirage_device():
    dev = FakeDevice("silent")
    hub = HardwareHub(enable_udp=False, port_lister=lambda: [dev.name])
    hub.start()
    try:
        assert wait(lambda: "no Mirage device" in hub.serial_state["status"], 6), hub.serial_state
        assert hub.device()["mode"] == "none"
    finally:
        hub.close(); dev.close()


def test_udp_listener():
    import socket
    hub = HardwareHub(enable_udp=True, port_lister=lambda: [], udp_port=18773)
    hub.start()
    try:
        time.sleep(0.4)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        adc = np.stack([np.full(20, 2048), np.full(20, 1024)], 1)
        for k in range(5):
            s.sendto(P.encode_udp_packet(k * 20, adc, imu_raw=(0, 0, 16384, 0, 0, 0)), ("127.0.0.1", 18773))
            time.sleep(0.02)
        assert wait(lambda: hub.device()["mode"] == "udp", 3), hub.udp_state
        ch = hub.pull()
        assert len(ch["emg_mV"]) == 200 and abs(ch["emg_mV"][-1, 0] - 2048 * 3300 / 4095) < 1e-2
        assert ch["imu"].shape == (5, 6) and abs(ch["imu"][0, 2] - 1) < 1e-4
    finally:
        hub.close()


def test_orientation_filter():
    o = Orientation()
    g = np.tile([[0.0, 0.0, 1.0]], (200, 1)); z = np.zeros((200, 3))
    assert abs(o.update(g, z, 0.01)[0]) < 0.1
    tilt = np.tile([[0.0, np.sin(np.radians(30)), np.cos(np.radians(30))]], (500, 1))   # 30 deg pitch
    p, r = o.update(tilt, np.zeros((500, 3)), 0.01)
    assert abs(p - 30) < 1.0 and abs(r) < 1.0
