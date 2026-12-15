import os, sys, importlib.util
import numpy as np
import pytest
from mirage import protocol as P

BC = "/Users/aaditya/mirage/work/claude/semg-handoff/v3/bench2ch/bench_check.py"


@pytest.fixture(scope="module")
def B():
    spec = importlib.util.spec_from_file_location("bench_check_real", BC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def samples(n=50, seed=0):
    return np.random.default_rng(seed).integers(1000, 2300, (n, 2))


def test_crc_and_frames_identical_to_bench_check(B):
    x = samples()
    assert P.crc16(b"123456789") == B.crc16(b"123456789") == 0x29B1       # CRC-16/CCITT-FALSE check value
    assert P.encode_data(7, 12345, 3, 0, x) == B.encode_data(7, 12345, 3, 0, x)
    assert P.encode_frame(3, b"pong") == B.encode_frame(3, b"pong")


def test_roundtrip_real_encoder_into_our_parser(B):
    stream = b"".join(B.encode_data(i, i * 25000, 0, 0, samples(50, i)) for i in range(10))
    dec = P.BenchDecoder()
    emg, _ = dec.feed(stream)
    exp = np.vstack([samples(50, i) for i in range(10)])
    assert emg.shape == (500, 2) and np.array_equal(emg, exp.astype(np.float32))
    assert dec.frames == 10 and dec.lost_frames == 0 and dec.bad_crc == 0


def test_framer_roundtrip_and_real_parser_reads_ours(B):
    fr = P.BenchFramer()
    x = np.random.default_rng(1).uniform(1600, 1700, (333, 2))
    b = fr.push(x[:123]) + fr.push(x[123:])
    assert len(fr.rest) == 33
    rp = B.Parser()                                     # the REAL parser decodes our bytes
    got = [B.decode_data(pl)["s"] for t, pl in rp.feed(b) if t == 1]
    assert np.array_equal(np.vstack(got), np.rint(x[:300]))
    assert rp.bad_crc == 0


def test_byte_by_byte_feed():
    stream = P.encode_data(0, 0, 0, 0, samples()) + P.encode_frame(3, b"pong bench2ch fw1")
    dec = P.BenchDecoder()
    n = 0
    infos = []
    for i in range(len(stream)):
        e, inf = dec.feed(stream[i:i + 1])
        n += len(e)
        infos += inf
    assert n == 50 and infos == ["pong bench2ch fw1"]


def test_bad_crc_resync(B):
    f = [B.encode_data(i, 0, 0, 0, samples(50, i)) for i in range(5)]
    bad = bytearray(f[2])
    bad[20] ^= 0xFF                                     # corrupt a payload byte
    stream = f[0] + f[1] + bytes(bad) + b"\x00\x13garbage\xA5" + f[3] + f[4]
    dec = P.BenchDecoder()
    emg, _ = dec.feed(stream)
    assert dec.bad_crc >= 1
    assert dec.frames == 4                              # frame 2 dropped, 0,1,3,4 recovered
    assert dec.lost_frames == 1                         # seq gap 1 -> 3 noticed
    assert np.array_equal(emg[100:150], samples(50, 3).astype(np.float32))


def test_duplicate_and_restart():
    f = [P.encode_data(i, 0, 0, 0, samples()) for i in (0, 1, 1, 2, 0, 1)]
    dec = P.BenchDecoder()
    emg, _ = dec.feed(b"".join(f))
    assert dec.frames == 5 and len(emg) == 250 and dec.lost_frames == 0


def test_status_decode():
    import struct
    pl = struct.pack("<IIIIHHBBBB", 1000, 2000, 1, 2, 2000, 0, 1, 1, 1, 2)
    assert P.decode_status(pl)["rate_hz"] == 2000 and P.decode_status(pl)["pin2"] == 2


def test_text_line():
    line = "ax=0.01 ay=-0.02 az=0.99 g | gx=1.5 gy=-2.0 gz=0.0 dps | emg=123 emg2=45 pinch=0 gv=4095 touch=0 target=1 tgt=0 mac=1 phone=0 pc=0 q=1"
    d = P.parse_line(line)
    assert d["ax"] == 0.01 and d["az"] == 0.99 and d["gy"] == -2.0 and d["emg"] == 123 and d["emg2"] == 45 and P.is_imu_line(d)
    assert P.parse_line("") is None and P.parse_line("I2C scan:") is None
    assert P.parse_line("ax=1 ay=2 az=3 gx=4 gy=5 gz=6 emg=7")["emg2"] is None        # older firmware, no emg2
    assert P.parse_line('{"ax":1,"ay":2,"az":3,"gx":0,"gy":0,"gz":0}')["az"] == 3.0


def test_udp_packet():
    adc = np.stack([np.arange(20) + 1000, np.arange(20) + 2000], 1)
    pk = P.parse_udp_packet(P.encode_udp_packet(100, adc, glove=[1] * 20, imu_raw=(0, 0, 16384, 131, 0, -131), flags=1, target=2, dropped=5))
    assert pk["first_idx"] == 100 and pk["n"] == 20 and pk["target"] == 2 and pk["dropped"] == 5
    assert np.array_equal(pk["adc"], adc) and pk["glove"].sum() == 20
    assert np.allclose(pk["imu"], [0, 0, 1, 1, 0, -1])
    assert P.parse_udp_packet(b"XX" + b"\0" * 40) is None and P.parse_udp_packet(b"EM\x01") is None
    assert P.HDR.size == 16
