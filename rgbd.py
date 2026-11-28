#!/usr/bin/env python3
"""rgbd - hands-off RGB effects for LED devices under /sys/class/leds.

Audio comes from whatever the default output sink is (PipeWire follows
default-device changes by itself), devices are discovered by polling sysfs so
unplug/replug just works, and when nothing is playing the lights fall back to
a slow ambient glow.

Run with --list to see what was detected.
"""
import colorsys
import errno
import logging
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np

LEDS = Path("/sys/class/leds")
RATE = 48000
FPS = 30
IDLE_PUSH_EVERY = 3  # while idle, send every Nth frame to the devices (slow glow doesn't need 30 fps)
NBANDS = 17
FFT = 2048
CHUNK = 1600  # frames per read: 1/30 s
SCAN_INTERVAL = 1.0
RETRY_PERMISSION = 30.0
IDLE_DB = -40.0   # overall RMS (dBFS) that counts as playing; below it for SILENCE_HOLD seconds -> idle glow
SILENCE_HOLD = 30.0  # seconds below IDLE_DB before switching to the idle glow
DB_FLOOR = -90.0  # level shown as off (display only; see IDLE_DB for idle detection)
DB_CEIL = -6.0    # level shown as full brightness
CURVE = 2.2       # exponential brightness curve: 0 = linear, higher = steeper at the loud end, dimmer quiet end
ATTACK = 0.02     # seconds; smoothing so small bumps don't flicker
RELEASE = 0.25
COLOR_HUE = 0.55  # colour for audio-reactive lighting when no track title is known (0.55 = cyan)
TITLE_COLOR = 1.0  # 1 = derive the colour from the playing track's title, 0 = always COLOR_HUE
PULSE_LIFE = 1.6
PULSE_SWEEP = 0.4  # seconds for a pulse to travel across a device

# USB vid:pid -> device kind. ASUS ROG Throne (17 underglow + logo), Corsair MM700 (left/right/logo),
# Sony DualSense / DualSense Edge (lightbar; the white player LEDs are left alone).
KINDS = {"0B05:18C5": "stand", "1B1C:1B9B": "mousepad", "054C:0CE6": "controller", "054C:0DF2": "controller"}
HID_ID = re.compile(r"^[0-9A-Fa-f]{4}:([0-9A-Fa-f]{4}):([0-9A-Fa-f]{4})\.[0-9A-Fa-f]+$")

CONFIG = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "rgbd.json"
TUNABLES = ("DB_FLOOR", "DB_CEIL", "CURVE", "ATTACK", "RELEASE", "COLOR_HUE", "IDLE_DB", "SILENCE_HOLD", "TITLE_COLOR")
_defaults = {k: globals()[k] for k in TUNABLES}
_config_mtime = None

log = logging.getLogger("rgbd")
stop = threading.Event()


def reload_config():
    """Apply ~/.config/rgbd.json over the defaults; missing keys fall back, so edits apply live."""
    global _config_mtime
    try:
        mtime = CONFIG.stat().st_mtime
    except OSError:
        mtime = None
    if mtime == _config_mtime:
        return
    _config_mtime = mtime
    values = dict(_defaults)
    try:
        if mtime is not None:
            import json
            values.update({k: float(v) for k, v in json.loads(CONFIG.read_text()).items() if k in TUNABLES})
    except (OSError, ValueError) as e:
        log.warning("ignoring %s: %s", CONFIG, e)
        return
    globals().update(values)
    log.info("settings: %s", ", ".join(f"{k}={values[k]}" for k in TUNABLES))


def hid_parent(led):
    """(instance name, "VID:PID") of the HID device an LED belongs to, from its sysfs path.
    Some drivers name LEDs after the input node (input48:...), which changes on reconnect."""
    for parent in Path(os.path.realpath(led)).parents:
        m = HID_ID.match(parent.name)
        if m:
            return parent.name, f"{m[1]}:{m[2]}".upper()
    return None


def scan():
    """Return {group_key: (kind, {zone: led_dir})} for all known devices."""
    found = {}
    try:
        entries = sorted(LEDS.iterdir())
    except OSError:
        return found
    for p in entries:
        if ":rgb:" not in p.name or not (p / "multi_intensity").exists():
            continue
        hid = hid_parent(p)
        kind = hid and KINDS.get(hid[1])
        if kind:
            found.setdefault(hid[0], (kind, {}))[1][p.name.split(":rgb:", 1)[1]] = p
    return found


class Device(threading.Thread):
    """Owns one physical device; writes the latest frame it was given."""

    def __init__(self, key, kind, zones):
        super().__init__(daemon=True, name=key)
        self.key, self.kind, self.zones = key, kind, zones
        self.cv = threading.Condition()
        self.frame = None
        self.dead = None  # None while healthy, else the error
        self.last = {}

    def push(self, frame):
        with self.cv:
            self.frame = frame
            self.cv.notify()

    def run(self):
        fds = {}
        try:
            for zone, d in self.zones.items():
                (d / "brightness").write_text((d / "max_brightness").read_text())
                fds[zone] = os.open(d / "multi_intensity", os.O_WRONLY)
            while not stop.is_set():
                with self.cv:
                    while self.frame is None and not stop.is_set():
                        self.cv.wait(0.5)
                    frame, self.frame = self.frame, None
                if frame is None:
                    continue
                for zone, rgb in frame.items():
                    if self.last.get(zone) != rgb:
                        os.pwrite(fds[zone], b"%d %d %d" % rgb, 0)
                        self.last[zone] = rgb
        except OSError as e:
            self.dead = e
        finally:
            for fd in fds.values():
                os.close(fd)


class Audio(threading.Thread):
    """Captures the default sink's monitor and keeps a spectrum up to date."""

    def __init__(self):
        super().__init__(daemon=True, name="audio")
        self.lock = threading.Lock()
        self.bands = np.zeros((2, NBANDS))  # per channel: left, right
        self.lr = (0.0, 0.0)
        self.last_sound = 0.0
        self.proc = None
        self.ring = np.zeros((FFT, 2), dtype=np.float32)
        self.window = np.hanning(FFT).astype(np.float32)
        edges = np.logspace(math.log10(40), math.log10(14000), NBANDS + 1)
        bin_hz = RATE / FFT
        ranges = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            a = int(lo / bin_hz)
            ranges.append((a, max(a + 1, int(hi / bin_hz))))
        self.ranges = ranges
        self.lo = np.array([a for a, _ in ranges])
        self.hi = np.array([b for _, b in ranges])

    def run(self):
        backoff = 1.0
        while not stop.is_set():
            started = time.monotonic()
            try:
                # With no target and stream.capture.sink, PipeWire links us to
                # the default sink's monitor and re-links when the default changes.
                self.proc = subprocess.Popen(
                    ["pw-record", "--raw", "-P", "{ stream.capture.sink=true }", "--format", "s16",
                     "--rate", str(RATE), "--channels", "2", "--latency", "20ms", "-"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                self._read(self.proc.stdout)
            except FileNotFoundError:
                log.error("pw-record not found; audio effects disabled")
                return
            except Exception:
                log.exception("audio capture failed")
            finally:
                if self.proc:
                    self.proc.kill()
                    self.proc.wait()
            if time.monotonic() - started > 10:
                backoff = 1.0
            log.warning("audio capture ended, retrying in %.0fs", backoff)
            stop.wait(backoff)
            backoff = min(backoff * 2, 5.0)

    def _read(self, f):
        n = CHUNK * 4
        while not stop.is_set():
            buf = f.read(n)
            if len(buf) < n:
                return
            x = np.frombuffer(buf, dtype="<i2").reshape(-1, 2).astype(np.float32) / 32768.0
            self._analyze(x)

    def _analyze(self, x):
        x = x - x.mean(axis=0)  # inputs like unplugged line-ins carry a constant DC offset that would read as sound
        rms = np.sqrt(np.mean(x * x, axis=0))
        self.ring = np.concatenate((self.ring, x))[-FFT:]
        loud = 20 * math.log10(float(rms.max()) + 1e-9) > IDLE_DB
        if loud:
            self.last_sound = time.monotonic()
        elif time.monotonic() - self.last_sound > SILENCE_HOLD:
            with self.lock:  # idle: nothing is shown, so skip the FFT
                self.bands, self.lr = np.zeros((2, NBANDS)), (0.0, 0.0)
            return
        # Fixed scale: a full-scale sine reads 0 dBFS. Band level is the summed power in the band, per channel.
        mag = np.abs(np.fft.rfft(self.ring * self.window[:, None], axis=0)) * (4.0 / FFT)
        cum = np.concatenate((np.zeros((1, 2)), np.cumsum(mag.astype(np.float64) ** 2, axis=0)))
        db = 10 * np.log10(cum[self.hi] - cum[self.lo] + 1e-12)
        bands = np.clip((db - DB_FLOOR) / (DB_CEIL - DB_FLOOR), 0, 1).T
        lr = tuple(float(np.clip((20 * math.log10(float(r) + 1e-9) - DB_FLOOR) / (DB_CEIL - DB_FLOOR), 0, 1))
                   for r in rms)
        with self.lock:
            self.bands, self.lr = bands, lr

    def snapshot(self):
        with self.lock:
            return self.bands.copy(), self.lr, self.last_sound


class Lock(threading.Thread):
    """Polls logind for the user's graphical session LockedHint."""

    def __init__(self):
        super().__init__(daemon=True, name="lock")
        self.locked = False

    @staticmethod
    def _busctl(*args):
        return subprocess.run(["busctl", "--system", "get-property", "org.freedesktop.login1", *args],
                              capture_output=True, text=True, timeout=5, check=True).stdout.split()

    def run(self):
        user = f"/org/freedesktop/login1/user/_{os.getuid()}"
        while not stop.is_set():
            try:
                session = self._busctl(user, "org.freedesktop.login1.User", "Display")[-1].strip('"')
                self.locked = self._busctl(session, "org.freedesktop.login1.Session", "LockedHint")[-1] == "true"
            except Exception as e:
                log.debug("lock state unavailable: %s", e)  # keep the last known state
            stop.wait(1.0)


class Notifications(threading.Thread):
    """Watches the session bus for desktop notifications."""

    def __init__(self):
        super().__init__(daemon=True, name="notify")
        self.lock = threading.Lock()
        self.events = []  # (monotonic time, hue)
        self.proc = None

    def run(self):
        while not stop.is_set():
            try:
                self.proc = subprocess.Popen(
                    ["dbus-monitor", "--session",
                     "type='method_call',interface='org.freedesktop.Notifications',member='Notify'"],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                pending = False
                for line in self.proc.stdout:
                    if line.startswith("method call") and "member=Notify" in line:
                        pending = True
                    elif pending and line.lstrip().startswith("string "):
                        pending = False  # first string argument is the app name
                        app = line.split('"', 1)[-1].rsplit('"', 1)[0]
                        now = time.monotonic()
                        with self.lock:
                            if not self.events or now - self.events[-1][0] > 0.15:
                                self.events.append((now, (zlib.crc32(app.encode()) % 360) / 360))
            except FileNotFoundError:
                log.error("dbus-monitor not found; notification effects disabled")
                return
            except Exception:
                log.exception("notification watcher failed")
            finally:
                if self.proc:
                    self.proc.kill()
                    self.proc.wait()
            stop.wait(2.0)

    def active(self, now):
        with self.lock:
            self.events = [e for e in self.events if now - e[0] < PULSE_LIFE][-8:]
            return list(self.events)


def title_hue(title):
    """Stable hue for a track: ignores case, (bracketed notes) and a trailing "- YouTube"."""
    t = re.sub(r"\(.*?\)|\[.*?\]", " ", title.lower())
    t = re.sub(r"\s*-\s*youtube\s*$", "", t.strip())
    t = " ".join(t.split())
    return (zlib.crc32(t.encode()) % 360) / 360


class NowPlaying(threading.Thread):
    """Reads the playing track's title from any MPRIS player on the session bus."""

    def __init__(self):
        super().__init__(daemon=True, name="nowplaying")
        self.title = None
        self.hue = None

    @staticmethod
    def _playing_title(conn, Gio, GLib):
        call = lambda *a: conn.call_sync(*a, Gio.DBusCallFlags.NONE, 2000, None).unpack()[0]
        names = call("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus",
                     "ListNames", None, GLib.VariantType("(as)"))
        for name in names:
            if name.startswith("org.mpris.MediaPlayer2."):
                props = call(name, "/org/mpris/MediaPlayer2", "org.freedesktop.DBus.Properties", "GetAll",
                             GLib.Variant("(s)", ("org.mpris.MediaPlayer2.Player",)), GLib.VariantType("(a{sv})"))
                if props.get("PlaybackStatus") == "Playing":
                    return props.get("Metadata", {}).get("xesam:title")
        return None

    def run(self):
        try:
            from gi.repository import Gio, GLib
        except ImportError:
            log.warning("python gi not available; title colours disabled")
            return
        conn = None
        while not stop.is_set():
            try:
                conn = conn or Gio.bus_get_sync(Gio.BusType.SESSION, None)
                title = self._playing_title(conn, Gio, GLib)
                # Keep the last track while paused, so the colour doesn't jump around.
                if title and title != self.title:
                    self.title, self.hue = title, title_hue(title)
                    log.info("now playing: %s (hue %.2f)", title, self.hue)
            except Exception as e:
                conn = None
                log.debug("MPRIS unavailable: %s", e)
            stop.wait(1.0)


def pulse_env(age):
    """Two quick blinks; zero outside them."""
    for start in (0.0, 0.6):
        x = (age - start) / 0.5
        if 0 <= x <= 1:
            return math.sin(math.pi * x) ** 2
    return 0.0


def curve(x):
    """Map a 0..1 level to brightness exponentially: expm1(k*x) / expm1(k)."""
    return x if CURVE < 1e-3 else math.expm1(CURVE * x) / math.expm1(CURVE)


def hsv(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, max(0.0, min(1.0, v)))
    return (int(r * 255), int(g * 255), int(b * 255))


def mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


class Scene:
    def __init__(self):
        self.shown = np.zeros((2, NBANDS))
        self.lr = [0.0, 0.0]
        self.act = 0.0
        self.on = 1.0
        self.pulses = []
        self.hue = COLOR_HUE
        self.target = COLOR_HUE
        self.sweep = 0.0
        self.busy = True

    def update(self, audio, lock, notifs, nowplaying, dt, now):
        self.on = max(0.0, min(1.0, self.on + (-1 if lock.locked else 1) * dt))
        self.pulses = notifs.active(time.monotonic())
        bands, lr, last_sound = audio.snapshot()
        live = time.monotonic() - last_sound < SILENCE_HOLD
        self.act = max(0.0, min(1.0, self.act + (1 if live else -1) * dt * 1.5))
        self.shown = self._follow(self.shown, bands, dt)
        self.lr = list(self._follow(np.array(self.lr), np.array(lr), dt))
        target = nowplaying.hue if TITLE_COLOR >= 0.5 and nowplaying.hue is not None else COLOR_HUE
        if target != self.target:
            # Sweep the long way round the wheel. Direction and distance are fixed when the
            # target changes; recomputing each frame would flip direction past the halfway point.
            self.target = target
            short = (target - self.hue + 0.5) % 1.0 - 0.5
            self.sweep = short - math.copysign(1.0, short) if short else 0.0
        step = self.sweep * (1 - math.exp(-dt / 0.6))
        self.sweep -= step
        self.hue = (self.hue + step) % 1.0
        self.t = now
        self.busy = self.act > 0.0 or bool(self.pulses) or 0.0 < self.on < 1.0

    @staticmethod
    def _follow(shown, target, dt):
        tau = np.where(target > shown, ATTACK, RELEASE)
        return shown + (target - shown) * (1 - np.exp(-dt / tau))

    def _ambient(self, pos):
        v = 0.30 + 0.20 * math.sin(self.t * 0.8 + pos * 3.0)
        return hsv(self.t * 0.02 + pos * 0.15, 1.0, v)

    def _live(self, pos, level):
        return hsv(self.hue, 1.0, curve(level))

    def _blend(self, pos, level):
        base = mix(self._ambient(pos), self._live(pos, level), self.act)
        base = tuple(int(c * self.on) for c in base)
        # notifications show through even when locked
        now = time.monotonic()
        for born, hue in self.pulses:
            env = pulse_env(now - born - pos * PULSE_SWEEP)
            if env > 0:
                base = mix(base, hsv(hue, 0.8, 1.0), env)
        return base

    def frame(self, kind, zones):
        out = {}
        bass = float(self.shown[:, :3].mean())
        if kind == "stand":
            # The strip is a ring open at the back (first LED back-left, last back-right),
            # so mirror it: bass at both back ends, treble at the front centre. The left half
            # follows the left channel, the right half the right channel, the centre LED both.
            strip = sorted(z for z in zones if z.startswith("underglow"))
            n = len(strip)
            steps = (n - 1) // 2 + 1  # distinct distances from the back
            for i, z in enumerate(strip):
                d = min(i, n - 1 - i)
                lo = d * NBANDS // steps
                hi = max(lo + 1, (d + 1) * NBANDS // steps)
                side = self.shown[:, lo:hi] if 2 * i == n - 1 else self.shown[0 if 2 * i < n - 1 else 1, lo:hi]
                out[z] = self._blend(d / max(1, steps - 1), float(side.mean()))
            if "logo" in zones:
                out["logo"] = self._blend(0.5, bass)
        else:
            color = self._blend(0.5, bass)  # whole device acts as one zone
            out = {z: color for z in zones}
        return {z: c for z, c in out.items() if z in zones}


def list_devices():
    for key, (kind, zones) in scan().items():
        ok = all(os.access(d / "multi_intensity", os.W_OK) for d in zones.values())
        print(f"{key}  {kind}  zones={len(zones)}  {'writable' if ok else 'NOT WRITABLE (permissions)'}")
    if not scan():
        print("no devices found")


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if "--list" in sys.argv:
        return list_devices()
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())

    audio = Audio()
    audio.start()
    lock, notifs = Lock(), Notifications()
    nowplaying = NowPlaying()
    lock.start()
    notifs.start()
    nowplaying.start()
    scene = Scene()
    devices = {}
    retry_at = {}
    next_scan = 0.0
    prev = time.monotonic()
    tick = 1.0 / FPS
    ticks = 0

    while not stop.is_set():
        now = time.monotonic()
        if now >= next_scan:
            next_scan = now + SCAN_INTERVAL
            reload_config()
            present = scan()
            for key, dev in list(devices.items()):
                if dev.dead or key not in present:
                    if dev.dead and isinstance(dev.dead, PermissionError):
                        retry_at[key] = now + RETRY_PERMISSION
                        log.error("%s: %s (is your user allowed to write /sys/class/leds?)", key, dev.dead)
                    else:
                        log.info("%s disconnected", key)
                    del devices[key]
            for key, (kind, zones) in present.items():
                if key not in devices and now >= retry_at.get(key, 0):
                    log.info("%s connected (%s, %d zones)", key, kind, len(zones))
                    devices[key] = Device(key, kind, zones)
                    devices[key].start()
        scene.update(audio, lock, notifs, nowplaying, now - prev, now)
        prev = now
        ticks += 1
        if scene.busy or ticks % IDLE_PUSH_EVERY == 0:
            for dev in devices.values():
                dev.push(scene.frame(dev.kind, dev.zones))
        stop.wait(max(0.0, tick - (time.monotonic() - now)))

    for t in (audio, notifs):
        if t.proc:
            t.proc.kill()


if __name__ == "__main__":
    main()
