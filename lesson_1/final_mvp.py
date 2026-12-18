from collections import deque
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

from CapsuleSDK.Capsule import Capsule, Capsule_Log_Level
from CapsuleSDK.Device import Device, Device_Connection_Status
from CapsuleSDK.DeviceLocator import DeviceLocator
from CapsuleSDK.DeviceType import DeviceType

DEVICE_TYPE = DeviceType.Noise
BIPOLAR_CHANNELS = False
TARGET_SERIAL = None
EEG_SECONDS = 5
P2P_WINDOW_SECONDS = 0.5
P2P_THRESHOLD = 0.0001
UPDATE_MS = 100

locator = None
device = None
channel_names = []
device_found = threading.Event()
device_connected = threading.Event()
eeg_received = threading.Event()
stop_event = threading.Event()
data_lock = threading.Lock()

sample_rate = 250.0
eeg_buffers = []


def on_devices(current_locator, devices, fail_reason):
    global device

    if len(devices) == 0:
        print("Capsule не найдена. Причина:", fail_reason.value)
        return

    print(f"Найдено устройств: {len(devices)}")
    selected = None

    for index in range(len(devices)):
        info = devices[index]
        print(
            f"{index + 1}. {info.get_name()} | "
            f"серийный номер {info.get_serial()} | "
            f"прошивка {info.get_firmware()}"
        )

        if TARGET_SERIAL is None and selected is None:
            selected = info
        elif info.get_serial() == TARGET_SERIAL:
            selected = info

    if selected is None:
        print("Устройство с указанным серийным номером не найдено")
        return

    print("\nПодключаемся к", selected.get_serial())
    device = Device(current_locator, selected.get_serial(), current_locator.get_lib())
    device_found.set()


def on_connection(_device, status):
    value = status.value if hasattr(status, "value") else status
    names = {
        Device_Connection_Status.Device_ConnectionState_Disconnected: "отключено",
        Device_Connection_Status.Device_ConnectionState_Connected: "подключено",
        Device_Connection_Status.Device_ConnectionState_UnsupportedConnection: "не поддерживается",
    }
    print("Статус подключения:", names.get(value, value))

    if value == Device_Connection_Status.Device_ConnectionState_Connected:
        device_connected.set()


def on_eeg(_device, eeg):
    with data_lock:
        for sample_index in range(eeg.get_samples_count()):
            values = [
                eeg.get_processed_value(channel_index, sample_index)
                for channel_index in range(eeg.get_channels_count())
            ]

            for buffer, value in zip(eeg_buffers, values):
                buffer.append(float(value))

    eeg_received.set()


def wait_for(event, timeout):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        locator.update()
        if event.is_set():
            return True
        time.sleep(0.02)

    return False


def print_device_info():
    global sample_rate, channel_names, eeg_buffers

    info = device.get_info()
    channels = device.get_channel_names()
    channel_names = [
        channels.get_name_by_index(index)
        for index in range(len(channels))
    ]
    sample_rate = float(device.get_eeg_sample_rate())
    buffer_size = int(sample_rate * EEG_SECONDS)
    eeg_buffers = [deque(maxlen=buffer_size) for _ in channel_names]

    print("\nИнформация об устройстве")
    print("Название:", info.get_name())
    print("Серийный номер:", info.get_serial())
    print("Прошивка:", info.get_firmware())
    print("Заряд:", device.get_battery_charge(), "%")
    print("Частота дискретизации:", sample_rate, "Гц")
    print("Каналы:", ", ".join(channel_names))


def locator_loop():
    while not stop_event.is_set():
        locator.update()
        time.sleep(0.01)


def copy_eeg():
    with data_lock:
        channels = [np.asarray(buffer) for buffer in eeg_buffers]
        names = list(channel_names)
        rate = sample_rate

    return channels, names, rate


def make_interface():
    channels, names, _ = copy_eeg()
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(12, 8),
        gridspec_kw={"height_ratios": [3, 2, 1]},
        constrained_layout=True,
    )
    eeg_axis, p2p_axis, progress_axis = axes

    eeg_lines = [
        eeg_axis.plot([], [], linewidth=1.2, label=names[index])[0]
        for index in range(len(channels))
    ]
    eeg_axis.set(title="ЭЭГ", ylabel="Напряжение, µV")
    eeg_axis.set_xlim(-EEG_SECONDS, 0)
    eeg_axis.legend(loc="upper right", ncols=len(eeg_lines))

    p2p_line, = p2p_axis.plot([], [], linewidth=2, color="#2563eb")
    threshold_line = p2p_axis.axhline(
        P2P_THRESHOLD,
        color="#dc2626",
        linestyle="--",
        label="Порог",
    )
    p2p_axis.set(title="Peak-to-peak", ylabel="Амплитуда", xlabel="Время, с")
    p2p_axis.legend(loc="upper right")

    progress_axis.barh([0], [100], height=0.55, color="#e2e8f0")
    progress_bar = progress_axis.barh([0], [0], height=0.55, color="#2563eb")[0]
    progress_text = progress_axis.text(50, 0, "0%", ha="center", va="center")
    progress_axis.set(xlim=(0, 100), ylim=(-0.5, 0.5), xlabel="Прогресс")
    progress_axis.set_yticks([])

    for axis in axes:
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)

    p2p_times = deque(maxlen=1000)
    p2p_values = deque(maxlen=1000)
    started_at = time.monotonic()
    progress = 0

    def update(_frame):
        nonlocal progress

        channels, names, rate = copy_eeg()
        all_eeg = []

        for line, values in zip(eeg_lines, channels):
            x_values = np.arange(-len(values) + 1, 1) / rate
            line.set_data(x_values, values)
            all_eeg.extend(values)

        if all_eeg:
            low, high = min(all_eeg), max(all_eeg)
            padding = max((high - low) * 0.1, np.finfo(float).eps)
            eeg_axis.set_ylim(low - padding, high + padding)

        window_size = int(rate * P2P_WINDOW_SECONDS)
        if any(len(values) < window_size for values in channels):
            return eeg_lines

        p2p_by_channel = [float(np.ptp(values[-window_size:])) for values in channels]
        p2p = max(p2p_by_channel)
        now = time.monotonic()
        elapsed = now - started_at

        p2p_times.append(elapsed)
        p2p_values.append(p2p)
        p2p_line.set_data(p2p_times, p2p_values)
        p2p_axis.set_xlim(max(0, elapsed - 20), max(20, elapsed))

        active = p2p > P2P_THRESHOLD
        progress = np.clip(progress + (2 if active else -1), 0, 100)
        progress_bar.set_color("#16a34a" if active else "#2563eb")
        progress_text.set_text(f"{progress:.0f}%")

        progress_bar.set_width(progress)

        y_max = max(max(p2p_values), P2P_THRESHOLD, np.finfo(float).eps)
        p2p_axis.set_ylim(0, y_max * 1.25)
        p2p_axis.set_title(
            "Peak-to-peak   "
            + "  ".join(
                f"{name} {value:.2e}"
                for name, value in zip(names, p2p_by_channel)
            )
        )

        return [*eeg_lines, p2p_line, threshold_line, progress_bar, progress_text]

    return figure, update


def main():
    global locator

    library = "CapsuleClient.dll" if sys.platform.startswith("win") else "libCapsuleClient.dylib"
    capsule = Capsule(str(ROOT / "CapsuleSDK" / library))
    capsule.set_log_level(Capsule_Log_Level.Error)
    locator = DeviceLocator(capsule.get_lib())
    locator.set_on_devices_list(on_devices)

    print("Ищем...")
    locator.request_devices(DEVICE_TYPE, 15)
    if not wait_for(device_found, 20):
        raise RuntimeError("Не удалось найти")

    device.set_on_connection_status_changed(on_connection)
    device.set_on_eeg(on_eeg)

    try:
        device.connect(bipolarChannels=BIPOLAR_CHANNELS)
        if not wait_for(device_connected, 40):
            raise RuntimeError("Не удалось подключиться")

        print_device_info()
        device.start()

        try:
            if not wait_for(eeg_received, 10):
                raise RuntimeError("Не удалось получить ЭЭГ")

            threading.Thread(target=locator_loop, daemon=True).start()
            figure, update = make_interface()
            animation = FuncAnimation(
                figure,
                update,
                interval=UPDATE_MS,
                blit=False,
                cache_frame_data=False,
            )
            plt.show()
        finally:
            stop_event.set()
            device.stop()
    finally:
        if device_connected.is_set():
            device.disconnect()
            print("Девайс отключен")
        device.release()


if __name__ == "__main__":
    main()
