from collections import deque
from pathlib import Path
import sys
import threading
import time

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from scipy import signal, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from CapsuleSDK.Capsule import Capsule, Capsule_Log_Level
from CapsuleSDK.Device import Device, Device_Connection_Status
from CapsuleSDK.DeviceLocator import DeviceLocator
from CapsuleSDK.DeviceType import DeviceType


DEVICE_TYPE = DeviceType.Noise
BIPOLAR_CHANNELS = False
TARGET_SERIAL = None
EEG_SECONDS = 5
PSD_MAX_HZ = 40
BETA_LOW_HZ = 13
BETA_HIGH_HZ = 30
BETA_HISTORY_SECONDS = 20
BETA_THRESHOLD = 1.9e-11
PROGRESS_STEP_UP = 2
PROGRESS_STEP_DOWN = 1
UPDATE_MS = 100
FILTER_LOW_HZ = 13
FILTER_HIGH_HZ = 30
ZSCORE_THRESHOLD = 3.0


locator = None
device = None
channel_names = []
resistance_values = {}
eeg_buffers = []
sample_rate = 250.0
psd_frequencies = np.array([])
psd_values = []
beta_times = deque()
beta_values = deque()
progress = 0.0
recording_started_at = 0.0
device_found = threading.Event()
device_connected = threading.Event()


def on_devices(current_locator, devices, fail_reason):
    global device

    if len(devices) == 0:
        print("Capsule не найдена. Причина:", fail_reason.value)
        return

    selected = None
    for index in range(len(devices)):
        info = devices[index]
        print(f"{index + 1}. {info.get_name()} | {info.get_serial()}")

        if TARGET_SERIAL is None and selected is None:
            selected = info
        elif info.get_serial() == TARGET_SERIAL:
            selected = info

    if selected is None:
        print("Устройство с указанным серийным номером не найдено")
        return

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
    for sample_index in range(eeg.get_samples_count()):
        for channel_index in range(eeg.get_channels_count()):
            value = eeg.get_processed_value(channel_index, sample_index)
            eeg_buffers[channel_index].append(value)


def filter_eeg(values):
    nyquist = 0.5 * sample_rate
    b, a = signal.butter(4, [FILTER_LOW_HZ / nyquist, FILTER_HIGH_HZ / nyquist], btype='band')
    filtered_data = signal.filtfilt(b, a, values)

    return signal.filtfilt(b, a, filtered_data)


def remove_artifacts(data):
    z_scores = np.abs(stats.zscore(data))
    clean_data = data.copy()
    clean_data[z_scores > ZSCORE_THRESHOLD] = np.nan

    return clean_data


def calculate_beta_power(frequencies, spectra):
    beta_mask = (
        (frequencies >= BETA_LOW_HZ)
        & (frequencies <= BETA_HIGH_HZ)
    )

    if np.count_nonzero(beta_mask) < 2:
        return 0.0

    channel_powers = [
        np.trapezoid(spectrum[beta_mask], frequencies[beta_mask])
        for spectrum in spectra
    ]
    return float(np.mean(channel_powers))


def on_psd(_device, psd):
    global psd_frequencies, psd_values, progress

    frequencies_count = psd.get_frequencies_count()
    psd_frequencies = np.array([
        psd.get_frequency(index)
        for index in range(frequencies_count)
    ])
    psd_values = [
        np.array([
            psd.get_psd(channel_index, frequency_index)
            for frequency_index in range(frequencies_count)
        ])
        for channel_index in range(psd.get_channels_count())
    ]

    beta_power = calculate_beta_power(psd_frequencies, psd_values)
    elapsed = time.monotonic() - recording_started_at
    beta_times.append(elapsed)
    beta_values.append(beta_power)

    while beta_times and elapsed - beta_times[0] > BETA_HISTORY_SECONDS:
        beta_times.popleft()
        beta_values.popleft()

    if beta_power >= BETA_THRESHOLD:
        progress += PROGRESS_STEP_UP
    else:
        progress -= PROGRESS_STEP_DOWN
    progress = float(np.clip(progress, 0, 100))


def on_resistances(_device, resistances):
    for index in range(len(resistances)):
        name = resistances.get_channel_name(index)
        value_kohm = resistances.get_value(index) / 1000
        resistance_values[name] = value_kohm


def wait_for(event, timeout):
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        locator.update()
        if event.is_set():
            return True
        time.sleep(0.02)

    return False


def prepare_eeg_buffers():
    global channel_names, eeg_buffers, sample_rate

    channels = device.get_channel_names()
    channel_names = [
        channels.get_name_by_index(index)
        for index in range(len(channels))
    ]
    sample_rate = device.get_eeg_sample_rate()
    buffer_size = int(sample_rate * EEG_SECONDS)
    eeg_buffers = [deque(maxlen=buffer_size) for _ in channel_names]

    print("Частота дискретизации:", sample_rate, "Гц")
    print("Каналы:", ", ".join(channel_names))
    print("Порог бета-мощности:", BETA_THRESHOLD, "В²")


def make_interface():
    figure, axes = plt.subplots(
        4,
        1,
        figsize=(11, 11),
        gridspec_kw={"height_ratios": [2, 2, 1.4, 0.6]},
    )
    eeg_axis, psd_axis, beta_axis, progress_axis = axes
    eeg_lines = [eeg_axis.plot([], [], label=name)[0] for name in channel_names]
    psd_lines = [psd_axis.plot([], [], label=name)[0] for name in channel_names]
    beta_line = beta_axis.plot([], [], color="#4C78A8", linewidth=2)[0]
    beta_text = beta_axis.text(0.99, 0.92, "", ha="right", transform=beta_axis.transAxes)
    progress_bar = progress_axis.barh(0, 0, color="#4C78A8", height=0.55)[0]
    progress_text = progress_axis.text(50, 0, "0 %", ha="center", va="center")

    eeg_axis.set_title("ЭЭГ")
    eeg_axis.set_xlabel("Время, с")
    eeg_axis.set_ylabel("Амплитуда, В")
    eeg_axis.set_xlim(-EEG_SECONDS, 0)
    eeg_axis.grid(alpha=0.2)
    eeg_axis.legend(loc="upper left", ncols=2)

    psd_axis.set_title("Спектральная плотность мощности")
    psd_axis.set_xlabel("Частота, Гц")
    psd_axis.set_ylabel("PSD, В²/Гц")
    psd_axis.set_xlim(0, PSD_MAX_HZ)
    psd_axis.set_yscale("log")
    psd_axis.set_ylim(1e-15, 1e-6)
    psd_axis.axvspan(BETA_LOW_HZ, BETA_HIGH_HZ, color="#F2CF5B", alpha=0.25)
    psd_axis.grid(alpha=0.2)
    psd_axis.legend(loc="upper right", ncols=2)

    beta_axis.set_title("Средняя мощность бета-ритма")
    beta_axis.set_xlabel("Время, с")
    beta_axis.set_ylabel("Мощность, В²")
    beta_axis.set_xlim(0, BETA_HISTORY_SECONDS)
    beta_axis.axhline(
        BETA_THRESHOLD,
        color="#E45756",
        linestyle="--",
        label="Порог",
    )
    beta_axis.grid(alpha=0.2)
    beta_axis.legend(loc="upper left")

    progress_axis.set_title("Прогресс")
    progress_axis.set_xlim(0, 100)
    progress_axis.set_ylim(-0.5, 0.5)
    progress_axis.set_yticks([])
    progress_axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()

    def update(_frame):
        locator.update()

        if resistance_values:
            res_text = f"{np.mean(list(resistance_values.values()))} кОм"
        else:
            res_text = "нет данных"
        eeg_axis.set_title(f"ЭЭГ (Средний импенданс: {res_text})")
        
        for line, buffer in zip(eeg_lines, eeg_buffers):
            values = filter_eeg(np.asarray(buffer))
            values = remove_artifacts(values)
            times = np.arange(-len(values), 0) / sample_rate
            line.set_data(times, values)

        eeg_axis.relim()
        eeg_axis.autoscale_view(scalex=False, scaley=True)

        for line, values in zip(psd_lines, psd_values):
            positive_values = np.maximum(values, np.finfo(float).tiny)
            line.set_data(psd_frequencies, positive_values)

        if psd_values:
            psd_axis.relim()
            psd_axis.autoscale_view(scalex=False, scaley=True)

        if beta_values:
            times = np.asarray(beta_times)
            values = np.asarray(beta_values)
            beta_line.set_data(times, values)
            beta_text.set_text(f"{values[-1]:.3e} В²")
            beta_axis.set_xlim(
                max(0, times[-1] - BETA_HISTORY_SECONDS),
                max(BETA_HISTORY_SECONDS, times[-1]),
            )
            beta_axis.relim()
            beta_axis.autoscale_view(scalex=False, scaley=True)

            active = values[-1] >= BETA_THRESHOLD
            progress_bar.set_color("#54A24B" if active else "#4C78A8")

        progress_bar.set_width(progress)
        progress_text.set_text(f"{progress:.0f} %")
        return eeg_lines + psd_lines + [
            beta_line,
            beta_text,
            progress_bar,
            progress_text,
        ]

    animation = FuncAnimation(
        figure,
        update,
        interval=UPDATE_MS,
        blit=False,
        cache_frame_data=False,
    )
    return figure, animation


def main():
    global locator, recording_started_at

    library = "CapsuleClient.dll" if sys.platform.startswith("win") else "libCapsuleClient.dylib"
    capsule = Capsule(str(ROOT / "CapsuleSDK" / library))
    capsule.set_log_level(Capsule_Log_Level.Error)
    locator = DeviceLocator(capsule.get_lib())
    locator.set_on_devices_list(on_devices)

    print("Ищем...")
    locator.request_devices(DEVICE_TYPE, 15)
    if not wait_for(device_found, 20):
        raise RuntimeError("Не удалось найти устройство")

    device.set_on_connection_status_changed(on_connection)
    device.set_on_eeg(on_eeg)
    device.set_on_psd(on_psd)
    device.set_on_resistances(on_resistances)

    try:
        device.connect(bipolarChannels=BIPOLAR_CHANNELS)
        if not wait_for(device_connected, 40):
            raise RuntimeError("Не удалось подключиться")

        prepare_eeg_buffers()
        recording_started_at = time.monotonic()
        device.start()

        try:
            _figure, _animation = make_interface()
            plt.show()
        finally:
            device.stop()
    finally:
        if device_connected.is_set():
            device.disconnect()
        device.release()


if __name__ == "__main__":
    main()
