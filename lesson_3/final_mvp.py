import asyncio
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
from bleak import BleakClient, BleakScanner

from CapsuleSDK.Capsule import Capsule, Capsule_Log_Level
from CapsuleSDK.Device import Device, Device_Connection_Status
from CapsuleSDK.DeviceLocator import DeviceLocator
from CapsuleSDK.DeviceType import DeviceType

DEVICE_TYPE = DeviceType.Noise
BIPOLAR_CHANNELS = False
TARGET_SERIAL = None
EEG_SECONDS = 5
ALPHA_LOW_HZ = 8
ALPHA_HIGH_HZ = 13
ALPHA_THRESHOLD = 6e-12
PROGRESS_STEP_UP = 2
PROGRESS_STEP_DOWN = 1
UPDATE_MS = 100

BLE_DEVICE_NAME = "neuro_car_red"
UART_SERVICE_UUID = "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
UART_RX_CHAR_UUID = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
DEFAULT_SPEED = 800
DRIVE_START_DELAY_SECONDS = 5
COMMAND_RESEND_SECONDS = 0.8

locator = None
device = None
channel_names = []
resistance_values = {}
device_found = threading.Event()
device_connected = threading.Event()
eeg_received = threading.Event()
stop_event = threading.Event()
data_lock = threading.Lock()

sample_rate = 250.0
eeg_buffers = []
current_alpha = 0.0
current_progress = 0.0
car = None
drive_enabled_at = None
last_car_direction = None
last_car_command_at = 0.0


class BleCarController:
    def __init__(self):
        self.client = None
        self.ble_device = None
        self.write_lock = None
        self.pending = set()
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.run_loop, daemon=True)
        self.thread.start()

    def run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    async def find_device(self):
        print(f"Ищем BLE-устройство {BLE_DEVICE_NAME!r}...")
        matches = {}

        def on_detected(found_device, advertisement):
            name = advertisement.local_name or found_device.name or ""
            if name == BLE_DEVICE_NAME:
                matches[found_device.address] = found_device

        scanner = BleakScanner(on_detected)
        await scanner.start()
        await asyncio.sleep(20)
        await scanner.stop()

        if len(matches) == 1:
            return next(iter(matches.values()))
        if len(matches) > 1:
            raise RuntimeError(f"Найдено несколько устройств {BLE_DEVICE_NAME!r}")
        raise RuntimeError(f"BLE-устройство {BLE_DEVICE_NAME!r} не найдено")

    async def connect_async(self):
        if self.client is not None and self.client.is_connected:
            return

        if self.ble_device is None:
            self.ble_device = await self.find_device()

        self.client = BleakClient(self.ble_device)
        await self.client.connect()
        self.write_lock = asyncio.Lock()
        print("Машинка подключена")

    def connect(self):
        future = asyncio.run_coroutine_threadsafe(self.connect_async(), self.loop)
        future.result()

    async def send_async(self, command):
        if self.client is None or not self.client.is_connected:
            print("Соединение с машинкой потеряно. Переподключаемся...")
            try:
                await self.connect_async()
            except Exception as error:
                print("Не удалось переподключиться:", error)
                return

        async with self.write_lock:
            try:
                await self.client.write_gatt_char(
                    UART_RX_CHAR_UUID,
                    command.encode("utf-8"),
                )
                print("Команда машинке:", command)
            except Exception as error:
                print("Не удалось отправить команду:", error)

    def send(self, command, wait=False):
        future = asyncio.run_coroutine_threadsafe(
            self.send_async(command),
            self.loop,
        )
        self.pending.add(future)
        future.add_done_callback(lambda done: self.pending.discard(done))

        if wait:
            future.result(timeout=5)

    async def close_async(self):
        if self.pending:
            await asyncio.gather(
                *(asyncio.wrap_future(future) for future in list(self.pending)),
                return_exceptions=True,
            )

        if self.client is not None and self.client.is_connected:
            async with self.write_lock:
                await self.client.write_gatt_char(UART_RX_CHAR_UUID, b"S")
            await self.client.disconnect()

    def close(self):
        future = asyncio.run_coroutine_threadsafe(self.close_async(), self.loop)
        future.result(timeout=5)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=2)


def car_command(direction):
    if direction == "F":
        return f"F,{DEFAULT_SPEED}"
    if direction == "B":
        return f"B,{DEFAULT_SPEED}"
    return "S"


def drive_car(direction):
    global last_car_direction, last_car_command_at

    if car is None or drive_enabled_at is None:
        return
    if time.monotonic() < drive_enabled_at:
        return

    now = time.monotonic()
    direction_changed = direction != last_car_direction
    resend_required = now - last_car_command_at >= COMMAND_RESEND_SECONDS

    if direction_changed or resend_required:
        car.send(car_command(direction))
        last_car_direction = direction
        last_car_command_at = now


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


def calculate_alpha_power(frequencies, spectra):
    alpha_mask = (
        (frequencies >= ALPHA_LOW_HZ)
        & (frequencies <= ALPHA_HIGH_HZ)
    )

    if np.count_nonzero(alpha_mask) < 2:
        return 0.0

    channel_powers = [
        np.trapezoid(spectrum[alpha_mask], frequencies[alpha_mask])
        for spectrum in spectra
    ]
    return float(np.mean(channel_powers))


def on_psd(_device, psd):
    global current_alpha, current_progress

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

    alpha_power = calculate_alpha_power(psd_frequencies, psd_values)
    with data_lock:
        current_alpha = alpha_power
        if alpha_power >= ALPHA_THRESHOLD:
            current_progress += PROGRESS_STEP_UP
        else:
            current_progress -= PROGRESS_STEP_DOWN
        current_progress = float(np.clip(current_progress, 0, 100))


def on_resistances(_device, resistances):
    with data_lock:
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
    eeg_axis, alpha_axis, progress_axis = axes

    eeg_lines = [
        eeg_axis.plot([], [], linewidth=1.2, label=names[index])[0]
        for index in range(len(channels))
    ]
    eeg_axis.set(title="ЭЭГ", ylabel="Напряжение, µV")
    eeg_axis.set_xlim(-EEG_SECONDS, 0)
    eeg_axis.legend(loc="upper right", ncols=len(eeg_lines))

    alpha_line, = alpha_axis.plot([], [], linewidth=2, color="#2563eb")
    threshold_line = alpha_axis.axhline(
        ALPHA_THRESHOLD,
        color="#dc2626",
        linestyle="--",
        label="Порог",
    )
    alpha_axis.set(title="Средняя мощность альфа-ритма", ylabel="Мощность, В²", xlabel="Время, с")
    alpha_axis.legend(loc="upper right")

    progress_axis.barh([0], [100], height=0.55, color="#e2e8f0")
    progress_bar = progress_axis.barh([0], [0], height=0.55, color="#2563eb")[0]
    progress_text = progress_axis.text(50, 0, "0%", ha="center", va="center")
    progress_axis.set(xlim=(0, 100), ylim=(-0.5, 0.5), xlabel="Прогресс")
    progress_axis.set_yticks([])

    for axis in axes:
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)

    alpha_times = deque(maxlen=1000)
    alpha_values = deque(maxlen=1000)
    started_at = time.monotonic()

    def update(_frame):

        channels, names, rate = copy_eeg()
        with data_lock:
            alpha = current_alpha
            progress = current_progress

        if resistance_values:
            res_text = f"{np.mean(list(resistance_values.values()))} кОм"
        else:
            res_text = "нет данных"
        eeg_axis.set_title(f"ЭЭГ (Средний импенданс: {res_text})")

        all_eeg = []

        for line, values in zip(eeg_lines, channels):
            x_values = np.arange(-len(values) + 1, 1) / rate
            line.set_data(x_values, values)
            all_eeg.extend(values)

        if all_eeg:
            low, high = min(all_eeg), max(all_eeg)
            padding = max((high - low) * 0.1, np.finfo(float).eps)
            eeg_axis.set_ylim(low - padding, high + padding)

        now = time.monotonic()
        elapsed = now - started_at

        alpha_times.append(elapsed)
        alpha_values.append(alpha)
        alpha_line.set_data(alpha_times, alpha_values)
        alpha_axis.set_xlim(max(0, elapsed - 20), max(20, elapsed))

        active = alpha > ALPHA_THRESHOLD
        progress_bar.set_color("#16a34a" if active else "#2563eb")
        progress_text.set_text(f"{progress:.0f}%")
        progress_bar.set_width(progress)

        drive_car("F" if active else "B")

        y_max = max(max(alpha_values), ALPHA_THRESHOLD, np.finfo(float).eps)
        alpha_axis.set_ylim(0, y_max * 1.25)
        alpha_axis.set_title(f"Средняя мощность альфа-ритма: {alpha} В²")

        return [*eeg_lines, alpha_line, threshold_line, progress_bar, progress_text]

    return figure, update


def main():
    global locator, car, drive_enabled_at

    car = BleCarController()
    try:
        car.connect()
        car.send(car_command("S"), wait=True)
    except Exception as error:
        print("Не удалось подключиться к машинке:", error)
        car.close()
        return

    try:
        library = "CapsuleClient.dll" if sys.platform.startswith("win") else "libCapsuleClient.dylib"
        capsule = Capsule(str(ROOT / "CapsuleSDK" / library))
        capsule.set_log_level(Capsule_Log_Level.Error)
        locator = DeviceLocator(capsule.get_lib())
        locator.set_on_devices_list(on_devices)

        print("Ищем нейроинтерфейс...")
        locator.request_devices(DEVICE_TYPE, 15)
        if not wait_for(device_found, 20):
            raise RuntimeError("Не удалось найти нейроинтерфейс")

        device.set_on_connection_status_changed(on_connection)
        device.set_on_eeg(on_eeg)
        device.set_on_psd(on_psd)
        device.set_on_resistances(on_resistances)

        try:
            device.connect(bipolarChannels=BIPOLAR_CHANNELS)
            if not wait_for(device_connected, 40):
                raise RuntimeError("Не удалось подключиться к нейроинтерфейсу")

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
                drive_enabled_at = time.monotonic() + DRIVE_START_DELAY_SECONDS
                print(
                    "Команды движения включатся через",
                    DRIVE_START_DELAY_SECONDS,
                    "секунд",
                )
                plt.show()
            finally:
                stop_event.set()
                device.stop()
        finally:
            if device_connected.is_set():
                device.disconnect()
                print("Нейроинтерфейс отключен")
            device.release()
    finally:
        try:
            car.close()
            print("Машинка остановлена и отключена")
        except Exception as error:
            print("Ошибка при отключении машинки:", error)


if __name__ == "__main__":
    main()
