import csv
import datetime
import time
import serial

PORT = "COM13"  # Ajustar para a porta do Arduino (ex.: '/dev/ttyACM0' no Linux)
BAUDRATE = 9600  # Confirmar com o Serial.begin() do sketch do Arduino
OUTPUT_FILE = f"imu_log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"


def main():
    print("A iniciar aquisição...")
    ser = serial.Serial(PORT, baudrate=BAUDRATE, timeout=1)
    time.sleep(2)  # Tempo habitual para o Arduino reiniciar ao abrir a porta série
    ser.reset_input_buffer()

    print(f"Porta em uso: {ser.name} | A guardar em: {OUTPUT_FILE}")

    t0 = time.perf_counter()
    try:
        with open(OUTPUT_FILE, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t_rel_s", "raw_line"])

            while True:
                if ser.in_waiting > 0:
                    raw = ser.readline()
                    t_rel = time.perf_counter() - t0
                    line = raw.decode("ascii", errors="replace").strip()
                    if line:
                        writer.writerow([f"{t_rel:.6f}", line])
                        print(f"{t_rel:.3f}s | {line}")
    except KeyboardInterrupt:
        print("\nAquisição interrompida pelo utilizador.")
    finally:
        ser.close()
        print("Porta série fechada.")

if __name__ == "__main__":
    main()