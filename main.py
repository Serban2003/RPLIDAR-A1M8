import logging
import time
import numpy as np
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from rplidar import RPLidar, RPLidarException

PORT = "COM7"
BAUDRATE = 115200
TIMEOUT = 2  # give the driver a bit more time
DMAX: int = 10000 # change the maximum displayed distance
IMIN: int = 0
IMAX: int = 50

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

def start_clean(lidar: RPLidar):
    """Reset device, flush serial buffers, and spin up the motor."""
    # Best-effort stop/reset in case we come from a bad state
    for fn in (lidar.stop, lidar.stop_motor, lidar.reset):
        try:
            fn()
        except Exception:
            pass
    time.sleep(0.5)

    # Flush serial buffers if exposed by the lib (many wheels do)
    try:
        lidar._serial.reset_input_buffer()
        lidar._serial.reset_output_buffer()
    except Exception:
        pass

    # Spin up the motor (some libs start it automatically; explicit is safer)
    try:
        lidar.start_motor()
    except Exception:
        pass

    time.sleep(0.5)  # give it time to stabilize

def get_device_info(lidar: RPLidar):
    print('\n' + '-'*18 + ' Lidar Status ' + '-'*18)
    try:
        info = lidar.get_info()
        for k, v in info.items():
            print(f"{k.capitalize():<13}: {v}")
        health = lidar.get_health()
        print(f"Health status: {health[0]} - {health[1]}")
    except Exception as ex:
        logging.error(f"Device info/health failed: {ex}")
    print('-'*50)

def robust_scan_stream(lidar: RPLidar, min_len=5):
    """Yield scans forever, with auto-recovery and library-compat fallback."""
    while True:
        start_clean(lidar)
        try:
            gen = lidar.iter_scans(max_buf_meas=5000, min_len=min_len, scan_type="normal")


            for scan in gen:      # scan: list[(quality, angle_deg, distance_mm)]
                yield scan
        except RPLidarException as e:
            logging.warning(f"LIDAR stream error: {e} -> resetting stream")
            # full desync recovery
            for fn in (lidar.stop, lidar.stop_motor):
                try: fn()
                except Exception: pass
            time.sleep(0.5)
            try: lidar.reset()
            except Exception: pass
            time.sleep(1.0)
            # loop continues to restart

def update_scatter(num, iterator, scatter):
        # get next scan (non-blocking enough for ~5-10Hz)
    scan = next(iterator)
    if not scan:
        return (scatter,)

    angles = np.radians([qad[1] for qad in scan])
    dists  = np.array([qad[2] for qad in scan], dtype=float)
    quals  = np.array([qad[0] for qad in scan], dtype=float)

    # polar PathCollection expects (theta, r)
    offsets = np.column_stack((angles, dists))
    scatter.set_offsets(offsets)
    scatter.set_array(quals)  # colors by quality (IMIN..IMAX)
    return (scatter,)

def plot_measurement(lidar: RPLidar):
    fig = plt.figure()
    title = 'RPLIDAR'
    fig.set_label(title)
    fig.canvas.manager.set_window_title(title)

    ax = plt.subplot(111, projection='polar')
    scatter = ax.scatter([0, 0], [0, 0], s=5, c=[IMIN, IMAX],
                         cmap=plt.cm.brg, linewidths=0, vmin=IMIN, vmax=IMAX)
    ax.set_title('360° scan result')
    ax.set_rmax(DMAX)
    ax.grid(True)

    def _on_close(_evt):
        for fn in (lidar.stop, lidar.stop_motor, lidar.disconnect):
            try: fn()
            except Exception: pass
    fig.canvas.mpl_connect("close_event", _on_close)

    iterator = robust_scan_stream(lidar, min_len=5)
    ani = animation.FuncAnimation(fig, update_scatter, fargs=(iterator, scatter), interval=50)

    plt.show()

def main():
    lidar = RPLidar(port=PORT, baudrate=BAUDRATE, timeout=TIMEOUT)
    
    try:
         plot_measurement(lidar)

    except KeyboardInterrupt:
        logging.info("Interrupted by user.")
    finally:
        for fn in (lidar.stop, lidar.stop_motor, lidar.disconnect):
            try: fn()
            except Exception: pass
   

if __name__ == "__main__":
    main()
