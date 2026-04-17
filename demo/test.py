import sys
import random
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt

sys.path.append("D:/CARLA_0.9.10/WindowsNoEditor/PythonAPI/carla/dist/carla-0.9.10-py3.7-win-amd64.egg")

import carla

# Connect to CARLA
client = carla.Client('localhost', 2000)
client.set_timeout(5.0)

world = client.load_world('Town01')

# ---------------- WEATHER ----------------
weather = carla.WeatherParameters(
    cloudiness=30.0,
    precipitation=40.0,
    precipitation_deposits=15.0,
    wind_intensity=30.0,
    fog_density=15.0,
    sun_altitude_angle=60.0,
    sun_azimuth_angle=210.0
)

world.set_weather(weather)

blueprint_library = world.get_blueprint_library()

# ---------------- VEHICLE ----------------
vehicle_bp = blueprint_library.find('vehicle.tesla.model3')

spawn_point = carla.Transform(
    carla.Location(x=280.90, y=324.65, z=1.04),
    carla.Rotation(pitch=0.0, yaw=180.0, roll=0.0)
)

vehicle = world.spawn_actor(vehicle_bp, spawn_point)

print("Vehicle spawned")

# ---------------- TARGET ----------------
target_location = world.get_map().get_spawn_points()[50].location

# ---------------- CAMERA ----------------
camera_bp = blueprint_library.find('sensor.camera.rgb')
camera_bp.set_attribute('image_size_x', '640')
camera_bp.set_attribute('image_size_y', '480')
camera_bp.set_attribute('fov', '110')

camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle)

control = carla.VehicleControl(throttle=0.4, steer=0.0)

# ---------------- DATA LOGGING ----------------
steering_history = []
left_history = []
right_history = []
speed_history = []

# ---------------- IMAGE PROCESSING ----------------
def process_image(image):
    img = np.frombuffer(image.raw_data, dtype=np.uint8)
    img = img.reshape((image.height, image.width, 4))
    img = img[:, :, :3]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    return edges

# ---------------- CONTROL LOGIC ----------------
def get_steering(edges):
    height, width = edges.shape

    left = np.sum(edges[:, :width // 2])
    right = np.sum(edges[:, width // 2:])

    left_history.append(left)
    right_history.append(right)

    if left > right:
        steer = 0.2
    else:
        steer = -0.2

    steering_history.append(steer)

    return steer

# ---------------- CAMERA CALLBACK ----------------
def camera_callback(image):
    global control

    edges = process_image(image)
    steer = get_steering(edges)

    control.steer = steer
    vehicle.apply_control(control)

    # Speed logging
    vel = vehicle.get_velocity()
    speed = np.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
    speed_history.append(speed)

    # Overlay
    cv2.putText(edges, "OnBoard Car Cam(RL CAR)", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Lane Detection", edges)
    cv2.waitKey(1)

camera.listen(camera_callback)

print("Autonomous driving started... (Press Q to exit)")

spectator = world.get_spectator()

try:
    prev_location = None

    while True:
        # ---------------- CAMERA FOLLOW ----------------
        transform = vehicle.get_transform()
        forward = transform.get_forward_vector()

        cam_target = transform.location - forward * 6 + carla.Location(z=4)

        if prev_location is None:
            smooth_location = cam_target
        else:
            smooth_location = prev_location + (cam_target - prev_location) * 0.1

        prev_location = smooth_location

        spectator.set_transform(carla.Transform(
            smooth_location,
            carla.Rotation(pitch=-15, yaw=transform.rotation.yaw)
        ))

        # ---------------- DESTINATION ----------------
        current_location = vehicle.get_location()
        distance = current_location.distance(target_location)

        if distance < 5:
            print("Reached destination")
            vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
            break

        # ---------------- EXIT ----------------
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Manual exit")
            break

        time.sleep(0.05)

finally:
    print("Cleaning up")
    camera.stop()
    camera.destroy()
    vehicle.destroy()
    cv2.destroyAllWindows()

    # ---------------- PLOTS ----------------
    print("Displaying graphs...")

    plt.figure()

    # Steering
    plt.subplot(3, 1, 1)
    plt.plot(steering_history)
    plt.title("Steering over Time")

    # Lane detection balance
    plt.subplot(3, 1, 2)
    plt.plot(left_history, label="Left")
    plt.plot(right_history, label="Right")
    plt.legend()
    plt.title("Lane Edge Intensity")

    # Speed
    plt.subplot(3, 1, 3)
    plt.plot(speed_history)
    plt.title("Vehicle Speed")

    plt.tight_layout()
    plt.show()