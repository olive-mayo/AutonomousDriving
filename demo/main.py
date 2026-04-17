import sys
import random
import time
import numpy as np
import cv2

sys.path.append("D:/CARLA_0.9.10/WindowsNoEditor/PythonAPI/carla/dist/carla-0.9.10-py3.7-win-amd64.egg")

import carla

# Connect to CARLA
client = carla.Client('localhost', 2000)
client.set_timeout(5.0)

world = client.load_world('Town01')
weather = carla.WeatherParameters(
    cloudiness=30.0,
    precipitation=40.0,
    precipitation_deposits=15.0,   # wetness equivalent
    wind_intensity=30.0,
    fog_density=15.0,
    sun_altitude_angle=60.0,
    sun_azimuth_angle=210.0
)

world.set_weather(weather)

blueprint_library = world.get_blueprint_library()

# Spawn fixed vehicle
vehicle_bp = blueprint_library.find('vehicle.tesla.model3')
spawn_point = carla.Transform(
    carla.Location(x=280.90, y=324.65, z=1.04),
    carla.Rotation(pitch=0.0, yaw=180.0, roll=0.0)
)
vehicle = world.spawn_actor(vehicle_bp, spawn_point)

print("Vehicle spawned")

# Target location
target_location = world.get_map().get_spawn_points()[50].location

# Attach camera (AI only)
camera_bp = blueprint_library.find('sensor.camera.rgb')
camera_bp.set_attribute('image_size_x', '640')
camera_bp.set_attribute('image_size_y', '480')
camera_bp.set_attribute('fov', '110')

camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle)

control = carla.VehicleControl(throttle=0.4, steer=0.0)

# --- IMAGE PROCESSING ---
def process_image(image):
    img = np.frombuffer(image.raw_data, dtype=np.uint8)
    img = img.reshape((image.height, image.width, 4))
    img = img[:, :, :3]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    return edges

# --- CONTROL LOGIC ---
def get_steering(edges):
    height, width = edges.shape

    left = np.sum(edges[:, :width // 2])
    right = np.sum(edges[:, width // 2:])

    if left > right:
        return 0.2
    else:
        return -0.2

# --- CAMERA CALLBACK ---
def camera_callback(image):
    global control

    edges = process_image(image)
    steer = get_steering(edges)

    control.steer = steer
    vehicle.apply_control(control)

    # Overlay text (YOUR IDENTIFIER)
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
        # --- SMOOTH THIRD PERSON CAMERA ---
        transform = vehicle.get_transform()
        forward = transform.get_forward_vector()

        target_location = transform.location - forward * 6 + carla.Location(z=4)

        # Smooth interpolation
        if prev_location is None:
            smooth_location = target_location
        else:
            smooth_location = prev_location + (target_location - prev_location) * 0.1  # smoothing factor

        prev_location = smooth_location

        camera_rotation = carla.Rotation(
            pitch=-15,
            yaw=transform.rotation.yaw
        )

        spectator.set_transform(carla.Transform(smooth_location, camera_rotation))

        # --- DESTINATION CHECK ---
        current_location = vehicle.get_location()
        distance = current_location.distance(target_location)

        if distance < 5:
            print("Reached destination")
            vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
            break

        # --- EXIT ON Q KEY ---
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