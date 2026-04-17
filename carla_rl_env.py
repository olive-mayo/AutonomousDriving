import sys
import time
import numpy as np
import gym
from gym import spaces

sys.path.append("D:/CARLA_0.9.10/WindowsNoEditor/PythonAPI/carla/dist/carla-0.9.10-py3.7-win-amd64.egg")

import carla


class CarlaEnv(gym.Env):

    def __init__(self):
        super(CarlaEnv, self).__init__()

        self.action_space = spaces.Box(
            low=np.array([-1.0]),
            high=np.array([1.0]),
            dtype=np.float32
        )

        self.observation_space = spaces.Box(
            low=-1, high=1, shape=(2,), dtype=np.float32
        )

        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(5.0)

        self.world = self.client.load_world('Town01')
        self.map = self.world.get_map()

        weather = carla.WeatherParameters(
            cloudiness=30.0,
            precipitation=40.0,
            precipitation_deposits=15.0,
            wind_intensity=30.0,
            fog_density=15.0,
            sun_altitude_angle=60.0,
            sun_azimuth_angle=210.0
        )
        self.world.set_weather(weather)

        self.blueprint_library = self.world.get_blueprint_library()

        self.vehicle = None
        self.collision_sensor = None

        self.prev_steer = 0.0
        self.collision = False
        self.step_count = 0

        self.route = []
        self.current_wp_index = 0

    def reset(self):

        self.cleanup()

        self.prev_steer = 0.0
        self.collision = False
        self.step_count = 0

        spawn_points = self.map.get_spawn_points()
        spawn_point = spawn_points[np.random.randint(len(spawn_points))]

        vehicle_bp = self.blueprint_library.find('vehicle.tesla.model3')
        self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)

        collision_bp = self.blueprint_library.find('sensor.other.collision')
        self.collision_sensor = self.world.spawn_actor(
            collision_bp, carla.Transform(), attach_to=self.vehicle
        )
        self.collision_sensor.listen(lambda event: self.collision_callback(event))

        # -------- ROUTE --------
        self.route = []
        wp = self.map.get_waypoint(spawn_point.location)

        for _ in range(50):
            next_wps = wp.next(5.0)
            if len(next_wps) == 0:
                break
            wp = next_wps[0]
            self.route.append(wp)

        self.current_wp_index = 0

        time.sleep(0.5)

        return self.get_state()

    def collision_callback(self, event):
        self.collision = True

    def get_waypoint(self):
        location = self.vehicle.get_transform().location
        return self.map.get_waypoint(location, project_to_road=False)

    def get_lane_offset(self, waypoint):

        transform = self.vehicle.get_transform()
        location = transform.location

        lane_center = waypoint.transform.location

        dx = location.x - lane_center.x
        dy = location.y - lane_center.y

        distance = np.sqrt(dx**2 + dy**2)
        offset = distance / waypoint.lane_width

        forward = waypoint.transform.get_forward_vector()
        right = carla.Vector3D(-forward.y, forward.x, 0)

        sign = np.sign(dx * right.x + dy * right.y)
        offset *= sign

        return np.clip(offset, -1, 1)

    def get_heading_error(self):

        if self.current_wp_index >= len(self.route):
            return 0.0

        vehicle_transform = self.vehicle.get_transform()
        vehicle_yaw = np.radians(vehicle_transform.rotation.yaw)

        target_wp = self.route[self.current_wp_index]
        wp_yaw = np.radians(target_wp.transform.rotation.yaw)

        error = wp_yaw - vehicle_yaw
        error = (error + np.pi) % (2 * np.pi) - np.pi

        return error / np.pi

    def update_route_index(self):

        if self.current_wp_index >= len(self.route):
            return

        vehicle_loc = self.vehicle.get_transform().location
        target_wp = self.route[self.current_wp_index]

        dist = vehicle_loc.distance(target_wp.transform.location)

        if dist < 2.0:
            self.current_wp_index += 1

    def get_state(self):

        waypoint = self.get_waypoint()

        if waypoint is None:
            return np.array([1.0, 0.0], dtype=np.float32)

        offset = self.get_lane_offset(waypoint)

        velocity = self.vehicle.get_velocity()
        speed = np.sqrt(velocity.x**2 + velocity.y**2)
        speed_norm = min(speed / 10.0, 1.0)

        return np.array([offset, speed_norm], dtype=np.float32)

    def step(self, action):

        self.step_count += 1

        if isinstance(action, (list, np.ndarray)):
            raw_steer = float(action[0])
        else:
            raw_steer = float(action)

        raw_steer = np.clip(raw_steer, -1.0, 1.0)

        steer = 0.8 * self.prev_steer + 0.2 * raw_steer
        steer *= 0.3

        self.vehicle.apply_control(
            carla.VehicleControl(throttle=0.4, steer=steer)
        )

        time.sleep(0.02)

        waypoint = self.get_waypoint()

        # -------- HARD OFF-ROAD --------
        if waypoint is None or waypoint.lane_type != carla.LaneType.Driving:
            return np.array([1.0, 0.0], dtype=np.float32), -30, True, {}

        offset = self.get_lane_offset(waypoint)

        # -------- ROUTE --------
        self.update_route_index()
        heading_error = self.get_heading_error()

        target_wp = None
        if self.current_wp_index < len(self.route):
            target_wp = self.route[self.current_wp_index]

        # -------- LANE DISCIPLINE --------
        if target_wp is not None:
            if waypoint.lane_id != target_wp.lane_id:
                return self.get_state(), -25, True, {}

        reward = 1.0

        # -------- STRONG CENTER --------
        reward += (1.0 - abs(offset)) * 4.0

        # -------- STRONG TURN COMMITMENT --------
        reward += (1.0 - abs(heading_error)) * 6.0

        # -------- EARLY TURN ENFORCEMENT --------
        if abs(heading_error) > 0.3:
            reward -= abs(offset) * 2.0

        # -------- EDGE PENALTY --------
        if abs(offset) > 0.5:
            reward -= 4

        # -------- SMOOTHNESS --------
        steer_diff = abs(steer - self.prev_steer)
        reward -= steer_diff * 1.5

        self.prev_steer = steer

        done = False

        if self.collision:
            return self.get_state(), -30, True, {}

        if self.step_count > 500:
            done = True

        return self.get_state(), reward, done, {}

    def cleanup(self):

        if self.collision_sensor is not None:
            self.collision_sensor.stop()
            self.collision_sensor.destroy()
            self.collision_sensor = None

        if self.vehicle is not None:
            self.vehicle.destroy()
            self.vehicle = None