from stable_baselines3 import PPO
from carla_rl_env import CarlaEnv
import time
import carla

env = CarlaEnv()

model = PPO.load("carla_lane_model_continuous_8")

obs = env.reset()

world = env.world
vehicle = env.vehicle
spectator = world.get_spectator()

print("Running trained model with stable cinematic camera...")

prev_location = None
prev_rotation = None

try:
    while True:
        action, _ = model.predict(obs)
        obs, reward, done, _ = env.step(action)

        transform = vehicle.get_transform()
        forward = transform.get_forward_vector()

        # -------- BETTER CAMERA POSITION --------
        target_location = transform.location - forward * 10 + carla.Location(z=5)

        target_rotation = carla.Rotation(
            pitch=-20,
            yaw=transform.rotation.yaw
        )

        # -------- STRONG SMOOTHING --------
        if prev_location is None:
            smooth_location = target_location
            smooth_rotation = target_rotation
        else:
            smooth_location = prev_location + (target_location - prev_location) * 0.05

            smooth_rotation = carla.Rotation(
                pitch=prev_rotation.pitch + (target_rotation.pitch - prev_rotation.pitch) * 0.05,
                yaw=prev_rotation.yaw + (target_rotation.yaw - prev_rotation.yaw) * 0.05,
                roll=0.0
            )

        prev_location = smooth_location
        prev_rotation = smooth_rotation

        spectator.set_transform(carla.Transform(
            smooth_location,
            smooth_rotation
        ))

        if done:
            print("Episode ended, resetting...")
            obs = env.reset()
            vehicle = env.vehicle
            prev_location = None
            prev_rotation = None

        time.sleep(0.05)

except KeyboardInterrupt:
    print("Stopped manually")