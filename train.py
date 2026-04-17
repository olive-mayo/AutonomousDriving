from stable_baselines3 import PPO
from carla_rl_env import CarlaEnv
import time
import os

env = CarlaEnv()

MODEL_NAME = input("Enter model name to continue (or press ENTER for new): ")

if MODEL_NAME:
    print(f"Loading model: {MODEL_NAME}")
    model = PPO.load(MODEL_NAME, env=env)
else:
    print("Creating new model")
    model = PPO("MlpPolicy", env, verbose=1)

# -------- TIMER START --------
start_time = time.time()

try:
    model.learn(total_timesteps=50000)

except KeyboardInterrupt:
    print("\nTraining interrupted manually.")

finally:
    # -------- TIMER END --------
    end_time = time.time()
    total_time = end_time - start_time

    minutes = int(total_time // 60)
    seconds = int(total_time % 60)

    print(f"\nTotal training time: {minutes} min {seconds} sec")

    # -------- SAVE NEW MODEL --------
    base_name = "carla_lane_model_continuous"
    i = 1
    while os.path.exists(f"{base_name}_{i}.zip"):
        i += 1

    model_name = f"{base_name}_{i}"
    model.save(model_name)

    print(f"Saved NEW model as: {model_name}")