from carla_rl_env import CarlaEnv

env = CarlaEnv()

state = env.reset()

print("Initial State:", state)

for _ in range(20):
    action = env.action_space.sample()
    state, reward, done, _ = env.step(action)

    print("State:", state, "Reward:", reward)

print("Test completed")