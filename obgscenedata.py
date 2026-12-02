
import stable_worldmodel as swm

# world = swm.World(
#     "swm/OGBScene-v0",
#     num_envs=1,
#     image_shape=(224, 224),
# )

# policy = swm.policy.RandomPolicy(seed=42)
# world.set_policy(policy)

# world.collect(
#     "data/ogbscene_videos",
#     episodes=10,
#     seed=42,
#     format="video",
# )

# world.close()

# print("Scene video collection completed!")



dataset = swm.data.load_dataset(
    name="./data/",
    frameskip=1,
    num_steps=16,
    # datasets_dir="./data",
    keys_to_load=["pixels", "action", "state"],
)

sample = dataset[0]

print("Pixels:", sample["pixels"].shape)
print("Action:", sample["action"].shape)
print("State:", sample["state"].shape)

print(dataset)
print(dataset[0].keys())