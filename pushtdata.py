import stable_worldmodel as swm
from stable_worldmodel.envs.pusht import WeakPolicy
from pathlib import Path
import matplotlib.pyplot as plt

CACHE_DIR = Path.home() / ".stable_worldmodel"
DATASETS_DIR = CACHE_DIR / "datasets"

DATASETS_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = DATASETS_DIR / "pusht_weak_expert.lance"

print("Cache directory:", CACHE_DIR)
print("Dataset directory:", DATA_PATH)

if not DATA_PATH.exists():
    print("\nCollecting PushT dataset...")

    world = swm.World(
        "swm/PushT-v1",
        num_envs=4,
        image_shape=(64, 64),
    )

    policy = WeakPolicy(dist_constraint=50)
    world.set_policy(policy)

    try:
        world.collect(
            str(DATA_PATH),
            episodes=10,
            seed=42,
        )
    finally:
        world.close()

    print("Collection completed!")

else:
    print("Existing dataset found. Skipping collection.")



if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

print("\nLocal dataset found!")
print("Location:", DATA_PATH)

print("\nLoading local PushT dataset...")

dataset = swm.data.load_dataset(
    str(DATASETS_DIR),
    cache_dir=str(CACHE_DIR),
    table_name="pusht_weak_expert",
    frameskip=1,
    num_steps=16,
    keys_to_load=[
        "pixels",
        "action",
        "state",
    ],
)

print(dataset)

sample = dataset[0]

print("\nAvailable keys:", sample.keys())

print("Pixels shape:", sample["pixels"].shape)
print("Action shape:", sample["action"].shape)
print("State shape:", sample["state"].shape)

print("\nPushT dataset loaded successfully!")



pixels = sample["pixels"]

fig, axes = plt.subplots(4, 4, figsize=(12, 12))

for i, ax in enumerate(axes.flat):
    ax.imshow(pixels[i].permute(1, 2, 0) if hasattr(pixels[i], "permute")
              else pixels[i].transpose(1, 2, 0))
    ax.set_title(f"Frame {i}")
    ax.axis("off")

plt.tight_layout()
plt.show()