from pathlib import Path

from reki.data.robotics.registry import ABSOLUTE_JOINT, DATASETS, DatasetSpec


DATASET_NAME = "a3_course_bc_left8"


def register_a3(name: str = DATASET_NAME, *, collection: Path | None = None) -> None:
    if collection is None and name in DATASETS:
        return
    cameras = {
        "observation.images.front": "observation.images.camera_top",
        "observation.images.left_wrist": "observation.images.camera_wrist_left",
        "observation.images.right_wrist": "observation.images.camera_wrist_right",
    }
    DATASETS[name] = DatasetSpec(
        family="A3", control_mode=ABSOLUTE_JOINT, cameras=cameras,
        embodiment="a3_left_joint", robot_type="a3_dual_arm_left7_gripper", collection=collection,
    )
