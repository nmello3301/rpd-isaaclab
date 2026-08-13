"""Setup for RPD IsaacLab manipulation tasks package."""

from setuptools import find_packages, setup

setup(
    name="rpd_isaaclab",
    version="0.1.0",
    description="RPD manipulation tasks (8 ManiSkill3 tasks) re-implemented in IsaacLab Manager-Based RL.",
    author="Thesis Author",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[],
)
