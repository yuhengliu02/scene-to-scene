import os

from setuptools import find_packages, setup

requirements_path = os.path.join(os.path.dirname(__file__), "requirements.txt")
with open(requirements_path) as f:
    install_requires = [line.strip() for line in f if line.strip()]

setup(
    name="s2s3d",
    version="1.0.0",
    description="Scene-to-Scene Translation in 3D with Video Generative Priors",
    packages=find_packages(include=["s2s3d", "s2s3d.*", "diffsynth", "diffsynth.*"]),
    install_requires=install_requires,
    include_package_data=True,
    python_requires=">=3.10",
)
