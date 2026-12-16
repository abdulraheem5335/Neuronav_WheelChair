from glob import glob

from setuptools import setup

package_name = "neuronav_wheelchair"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Neuronav team",
    description="Gazebo + ROS 2 simulation of the Neuronav wheelchair",
    license="MIT",
    entry_points={"console_scripts": [
        "bci_replay_node = neuronav_wheelchair.bci_replay_node:main",
        "controller_node = neuronav_wheelchair.controller_node:main",
        "arm_controller_node = neuronav_wheelchair.arm_controller_node:main",
        "arm_eeg_node = neuronav_wheelchair.arm_eeg_node:main",
        "make_world = neuronav_wheelchair.make_world:main",
        "vision_node = neuronav_wheelchair.vision_node:main",
        "eeg_live_node = neuronav_wheelchair.eeg_live_node:main",
    ]},
)
