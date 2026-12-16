from glob import glob

from setuptools import setup

package_name = "neuronav_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/urdf", glob("urdf/*")),
        ("share/" + package_name + "/worlds", glob("worlds/*")),
        ("share/" + package_name + "/config", glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Neuronav team",
    description="Gazebo + ROS 2 simulation of the Neuronav arm",
    license="MIT",
    entry_points={"console_scripts": ["arm_sim_node = neuronav_sim.arm_sim_node:main"]},
)
