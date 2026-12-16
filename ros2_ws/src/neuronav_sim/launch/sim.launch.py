"""Neuronav arm in Gazebo Sim.

  ros2 launch neuronav_sim sim.launch.py              # Gazebo GUI
  ros2 launch neuronav_sim sim.launch.py headless:=true rviz:=false

Then point the Neuronav server at it:  python scripts/run_live.py --arm ros2://
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("neuronav_sim")
    urdf_path = os.path.join(share, "urdf", "neuronav_arm.urdf")
    world = os.path.join(share, "worlds", "neuronav_lab.sdf")
    with open(urdf_path) as f:
        robot_description = f.read()

    headless = LaunchConfiguration("headless")
    gz_args = PythonExpression(["'-r -s ' if '", headless, "' == 'true' else '-r '"])

    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": [gz_args, world], "on_exit_shutdown": "true"}.items(),
    )
    spawn = Node(package="ros_gz_sim", executable="create", output="screen",
                 arguments=["-name", "neuronav_arm", "-file", urdf_path, "-z", "0.0"])
    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
                  parameters=[{"config_file": os.path.join(share, "config", "bridge.yaml")}])
    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
               parameters=[{"robot_description": robot_description, "use_sim_time": True}])
    arm = Node(package="neuronav_sim", executable="arm_sim_node", output="screen",
               parameters=[{"step_deg": LaunchConfiguration("step_deg")}])
    rviz = Node(package="rviz2", executable="rviz2", output="screen",
                arguments=["-d", os.path.join(share, "config", "neuronav.rviz")],
                parameters=[{"use_sim_time": True}], condition=IfCondition(LaunchConfiguration("rviz")))

    # Gazebo transport discovery uses multicast; on laptops with VPNs/odd routes it silently fails.
    # Pin it to loopback unless the user already chose an interface.
    gz_ip = SetEnvironmentVariable("GZ_IP", os.environ.get("GZ_IP", "127.0.0.1"))

    return LaunchDescription([
        gz_ip,
        DeclareLaunchArgument("headless", default_value="false", description="run Gazebo server only"),
        DeclareLaunchArgument("rviz", default_value="false", description="also open RViz"),
        DeclareLaunchArgument("step_deg", default_value="3", description="degrees per motion command"),
        gz, rsp, bridge,
        TimerAction(period=2.0, actions=[spawn]),
        TimerAction(period=3.0, actions=[arm]),
        rviz,
    ])
