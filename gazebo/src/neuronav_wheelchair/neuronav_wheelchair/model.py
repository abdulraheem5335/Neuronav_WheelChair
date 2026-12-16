"""SDF of a mid-wheel-drive power wheelchair (turns on the spot, like most indoor power chairs).

  base_link    seat frame with seat, backrest, armrests, footplate (one rigid body, ~110 kg
               with the user)
  drive wheels two powered wheels in the middle (r = 0.17 m, track 0.56 m)  -> DiffDrive
  casters      four frictionless ball casters, front and back
  laser        2-D lidar at the front, 270 degrees, 0.12-12 m                -> safety + obstacles
  camera       optional RGB-D camera at seated eye height                   -> vision (later)

Ground-truth pose comes from OdometryPublisher: the chair is assumed to be localised on a
known floor map (what a real chair gets from AMCL / SLAM). Stated, not hidden.
"""
from __future__ import annotations

WHEEL_R = 0.17
TRACK = 0.56
LENGTH = 1.00            # footprint, m (used for clearance)
WIDTH = 0.66
LASER_X = 0.58           # laser position in base_link (m): ahead of the footplate


def _mat(rgba):
    return f"<material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material>"


def _vbox(name, x, y, z, sx, sy, sz, rgba):
    """z is the height above the floor; base_link sits at wheel-axle height."""
    return (f"<visual name='{name}'><pose>{x} {y} {z - WHEEL_R:.3f} 0 0 0</pose>"
            f"<geometry><box><size>{sx} {sy} {sz}</size></box></geometry>{_mat(rgba)}</visual>")


def wheelchair_sdf(camera: bool = False, laser: bool = True, ns: str = "/wheelchair") -> str:
    frame, seat, dark, accent = "0.18 0.19 0.20 1", "0.10 0.35 0.33 1", "0.08 0.08 0.08 1", "0.06 0.46 0.43 1"
    body_vis = "".join([
        _vbox("chassis", 0, 0, 0.22, 0.80, 0.50, 0.12, frame),
        _vbox("seat", 0.02, 0, 0.50, 0.48, 0.50, 0.08, seat),
        _vbox("back", -0.24, 0, 0.82, 0.08, 0.50, 0.56, seat),
        _vbox("arm_l", 0.02, 0.29, 0.68, 0.42, 0.06, 0.05, frame),
        _vbox("arm_r", 0.02, -0.29, 0.68, 0.42, 0.06, 0.05, frame),
        _vbox("joystick", 0.20, -0.29, 0.74, 0.06, 0.06, 0.08, accent),
        _vbox("leg_rest", 0.36, 0, 0.30, 0.06, 0.40, 0.30, frame),
        _vbox("foot_plate", 0.44, 0, 0.13, 0.18, 0.42, 0.02, dark),
        _vbox("head_rest", -0.26, 0, 1.16, 0.06, 0.30, 0.14, seat),
    ])
    casters = "".join(
        f"<collision name='caster_{n}'><pose>{x} {y} {0.06 - WHEEL_R} 0 0 0</pose>"
        f"<geometry><sphere><radius>0.06</radius></sphere></geometry>"
        f"<surface><friction><ode><mu>0.0</mu><mu2>0.0</mu2></ode></friction></surface></collision>"
        f"<visual name='caster_{n}_v'><pose>{x} {y} {0.06 - WHEEL_R} 0 0 0</pose>"
        f"<geometry><sphere><radius>0.06</radius></sphere></geometry>{_mat(dark)}</visual>"
        for n, x, y in (("fl", 0.34, 0.22), ("fr", 0.34, -0.22), ("bl", -0.34, 0.22), ("br", -0.34, -0.22)))

    def wheel(side, y):
        return f"""
    <link name="{side}_wheel"><pose>0 {y} {WHEEL_R} -1.5708 0 0</pose>
      <inertial><mass>4</mass><inertia><ixx>0.03</ixx><iyy>0.03</iyy><izz>0.06</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
      <collision name="c"><geometry><cylinder><radius>{WHEEL_R}</radius><length>0.07</length></cylinder></geometry>
        <surface><friction><ode><mu>1.2</mu><mu2>1.2</mu2></ode></friction></surface></collision>
      <visual name="v"><geometry><cylinder><radius>{WHEEL_R}</radius><length>0.07</length></cylinder></geometry>{_mat(dark)}</visual>
      <visual name="hub"><geometry><cylinder><radius>0.06</radius><length>0.075</length></cylinder></geometry>{_mat(accent)}</visual>
    </link>
    <joint name="{side}_wheel_joint" type="revolute"><parent>base_link</parent><child>{side}_wheel</child>
      <axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis></joint>"""

    laser_sensor = f"""
      <sensor name="laser" type="gpu_lidar"><pose>{LASER_X} 0 {0.30 - WHEEL_R} 0 0 0</pose>
        <topic>{ns}/scan</topic><update_rate>10</update_rate><always_on>1</always_on><visualize>true</visualize>
        <lidar><scan><horizontal><samples>271</samples><resolution>1</resolution>
          <min_angle>-2.356</min_angle><max_angle>2.356</max_angle></horizontal></scan>
          <range><min>0.12</min><max>12.0</max><resolution>0.01</resolution></range></lidar>
      </sensor>""" if laser else ""
    camera_sensor = f"""
      <sensor name="camera" type="rgbd_camera"><pose>0.10 0 {1.20 - WHEEL_R} 0 0.12 0</pose>
        <topic>{ns}/camera</topic><update_rate>5</update_rate><always_on>1</always_on>
        <camera><horizontal_fov>1.40</horizontal_fov><image><width>480</width><height>270</height></image>
          <clip><near>0.1</near><far>40</far></clip></camera>
      </sensor>""" if camera else ""
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="wheelchair">
    <pose>0 0 0 0 0 0</pose>
    <link name="base_link"><pose>0 0 {WHEEL_R} 0 0 0</pose>
      <inertial><pose>0 0 0.25 0 0 0</pose><mass>110</mass>
        <inertia><ixx>9</ixx><iyy>10</iyy><izz>8</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
      <collision name="body"><pose>0.04 0 {0.45 - WHEEL_R} 0 0 0</pose>
        <geometry><box><size>{LENGTH - 0.02} {WIDTH - 0.02} 0.55</size></box></geometry></collision>
      {body_vis}
      {casters}
      {laser_sensor}{camera_sensor}
    </link>
    {wheel("left", TRACK / 2)}
    {wheel("right", -TRACK / 2)}
    <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
      <left_joint>left_wheel_joint</left_joint><right_joint>right_wheel_joint</right_joint>
      <wheel_separation>{TRACK}</wheel_separation><wheel_radius>{WHEEL_R}</wheel_radius>
      <topic>{ns}/cmd_vel</topic><odom_topic>{ns}/wheel_odom</odom_topic>
      <max_linear_acceleration>1.0</max_linear_acceleration><min_linear_acceleration>-1.5</min_linear_acceleration>
      <max_angular_acceleration>2.5</max_angular_acceleration><min_angular_acceleration>-2.5</min_angular_acceleration>
      <max_velocity>1.6</max_velocity>
    </plugin>
    <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
      <odom_frame>map</odom_frame><robot_base_frame>base_link</robot_base_frame>
      <odom_topic>{ns}/pose</odom_topic><dimensions>2</dimensions><odom_publish_frequency>30</odom_publish_frequency>
    </plugin>
  </model>
</sdf>
"""
