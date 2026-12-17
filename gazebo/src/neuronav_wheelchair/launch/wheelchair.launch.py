"""Neuronav wheelchair in Gazebo Sim: one benchmark route, one user's real EEG, one method.

  ros2 launch neuronav_wheelchair wheelchair.launch.py                       # GUI, A03, ours, route 0
  ros2 launch neuronav_wheelchair wheelchair.launch.py subject:=A04 method:=stop_decide route:=3
  ros2 launch neuronav_wheelchair wheelchair.launch.py headless:=true       # batch: exits when done

Arguments
  subject     A01..A09 (BCI IV-2a users of the MVP)       method  ours | ours_nopace | ours_novision |
  route       MVP benchmark route number                           ours_raw | stop_decide | vanacker
  obstacles   true: parked carts / standing people         camera  true: RGB-D camera on the chair
  headless    true: no GUI, shut down when the route ends  out_dir results (default: <mvp>/outputs/gazebo)
  mvp_root    path to the MVP (default: found from here)   rtf     real-time factor (headless)
  model       all: every model trained for the robotic arm votes (default); commands: feet = go / straight,
              left hand, right hand = turn, tongue = stop; the chair moves only on a command
              one of CSP+LDA, EEGNet, ShallowConvNet, EEGTCNet, ATCNet, TCFormer: that arm model alone
              mvp: the MVP's 3-class EEGNet (left, right, rest) with the method chosen above
  vision      segformer: the MVP's SegFormer on the chair's camera, live (default, turns the camera on)
              script: the benchmark's vision values (comparable with the MVP's 2-D benchmark)
  paths       depth: a path is a real gap in the wall, from the depth camera and SegFormer's floor (default)
              doors: the MVP's rule, every door that touches the floor counts as a path
  doors       mixed: closed room doors, and side corridors with and without a doorway (default)
              open: an open doorway at every side corridor and no other doors (as before 17 December 2026)
  eeg         only with model:=mvp   live: decoded every 0.25 s (default)
              replay: the decoder outputs the MVP exported (fast, identical to its 2-D benchmark)
  dashboard   true: also start the website and open http://127.0.0.1:3100/live
  python      Linux Python with torch, transformers, opencv for the live EEG / vision nodes
              (default: $NEURONAV_PYTHON, else <mvp>/.venv/bin/python, else ../.venv/bin/python)

Watch the brain side:   ros2 run rqt_image_view rqt_image_view /wheelchair/eeg_view
Watch what it sees:     ros2 run rqt_image_view rqt_image_view /wheelchair/vision/overlay   (vision:=segformer)
"""
import os
import tempfile
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _python(mvp: Path, override: str) -> str:
    """A Linux Python with torch (+ transformers, opencv) for the live EEG and vision nodes."""
    for c in (override, os.environ.get("NEURONAV_PYTHON", ""), str(mvp / ".venv" / "bin" / "python"),
              str(mvp.parent / ".venv" / "bin" / "python")):
        if c and Path(c).is_file():
            return c
    return ""


def _setup(context):
    from neuronav_wheelchair.make_world import generate
    share = get_package_share_directory("neuronav_wheelchair")
    arg = lambda n: LaunchConfiguration(n).perform(context)            # noqa: E731
    truthy = lambda n: arg(n).lower() in ("1", "true", "yes")          # noqa: E731
    from neuronav_wheelchair.mvp_bridge import find_mvp
    mvp = find_mvp(arg("mvp_root"))
    mvp_root = str(mvp)
    out_dir = arg("out_dir") or str(mvp / "outputs" / "gazebo")
    vision, eeg = arg("vision"), arg("eeg")
    if eeg not in ("live", "replay"):
        raise RuntimeError("eeg must be live or replay")
    if vision not in ("script", "segformer"):
        raise RuntimeError("vision must be script or segformer")
    model = arg("model")
    arm = model != "mvp"
    if model not in ("mvp", "all", "CSP+LDA", "EEGNet", "ShallowConvNet", "EEGTCNet", "ATCNet", "TCFormer"):
        raise RuntimeError("model must be all, mvp, CSP+LDA, EEGNet, ShallowConvNet, EEGTCNet, ATCNet or TCFormer")
    if arm and (arg("method") != "ours" or eeg != "live"):
        raise RuntimeError("method:= and eeg:= compare the MVP's own decoder: add model:=mvp")
    if arg("paths") not in ("depth", "doors") or arg("doors") not in ("mixed", "open"):
        raise RuntimeError("paths must be depth or doors; doors must be mixed or open")
    headless, camera = truthy("headless"), truthy("camera") or vision == "segformer"
    route = int(arg("route"))
    work = Path(tempfile.gettempdir()) / "neuronav_ward"
    files = generate(route, work, mvp_root, obstacles=truthy("obstacles"), camera=camera,
                     rtf=float(arg("rtf")) if headless else 1.0, doors=arg("doors"))

    gz_args = ("-r -s --headless-rendering " if headless else "-r ") + files["world"]
    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items())
    spawn = Node(package="ros_gz_sim", executable="create", output="screen",
                 arguments=["-name", "wheelchair", "-file", files["chair"], "-x", "0", "-y", "0", "-z", "0.02"])
    bridges = [Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
                    parameters=[{"config_file": os.path.join(share, "config", "bridge.yaml")}])]
    if camera:
        bridges.append(Node(package="ros_gz_bridge", executable="parameter_bridge", name="camera_bridge", output="screen",
                            parameters=[{"config_file": os.path.join(share, "config", "bridge_camera.yaml")}]))
    common = {"use_sim_time": True, "mvp_root": mvp_root, "subject": arg("subject")}
    method = arg("method")
    bci = Node(package="neuronav_wheelchair", executable="bci_replay_node", output="screen",
               parameters=[{**common, "seed": int(arg("seed")), "stream": "raw" if method == "ours_raw" else "calT"}])
    ctrl = Node(package="neuronav_wheelchair", executable="arm_controller_node" if arm else "controller_node", output="screen",
                parameters=[{**common, "method": method, "route_file": files["route"], "out_dir": out_dir, "vision": vision,
                             "model": model, "paths": arg("paths"), "doors": arg("doors"),
                             "seed": int(arg("seed")), "shutdown_on_finish": headless}])
    actions = [gz, *bridges, TimerAction(period=3.0, actions=[spawn])]
    # torch (+ transformers) live in the project's venv, not in the system Python that ROS uses
    py = _python(mvp, arg("python"))
    if (eeg == "live" or vision == "segformer") and not py:
        raise RuntimeError("eeg:=live / vision:=segformer need a Linux Python with torch, transformers, opencv: "
                           "pass python:=/path/to/python, set NEURONAV_PYTHON, or use eeg:=replay vision:=script")
    if eeg == "live":
        # the brain: real EEG through the user's decoder (the route starts with its first output)
        bci = ExecuteProcess(
            cmd=[py, "-m", f"neuronav_wheelchair.{'arm_eeg_node' if arm else 'eeg_live_node'}", "--ros-args", "-r", "__node:=eeg_live",
                 "-p", "use_sim_time:=true", "-p", f"mvp_root:={mvp_root}", "-p", f"subject:={arg('subject')}",
                 "-p", f"seed:={int(arg('seed'))}", "-p", f"calibrated:={'false' if method == 'ours_raw' else 'true'}",
                 "-p", f"model:={model}"],
            name="eeg_live_node", output="screen")
        actions.append(bci)
    if vision == "segformer":
        actions.append(ExecuteProcess(
            cmd=[py, "-m", "neuronav_wheelchair.vision_node", "--ros-args", "-r", "__node:=wheelchair_vision", "-p", f"paths:={arg('paths')}",
                 "-p", "use_sim_time:=true", "-p", f"mvp_root:={mvp_root}"],
            name="vision_node", output="screen"))
        # the chair waits until SegFormer is loaded (a few seconds) before it starts moving
        actions.append(TimerAction(period=12.0, actions=[ctrl] if eeg == "live" else [ctrl, bci]))
    else:
        actions.append(TimerAction(period=5.0, actions=[ctrl] if eeg == "live" else [ctrl, bci]))
    if truthy("dashboard"):
        web = mvp / "web"
        if (web / ".next" / "BUILD_ID").is_file():
            actions.append(ExecuteProcess(cmd=["npm", "run", "start"], cwd=str(web), name="website", output="log"))
            if not headless:
                actions.append(TimerAction(period=5.0, actions=[
                    ExecuteProcess(cmd=["xdg-open", "http://127.0.0.1:3100/live"], name="open_website", output="log")]))
        else:
            actions.append(LogInfo(msg=f"website not built yet: cd {web} && npm install && npm run build"))
    if headless:   # batch mode: the run ends when the route is done
        actions.append(RegisterEventHandler(OnProcessExit(target_action=ctrl, on_exit=[EmitEvent(event=Shutdown())])))
    return actions


def generate_launch_description():
    args = [("subject", "A03"), ("method", "ours"), ("route", "0"), ("seed", "0"), ("obstacles", "true"),
            ("camera", "false"), ("headless", "false"), ("rtf", "1.0"),
            ("model", "all"), ("dashboard", "true"), ("vision", "segformer"), ("paths", "depth"), ("doors", "mixed"), ("eeg", "live"), ("python", ""), ("out_dir", ""), ("mvp_root", "")]
    return LaunchDescription([
        # Gazebo transport discovery uses multicast; pin it to loopback unless chosen otherwise
        SetEnvironmentVariable("GZ_IP", os.environ.get("GZ_IP", "127.0.0.1")),
        *[DeclareLaunchArgument(n, default_value=v) for n, v in args],
        OpaqueFunction(function=_setup),
    ])
