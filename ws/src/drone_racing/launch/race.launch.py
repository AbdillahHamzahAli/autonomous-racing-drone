"""Lomba: pengendali + sumber posisi gate (kamera atau file) + wasit."""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from drone_racing.track import load_track

PROJECT = os.environ.get('PROJECT_DIR', '/project')


def setup(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    share = Path(get_package_share_directory('drone_racing'))
    track_file = str(share / 'config' / f'track_{arg("track")}.yaml')
    laps = int(arg('laps'))
    vision = arg('vision').lower() in ('true', '1')
    sim_time = {'use_sim_time': True}
    track = load_track(track_file)
    hints = vision and track.hints
    referee = Node(package='drone_racing', executable='referee', output='screen', parameters=[sim_time, {
        'track': track_file, 'laps': laps, 'report': arg('report')}])
    if arg('pilot'):
        by_camera = arg('position') == 'camera'
        camera = share / 'config' / ('camera_wide.yaml' if by_camera else 'camera.yaml')
        finder = ExecuteProcess(output='screen', cmd=[
            '/opt/yolo/bin/python', '-m', 'drone_racing.corner_finder', '--ros-args', '-p', 'use_sim_time:=true',
            '-p', f'track:={track_file}', '-p', f'camera:={camera}', '-p', f'weights:={PROJECT}/models/gatenet.pt'])
        return [referee, *([finder] if by_camera else []), ExecuteProcess(output='screen', cmd=[
            '/opt/yolo/bin/python', '-m', 'drone_racing.neural_racer', '--ros-args', '-p', 'use_sim_time:=true',
            '-p', f'track:={track_file}', '-p', f'camera:={camera}', '-p', f'laps:={laps}',
            '-p', f'by_camera:={str(by_camera).lower()}',
            '-p', f'pilot:={Path(PROJECT) / arg("pilot")}',
            '-p', f'slow_pilot:={PROJECT}/models/pilot_slow.pt'])]
    actions = [
        referee,
        Node(package='drone_racing', executable='racer', output='screen', parameters=[sim_time, {
            'speed': float(arg('speed')), 'max_accel': float(arg('max_accel')), 'laps': laps,
            'gate_count': len(track.gates), 'ordered': not vision or hints,
            'hints': track_file if hints else ''}]),
    ]
    if vision:
        camera = str(share / 'config/camera.yaml')
        actions += [
            # Python venv khusus YOLO
            ExecuteProcess(output='screen', cmd=[
                '/opt/yolo/bin/python', '-m', 'drone_racing.gate_detector', '--ros-args',
                '-p', 'use_sim_time:=true', '-p', f'camera:={camera}', '-p', f'weights:={arg("weights")}']),
            Node(package='drone_racing', executable='gate_mapper', output='screen',
                 parameters=[sim_time, {'camera': camera}]),
        ]
    else:
        actions.append(Node(package='drone_racing', executable='known_gates', output='screen',
                            parameters=[{'track': track_file}]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('track', default_value='a2rl'),
        DeclareLaunchArgument('vision', default_value='true', description='false = posisi gate dari file'),
        DeclareLaunchArgument('speed', default_value='5.0', description='m/s'),
        DeclareLaunchArgument('max_accel', default_value='6.0', description='m/s^2'),
        DeclareLaunchArgument('laps', default_value='1'),
        DeclareLaunchArgument('weights', default_value=f'{PROJECT}/models/gate_pose.pt'),
        DeclareLaunchArgument('pilot', default_value='',
                              description='bobot pengendali jaringan saraf'),
        DeclareLaunchArgument('position', default_value='simulator',
                              description='untuk pilot: simulator | camera (perlu sim camera:=wide)'),
        DeclareLaunchArgument('report', default_value='', description='simpan hasil wasit ke file JSON'),
        OpaqueFunction(function=setup),
    ])
