"""Gazebo + PX4 SITL + jembatan ke ROS 2."""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml

from drone_racing import drone

PROJECT = Path(os.environ.get('PROJECT_DIR', '/project'))
PX4_BUILD = Path(os.environ.get('PX4_BUILD', '/opt/PX4-Autopilot/build/px4_sitl_default'))

PX4_ENV = {
    'PX4_GZ_STANDALONE': '1',
    'PX4_GZ_WORLD': 'race',
    'PX4_GZ_MODELS': str(PROJECT / 'sim/models'),
    'PX4_SIM_MODEL': f'gz_{drone.MODEL}',
    'PX4_SYS_AUTOSTART': '4001',           # airframe x500 sebagai dasar, ditimpa oleh drone.px4_params()
    'PX4_GZ_NO_FOLLOW': '1',               # kamera jendela Gazebo diatur chase_view.py
    'PX4_PARAM_UXRCE_DDS_SYNCT': '0',      # timestamp PX4 = waktu simulasi, sama dengan gambar kamera
    'PX4_PARAM_NAV_DLL_ACT': '0',          # boleh terbang tanpa ground station
    'PX4_PARAM_SENS_GPS0_DELAY': '0',      # GPS simulasi tidak terlambat (bawaan PX4: 110 ms)
    'PX4_PARAM_MPC_XY_P': '1.8',           # lebih ketat mengikuti lintasan (bawaan 0.95)
    'PX4_PARAM_MPC_XY_VEL_P_ACC': '3.2',   # bawaan 1.8
    # Untuk split-S: bawaan PX4 membatasi turun 1.5 m/s dan miring 45 derajat, serta melemahkan gaya mendatar saat menukik
    'PX4_PARAM_MPC_Z_VEL_MAX_DN': '4.0', 'PX4_PARAM_MPC_TILTMAX_AIR': '75.0', 'PX4_PARAM_MPC_ACC_DECOUPLE': '0',
    'PX4_PARAM_COM_RCL_EXCEPT': '4',       # boleh offboard tanpa remote
}


# PX4 menyimpan parameter antar sesi, jadi setiap mode harus menulis semua nilainya, termasuk nilai bawaan
GPS_PARAMS = {
    'PX4_PARAM_EKF2_EV_CTRL': '0', 'PX4_PARAM_EKF2_HGT_REF': '1', 'PX4_PARAM_EKF2_GPS_CTRL': '7',
    'PX4_PARAM_EKF2_BARO_CTRL': '1', 'PX4_PARAM_EKF2_MAG_TYPE': '0',
    'PX4_PARAM_SYS_HAS_GPS': '1', 'PX4_PARAM_SYS_HAS_MAG': '1', 'PX4_PARAM_SYS_HAS_BARO': '1',
}
VIO_PARAMS = {
    'PX4_PARAM_EKF2_EV_CTRL': '15',        # posisi, ketinggian, kecepatan, dan yaw dari VIO
    'PX4_PARAM_EKF2_HGT_REF': '3',         # acuan ketinggian: vision
    'PX4_PARAM_EKF2_GPS_CTRL': '0', 'PX4_PARAM_EKF2_BARO_CTRL': '0', 'PX4_PARAM_EKF2_MAG_TYPE': '5',
    'PX4_PARAM_SYS_HAS_GPS': '0', 'PX4_PARAM_SYS_HAS_MAG': '0', 'PX4_PARAM_SYS_HAS_BARO': '0',
}
NAV_MODES = {
    'gps': GPS_PARAMS,      # bawaan: GPS + IMU + magnetometer + barometer
    'shadow': GPS_PARAMS,   # terbang dengan GPS, VIO hanya berjalan berdampingan untuk diukur
    'vio': VIO_PARAMS,      # hanya kamera + IMU
}


CAMERAS = {'normal': 'camera.yaml', 'wide': 'camera_wide.yaml'}     # wide = 155 derajat, 90 Hz
IMU = f'/world/race/model/{drone.MODEL}_0/link/base_link/sensor/imu_sensor/imu'     # PX4 menambah _0 pada nama model
REALISM = ('none', 'camera')   # camera = blur gerak, derau, dan keterlambatan gambar


def vio_nodes(config):
    sim_time = {'use_sim_time': True}
    return [
        Node(package='drone_racing', executable='vio_bridge', output='screen', parameters=[sim_time]),
        Node(package='ov_msckf', executable='run_subscribe_msckf', output='screen',
             parameters=[sim_time, {'config_path': str(config / 'openvins/estimator_config.yaml')}],
             remappings=[('odomimu', '/vio/odometry')]),
    ]


def setup(context):
    track = LaunchConfiguration('track').perform(context)
    nav = LaunchConfiguration('nav').perform(context)
    if nav not in NAV_MODES:
        raise ValueError(f'nav:={nav} tidak dikenal, pilihannya: {", ".join(NAV_MODES)}')
    realism = LaunchConfiguration('realism').perform(context)
    if realism not in REALISM:
        raise ValueError(f'realism:={realism} tidak dikenal, pilihannya: {", ".join(REALISM)}')
    lens = LaunchConfiguration('camera').perform(context)
    if lens not in CAMERAS:
        raise ValueError(f'camera:={lens} tidak dikenal, pilihannya: {", ".join(CAMERAS)}')
    if lens == 'wide' and nav != 'gps':
        raise ValueError('camera:=wide hanya untuk nav:=gps; OpenVINS dikalibrasi untuk kamera normal')
    headless = LaunchConfiguration('headless').perform(context).lower() in ('true', '1')
    config = Path(get_package_share_directory('drone_racing')) / 'config'
    track_file = config / f'track_{track}.yaml'
    camera_file = config / CAMERAS[lens]
    world = PROJECT / 'sim/worlds/race.sdf'

    make_world = ExecuteProcess(
        cmd=['ros2', 'run', 'drone_racing', 'make_world', str(track_file), str(world)], output='screen')

    drone.write_model(PROJECT / 'sim', yaml.safe_load(camera_file.read_text()))
    # Folder sendiri: parameter yang tersimpan hanya cocok untuk drone ini
    rootfs = Path.home() / f'px4_{drone.MODEL}'
    rootfs.mkdir(exist_ok=True)
    gazebo = ExecuteProcess(cmd=['gz', 'sim', '-r', '-s', '-v1', str(world)], output='screen', on_exit=Shutdown())
    px4 = ExecuteProcess(
        cmd=[str(PX4_BUILD / 'bin/px4'), '-d', '-w', str(rootfs), '-s', 'etc/init.d-posix/rcS',
             str(PX4_BUILD / 'etc')],
        additional_env={**PX4_ENV, **drone.px4_params(), **NAV_MODES[nav]}, output='screen', on_exit=Shutdown())
    running = [gazebo, px4]
    if not headless:
        running += [ExecuteProcess(cmd=['gz', 'sim', '-g', '-v1'], output='log'),
                    ExecuteProcess(cmd=['python3', '-m', 'drone_racing.chase_view', f'{drone.MODEL}_0'], output='screen')]

    return [
        make_world,
        RegisterEventHandler(OnProcessExit(target_action=make_world, on_exit=running)),
        ExecuteProcess(cmd=['MicroXRCEAgent', 'udp4', '-p', '8888'], output='log'),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='gz_bridge', output='log',
             arguments=[
                 '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                 '/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
                 '/ground_truth@nav_msgs/msg/Odometry[gz.msgs.Odometry',
                 f'{IMU}@sensor_msgs/msg/Imu[gz.msgs.IMU',
             ], remappings=[(IMU, '/imu')]),
        Node(package='drone_racing', executable='camera_sim', output='screen', parameters=[{
            'camera': str(camera_file), 'effects': realism == 'camera'}]),
        *(vio_nodes(config) if nav != 'gps' else []),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('track', default_value='a2rl', description='config/track_<nama>.yaml'),
        DeclareLaunchArgument('nav', default_value='gps', description=' | '.join(NAV_MODES)),
        DeclareLaunchArgument('camera', default_value='normal', description=' | '.join(CAMERAS)),
        DeclareLaunchArgument('realism', default_value='none', description=' | '.join(REALISM)),
        DeclareLaunchArgument('headless', default_value='false', description='true = tanpa jendela Gazebo'),
        OpaqueFunction(function=setup),
    ])
