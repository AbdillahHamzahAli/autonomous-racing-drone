<a id="readme-top"></a>

<!-- PROJECT SHIELDS -->
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![MIT License][license-shield]][license-url]



<!-- PROJECT LOGO -->
<br />
<div align="center">
  <a href="https://github.com/AbdillahHamzahAli/autonomous-racing-drone">
    <img src="images/logo.png" alt="Logo: a quadcopter flying through a purple gate" width="80" height="80">
  </a>

<h3 align="center">Autonomous Racing Drone</h3>

  <p align="center">
    A simulated racing drone that finds and flies through gates on its own, using one front camera.
    <br />
    <a href="#usage"><strong>Explore the docs »</strong></a>
    <br />
    <br />
    <a href="#about-the-project">View Demo</a>
    &middot;
    <a href="https://github.com/AbdillahHamzahAli/autonomous-racing-drone/issues/new?labels=bug&template=bug-report---.md">Report Bug</a>
    &middot;
    <a href="https://github.com/AbdillahHamzahAli/autonomous-racing-drone/issues/new?labels=enhancement&template=feature-request---.md">Request Feature</a>
  </p>
</div>



<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#how-it-works">How It Works</a></li>
        <li><a href="#results">Results</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li>
      <a href="#usage">Usage</a>
      <ul>
        <li><a href="#flying-without-gps">Flying Without GPS</a></li>
        <li><a href="#neural-controller">Neural Controller</a></li>
        <li><a href="#indoor-arena">Indoor Arena</a></li>
        <li><a href="#automated-trials">Automated Trials</a></li>
        <li><a href="#custom-tracks">Custom Tracks</a></li>
        <li><a href="#retraining-the-detector">Retraining the Detector</a></li>
        <li><a href="#project-structure">Project Structure</a></li>
        <li><a href="#technical-notes">Technical Notes</a></li>
      </ul>
    </li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>



<!-- ABOUT THE PROJECT -->
## About The Project

![Left: the drone racing through purple gates in an indoor hall, seen from behind. Right: its camera image with the detected gate corners][demo]

_One lap with the [neural controller](#neural-controller) at real speed: 6.9 s from the first gate to the last, up to 32 m/s. Left:
the recorded flight replayed with a camera behind the drone, and a map of the flown path. Right: the drone's own camera with
the gate corners found by GateNet._

With the default racer, the drone is **not told exactly where the gates are**. It knows the order of the gates, their
[rough positions](#indoor-arena), and how large the opening is (1.5 m). It takes off, finds the gates with its camera,
measures where they really are while flying, and plans a smooth path through each one.

The [neural controller](#neural-controller) in the video is faster and commands the motors directly. It does know the exact
position of every gate.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



### How It Works

![Data flow: Gazebo sends camera images to gate_detector, gate_mapper builds the gate map, racer sends setpoints to PX4, and PX4 drives the motors in Gazebo. With nav:=vio, OpenVINS estimates the drone pose from images and IMU and sends it to PX4. The referee scores the race from the true pose.][how-it-works]

_Editable source: [`images/how-it-works.excalidraw`](images/how-it-works.excalidraw), open it at [excalidraw.com](https://excalidraw.com)._

This is the default racer. The [neural controller](#neural-controller) works differently.

- **Gate order** comes from the hints. The camera measures the exact position of each gate.
- **Own position** comes from the PX4 estimator. By default it uses simulated GPS, IMU, magnetometer, and barometer.
  With `nav:=vio` it uses only the camera and the IMU, see [Flying Without GPS](#flying-without-gps).
- **The referee** uses the true position from Gazebo, which the flight system never sees.

### The Drone

![The racing drone from four angles][drone]

A 5-inch racing quadcopter built for this project. Its looks come from `sim/meshes/racing-fpv-drone.glb`. Its mass, motors,
PX4 settings, and the body size used by the referee come from the parts table in
`ws/src/drone_racing/drone_racing/drone.py`.

| | |
|---|---|
| Mass | 0.64 kg, including a 6S battery and a computer for the detector |
| Motor to motor | 220 mm diagonal, 5-inch propellers |
| Thrust-to-weight ratio | 8.5, from a bench test of a 2207 1950KV motor on 6S |
| Camera | 640 × 480 at 30 Hz, 120° fisheye lens, tilted up 25° |
| Camera with `camera:=wide` | 640 × 480 at about 80 Hz, 155° fisheye lens, tilted up 50°, for the neural controller |

The part masses and the propeller torque are estimates, not measurements of a real drone. The simulated camera sits 4 cm in
front of the lens of the 3D model, so that the propellers stay out of the image.

### Results

Races without GPS and with the [realistic camera](#realistic-camera) (`nav:=vio realism:=camera`, 29 December 2026):

| `speed` and `max_accel` | Races | Gates passed | Median time (s) | Median clearance | Smallest clearance |
|---|---|---|---|---|---|
| 8 and 8 | 2 | 22/22 | 25.2 | 0.41 m | 0.40 m |
| 11 and 11 | 3 | 33/33 | 20.6 | 0.36 m | 0.36 m |

The time runs from the first gate to the last. Clearance is the estimated gap between the propeller tips and the gate
frame at the tightest gate of a race.

The drone asks for extra acceleration to make up for air drag and for the damping in PX4 (see
[Technical Notes](#technical-notes)). Without this, measured with an earlier and lower air drag, the median clearance fell
from 0.42 m to 0.21 m at 11 m/s, and the drone went up to 0.47 m wide in the sharp turn before the last gate.

The [neural controller](#neural-controller) flies the same lap in 6.9 s and reaches 32 m/s, also with only a camera and the
IMU. It has an easier task than the racer in the table: it knows the exact position of every gate and uses a wider camera.

On 240 images of random gate layouts that were not used for training, the detector reaches a corner mAP50 of 0.977. With
the confidence limit used in flight it finds 575 of the 696 gates that have all four corners in view, with a median corner
error of 0.9 pixels.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



### Built With

* [![ROS 2][ROS2-shield]][ROS2-url]
* [![Gazebo][Gazebo-shield]][Gazebo-url]
* [![PX4][PX4-shield]][PX4-url]
* [![Ultralytics YOLO][YOLO-shield]][YOLO-url]
* [![PyTorch][PyTorch-shield]][PyTorch-url]
* [![OpenCV][OpenCV-shield]][OpenCV-url]
* [![Python][Python-shield]][Python-url]
* [![Docker][Docker-shield]][Docker-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- GETTING STARTED -->
## Getting Started

Everything runs inside one Docker container, so ROS 2, Gazebo, and PX4 do not need to be installed on your machine.

### Prerequisites

* Linux with an X11 or XWayland desktop
* An NVIDIA GPU with its driver (tested on an RTX 3050 Laptop, 4 GB)
* About 20 GB of free disk space for the image
* Docker with Compose, the NVIDIA Container Toolkit, and `xhost`. On Arch Linux:
  ```sh
  sudo pacman -S docker docker-compose nvidia-container-toolkit xorg-xhost
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl enable --now docker
  sudo systemctl restart docker
  ```

### Installation

1. Clone the repo
   ```sh
   git clone https://github.com/AbdillahHamzahAli/autonomous-racing-drone.git
   cd autonomous-racing-drone
   ```
2. Build the image. This compiles PX4 and only needs to be done once.
   ```sh
   ./dronectl rebuild
   ```
3. Build the ROS 2 workspace
   ```sh
   ./dronectl build
   ```
4. Check the installation
   ```sh
   ./dronectl test
   ```

The trained detector is included in `models/gate_pose.pt`, so no training is needed.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- USAGE EXAMPLES -->
## Usage

```sh
./dronectl sim      # terminal 1: Gazebo + PX4, wait for "Ready for takeoff"
./dronectl race     # terminal 2: start the race
./dronectl view     # optional: camera image with detections
```

The Gazebo window follows the drone from behind. The distance is set by `BACK` and `UP` in
`ws/src/drone_racing/drone_racing/chase_view.py`.

To race again, stop `sim` with Ctrl+C and start it again, so the drone returns to the start.

| `race` argument | Default | Meaning |
|---|---|---|
| `speed:=3.0` | `5.0` | cruise speed, m/s |
| `max_accel:=5.0` | `6.0` | acceleration limit of the path, m/s² |
| `laps:=2` | `1` | number of laps |
| `track:=<name>` | `a2rl` | a [custom track](#custom-tracks); pass the same value to `sim` |
| `vision:=false` | `true` | read gate positions from the track file, for debugging |
| `pilot:=<weights>` | none | fly with the [neural controller](#neural-controller); `speed`, `max_accel`, and `vision` then have no effect |
| `position:=camera` | `simulator` | only with `pilot`: find the position with the camera and the IMU; needs `camera:=wide` in `sim` |

Run `./dronectl help` for all commands. The command-line output is in Indonesian.

### Flying Without GPS

```sh
./dronectl sim nav:=vio     # terminal 1
./dronectl race             # terminal 2
```

| `nav` | PX4 position source |
|---|---|
| `gps` (default) | GPS, IMU, magnetometer, barometer |
| `vio` | camera and IMU, combined by [OpenVINS](https://github.com/rpng/open_vins) |
| `shadow` | same as `gps`, with OpenVINS running alongside so its drift can be measured |

The VIO position slowly drifts: its largest error was between 0.4 and 0.7 m in the races above. The drone still
passes the gates because it keeps measuring them, so the gate map drifts along with its own position.

If VIO stops during a race, the drone brakes and lands. Without any position source it still slides sideways, and in a
test it touched the ground at about 4.5 m/s.

### Realistic Camera

```sh
./dronectl sim nav:=vio realism:=camera
```

`realism:=camera` adds motion blur from rotation (5 ms exposure), sensor noise, and a 30 ms delay to every image. The
default, `realism:=none`, keeps the images clean. The fisheye lens is always on. Blur from forward motion and rolling
shutter are not simulated.

### Neural Controller

```sh
./dronectl sim camera:=wide realism:=camera                             # terminal 1
./dronectl race pilot:=models/pilot_fast.pt position:=camera            # terminal 2
./dronectl view                                                         # optional: camera image with the corners it finds
```

With the Gazebo window open, the race looks about half as fast as it is, because the wide camera is heavy to render. The
times below are simulation time.

A small neural network (three layers of 64 neurons) commands the four motors directly, 125 times per second, instead of
following a planned path. It follows the controller of [MonoRace](https://arxiv.org/abs/2601.15222). PX4 only does the
takeoff and the landing. After the last gate `models/pilot_slow.pt` takes over and slows the drone down, because PX4
cannot stop it from racing speed inside the hall.

With `position:=camera` the drone finds its own position with only the camera and the IMU, as in MonoRace:

1. `corner_finder.py` cuts out the part of the image where the nearest two gates should be. GateNet, a small U-Net, marks the
   pixels that belong to a gate frame. The corners are the points where the straight edges of that mask cross.
2. `estimator.py`, a Kalman filter, combines the corners with the IMU. Each image corrects the position at the moment it was
   taken, and the IMU data since then brings the result up to the present.

The camera is a second one (`camera_wide.yaml`): 155° × 116°, tilted up 50°, about 80 images per second. The drone knows
its start position and the exact position of every gate. PX4 still uses GPS, but only for the takeoff and the landing.

![The drone's camera image with gates 6 and 3 outlined in green and yellow][neural-view]

_`./dronectl view` during a race. Green marks the opening, yellow the outside of the frame. A corner without a mark was not
found. At most two gates are marked, because the drone reads only the nearest two._

Races with the [realistic camera](#realistic-camera) (30 December 2026):

| Races with `pilot_fast.pt` | Gates passed | First to last gate (s) | Top speed | Smallest clearance |
|---|---|---|---|---|
| 6 of one lap | 66/66 | 6.9 | 32 m/s | 0.31 m |
| 1 of two laps | 22/22 | 14.4 | 32 m/s | 0.32 m |
| 2 of one lap, images 45 ms late instead of 30 ms | 22/22 | 6.9 | 32 m/s | 0.31 m |

During three of these races the position was at most 0.13 m off. The simulation runs slower than real time with this camera,
at about 60% of normal speed, so the image processing has more time than it would have on a real drone.

With the default, `position:=simulator`, the network gets the true position, which tests the controller alone:

| Weights | Laps | Races | Gates passed | First to last gate (s) | Top speed | Smallest clearance |
|---|---|---|---|---|---|---|
| `pilot_fast.pt` | 1 | 4 | 44/44 | 6.9 | 32 m/s | 0.34 m |
| `pilot_fast.pt` | 2 | 1 | 22/22 | 14.3 | 32 m/s | 0.33 m |
| `pilot_slow.pt` | 1 | 1 | 11/11 | 16.4 | 13 m/s | 0.29 m |

The four races are nearly identical because the position has no noise, so they do not show how robust the controller is.
This was measured in the light simulation, with 1,024 races per row and drones that differ by up to 10%:

| Error given to `pilot_fast.pt` | Races finished |
|---|---|
| none | 100% |
| position off by 0.1 m on each axis (standard deviation) | 99% |
| position off by 0.2 m on each axis | 53% |
| position, speed, and attitude 8 ms late | 61% |
| position, speed, and attitude 16 ms late | 1% |

The simulated drone is also easier to fly fast than a real one: the propellers do not lose thrust at high speed, the battery
voltage does not drop, and the IMU does not saturate.

Training takes place in a light simulation of the same drone that runs thousands of races at once on the GPU
(`quad.py`). `scripts/compare_quad.py` compares it with Gazebo: after 0.5 s the positions differ by at most 0.044 m.

```sh
./dronectl pilot --name slow --speed 10 --opening 0.5 --spread 0.3 --iterations 1000    # about 10 minutes
./dronectl pilot --name fast --base runs/pilot/slow.pt --opening 0.45 --spread 0.2 --iterations 1500    # about 15 minutes
./dronectl pilot --name fast --test    # → runs/pilot/fast.pt
```

Do not train while a race is running: both need the GPU.

### Indoor Arena

The race takes place in an indoor hall made in Blender. The course has 11 purple gates, two of them double, and a split-S:
the drone flies through the upper opening of a double gate, dives while turning back, and returns through the lower
opening.

The nearest gate ahead is often not the next one here. So the drone is given hints: the order of the gates
and their positions rounded to 1 m, up to 0.9 m off. The camera measures the exact position of each gate during the flight.

With `vision:=false` the gate positions come from the track file instead of the camera. With `nav:=vio`, nothing then
corrects the drift of the position.

### Automated Trials

Fly one full race without a window and print the referee's result:

```sh
./dronectl trial speed:=4.0
./dronectl trial nav:=vio realism:=camera
TRIAL_TIMEOUT=150 ./dronectl trial laps:=3
scripts/batch.sh 5 nav:=vio speed:=8.0    # 5 races, one line each in runs/batch.tsv
```

To measure the position error, record a trial and compare it with the true position:

```sh
TRIAL_BAG=full ./dronectl trial nav:=shadow
./dronectl python3 /project/scripts/nav_error.py /project/runs/trial/bag    # drift of PX4 and VIO
./dronectl bash /project/scripts/replay_vio.sh /project/runs/trial/bag num_pts=350    # try VIO settings without flying
./dronectl python3 /project/scripts/ekf_sources.py    # sensors PX4 used in the last flight
```

### Custom Tracks

1. Make a Gazebo world with the gates in it and save it in `sim/worlds`. `arena.sdf` is an example.
2. Copy `ws/src/drone_racing/config/track_a2rl.yaml` to `track_<name>.yaml`. Set `world` to your file and list the gates
   in flying order. The positions must match the world, because the referee only reads this list.
3. Run `./dronectl build`, then pass `track:=<name>` to both `sim` and `race`.

For a split-S, list the lower gate directly after the upper one with the opposite `yaw`, and keep about 4 m free behind
them.

`hints: true` gives the drone the order of the gates and their rounded positions. Without it, the drone flies to the
nearest gate ahead on the first lap and repeats that order later, so the nearest gate ahead must always be the next one.

### Retraining the Detector

Retrain when the shape, color, or size of the gates changes. Labels are computed from the known gate positions, so
nothing is labeled by hand. Each world is the indoor hall with the purple gates, some of them stacked, at random places.

```sh
./dronectl dataset  # random worlds → data/gates_arena
./dronectl train --base gate_pose.pt --epochs 20    # → models/gate_pose.pt
```

`--base gate_pose.pt` continues from the current model. Without it, training starts from the general YOLO model and needs
more epochs. `--data` selects another dataset, and `--name` the folder in `runs/` for the training log.

GateNet learns from photos of the wide camera. `scripts/compare_vision.py` compares it with YOLO on 320 photos that were
not used for training. YOLO was trained on the same photos.

```sh
./dronectl dataset --camera camera_wide.yaml --output /project/data/gates_wide --train 2080 --val 320
./dronectl gatenet    # about 14 minutes → runs/gatenet/gatenet.pt, copy it to models/ to fly with it
./dronectl train --data /project/data/gates_wide/data.yaml --base gate_pose.pt --epochs 20 --name gate_pose_wide \
    --output gate_pose_wide.pt    # YOLO, only for the comparison
./dronectl /opt/yolo/bin/python /project/scripts/compare_vision.py
```

| | GateNet | YOLO |
|---|---|---|
| Corners of the opening found within 3 pixels | 1,446 of 2,105 | 1,324 of 2,105 |
| Outer corners found | 1,017 | not trained for these |
| Median error of the found corners | 0.55 pixels | 1.47 pixels |

YOLO finds more gates beyond 10 m. GateNet is given a position that is wrong by about 0.2 m per axis, as in flight; YOLO does
not need one.

### Project Structure

| Path | Contents |
|---|---|
| `dronectl` | launcher for every command |
| `docker/` | image and container environment |
| `ws/src/drone_racing/drone_racing/drone.py` | the drone's parts, motors, and PX4 tuning |
| `sim/meshes/` | 3D model of the drone |
| `ws/src/drone_racing` | ROS 2 nodes, configuration, launch files, tests |
| `scripts/` | automated trials, position error, and VIO replay |
| `training/train.py` | YOLO training |
| `training/train_pilot.py` | training of the neural controller |
| `models/gate_pose.pt` | trained detector |
| `training/train_gatenet.py` | training of GateNet |
| `models/gatenet.pt` | trained GateNet |
| `models/pilot_fast.pt`, `models/pilot_slow.pt` | trained neural controllers |

### Technical Notes

- All code uses ENU coordinates. PX4's NED frame only appears when messages are exchanged with PX4.
- `sim` writes the Gazebo model to `sim/models/racer5` from `drone.py` and `config/camera.yaml`. Edit those two files, not
  the model.
- The 3D model is a single mesh. `drone_mesh.py` cuts it into the body and four propellers so that the propellers can spin.
  The cut positions are measured for this file, so another 3D model needs its own values.
- OpenVINS officially supports ROS 2 only up to Humble. `docker/Dockerfile` patches it for Jazzy, and also makes it
  publish its position before the drone first moves, because PX4 needs a position to take off.
- OpenVINS treats the drone as standing still while the image barely moves (`zupt_max_disparity`) or while the IMU
  measures no motion (`zupt_chi2_multipler`). In a large hall a vertical takeoff moves the image very little, so the image
  limit is 0.05 pixels. At 0.5 the height was 3.4 m off within 4 s. Camera noise alone moves the image more than that, so
  the IMU check is what lets the drone take off with `realism:=camera`.
- A normal camera cannot see 90° from its axis, so for `camera:=wide` Gazebo renders the fisheye image itself.
- With the default camera, Gazebo renders a normal wide image. The `camera_sim` node bends it into the fisheye image and adds the camera effects.
- The air drag uses the values that the MonoRace paper measured on a real racing drone, 0.36 m/s² per m/s from the
  propellers plus a part from the body that grows with the square of the speed. PX4 does not know about it, and its
  velocity controller takes away 20% of every acceleration (`MPC_XY_VEL_D_ACC`). PX4 corrects both only after the drone has left its path, and the
  correction still pushes in the old direction after a sharp turn. So `racer.py` adds both to the acceleration it sends,
  using the values in `drone.py`.
- `docker/openvins-fisheye.patch` keeps OpenVINS alive when a tracked point leaves the fisheye image. Without it, OpenVINS
  crashed in 2 of 8 races at 11 m/s. Run `./dronectl rebuild` once if your image is older than this patch.
- PX4 reads `/model/<name>/odometry_with_covariance` from Gazebo as external vision. The referee's odometry plugin
  must not use that topic, or `nav:=vio` would fly on the true position. A test checks this.
- The split-S needs a faster descent and more tilt than PX4 allows by default, so `sim.launch.py` raises
  `MPC_Z_VEL_MAX_DN` and `MPC_TILTMAX_AIR` and turns off `MPC_ACC_DECOUPLE`. The drone does not fly upside down: PX4
  position control cannot tilt beyond 89°.
- While landing, PX4 writes its own setpoints to the topic that `racer.py` uses. The racer must stop sending once PX4 is in
  land mode, otherwise the motors follow both in turn and the drone hovers instead of landing.
- In direct motor control PX4 takes the square root of each command (`THR_MDL_FAC` is 1), so `neural_racer.py` sends the
  square of the wanted rotor speed.
- PX4 saves its parameters between sessions, so each `nav` mode in `sim.launch.py` sets every parameter it relies on.
- The PX4 version and the `px4_msgs` branch in `docker/Dockerfile` must match.
- The world is placed in Jakarta because magnetic declination there is close to zero. At PX4's default location
  (Zurich), the PX4 heading was 6° off from Gazebo.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- ROADMAP -->
## Roadmap

- [x] Offboard flight through known gates
- [x] Gate detection with YOLO-pose and an automatically labeled dataset
- [x] Camera-only racing over several laps
- [ ] Obstacles between gates, avoided with a depth camera (the path between gates is currently assumed to be clear)
- [x] Neural controller that commands the motors directly
- [x] Position from the gate corners and the IMU, corrected for the camera delay
- [ ] Takeoff and landing without GPS for the neural controller
- [ ] Flying fast with gate positions that are slightly wrong
- [x] Flight without GPS

See the [open issues](https://github.com/AbdillahHamzahAli/autonomous-racing-drone/issues) for proposed features and known issues.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- CONTRIBUTING -->
## Contributing

Contributions are **greatly appreciated**. If you have a suggestion, fork the repo and create a pull request, or open an
issue with the tag "enhancement".

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Run the tests (`./dronectl test`) and at least one race (`./dronectl trial`)
4. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
5. Push to the Branch (`git push origin feature/AmazingFeature`)
6. Open a Pull Request

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Top contributors:

<a href="https://github.com/AbdillahHamzahAli/autonomous-racing-drone/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=AbdillahHamzahAli/autonomous-racing-drone" alt="contrib.rocks image" />
</a>



<!-- LICENSE -->
## License

The code in this repository is distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.

Gate detection depends on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is licensed under
AGPL-3.0. Ultralytics applies the same license to models trained with it, which includes `models/gate_pose.pt`. Check
their terms before using this project in closed-source or commercial work.

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- CONTACT -->
## Contact

Hamzah Ali Abdillah - [@AbdillahHamzahAli](https://github.com/AbdillahHamzahAli)

Project Link: [https://github.com/AbdillahHamzahAli/autonomous-racing-drone](https://github.com/AbdillahHamzahAli/autonomous-racing-drone)

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

* [PX4-gazebo-models](https://github.com/PX4/PX4-gazebo-models), the source of the simulated sensor noise
* [Racing FPV Drone](https://mint.gg/free-3d-models/racing-fpv-drone) by Mint, the 3D model of the drone (CC0 1.0)
* [Skystars Koko 2207 test](https://www.firstquadcopter.com/reviews/skystars-koko-2207-1950kv-review/), the source of the
  motor thrust and speed
* [Micro XRCE-DDS Agent](https://github.com/eProsima/Micro-XRCE-DDS-Agent), the bridge between PX4 and ROS 2
* [MonoRace](https://arxiv.org/abs/2601.15222), the paper behind the neural controller and the measured air drag
* [Autonomous Drone Racing: A Survey](https://arxiv.org/abs/2301.01755)
* [Best-README-Template](https://github.com/othneildrew/Best-README-Template)

<p align="right">(<a href="#readme-top">back to top</a>)</p>



<!-- MARKDOWN LINKS & IMAGES -->
[contributors-shield]: https://img.shields.io/github/contributors/AbdillahHamzahAli/autonomous-racing-drone.svg?style=for-the-badge
[contributors-url]: https://github.com/AbdillahHamzahAli/autonomous-racing-drone/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/AbdillahHamzahAli/autonomous-racing-drone.svg?style=for-the-badge
[forks-url]: https://github.com/AbdillahHamzahAli/autonomous-racing-drone/network/members
[stars-shield]: https://img.shields.io/github/stars/AbdillahHamzahAli/autonomous-racing-drone.svg?style=for-the-badge
[stars-url]: https://github.com/AbdillahHamzahAli/autonomous-racing-drone/stargazers
[issues-shield]: https://img.shields.io/github/issues/AbdillahHamzahAli/autonomous-racing-drone.svg?style=for-the-badge
[issues-url]: https://github.com/AbdillahHamzahAli/autonomous-racing-drone/issues
[license-shield]: https://img.shields.io/github/license/AbdillahHamzahAli/autonomous-racing-drone.svg?style=for-the-badge
[license-url]: https://github.com/AbdillahHamzahAli/autonomous-racing-drone/blob/main/LICENSE
[demo]: images/demo.webp
[how-it-works]: images/how-it-works.png
[neural-view]: images/neural-view.webp
[drone]: images/drone.png
[ROS2-shield]: https://img.shields.io/badge/ROS_2_Jazzy-22314E?style=for-the-badge&logo=ros&logoColor=white
[ROS2-url]: https://docs.ros.org/en/jazzy/
[Gazebo-shield]: https://img.shields.io/badge/Gazebo_Harmonic-F58113?style=for-the-badge&logo=gazebo&logoColor=white
[Gazebo-url]: https://gazebosim.org/
[PX4-shield]: https://img.shields.io/badge/PX4_v1.18-0A1E3C?style=for-the-badge
[PX4-url]: https://px4.io/
[YOLO-shield]: https://img.shields.io/badge/YOLO26--pose-111F68?style=for-the-badge&logo=ultralytics&logoColor=white
[YOLO-url]: https://docs.ultralytics.com/
[PyTorch-shield]: https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white
[PyTorch-url]: https://pytorch.org/
[OpenCV-shield]: https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white
[OpenCV-url]: https://opencv.org/
[Python-shield]: https://img.shields.io/badge/Python_3.12-3776AB?style=for-the-badge&logo=python&logoColor=white
[Python-url]: https://www.python.org/
[Docker-shield]: https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white
[Docker-url]: https://www.docker.com/
