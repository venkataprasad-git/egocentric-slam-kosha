# OpenVINS (ROS1 noetic) — baseline multi-camera VIO used in the LaMAria paper.
FROM ros:noetic-ros-base
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    git python3-catkin-tools libeigen3-dev libboost-all-dev libceres-dev \
    ros-noetic-cv-bridge ros-noetic-image-transport ros-noetic-tf ros-noetic-rosbag \
    libopencv-dev python3-opencv && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /catkin_ws/src && cd /catkin_ws/src && \
    git clone https://github.com/rpng/open_vins.git && cd open_vins && git checkout v2.7
WORKDIR /catkin_ws
RUN . /opt/ros/noetic/setup.sh && catkin config --cmake-args -DCMAKE_BUILD_TYPE=Release -DENABLE_ROS=ON && \
    catkin build -j16 ov_msckf
