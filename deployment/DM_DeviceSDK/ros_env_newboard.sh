#!/bin/bash
source /opt/ros/humble/setup.bash || return 1
export ROS_DOMAIN_ID=23
export ROS_LOCALHOST_ONLY=1
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
