#/usr/bin/env sh

# Ensure conda libs take precedence over system libs
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

ROS_ENV_FILE="scripts/personal_ros_env.sh"

if [ -f "$ROS_ENV_FILE" ]; then
    echo "$ROS_ENV_FILE already exists. Sourcing it..."
    . "$ROS_ENV_FILE"
else
    if ["$ROS_DISTRO" = "jazzy"]; then
        export ROS_DOMAIN_ID=3 # 3 For Lab Robot
        export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
        export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    elif ["$ROS_DISTRO" = "humble"]; then
        export ROS_DOMAIN_ID=3 # For Lab Robot
        export ROS_LOCALHOST_ONLY=0
        export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    fi
fi

ros2 daemon stop
ros2 daemon start
