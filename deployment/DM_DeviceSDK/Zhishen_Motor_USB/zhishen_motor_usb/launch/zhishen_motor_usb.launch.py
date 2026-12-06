from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import ThisLaunchFileDir
from pathlib import Path


def generate_launch_description():
    cfg_path = Path(__file__).resolve().parent.parent / 'config' / 'zhishen_motor_usb.yaml'
    return LaunchDescription([
        Node(
            package='zhishen_motor_usb',
            executable='zhishen_motor_usb_node',
            name='zhishen_motor_usb_node',
            parameters=[str(cfg_path)],
            output='screen'
        )
    ])
