from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg_path = get_package_share_directory('meraki_bringup')

    # Ruta del URDF del robot diferencial (expansión del xacro)
    urdf_path = os.path.join(pkg_path, 'urdf', 'diff_drive_robot.urdf')

    # ==============================
    # 1) GAZEBO HARMONIC
    # ==============================
    gz_sim = ExecuteProcess(
        cmd=['gz', 'sim', '-r', 'empty.sdf'],
        output='screen'
    )

    # Spawnear el robot en el mundo "empty"
    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_meraki_bot',
        output='screen',
        arguments=[
            '-world', 'empty',
            '-file', urdf_path,
            '-name', 'meraki_bot',
            '-x', '0', '-y', '0', '-z', '0.2',
        ],
    )

    # Bridge /cmd_vel <-> /cmd_vel (ROS <-> Gazebo)
    cmd_vel_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='cmd_vel_bridge',
        output='screen',
        arguments=[
            '/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
        ],
    )

    # ==============================
    # 2) TF base_link (map fijo)
    # ==============================
    static_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='base_link_tf',
        arguments=['0', '0', '0', '0', '0', '0', 'map', 'base_link']
    )

    # ==============================
    # 3) CÁMARA (real o video)
    # ==============================
    camera_node = Node(
        package='meraki_bringup',
        executable='camera_node',
        name='meraki_camera_node',
        output='screen',
        parameters=[{
            'source_type': 'camera',   # o 'video' si usas archivo
            'device_index': 0,
            'fps': 20.0
        }]
    )

    # ==============================
    # 4) PERCEPCIÓN
    # ==============================
    line_perception_node = Node(
        package='meraki_bringup',
        executable='line_perception_node',
        name='meraki_line_perception_node',
        output='screen'
    )

    lidar_perception_node = Node(
        package='meraki_bringup',
        executable='lidar_perception_node',
        name='meraki_lidar_perception_node',
        output='screen'
    )

    mapper_node = Node(
        package='meraki_bringup',
        executable='meraki_mapper_node',
        name='meraki_mapper_node',
        output='screen',
        parameters=[{
            'lane_angle_gain': 1.0,
            'lane_angle_bias_deg': 0.0
        }]
    )

    fusion_node = Node(
        package='meraki_bringup',
        executable='fusion_perception_node',
        name='meraki_fusion_perception_node',
        output='screen',
        parameters=[{
            'k_avoid': 0.5,
            'k_vel_obs': 1.0,
            'k_vel_lane': 0.5,
            'lane_angle_gain': 1.0
        }]
    )

    # ==============================
    # 5) CONTROLADOR MERAKI
    #     (publica en /cmd_vel)
    # ==============================
    controller_node = Node(
        package='meraki_bringup',
        executable='meraki_controller_node',  # ajusta el nombre si es otro
        name='meraki_controller_node',
        output='screen'
        # No hace falta remap: tanto ROS como Gazebo usan /cmd_vel
    )

    esp32_bridge_node = Node(
        package='meraki_bringup',
        executable='esp32_bridge_node',
        name='meraki_esp32_bridge',
        output='screen',
        parameters=[{
            'esp32_url': 'http://172.20.10.8/cmd_vel',  # cambia IP/URL
            'send_rate': 20.0,
            'enable_bridge': True
        }]
    )

    return LaunchDescription([
        gz_sim,
        spawn_robot,
        cmd_vel_bridge,

        static_tf,
        camera_node,
        line_perception_node,
        lidar_perception_node,
        mapper_node,
        fusion_node,
        controller_node,
        esp32_bridge_node,
    ])

