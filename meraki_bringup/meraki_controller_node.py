import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3, Twist
import math


class MerakiControllerNode(Node):
    """
    Controlador simple para un robot diferencial de 2 llantas.

    Suscribe:
      - /meraki/perception/fusion (Vector3: x=offset_ref, y=factor_vel, z=confianza)

    Publica:
      - /cmd_vel (Twist: linear.x, angular.z)
    """

    def __init__(self):
        super().__init__('meraki_controller_node')

        # Parámetros
        self.declare_parameter('v_max', 0.30)         # m/s
        self.declare_parameter('w_max', 1.2)         # rad/s
        self.declare_parameter('k_offset', 0.5)      # ganancia sobre offset
        self.declare_parameter('conf_min', 0.3)      # confianza mínima

        self.v_max = self.get_parameter('v_max').value
        self.w_max = self.get_parameter('w_max').value
        self.k_offset = self.get_parameter('k_offset').value
        self.conf_min = self.get_parameter('conf_min').value

        # Suscriptor a la fusión
        self.sub_fusion = self.create_subscription(
            Vector3,
            '/meraki/perception/fusion',
            self.fusion_callback,
            10
        )

        # Publicador de /cmd_vel
        self.pub_cmd = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        # Último comando (por si quieres debug)
        self.last_cmd = Twist()

        self.get_logger().info('MerakiControllerNode iniciado.')

    def fusion_callback(self, msg: Vector3):
        offset_ref = float(msg.x)    # -1.5 .. 1.5
        factor_vel = float(msg.y)    # 0 .. 1
        confianza = float(msg.z)     # 0 .. 1

        cmd = Twist()

        # Si la confianza es muy baja, mejor nos detenemos
        if confianza < self.conf_min:
            cmd.linear.x = 0.0
            cmd.angular.z = 0.0
            self.pub_cmd.publish(cmd)
            self.last_cmd = cmd
            return

        # Velocidad lineal: escalada por factor_vel y confianza
        v = self.v_max * factor_vel * confianza

        # Control angular proporcional al offset
        # offset_ref > 0 => queremos ir hacia la izquierda => omega positiva
        w = self.k_offset * offset_ref

        # Saturación
        if w > self.w_max:
            w = self.w_max
        elif w < -self.w_max:
            w = -self.w_max

        cmd.linear.x = float(v)
        cmd.angular.z = float(w)

        self.pub_cmd.publish(cmd)
        self.last_cmd = cmd

        self.get_logger().debug(
            f"[CTRL] off={offset_ref:.3f} vel_fac={factor_vel:.2f} "
            f"conf={confianza:.2f} -> v={v:.2f} m/s, w={w:.2f} rad/s"
        )


def main(args=None):
    rclpy.init(args=args)
    node = MerakiControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
