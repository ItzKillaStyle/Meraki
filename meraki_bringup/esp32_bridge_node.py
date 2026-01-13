import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import requests
import threading


class ESP32BridgeNode(Node):
    def __init__(self):
        super().__init__('esp32_bridge_node')

        # Parámetros configurables desde launch
        self.declare_parameter('esp32_url', 'http://172.20.10.7/cmd_vel')
        self.declare_parameter('send_rate', 20.0)   # Hz
        self.declare_parameter('enable_bridge', True)

        self.esp32_url = self.get_parameter('esp32_url').get_parameter_value().string_value
        self.send_rate = self.get_parameter('send_rate').get_parameter_value().double_value
        self.enabled = self.get_parameter('enable_bridge').get_parameter_value().bool_value

        # Último cmd_vel recibido
        self.last_cmd = Twist()
        self.lock = threading.Lock()

        # Suscripción a /cmd_vel
        self.sub_cmd = self.create_subscription(
            Twist,
            '/cmd_vel',
            self.cmd_callback,
            10
        )

        # Timer para enviar periódicamente a la ESP32
        period = 1.0 / max(self.send_rate, 1.0)
        self.timer = self.create_timer(period, self.timer_callback)

        self.get_logger().info(
            f'ESP32BridgeNode iniciado. URL={self.esp32_url}, rate={self.send_rate} Hz, enabled={self.enabled}'
        )

    def cmd_callback(self, msg: Twist):
        # Guardamos el último comando de forma thread-safe
        with self.lock:
            self.last_cmd = msg

    def timer_callback(self):
        if not self.enabled:
            return

        with self.lock:
            v = float(self.last_cmd.linear.x)
            w = float(self.last_cmd.angular.z)

        payload = {
            'v': v,
            'w': w
        }

        # Enviar en un thread separado para no bloquear el executor
        threading.Thread(target=self._send_post, args=(payload,), daemon=True).start()

    def _send_post(self, payload):
        try:
            # timeout pequeño para no colgar ROS si la ESP32 muere
            resp = requests.post(self.esp32_url, json=payload, timeout=0.05)
            if resp.status_code != 200:
                self.get_logger().warn(f'ESP32 respondió con código {resp.status_code}')
        except requests.exceptions.RequestException as e:
            self.get_logger().debug(f'Error enviando a ESP32: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = ESP32BridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
