import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2


class CameraNode(Node):
    def __init__(self):
        super().__init__('meraki_camera_node')

        self.bridge = CvBridge()

        # Parámetros
        self.declare_parameter('source_type', 'camera')   # 'camera' o 'video'
        self.declare_parameter('device_index', 0)         # índice de /dev/videoX
        self.declare_parameter('video_path', '')          # ruta al .mp4, .avi, etc.
        self.declare_parameter('fps', 20.0)               # frecuencia de publicación deseada

        self.source_type = self.get_parameter('source_type').get_parameter_value().string_value
        self.device_index = self.get_parameter('device_index').get_parameter_value().integer_value
        self.video_path = self.get_parameter('video_path').get_parameter_value().string_value
        self.fps = self.get_parameter('fps').get_parameter_value().double_value

        # Elegir fuente
        if self.source_type == 'video':
            self.get_logger().info(f'Usando VIDEO como fuente: {self.video_path}')
            self.cap = cv2.VideoCapture(self.video_path)
        else:
            self.get_logger().info(f'Usando CÁMARA /dev/video{self.device_index}')
            self.cap = cv2.VideoCapture(self.device_index)

        if not self.cap.isOpened():
            self.get_logger().error('No se pudo abrir la fuente de video.')
            raise RuntimeError('No se pudo abrir la fuente de video.')

        # Publisher
        self.pub = self.create_publisher(Image, '/meraki/camera/image_raw', 10)

        # Timer según FPS deseado
        period = 1.0 / max(self.fps, 1.0)
        self.timer = self.create_timer(period, self.timer_callback)

    def timer_callback(self):
        ret, frame = self.cap.read()

        if not ret:
            # Si es video, intentamos reiniciar para que se repita en loop
            if self.source_type == 'video':
                self.get_logger().info('Fin de video, reiniciando...')
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
                if not ret:
                    self.get_logger().error('No se pudo leer frame del video tras reiniciar.')
                    return
            else:
                self.get_logger().warn('No se pudo leer frame de la cámara.')
                return

        # Convertir a mensaje ROS
        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_link'

        self.pub.publish(msg)

    def destroy_node(self):
        if hasattr(self, 'cap') and self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
