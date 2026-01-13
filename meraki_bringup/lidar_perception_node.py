import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Vector3
import math
import numpy as np


class MerakiLidarPerceptionNode(Node):
    def __init__(self):
        super().__init__('meraki_lidar_perception')

        # ==============================
        # Parámetros configurables
        # ==============================
        # Sector frontal para cálculo de riesgo (ej: ±20°)
        self.declare_parameter('frontal_angle_deg', 20.0)
        # Distancia a partir de la cual consideramos riesgo = 0
        self.declare_parameter('dist_safe', 0.1)    # m
        # Distancia a partir de la cual riesgo = 1 (muy cerca)
        self.declare_parameter('dist_crit', 0.3)    # m
        # Filtro exponencial para suavizar riesgo (0=no filtra, 1=solo nuevo)
        self.declare_parameter('alpha_risk', 0.4)

        self.frontal_angle_deg = (
            self.get_parameter('frontal_angle_deg').get_parameter_value().double_value
        )
        self.dist_safe = (
            self.get_parameter('dist_safe').get_parameter_value().double_value
        )
        self.dist_crit = (
            self.get_parameter('dist_crit').get_parameter_value().double_value
        )
        self.alpha_risk = (
            self.get_parameter('alpha_risk').get_parameter_value().double_value
        )

        # Estado filtrado de riesgo
        self.riesgo_filtrado = 0.0

        # ==============================
        # Suscripciones / publicaciones
        # ==============================
        self.subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            20
        )

        self.pub_obs = self.create_publisher(
            Vector3,
            '/meraki/perception/obstacles',
            10
        )

        self.get_logger().info(
            f"Nodo de percepción LiDAR iniciado "
            f"(frontal ±{self.frontal_angle_deg}°, dist_safe={self.dist_safe} m, "
            f"dist_crit={self.dist_crit} m)"
        )

    # ==========================================================
    # Callback de LiDAR
    # ==========================================================
    def scan_callback(self, msg: LaserScan):
        ranges = np.array(msg.ranges, dtype=np.float32)

        # Reemplazar 'inf' por un valor alto controlado
        ranges[np.isinf(ranges)] = msg.range_max

        # --------------------------------------------------
        # 1) Obstáculo más cercano (global: para info)
        # --------------------------------------------------
        dist_min_global = float(np.min(ranges))
        idx_min_global = int(np.argmin(ranges))
        angle_min_global = msg.angle_min + idx_min_global * msg.angle_increment

        # --------------------------------------------------
        # 2) Región frontal (–A° a +A°) para riesgo/ángulo evasivo
        # --------------------------------------------------
        ang_lim = math.radians(self.frontal_angle_deg)
        ang_min_front = -ang_lim
        ang_max_front = +ang_lim

        idx_a = int((ang_min_front - msg.angle_min) / msg.angle_increment)
        idx_b = int((ang_max_front - msg.angle_min) / msg.angle_increment)

        idx_a = max(0, idx_a)
        idx_b = min(len(ranges) - 1, idx_b)

        frontal = ranges[idx_a:idx_b + 1]

        if len(frontal) > 0:
            # Distancia mínima en el sector frontal
            dist_frontal = float(np.min(frontal))
            idx_min_front = int(np.argmin(frontal)) + idx_a
            angle_min_front = msg.angle_min + idx_min_front * msg.angle_increment
        else:
            dist_frontal = msg.range_max
            angle_min_front = 0.0

        # --------------------------------------------------
        # 3) Normalización de riesgo (0 = seguro, 1 = muy cerca)
        #    - dist >= dist_safe  -> riesgo = 0
        #    - dist <= dist_crit  -> riesgo = 1
        #    - lineal entre ambos
        # --------------------------------------------------
        if dist_frontal >= self.dist_safe:
            riesgo_raw = 0.0
        elif dist_frontal <= self.dist_crit:
            riesgo_raw = 1.0
        else:
            riesgo_raw = (self.dist_safe - dist_frontal) / (self.dist_safe - self.dist_crit)

        riesgo_raw = max(0.0, min(1.0, riesgo_raw))

        # Filtro exponencial para evitar saltos bruscos
        self.riesgo_filtrado = (
            self.alpha_risk * riesgo_raw +
            (1.0 - self.alpha_risk) * self.riesgo_filtrado
        )

        # --------------------------------------------------
        # 4) Publicar percepción compacta
        #     x = distancia mínima global
        #     y = ángulo del obstáculo MÁS CERCANO FRONTAL (rad)
        #     z = riesgo frontal filtrado [0, 1]
        # --------------------------------------------------
        msg_out = Vector3()
        msg_out.x = dist_min_global
        msg_out.y = angle_min_front
        msg_out.z = self.riesgo_filtrado

        self.pub_obs.publish(msg_out)

        # Debug opcional
        self.get_logger().debug(
            f"dist_global={dist_min_global:.2f} m | "
            f"dist_front={dist_frontal:.2f} m | "
            f"ang_front={math.degrees(angle_min_front):.1f}° | "
            f"riesgo_raw={riesgo_raw:.2f} | "
            f"riesgo_filt={self.riesgo_filtrado:.2f}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = MerakiLidarPerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
