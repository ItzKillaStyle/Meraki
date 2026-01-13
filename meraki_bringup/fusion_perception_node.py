import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3


class FusionPerceptionNode(Node):
    """
    Nodo de fusión de percepción Meraki.

    Suscribe:
      - /meraki/perception/lane      (Vector3: x=offset_norm, y=angulo, z=calidad)
      - /meraki/perception/obstacles (Vector3: x=dist_min,    y=ang_min, z=riesgo)

    Publica:
      - /meraki/perception/fusion    (Vector3: x=offset_ref, y=factor_vel, z=confianza)
    """

    def __init__(self):
        super().__init__('meraki_fusion_perception_node')

        # ==========================
        # Suscripciones
        # ==========================
        self.sub_lane = self.create_subscription(
            Vector3,
            '/meraki/perception/lane',
            self.lane_callback,
            10
        )

        self.sub_obs = self.create_subscription(
            Vector3,
            '/meraki/perception/obstacles',
            self.obs_callback,
            10
        )

        # ==========================
        # Publicador
        # ==========================
        self.pub_fusion = self.create_publisher(
            Vector3,
            '/meraki/perception/fusion',
            10
        )

        # ==========================
        # Estado interno
        # ==========================
        self.lane_offset = 0.0    # normalizado [-1.5, 1.5]
        self.lane_angle = 0.0     # rad
        self.lane_quality = 0.0   # [0, 1]

        self.obs_dist_min = 999.0  # m
        self.obs_angle = 0.0       # rad
        self.obs_risk = 0.0        # [0, 1]

        # ==========================
        # Parámetros de fusión
        # ==========================
        self.declare_parameter('k_avoid', 0.5)      # cuánto empujamos lateralmente según riesgo y ángulo
        self.declare_parameter('k_vel_obs', 1.0)    # cuánto reduce la velocidad el riesgo del LiDAR
        self.declare_parameter('k_vel_lane', 0.5)   # cuánto reduce la velocidad la mala calidad del carril
        self.declare_parameter('lane_quality_min', 0.2)

        self.k_avoid = self.get_parameter('k_avoid').value
        self.k_vel_obs = self.get_parameter('k_vel_obs').value
        self.k_vel_lane = self.get_parameter('k_vel_lane').value
        self.lane_quality_min = self.get_parameter('lane_quality_min').value

        # Timer para publicar fusión a 20 Hz
        self.timer = self.create_timer(0.05, self.publish_fusion)

        self.get_logger().info('FusionPercepcionNode iniciado.')

    # ==========================
    # Callbacks
    # ==========================
    def lane_callback(self, msg: Vector3):
        self.lane_offset = float(msg.x)
        self.lane_angle = float(msg.y)
        self.lane_quality = float(msg.z)

    def obs_callback(self, msg: Vector3):
        self.obs_dist_min = float(msg.x)
        self.obs_angle = float(msg.y)
        self.obs_risk = float(msg.z)

    # ==========================
    # Publicación de fusión
    # ==========================
    def publish_fusion(self):
        # 1) Offset de referencia basado en carril
        offset_ref = self.lane_offset

        # Si la calidad del carril es muy baja, dejamos el offset en 0
        if self.lane_quality < self.lane_quality_min:
            offset_ref = 0.0

        # 2) Ajuste lateral por obstáculo (evasión dentro del carril)
        # Convención asumida:
        #   - obs_angle > 0 => obstáculo a la izquierda
        #   - obs_angle < 0 => obstáculo a la derecha
        # Queremos empujar el offset en dirección opuesta al obstáculo.
        avoid_term = 0.0

        if self.obs_risk > 0.0:
            if self.obs_angle > 0.0:
                # obstáculo a la IZQUIERDA -> muévete a la DERECHA (offset negativo)
                avoid_term = -self.k_avoid * self.obs_risk
            elif self.obs_angle < 0.0:
                # obstáculo a la DERECHA -> muévete a la IZQUIERDA (offset positivo)
                avoid_term = self.k_avoid * self.obs_risk

        offset_ref += avoid_term

        # Saturar offset de seguridad
        if offset_ref > 1.5:
            offset_ref = 1.5
        elif offset_ref < -1.5:
            offset_ref = -1.5

        # 3) Factor de velocidad
        #   - baja por obstáculos cerca (obs_risk)
        #   - baja si la calidad de carril es mala
        vel_from_obs = 1.0 - self.k_vel_obs * self.obs_risk
        vel_from_lane = 1.0 - self.k_vel_lane * (1.0 - self.lane_quality)

        factor_vel = min(vel_from_obs, vel_from_lane)
        factor_vel = max(0.0, min(1.0, factor_vel))

        # 4) Confianza global
        #   - alta si el carril es bueno y el riesgo de obstáculo es bajo
        confianza = self.lane_quality * (1.0 - 0.5 * self.obs_risk)
        confianza = max(0.0, min(1.0, confianza))

        # 5) Publicar
        msg_out = Vector3()
        msg_out.x = float(offset_ref)
        msg_out.y = float(factor_vel)
        msg_out.z = float(confianza)

        self.pub_fusion.publish(msg_out)

        self.get_logger().debug(
            f"[FUSION] lane_off={self.lane_offset:.3f} "
            f"lane_q={self.lane_quality:.2f} | "
            f"obs_risk={self.obs_risk:.2f} ang={self.obs_angle:.2f} rad | "
            f"offset_ref={offset_ref:.3f} vel={factor_vel:.2f} conf={confianza:.2f}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = FusionPerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
