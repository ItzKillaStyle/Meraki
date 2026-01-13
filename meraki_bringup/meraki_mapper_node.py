import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid, MapMetaData
from geometry_msgs.msg import Vector3
import numpy as np
import math


# ============================================================
# Función de INFLACIÓN de obstáculos (safety bubble)
# ============================================================
def inflar_obstaculos(grid, inflation_cells=4, core_value=100):
    """
    Crea una 'burbuja' alrededor de cada obstáculo:
      - 100  = obstáculo detectado
      - 80-90 = zona cercana al obstáculo (coste alto, mejor evitar)

    inflation_cells: radio en celdas alrededor de cada obstáculo.
    """
    h, w = grid.shape
    new_grid = grid.copy()

    for r in range(h):
        for c in range(w):
            if grid[r, c] == core_value:
                # Inflar alrededor del obstáculo
                for dr in range(-inflation_cells, inflation_cells + 1):
                    for dc in range(-inflation_cells, inflation_cells + 1):
                        rr = r + dr
                        cc = c + dc
                        if 0 <= rr < h and 0 <= cc < w:
                            dist = abs(dr) + abs(dc)
                            if dist == 0:
                                continue
                            # cuanto más lejos, menor coste pero aún "caro"
                            costo = max(60, core_value - dist * 5)
                            if new_grid[rr, cc] < costo:
                                new_grid[rr, cc] = costo

    return new_grid


class MerakiMapperNode(Node):
    def __init__(self):
        super().__init__("meraki_mapper")

        # ================================
        # Suscripciones
        # ================================
        # LiDAR (driver oficial RPLIDAR: /scan)
        self.sub_scan = self.create_subscription(
            LaserScan,
            "/scan",
            self.scan_callback,
            20
        )

        # Percepción de carril desde la cámara
        # Vector3: x = offset_norm, y = angulo (rad), z = calidad (0-1)
        self.sub_lane = self.create_subscription(
            Vector3,
            "/meraki/perception/lane",
            self.lane_callback,
            10
        )

        # ================================
        # Publicador del mapa local
        # ================================
        self.map_pub = self.create_publisher(
            OccupancyGrid,
            "/meraki/perception/map",
            10
        )

        self.declare_parameter('lane_angle_gain', 1.0)
        self.declare_parameter('lane_angle_bias_deg', 0.0)

        self.lane_angle_gain = (
            self.get_parameter('lane_angle_gain')
                .get_parameter_value().double_value
        )
        lane_angle_bias_deg = (
            self.get_parameter('lane_angle_bias_deg')
                .get_parameter_value().double_value
        )
        self.lane_angle_bias = math.radians(lane_angle_bias_deg)

        # ================================
        # Parámetros del mapa local
        # ================================
        self.width_m = 10.0       # metros (ancho total)
        self.height_m = 10.0      # metros (alto total)
        self.resolution = 0.10    # metros por celda (10 cm)

        self.width_cells = int(self.width_m / self.resolution)
        self.height_cells = int(self.height_m / self.resolution)

        # Mapa centrado en el robot (base_link en el centro del grid)
        self.origin_x = -self.width_m / 2.0   # posición x del (0,0) del mapa en base_link
        self.origin_y = -self.height_m / 2.0  # posición y del (0,0) del mapa en base_link

        # Mapa de ocupación base: 0 libre, 100 ocupado
        self.grid = np.zeros((self.height_cells, self.width_cells), dtype=np.int8)

        # ================================
        # Parámetros del corredor de carril
        # ================================
        self.lane_offset_norm = 0.0   # offset lateral normalizado de la cámara
        self.lane_angle = 0.0         # ángulo del carril (rad)
        self.lane_quality = 0.0       # calidad de la detección (0-1)

        self.lane_quality_min = 0.3   # por debajo de esto no dibujamos corredor
        self.lane_offset_gain_m = 1.0  # cuánto metro vale offset_norm=1
        self.lane_width_m = 1.0        # ancho del corredor drivable (ej. 1 m)
        self.lane_forward_m = 5.0      # hasta cuántos metros hacia adelante pintamos el corredor

        # Timer para publicar el mapa a 10 Hz
        self.timer = self.create_timer(0.1, self.publish_map)

        self.get_logger().info("MerakiMapper iniciado (LiDAR + corredor de carril).")

    # ============================================================
    # Callback del LiDAR
    # ============================================================
    def scan_callback(self, msg: LaserScan):
        # Limpiar el mapa (solo ocupación LiDAR, corredor se dibuja en publish_map)
        self.grid.fill(0)

        angle_min = msg.angle_min
        angle_inc = msg.angle_increment

        ranges = np.array(msg.ranges, dtype=np.float32)

        # Reemplazar inf con valor máximo
        ranges[np.isinf(ranges)] = msg.range_max

        for i, r in enumerate(ranges):
            if r < msg.range_min or r > msg.range_max:
                continue
            angle = angle_min + i * angle_inc

            # Corregir orientación del lidar (180 grados)
            angle_corr = angle + math.pi

            # Opcional: normalizar a [-pi, pi]
            if angle_corr > math.pi:
                angle_corr -= 2.0 * math.pi

            # Coordenadas en el frame del robot (base_link “real”)
            x = float(r * math.cos(angle_corr))
            y = float(r * math.sin(angle_corr))

            col, row = self.xy_to_cell(x, y)
            if self.is_inside_grid(row, col):
                # 100 = celda ocupada (obstáculo "duro")
                self.grid[row, col] = 100

    # ============================================================
    # Callback de la percepción de carril (cámara)
    # ============================================================
    def lane_callback(self, msg: Vector3):
        # Guardar valores actuales de la cámara
        self.lane_offset_norm = float(msg.x)
        self.lane_angle = float(msg.y)
        self.lane_quality = float(msg.z)

    # ============================================================
    # Publicar OccupancyGrid
    # ============================================================
    def publish_map(self):
        # 1) Inflar obstáculos para crear zona de seguridad
        grid_inflated = inflar_obstaculos(self.grid, inflation_cells=1, core_value=100)

        # 2) Copia sobre la que pintaremos el corredor
        grid_with_lane = grid_inflated.copy()

        # 3) Dibujar corredor drivable si la calidad es suficiente
        if self.lane_quality >= self.lane_quality_min:
            self.draw_lane_corridor(grid_with_lane)

        # 4) Construir mensaje OccupancyGrid
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"   # mapa local respecto al robot

        meta = MapMetaData()
        meta.resolution = self.resolution
        meta.width = self.width_cells
        meta.height = self.height_cells
        meta.origin.position.x = self.origin_x
        meta.origin.position.y = self.origin_y
        meta.origin.position.z = 0.0

        msg.info = meta
        msg.data = grid_with_lane.flatten().tolist()

        self.map_pub.publish(msg)

    # ============================================================
    # Dibujo del corredor drivable usando la cámara
    # ============================================================
    def draw_lane_corridor(self, grid):
        """
        Dibuja un "corredor drivable" en el OccupancyGrid,
        alineado con el carril detectado por la cámara.
        - grid: matriz de ocupación donde pintamos el carril
        """
        # Convertir offset normalizado a metros
        offset_m = self.lane_offset_norm * self.lane_offset_gain_m
        angle = self.lane_angle * self.lane_angle_gain + self.lane_angle_bias

        half_width = self.lane_width_m / 2.0

        # Recorremos desde x=0 hasta lane_forward_m hacia adelante
        x = 0.0
        dx = self.resolution  # paso de muestreo ~ una celda

        while x <= self.lane_forward_m:
            # Línea central del carril en coordenadas del robot
            y_center = offset_m + math.tan(angle) * x

            # Pintar un "corredor" alrededor de esa línea, de ancho lane_width_m
            y_min = y_center - half_width
            y_max = y_center + half_width

            # Para llenar el corredor, amostramos en Y también
            y = y_min
            dy = self.resolution
            while y <= y_max:
                col, row = self.xy_to_cell(x, y)
                if self.is_inside_grid(row, col):
                    # No sobreescribir obstáculos ni su zona inflada (>=80)
                    if grid[row, col] < 50:
                        # 30 = zona drivable (carril preferente)
                        grid[row, col] = 30
                y += dy

            x += dx

    # ============================================================
    # Utilidades para conversión XY <-> celda
    # ============================================================
    def xy_to_cell(self, x, y):
        """
        Convierte coordenadas (x, y) en base_link a índices de celda (col, row).
        """
        col = int((x - self.origin_x) / self.resolution)
        row = int((y - self.origin_y) / self.resolution)
        return col, row

    def is_inside_grid(self, row, col):
        return (0 <= row < self.height_cells) and (0 <= col < self.width_cells)


def main(args=None):
    rclpy.init(args=args)
    node = MerakiMapperNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

