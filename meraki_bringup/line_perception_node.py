import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import Vector3
from cv_bridge import CvBridge, CvBridgeError
import cv2
import math

from meraki_bringup.procesamiento_lineas import detectar_y_analizar_lineas

WINDOW_NAME = 'Meraki - Detección de líneas'


class LinePerceptionNode(Node):
    def __init__(self):
        super().__init__('meraki_line_perception_node')

        self.bridge = CvBridge()

        # Suscripción a la cámara
        self.subscription = self.create_subscription(
            Image,
            '/meraki/camera/image_raw',
            self.image_callback,
            10
        )


        # Publicador de percepción de carril
        self.lane_pub = self.create_publisher(
            Vector3,
            '/meraki/perception/lane',
            10
        )

        self.debug_img_pub = self.create_publisher(
            Image,
            '/meraki/camera/lanes_debug',
            10
        )

        # Parámetros de filtrado
        self.alpha = 0.7               # 0.0 = sin suavizado, 1.0 = muy lento (no lo uses)
        self.umbral_calidad = 0.3      # debajo de esto consideramos “línea no confiable”

        # Estados filtrados
        self.offset_filtrado = 0.0
        self.angulo_filtrado = 0.0
        self.calidad_filtrada = 0.0
        self.tiene_valor = False       # aún no hemos tenido una detección confiable

        # Debug visual
        self.mostrar_debug = True
        if self.mostrar_debug:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        self.get_logger().info('Nodo de percepción de líneas iniciado con suavizado y manejo de línea perdida.')

    # ------------------------------------------------------
    # Filtro exponencial simple
    # ------------------------------------------------------
    def _suavizar(self, previo, nuevo):
        return self.alpha * previo + (1.0 - self.alpha) * nuevo

    def image_callback(self, msg: Image):
        # 1) Convertir la imagen
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f'Error al convertir imagen: {e}')
            return

        # 2) Ejecutar procesamiento de líneas
        try:
            frame_resultado, analisis = detectar_y_analizar_lineas(frame)
        except Exception as e:
            self.get_logger().error(f'Error en detectar_y_analizar_lineas: {e}')
            return

        # Publicar imagen procesada (debug)
        try:
            msg_debug = self.bridge.cv2_to_imgmsg(frame_resultado, encoding='bgr8')
            self.debug_img_pub.publish(msg_debug)
        except Exception as e:
            self.get_logger().error(f'Error publicando imagen procesada: {e}')

        h, w = frame_resultado.shape[:2]

        datos_izq = analisis["Izquierda"]
        datos_cen = analisis["Centro"]
        datos_der = analisis["Derecha"]

        tiene_izq = datos_izq["intermitencia"] > 0
        tiene_cen = datos_cen["intermitencia"] > 0
        tiene_der = datos_der["intermitencia"] > 0

        # 3) Calcular offset y pendiente usando IZQ+DER si se puede
        if tiene_izq and tiene_der:
            x_base_izq = datos_izq["x_base"]
            x_base_der = datos_der["x_base"]

            x_centro_carril = 0.5 * (x_base_izq + x_base_der)
            offset_pix = x_centro_carril - (w / 2.0)
            offset_norm = offset_pix / (w / 2.0)

            m_izq = datos_izq["pendiente_prom"]
            m_der = datos_der["pendiente_prom"]
            m = 0.5 * (m_izq + m_der)

            zona_ref = "CentroGeom"
        else:
            # Fallback a zona con mejor intermitencia
            zona_ref = "Centro"
            if datos_cen["intermitencia"] == 0:
                if datos_izq["intermitencia"] > datos_der["intermitencia"]:
                    if datos_izq["intermitencia"] > 0:
                        zona_ref = "Izquierda"
                elif datos_der["intermitencia"] > 0:
                    zona_ref = "Derecha"

            datos = analisis[zona_ref]
            m = datos["pendiente_prom"]
            x_base = datos["x_base"]
            offset_pix = x_base - (w / 2.0)
            offset_norm = offset_pix / (w / 2.0)

        # limitar offset normalizado
        offset_norm = max(-1.5, min(1.5, offset_norm))
        angulo = math.atan(m)

        # 4) Calcular calidad basada en cuántas líneas vemos
        inter_total = (
            datos_izq["intermitencia"] +
            datos_cen["intermitencia"] +
            datos_der["intermitencia"]
        )
        N_ref = 15.0
        calidad_det = min(1.0, inter_total / N_ref)

        # bonus según combinación geométrica
        if tiene_izq and tiene_der:
            calidad = max(calidad_det, 0.8)
        elif tiene_cen and (tiene_izq or tiene_der):
            calidad = max(calidad_det * 0.9, 0.6)
        elif tiene_izq or tiene_cen or tiene_der:
            calidad = max(calidad_det * 0.7, 0.3)
        else:
            calidad = 0.0

        # 5) Manejo de calidad baja / filtro exponencial
        if calidad < self.umbral_calidad:
            self.get_logger().warn(
                f'Línea poco confiable (calidad={calidad:.2f}) zona_ref={zona_ref}. '
                f'Usando valores filtrados anteriores.'
            )

            if not self.tiene_valor:
                self.offset_filtrado = 0.0
                self.angulo_filtrado = 0.0
                self.calidad_filtrada = 0.0
            else:
                self.calidad_filtrada = self._suavizar(self.calidad_filtrada, 0.0)
        else:
            if not self.tiene_valor:
                self.offset_filtrado = offset_norm
                self.angulo_filtrado = angulo
                self.calidad_filtrada = calidad
                self.tiene_valor = True
            else:
                self.offset_filtrado = self._suavizar(self.offset_filtrado, offset_norm)
                self.angulo_filtrado = self._suavizar(self.angulo_filtrado, angulo)
                self.calidad_filtrada = self._suavizar(self.calidad_filtrada, calidad)

        # 6) Publicar Vector3 filtrado
        msg_lane = Vector3()
        msg_lane.x = float(self.offset_filtrado)
        msg_lane.y = float(self.angulo_filtrado)
        msg_lane.z = float(self.calidad_filtrada)
        self.lane_pub.publish(msg_lane)

        self.get_logger().debug(
            f"[LANE] zona_ref={zona_ref} | raw_offset={offset_norm:.3f} raw_ang={angulo:.3f} "
            f"raw_q={calidad:.2f} || flt_offset={self.offset_filtrado:.3f} "
            f"flt_ang={self.angulo_filtrado:.3f} flt_q={self.calidad_filtrada:.2f}"
        )

        # 7) Overlay debug en la imagen (opcional, como ya tenías)
        if self.mostrar_debug:
            ytxt = 20
            cv2.putText(frame_resultado, f"Zona ref: {zona_ref}",
                        (10, ytxt), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2)
            ytxt += 20
            cv2.putText(frame_resultado,
                        f"Offset flt: {self.offset_filtrado:.3f}",
                        (10, ytxt), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1)
            ytxt += 20
            cv2.putText(frame_resultado,
                        f"Ang flt: {self.angulo_filtrado:.3f} rad",
                        (10, ytxt), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1)
            ytxt += 20
            cv2.putText(frame_resultado,
                        f"Calidad flt: {self.calidad_filtrada:.2f}",
                        (10, ytxt), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0) if self.calidad_filtrada >= self.umbral_calidad else (0, 0, 255),
                        1)

            cv2.imshow(WINDOW_NAME, frame_resultado)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.get_logger().info('Tecla Q presionada, cerrando nodo.')
                rclpy.shutdown()

    def destroy_node(self):
        if self.mostrar_debug:
            cv2.destroyWindow(WINDOW_NAME)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = LinePerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()


