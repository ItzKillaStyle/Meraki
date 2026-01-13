# ==========================================================
# MÓDULO DE PROCESAMIENTO DE LÍNEAS (COLOR + CANNY + HISTOGRAMA)
# Versión ajustada para ROS2 (más robusta, menos falsos positivos)
# ==========================================================
import cv2
import numpy as np

# Parámetros globales ajustables
HOUGH_THRESHOLD = 100
HOUGH_MIN_LINE_LENGTH = 50
HOUGH_MAX_LINE_GAP = 20
PENDIENTE_MIN_ABS = 0.4
LONGITUD_MAX = 400


# ==========================================================
# DETECCIÓN DE LÍNEAS POR COLOR Y BORDES (SIN DEBUG)
# ==========================================================
def detectar_lineas_color_y_bordes(frame, zona):
    """
    Detecta líneas combinando color (HSV) y bordes Canny.
    Retorna:
      - resultados: lista de (x1, y1, x2, y2, pendiente, longitud)
      - combined_edges: imagen fusionada (solo si quieres debug luego)
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # --- Máscaras por color ---
    if zona == "Centro":  # Amarillo
        lower = np.array([18, 80, 80])
        upper = np.array([35, 255, 255])
    else:  # Blanco
        lower = np.array([0, 0, 200])
        upper = np.array([180, 55, 255])

    mask_color = cv2.inRange(hsv, lower, upper)

    # --- Bordes Canny ---
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gris, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 150)

    # --- Fusión ponderada ---
    combined_edges = cv2.addWeighted(edges, 0.5, mask_color, 0.8, 0)

    # --- Hough ---
    lineas = cv2.HoughLinesP(
        combined_edges, 1, np.pi / 180, 60,
        minLineLength=30, maxLineGap=50
    )

    resultados = []
    if lineas is not None:
        for l in lineas:
            x1, y1, x2, y2 = l[0]
            if x2 == x1:
                continue
            pendiente = (y2 - y1) / (x2 - x1)
            if abs(pendiente) < 0.4:
                continue
            longitud = np.hypot(x2 - x1, y2 - y1)
            resultados.append((x1, y1, x2, y2, pendiente, longitud))

    resultados.sort(key=lambda x: x[5], reverse=True)
    return resultados, combined_edges


# ==========================================================
# ANÁLISIS DE LÍNEAS (SIN DEBUG)
# ==========================================================
def detectar_y_analizar_lineas(frame):
    """
    Procesa izquierda, centro y derecha, selecciona SOLO UNA línea por zona.
    Devuelve:
      - resultado: frame con las líneas dibujadas
      - analisis: dict por zona con:
          pendiente_prom, longitud_prom, intermitencia, x_base
    """
    frame = cv2.resize(frame, (960, 540))
    h, w = frame.shape[:2]

    # ROI trapezoidal general
    trapezoide = np.zeros((h, w), dtype=np.uint8)
    roi_vertices = np.array([[
        (0, h),
        (w, h),
        (w // 2 + 405, int(h * 0.3)),
        (w // 2 - 405, int(h * 0.3))
    ]], dtype=np.int32)
    cv2.fillPoly(trapezoide, roi_vertices, 255)

    # Centro
    centro_vertices = np.array([
        (int(w * 0.45), int(h * 0.35)),
        (int(w * 0.55), int(h * 0.35)),
        (int(w * 0.9),  h),
        (int(w * 0.1),  h)
    ], dtype=np.int32)
    mask_centro = np.zeros_like(trapezoide)
    cv2.fillPoly(mask_centro, [centro_vertices], 255)
    mask_centro = cv2.bitwise_and(mask_centro, trapezoide)

    resto = cv2.subtract(trapezoide, mask_centro)
    mask_izq = resto.copy()
    mask_izq[:, int(w / 2):] = 0
    mask_der = resto.copy()
    mask_der[:, :int(w / 2)] = 0

    zonas = {
        "Izquierda": mask_izq,
        "Centro": mask_centro,
        "Derecha": mask_der
    }

    colores_lineas = {
        "Izquierda": (255, 0, 0),
        "Centro": (0, 0, 255),
        "Derecha": (0, 255, 0)
    }

    resultado = frame.copy()
    analisis = {}

    margen_centro = w * 0.10   # 10% del ancho
    margen_borde  = w * 0.05   # evita pegarse al borde

    for nombre, mask in zonas.items():
        lineas_globales, _ = detectar_lineas_color_y_bordes(frame, nombre)

        # Filtrar por máscara y propiedades geométricas básicas
        lineas_filtradas = []
        for (x1, y1, x2, y2, m, L) in lineas_globales:
            # signo de pendiente según zona (imagen: origen arriba izq, y hacia abajo)
            if nombre == "Izquierda" and m >= 0:
                continue
            if nombre == "Derecha" and m <= 0:
                continue

            xm = int((x1 + x2) / 2)
            ym = int((y1 + y2) / 2)
            if not (0 <= xm < w and 0 <= ym < h):
                continue
            if mask[ym, xm] == 0:
                continue

            lineas_filtradas.append((x1, y1, x2, y2, m, L))

        pendiente_prom = 0.0
        long_prom = 0.0
        intermitencia = len(lineas_filtradas)
        x_base = None

        if lineas_filtradas:
            # Elegir la línea más larga dentro de la zona
            x1, y1, x2, y2, m, L = max(lineas_filtradas, key=lambda x: x[5])

            if x2 != x1:
                m_ext = (y2 - y1) / (x2 - x1)
                b_ext = y1 - m_ext * x1

                y_bottom = h - 1
                y_top = int(h * 0.3)

                x_bottom = int((y_bottom - b_ext) / m_ext)
                x_top = int((y_top - b_ext) / m_ext)

                # Clampear a la imagen
                x_bottom = max(0, min(w - 1, x_bottom))
                x_top = max(0, min(w - 1, x_top))

                # Filtro: la línea debe tocar cerca de la base
                if y_bottom < h * 0.8:
                    x_bottom = None

                # Filtro: posición esperada por zona
                if x_bottom is not None:
                    es_valida = True
                    if nombre == "Izquierda":
                        if not (margen_borde < x_bottom < w/2 - margen_centro):
                            es_valida = False
                    elif nombre == "Centro":
                        if not (w/2 - margen_centro < x_bottom < w/2 + margen_centro):
                            es_valida = False
                    elif nombre == "Derecha":
                        if not (w/2 + margen_centro < x_bottom < w - margen_borde):
                            es_valida = False

                    if es_valida:
                        L_ext = float(np.hypot(x_top - x_bottom, y_top - y_bottom))

                        cv2.line(resultado,
                                 (x_bottom, y_bottom),
                                 (x_top, y_top),
                                 colores_lineas[nombre], 3)

                        pendiente_prom = float(m_ext)
                        long_prom = L_ext
                        x_base = float(x_bottom)

        if x_base is None:
            x_base = float(w / 2.0)

        analisis[nombre] = {
            "pendiente_prom": round(pendiente_prom, 3),
            "longitud_prom": round(long_prom, 2),
            "intermitencia": intermitencia,
            "x_base": x_base
        }

    return resultado, analisis


