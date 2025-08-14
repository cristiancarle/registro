import cv2
import numpy as np
import tensorflow as tf
import json
import os
from datetime import datetime
import time

# --- Configuración ---
# Reemplaza 'coco.names' y 'ssd_mobilenet_v3_large_coco_2020_01_14.tflite'
# con los nombres de tus archivos si son diferentes.
# Estos archivos deben estar en la misma carpeta que el script.
# Puedes descargarlos del repositorio de TensorFlow Hub.
model_path = 'ssd_mobilenet_v3_large_coco_2020_01_14.tflite'
labels_path = 'coco.names'
history_file = 'conteo_historial.json'
confidence_threshold = 0.5  # Nivel de confianza para la detección

# --- Inicialización del modelo de IA ---
try:
    # Carga el modelo de TensorFlow Lite
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Carga las etiquetas (nombres de las clases)
    with open(labels_path, 'r') as f:
        labels = [line.strip() for line in f.readlines()]
    print("Modelo y etiquetas cargadas con éxito.")
except Exception as e:
    print(f"Error al cargar el modelo o las etiquetas: {e}")
    exit()

# --- Funciones de procesamiento de video ---

def load_history():
    """Carga el historial de conteo desde un archivo JSON."""
    if os.path.exists(history_file):
        with open(history_file, 'r') as f:
            return json.load(f)
    return []

def save_to_history(count):
    """Guarda el conteo actual en el archivo de historial."""
    history = load_history()
    history.append({
        'count': count,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    })
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=4)
    print(f"Conteo guardado: {count} personas.")

def process_frame(frame):
    """Procesa un fotograma para detectar personas."""
    height, width, _ = frame.shape
    
    # Preparar la imagen para el modelo
    input_shape = input_details[0]['shape']
    input_data = cv2.resize(frame, (input_shape[1], input_shape[2]))
    input_data = np.expand_dims(input_data, axis=0)
    input_data = (np.float32(input_data) - 127.5) / 127.5 # Normalizar la imagen

    # Realizar la inferencia
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    # Obtener los resultados
    boxes = interpreter.get_tensor(output_details[0]['index'])[0]
    classes = interpreter.get_tensor(output_details[1]['index'])[0]
    scores = interpreter.get_tensor(output_details[2]['index'])[0]

    person_count = 0
    
    # Recorrer las detecciones y dibujar los cuadros
    for i in range(len(scores)):
        if scores[i] > confidence_threshold and labels[int(classes[i])] == 'person':
            person_count += 1
            ymin, xmin, ymax, xmax = boxes[i]
            
            # Calcular las coordenadas reales
            start_point = (int(xmin * width), int(ymin * height))
            end_point = (int(xmax * width), int(ymax * height))
            
            # Dibujar el rectángulo
            cv2.rectangle(frame, start_point, end_point, (0, 255, 0), 2)
            
            # Poner la etiqueta
            label = f'Persona: {int(scores[i]*100)}%'
            cv2.putText(frame, label, (start_point[0], start_point[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return frame, person_count

# --- Bucle principal ---

# Iniciar la captura de video
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: No se pudo abrir la cámara.")
    exit()

print("Cámara iniciada. Presiona 'q' para salir.")

last_save_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Voltear el fotograma horizontalmente para una mejor visualización
    frame = cv2.flip(frame, 1)

    # Procesar el fotograma
    processed_frame, current_count = process_frame(frame)
    
    # Mostrar el conteo en la esquina superior izquierda
    cv2.putText(processed_frame, f'Personas: {current_count}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Guardar el conteo en el historial cada 5 segundos
    if time.time() - last_save_time > 5:
        save_to_history(current_count)
        last_save_time = time.time()
    
    # Mostrar el resultado
    cv2.imshow('Contador de Personas', processed_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Limpieza al salir ---
cap.release()
cv2.destroyAllWindows()
print("Aplicación finalizada.")