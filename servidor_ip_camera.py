import socket
import cv2
import json
import base64
from ultralytics import YOLO
import numpy as np
import threading
from datetime import datetime
import time
import urllib.parse

class IPCameraYOLOServer:
    """
    Servidor YOLO compatible con múltiples tipos de cámaras IP
    Soporta: RTSP, HTTP/MJPEG, ONVIF, etc.
    """
    
    def __init__(self, host='0.0.0.0', video_port=9999, alert_port=8888, 
                 camera_source=None, model_path='yolov8n.pt'):
        """
        Args:
            camera_source: URL de la cámara IP o índice de cámara
                Ejemplos:
                - RTSP: 'rtsp://usuario:password@192.168.1.100:554/stream'
                - HTTP MJPEG: 'http://192.168.1.100:8080/video'
                - Cámara USB: 0
        """
        self.host = host
        self.video_port = video_port
        self.alert_port = alert_port
        self.camera_source = camera_source or 0
        self.model = YOLO(model_path)
        
        self.video_socket = None
        self.alert_socket = None
        self.video_clients = []
        self.alert_clients = []
        
        self.prev_frame = None
        self.motion_detected = False
        self.last_alert_time = 0
        self.alert_cooldown = 5
        self.running = True
        
        self.clients_lock = threading.Lock()
        
        # Estadísticas de conexión
        self.connection_attempts = 0
        self.last_frame_time = None
        self.fps_counter = 0
        self.fps = 0
        
    def get_camera_stream(self):
        """
        Conecta a la cámara IP con reintentos automáticos
        """
        print(f"📹 Conectando a cámara: {self.camera_source}")
        
        # Configurar opciones de OpenCV para streaming
        cap = cv2.VideoCapture(self.camera_source)
        
        # Configuraciones para mejor streaming
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reducir buffer para menor latencia
        
        # Para cámaras RTSP/IP
        if isinstance(self.camera_source, str):
            if 'rtsp' in self.camera_source.lower():
                # Configuraciones específicas para RTSP
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'H264'))
                print("Modo RTSP configurado")
            elif 'http' in self.camera_source.lower():
                print("Modo HTTP/MJPEG configurado")
        
        # Verificar conexión
        if not cap.isOpened():
            print("Error: No se pudo conectar a la cámara")
            return None
        
        # Obtener información de la cámara
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        print(f"Cámara conectada: {width}x{height} @ {fps}fps")
        
        return cap
    
    def detect_motion(self, frame):
        """Detecta movimiento entre frames"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        if self.prev_frame is None:
            self.prev_frame = gray
            return [], 0
        
        frame_delta = cv2.absdiff(self.prev_frame, gray)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        motion_areas = []
        for contour in contours:
            if cv2.contourArea(contour) < 500:
                continue
            (x, y, w, h) = cv2.boundingRect(contour)
            motion_areas.append((x, y, w, h))
        
        self.prev_frame = gray
        return motion_areas, len(motion_areas)
    
    def send_alert(self, motion_count, detections):
        """Envía alerta JSON a clientes Flutter"""
        current_time = time.time()
        
        if current_time - self.last_alert_time < self.alert_cooldown:
            return
        
        self.last_alert_time = current_time
        
        alert_data = {
            'type': 'motion_alert',
            'timestamp': datetime.now().isoformat(),
            'motion_areas': motion_count,
            'objects_detected': len(detections),
            'detected_objects': [det['class'] for det in detections],
            'camera_source': str(self.camera_source),
            'message': f'Movimiento detectado! {motion_count} áreas'
        }
        
        alert_json = json.dumps(alert_data) + '\n'
        
        with self.clients_lock:
            disconnected = []
            for client in self.alert_clients:
                try:
                    client.sendall(alert_json.encode('utf-8'))
                    print(f"Alerta enviada")
                except:
                    disconnected.append(client)
            
            for client in disconnected:
                self.alert_clients.remove(client)
    
    def handle_alert_client(self, client_socket, addr):
        """Maneja cliente de alertas"""
        print(f"📱 Cliente alertas: {addr}")
        
        with self.clients_lock:
            self.alert_clients.append(client_socket)
        
        try:
            welcome = {
                'type': 'connection',
                'message': 'Conectado al servidor de alertas',
                'camera_source': str(self.camera_source),
                'timestamp': datetime.now().isoformat()
            }
            client_socket.sendall((json.dumps(welcome) + '\n').encode('utf-8'))
            
            while self.running:
                time.sleep(30)
                heartbeat = {
                    'type': 'heartbeat', 
                    'timestamp': datetime.now().isoformat(),
                    'fps': self.fps
                }
                client_socket.sendall((json.dumps(heartbeat) + '\n').encode('utf-8'))
                
        except:
            pass
        finally:
            with self.clients_lock:
                if client_socket in self.alert_clients:
                    self.alert_clients.remove(client_socket)
            client_socket.close()
    
    def handle_video_client(self, client_socket, addr):
        """Maneja cliente de video"""
        print(f"Cliente video: {addr}")
        
        with self.clients_lock:
            self.video_clients.append(client_socket)
        
        try:
            while self.running:
                time.sleep(0.01)
        except:
            pass
        finally:
            with self.clients_lock:
                if client_socket in self.video_clients:
                    self.video_clients.remove(client_socket)
            client_socket.close()
    
    def accept_connections(self):
        """Acepta conexiones"""
        def accept_video():
            while self.running:
                try:
                    client, addr = self.video_socket.accept()
                    thread = threading.Thread(target=self.handle_video_client, 
                                            args=(client, addr))
                    thread.daemon = True
                    thread.start()
                except:
                    break
        
        def accept_alerts():
            while self.running:
                try:
                    client, addr = self.alert_socket.accept()
                    thread = threading.Thread(target=self.handle_alert_client, 
                                            args=(client, addr))
                    thread.daemon = True
                    thread.start()
                except:
                    break
        
        video_thread = threading.Thread(target=accept_video)
        video_thread.daemon = True
        video_thread.start()
        
        alert_thread = threading.Thread(target=accept_alerts)
        alert_thread.daemon = True
        alert_thread.start()
    
    def broadcast_frame_json(self, frame, detections, motion_count, timestamp):
        """Envía frame en formato JSON + Base64"""
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        
        data = {
            'type': 'video_frame',
            'frame': frame_base64,
            'detections': detections,
            'motion_detected': motion_count > 0,
            'motion_areas': motion_count,
            'fps': self.fps,
            'timestamp': timestamp
        }
        
        json_str = json.dumps(data) + '\n'
        message = json_str.encode('utf-8')
        
        with self.clients_lock:
            disconnected = []
            for client in self.video_clients:
                try:
                    client.sendall(message)
                except Exception as e:
                    disconnected.append(client)
            
            for client in disconnected:
                self.video_clients.remove(client)
    
    def calculate_fps(self):
        """Calcula FPS actual"""
        current_time = time.time()
        if self.last_frame_time is not None:
            self.fps_counter += 1
            if current_time - self.last_frame_time >= 1.0:
                self.fps = self.fps_counter
                self.fps_counter = 0
                self.last_frame_time = current_time
        else:
            self.last_frame_time = current_time
    
    def start(self):
        """Inicia el servidor"""
        self.video_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.video_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.video_socket.bind((self.host, self.video_port))
        self.video_socket.listen(5)
        
        self.alert_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.alert_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.alert_socket.bind((self.host, self.alert_port))
        self.alert_socket.listen(5)
        
        print("="*60)
        print("SERVIDOR YOLO CON CÁMARA IP")
        print("="*60)
        print(f"Puerto video: {self.video_port}")
        print(f"Puerto alertas: {self.alert_port}")
        print(f"IP servidor: {self.host}")
        print(f"Fuente cámara: {self.camera_source}")
        print("="*60)
        
        self.accept_connections()
        
        # Conectar a la cámara IP
        cap = None
        reconnect_delay = 5
        
        while self.running:
            try:
                if cap is None or not cap.isOpened():
                    cap = self.get_camera_stream()
                    if cap is None:
                        print(f"Reintentando en {reconnect_delay} segundos...")
                        time.sleep(reconnect_delay)
                        continue
                
                frame_count = 0
                consecutive_errors = 0
                
                while self.running:
                    ret, frame = cap.read()
                    
                    if not ret:
                        consecutive_errors += 1
                        print(f"Error leyendo frame ({consecutive_errors}/10)")
                        
                        if consecutive_errors >= 10:
                            print("Demasiados errores, reconectando...")
                            cap.release()
                            cap = None
                            break
                        
                        time.sleep(0.1)
                        continue
                    
                    consecutive_errors = 0
                    frame_count += 1
                    
                    # Calcular FPS
                    self.calculate_fps()
                    
                    # Detección de movimiento
                    motion_areas, motion_count = self.detect_motion(frame)
                    
                    # YOLO cada 3 frames
                    detections = []
                    if frame_count % 3 == 0:
                        results = self.model(frame, verbose=False)
                        annotated_frame = results[0].plot()
                        
                        for box in results[0].boxes:
                            detection = {
                                'class': results[0].names[int(box.cls[0])],
                                'confidence': float(box.conf[0]),
                                'bbox': box.xyxy[0].tolist()
                            }
                            detections.append(detection)
                    else:
                        annotated_frame = frame.copy()
                    
                    # Dibujar movimiento
                    if motion_areas:
                        for (x, y, w, h) in motion_areas:
                            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), 
                                        (0, 255, 0), 2)
                    
                    # Indicadores visuales
                    status = "MOVIMIENTO" if motion_count > 0 else "VIGILANCIA"
                    color = (0, 0, 255) if motion_count > 0 else (0, 255, 0)
                    cv2.putText(annotated_frame, status, (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
                    # FPS y timestamp
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    cv2.putText(annotated_frame, f"{timestamp} | {self.fps} FPS", (10, 60), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Enviar alerta
                    if motion_count > 0 and not self.motion_detected:
                        self.motion_detected = True
                        self.send_alert(motion_count, detections)
                    elif motion_count == 0:
                        self.motion_detected = False
                    
                    # Broadcast video
                    if self.video_clients:
                        self.broadcast_frame_json(annotated_frame, detections, 
                                                motion_count, timestamp)
                    
                    with self.clients_lock:
                        print(f"Video: {len(self.video_clients)} | "
                              f"Alertas: {len(self.alert_clients)} | "
                              f"Movimiento: {motion_count} | "
                              f"Objetos: {len(detections)} | "
                              f"FPS: {self.fps}", end='   \r')
                    
            except KeyboardInterrupt:
                print("\nServidor detenido por el usuario")
                break
            except Exception as e:
                print(f"\nError: {e}")
                if cap:
                    cap.release()
                    cap = None
                print(f"Reintentando en {reconnect_delay} segundos...")
                time.sleep(reconnect_delay)
        
        # Limpieza
        self.running = False
        if cap:
            cap.release()
        
        with self.clients_lock:
            for client in self.video_clients + self.alert_clients:
                client.close()
        
        if self.video_socket:
            self.video_socket.close()
        if self.alert_socket:
            self.alert_socket.close()
        
        print("Servidor cerrado")


def main():
    """
    Función principal con ejemplos de configuración para diferentes cámaras
    """
    
    print("="*60)
    print("CONFIGURACIÓN DE CÁMARA IP")
    print("="*60)
    print("\nSelecciona el tipo de cámara:")
    print("1. Cámara USB local (webcam)")
    print("2. Cámara IP RTSP")
    print("3. Cámara IP HTTP/MJPEG")
    print("4. Cámara Android (IP Webcam app)")
    print("5. Configuración personalizada")
    print("="*60)
    
    choice = input("\nOpción (1-5): ").strip()
    
    if choice == "1":
        camera_source = 0
        print("Usando cámara USB local")
        
    elif choice == "2":
        print("\nFormato RTSP:")
        print("   rtsp://usuario:password@IP:puerto/ruta")
        print("   Ejemplo: rtsp://admin:12345@192.168.1.100:554/stream1")
        camera_source = input("\nURL RTSP: ").strip()
        
    elif choice == "3":
        print("\nFormato HTTP/MJPEG:")
        print("   http://IP:puerto/video")
        print("   Ejemplo: http://192.168.1.100:8080/video")
        camera_source = input("\nURL HTTP: ").strip()
        
    elif choice == "4":
        ip = input("\nIP del teléfono Android: ").strip()
        port = input("Puerto (default 8080): ").strip() or "8080"
        camera_source = f"http://{ip}:{port}/video"
        print(f"Usando: {camera_source}")
        
    else:
        camera_source = input("\nURL o índice de cámara: ").strip()
        if camera_source.isdigit():
            camera_source = int(camera_source)
    
    # Iniciar servidor
    server = IPCameraYOLOServer(
        host='192.168.0.13',
        video_port=9999,
        alert_port=8888,
        camera_source=camera_source,
        model_path='yolov8n.pt'
    )
    
    server.start()


if __name__ == "__main__":
    main()