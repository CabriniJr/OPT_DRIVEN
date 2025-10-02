"""
PoC: Webcam -> YOLO (person) -> IoT Agent FIWARE (Ultralight via MQTT)

Dependências (no venv):
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
  pip install ultralytics opencv-python paho-mqtt

Windows: VideoCapture(..., cv2.CAP_DSHOW)
Linux:   VideoCapture(..., cv2.CAP_V4L2)
"""

from __future__ import annotations
import time
import json
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import cv2
from ultralytics import YOLO
import paho.mqtt.client as mqtt


# ==============================
# CONFIGURAÇÕES (ajuste aqui)
# ==============================
CONFIG: Dict[str, Any] = {
    # Câmera
    "camera_index": 0,
    "force_backend": "windows",   # "windows" -> CAP_DSHOW | "linux" -> CAP_V4L2 | None -> auto
    "capture_width": 640,
    "capture_height": 480,

    # YOLO
    "yolo_model_path": "yolov8n.pt",
    "imgsz": 480,                 # (reduza para 320/416 p/ mais FPS)
    "conf": 0.5,                  # limiar de confiança
    "only_person": True,          # classes=[0] (person)
    "show_preview": True,         # janela de debug

    # Publicação de eventos (anti-spam)
    "publish_period_s": 1.0,      # min. intervalo entre publicações quando há detecção
    "idle_timeout_s": 3.0,        # após X s sem detecção, publica idle (se None, desativa)

    # MQTT / FIWARE (Ultralight, IoT Agent)
    "mqtt": {
        "host": "20.81.238.71",
        "port": 1883,
        # No IoT Agent Ultralight/MQTT, use FIWARE-Service e FIWARE-ServicePath como user/password
        "fiware_service": "smart",
        "fiware_service_path": "/",
        "apikey": "TEF",
        "device_id": "cam001",
        "qos": 0,
        "retain": False
    }
}


# ==============================
# UTILITÁRIOS
# ==============================

def get_capture_backend(force_backend: Optional[str]) -> int:
    if force_backend is None:
        return 0  # autodetect pelo OpenCV
    if force_backend.lower() == "windows":
        return cv2.CAP_DSHOW
    if force_backend.lower() == "linux":
        return cv2.CAP_V4L2
    return 0


def open_camera(index: int, backend_hint: Optional[str], width: int, height: int) -> cv2.VideoCapture:
    backend = get_capture_backend(backend_hint)
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        raise RuntimeError("Não abriu a webcam. Feche apps que usam a câmera (Teams/Zoom) e tente novamente.")

    # tentar fixar a resolução desejada
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  float(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    return cap


def normalize_frame(frame: Any) -> Optional[np.ndarray]:
    """Garante ndarray uint8 HxWx3 em BGR; retorna None se inválido."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return None

    # cinza -> BGR
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        # 4 canais -> converte BGRA->BGR
        if frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        elif frame.shape[2] != 3:
            return None

    if frame.dtype != np.uint8:
        frame = frame.astype(np.uint8, copy=False)
    if not frame.flags["C_CONTIGUOUS"]:
        frame = np.ascontiguousarray(frame)

    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return None
    return frame


def load_detector(model_path: str) -> YOLO:
    return YOLO(model_path)


def detect_persons(
    model: YOLO,
    frame_bgr: np.ndarray,
    imgsz: int,
    conf: float,
    only_person: bool
) -> List[Tuple[int, int, int, int, float]]:
    """Retorna lista de detecções [(x1,y1,x2,y2,conf), ...]"""
    classes = [0] if only_person else None
    results = model.predict(source=frame_bgr, imgsz=imgsz, conf=conf, classes=classes, verbose=False)
    r = results[0]
    dets: List[Tuple[int, int, int, int, float]] = []
    if getattr(r, "boxes", None) is not None:
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().astype(int)
            c = float(b.conf[0].cpu().numpy())
            dets.append((x1, y1, x2, y2, c))
    return dets


def draw_overlays(frame_bgr: np.ndarray, dets: List[Tuple[int, int, int, int, float]]) -> None:
    for (x1, y1, x2, y2, c) in dets:
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame_bgr, f"{c:.2f}", (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
        )


# ==============================
# MQTT (FIWARE Ultralight)
# ==============================

def build_ultralight_payload(state: str, count: int) -> str:
    # Ultralight: k1|v1|k2|v2...
    # mapeado no IoT Agent:
    #  s -> state (Text)
    #  c -> count (Integer)
    return f"s|{state}|c|{count}"


def ul_topic_attrs(apikey: str, device_id: str) -> str:
    return f"/{apikey}/{device_id}/attrs"


def create_mqtt_client(cfg: Dict[str, Any]) -> mqtt.Client:
    client = mqtt.Client()
    # No IoT Agent Ultralight/MQTT:
    # username = FIWARE-Service, password = FIWARE-ServicePath
    client.username_pw_set(cfg["fiware_service"], cfg["fiware_service_path"])
    client.connect(cfg["host"], int(cfg["port"]), keepalive=60)
    client.loop_start()
    return client


def publish_ultralight_attrs(
    client: mqtt.Client,
    apikey: str,
    device_id: str,
    state: str,
    count: int,
    qos: int = 0,
    retain: bool = False
) -> None:
    topic = ul_topic_attrs(apikey, device_id)
    payload = build_ultralight_payload(state, count)
    r = client.publish(topic, payload, qos=qos, retain=retain)
    # opcional: verificar resultado
    # if r.rc != mqtt.MQTT_ERR_SUCCESS:
    #     print("WARN: MQTT publish rc:", r.rc)


# ==============================
# MAIN LOOP
# ==============================

def main() -> None:
    cfg = CONFIG
    cam_cfg = cfg
    mqtt_cfg = cfg["mqtt"]

    # 1) Inicializa câmera
    cap = open_camera(
        index=cam_cfg["camera_index"],
        backend_hint=cam_cfg.get("force_backend"),
        width=cam_cfg["capture_width"],
        height=cam_cfg["capture_height"],
    )

    # 2) Carrega modelo
    model = load_detector(cfg["yolo_model_path"])

    # 3) MQTT (opcional, mas recomendado para PoC FIWARE)
    client = create_mqtt_client(mqtt_cfg)

    last_pub = 0.0
    last_seen = 0.0  # para publicar "idle" após período sem detecção
    idle_sent = False

    print("Rodando... (tecle 'q' na janela para sair)")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("WARN: falha ao ler frame")
                continue

            frame = normalize_frame(frame)
            if frame is None:
                print("WARN: frame inválido; pulando")
                continue

            # 4) Detecção
            try:
                dets = detect_persons(
                    model=model,
                    frame_bgr=frame,
                    imgsz=cfg["imgsz"],
                    conf=cfg["conf"],
                    only_person=cfg["only_person"],
                )
            except Exception as e:
                h, w = frame.shape[:2]
                print(f"ERRO inferência: {type(e).__name__}: {e} | frame={w}x{h}")
                continue

            now = time.time()

            # 5) Publicação quando detectar (com rate limit)
            if dets:
                idle_sent = False
                last_seen = now
                if (now - last_pub) >= cfg["publish_period_s"]:
                    publish_ultralight_attrs(
                        client=client,
                        apikey=mqtt_cfg["apikey"],
                        device_id=mqtt_cfg["device_id"],
                        state="detected",
                        count=len(dets),
                        qos=mqtt_cfg["qos"],
                        retain=mqtt_cfg["retain"],
                    )
                    last_pub = now

            # 6) Publicar "idle" após X segundos sem detecção (opcional)
            idle_timeout = cfg.get("idle_timeout_s")
            if idle_timeout is not None and (now - last_seen) >= idle_timeout and not idle_sent:
                publish_ultralight_attrs(
                    client=client,
                    apikey=mqtt_cfg["apikey"],
                    device_id=mqtt_cfg["device_id"],
                    state="idle",
                    count=0,
                    qos=mqtt_cfg["qos"],
                    retain=mqtt_cfg["retain"],
                )
                idle_sent = True
                last_pub = now

            # 7) Preview (desligue no Pi para ganhar FPS)
            if cfg["show_preview"]:
                draw_overlays(frame, dets)
                cv2.imshow("YOLO PoC (q sai)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        try:
            cap.release()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        # encerra MQTT
        try:
            client.loop_stop()
            client.disconnect()
        except Exception:
            pass


# ==============================
# ENTRYPOINT
# ==============================
if __name__ == "__main__":
    main()
