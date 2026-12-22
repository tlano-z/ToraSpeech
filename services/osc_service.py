from __future__ import annotations

import threading

from pythonosc import udp_client


class OSCService:
    def __init__(self, config: dict) -> None:
        self._lock = threading.Lock()
        self.client = udp_client.SimpleUDPClient(config["host"], int(config["port"]))

        self.chatbox_input_address = config.get("chatbox_input_address", "/chatbox/input")
        self.chatbox_typing_address = config.get("chatbox_typing_address", "/chatbox/typing")

    def _send(self, address: str, value: object) -> None:
        with self._lock:
            self.client.send_message(address, value)

    def send_chatbox_message(self, text: str) -> None:
        self._send(self.chatbox_input_address, [text, True, True])

    def set_typing(self, is_typing: bool) -> None:
        self._send(self.chatbox_typing_address, bool(is_typing))

    def close(self) -> None:
        with self._lock:
            sock = getattr(self.client, "_sock", None)
            if sock is not None:
                try:
                    sock.close()
                except Exception:  # noqa: BLE001
                    pass
