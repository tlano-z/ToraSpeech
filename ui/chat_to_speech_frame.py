from __future__ import annotations

import csv
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import wx

from queueing.speech_queue import SpeechJob, SpeechQueueWorker
from services.chibi_asr_engine import ASRResult
from services.model_manager import TTSModelEntry
from services.osc_service import OSCService
from services.paths import get_assets_dir, get_config_dir
from services.tts_service import TTSService
from services.voice_changer import VoiceChangerService, VoiceChangerSettings
from ui.asr_settings_dialog import ASRSettingsDialog
from ui.audio_device_dialog import AudioDeviceDialog


class ChatToSpeechFrame(wx.Frame):
    MAX_LOG_LINES = 200
    SPEED_MIN_TENTHS = 5   # 0.5x
    SPEED_MAX_TENTHS = 20  # 2.0x

    def __init__(
        self,
        config: dict,
        tts_service: TTSService,
        *,
        config_path: Path | None = None,
    ) -> None:
        base_title = config.get("ui", {}).get("window_title", "ToraSpeech")
        super().__init__(parent=None, title=base_title)

        self.config = config
        self.tts_service = tts_service
        self.config_path = config_path or (get_config_dir() / "app_settings.json")
        self.audio_device_checkboxes: list[tuple[str, wx.CheckBox]] = []
        self._model_entries: list[TTSModelEntry] = []

        self.typing_enabled = True
        self.is_typing = False
        self._asr_speaking = False
        self.text_limit = self._resolve_text_limit()
        self._speed_tenths = self._resolve_default_speed_tenths()
        self._closing = False
        self._tts_load_generation = 0
        self._asr_starting = False
        self._last_level_ui_update = 0.0
        self._ptt_button_held = False

        self.typing_timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self.on_typing_timer, self.typing_timer)

        self.ptt_ui_timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self.on_ptt_ui_timer, self.ptt_ui_timer)

        self.voice_changer = VoiceChangerService(
            VoiceChangerSettings.from_config(config),
            on_level=self._on_asr_level,
            on_partial=lambda text: wx.CallAfter(self._set_asr_partial_text, text),
            on_speech_activity=lambda active: wx.CallAfter(self._on_asr_speech_activity, active),
            on_final_submit=lambda sp, disp, res: wx.CallAfter(self._on_asr_final_submit, sp, disp, res),
            on_final_draft=lambda sp, disp, res: wx.CallAfter(self._on_asr_final_draft, sp, disp, res),
            on_state=lambda state: wx.CallAfter(self._set_asr_state_label, state),
            on_ptt_active=lambda active: wx.CallAfter(self._set_ptt_active_ui, active),
            on_log=lambda msg: wx.CallAfter(self.append_log, msg),
        )

        self.speech_queue = SpeechQueueWorker(
            tts_service,
            on_status=lambda text: wx.CallAfter(self.set_playback_status, text),
            on_queue_size=lambda size: wx.CallAfter(self.set_queue_size, size),
            on_error=lambda msg: wx.CallAfter(self.append_log, msg),
            on_playback_active=self.voice_changer.set_playback_active,
        )
        self.speech_queue.start()

        self._build_ui()
        self._load_icon()
        self._setup_accelerators()

        self.Centre()
        self.Show(True)

        self._load_tts_model_async(warmup=True)
        self._refresh_asr_status_label()
        if self.voice_changer.settings.preload_on_startup:
            self._preload_asr_async()

    def _build_ui(self) -> None:
        panel = wx.Panel(self)
        self.main_panel = panel
        root = wx.BoxSizer(wx.VERTICAL)

        self.Bind(wx.EVT_CHAR_HOOK, self.on_char_hook)

        # =====================================================
        # 1. テキスト送信
        # =====================================================
        text_box = wx.StaticBoxSizer(wx.StaticBox(panel, label="テキスト送信"), wx.VERTICAL)
        text_parent = text_box.GetStaticBox()

        self.text_input = wx.TextCtrl(
            text_parent,
            style=wx.TE_MULTILINE | wx.TE_PROCESS_ENTER | wx.TE_RICH2,
        )
        if self.text_limit is not None:
            self.text_input.SetMaxLength(self.text_limit)
        self.text_input.SetMinSize((-1, 100))
        self.text_input.Bind(wx.EVT_TEXT, self.on_text_change)
        text_box.Add(self.text_input, proportion=1, flag=wx.EXPAND | wx.ALL, border=6)

        text_opt_row = wx.BoxSizer(wx.HORIZONTAL)
        self.text_count_label = wx.StaticText(text_parent, label="")
        text_opt_row.Add(self.text_count_label, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=16)

        self.send_osc_checkbox = wx.CheckBox(text_parent, label="VRChat OSCテキスト送信")
        self.send_osc_checkbox.SetValue(bool(self.config.get("osc", {}).get("enabled_by_default", True)))
        self.send_osc_checkbox.Bind(wx.EVT_CHECKBOX, self.on_send_osc_toggle)
        text_opt_row.Add(self.send_osc_checkbox, flag=wx.ALIGN_CENTER_VERTICAL)
        text_box.Add(text_opt_row, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=6)

        btn_row = wx.BoxSizer(wx.HORIZONTAL)
        send_button = wx.Button(text_parent, label="送信")
        partial_button = wx.Button(text_parent, label="途中送信")
        clear_button = wx.Button(text_parent, label="クリア")
        paste_button = wx.Button(text_parent, label="貼り付け")
        reload_config_button = wx.Button(text_parent, label="設定再読込")

        send_button.Bind(wx.EVT_BUTTON, self.on_send)
        partial_button.Bind(wx.EVT_BUTTON, self.on_partial_send)
        clear_button.Bind(wx.EVT_BUTTON, self.on_clear)
        paste_button.Bind(wx.EVT_BUTTON, self.on_paste)
        reload_config_button.Bind(wx.EVT_BUTTON, self.on_reload_config)

        btn_row.AddStretchSpacer()
        btn_row.Add(send_button)
        btn_row.AddSpacer(8)
        btn_row.Add(partial_button)
        btn_row.AddSpacer(8)
        btn_row.Add(clear_button)
        btn_row.AddSpacer(8)
        btn_row.Add(paste_button)
        btn_row.AddSpacer(8)
        btn_row.Add(reload_config_button)
        text_box.Add(btn_row, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=6)

        root.Add(text_box, proportion=1, flag=wx.EXPAND | wx.ALL, border=8)

        # =====================================================
        # 2. 定型文送信
        # =====================================================
        fixed_box = wx.StaticBoxSizer(wx.StaticBox(panel, label="定型文送信"), wx.VERTICAL)
        fixed_parent = fixed_box.GetStaticBox()
        max_phrases = int(self.config.get("ui", {}).get("max_fixed_phrases", 8))
        rows = (max_phrases + 1) // 2
        grid = wx.GridSizer(rows=rows, cols=2, vgap=6, hgap=8)
        self.fixed_phrase_buttons: list[wx.Button] = []
        self.fixed_phrase_values: list[str] = []

        for i in range(max_phrases):
            button = wx.Button(fixed_parent, label="(未設定)")
            button.Bind(wx.EVT_BUTTON, lambda event, idx=i: self.on_fixed_phrase_click(idx))
            self.fixed_phrase_buttons.append(button)
            grid.Add(button, flag=wx.EXPAND)

        fixed_box.Add(grid, proportion=1, flag=wx.EXPAND | wx.ALL, border=6)
        root.Add(fixed_box, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=8)
        self.refresh_fixed_phrase_buttons()

        # =====================================================
        # 3. 音声出力（オンオフ / 再生停止 / 話速 / モデル / デバイス）
        # =====================================================
        audio_out_box = wx.StaticBoxSizer(wx.StaticBox(panel, label="音声出力"), wx.VERTICAL)
        out_parent = audio_out_box.GetStaticBox()

        out_top_row = wx.BoxSizer(wx.HORIZONTAL)
        self.audio_output_toggle_btn = wx.ToggleButton(out_parent, label="音声出力: ON", size=(124, -1))
        self.audio_output_toggle_btn.SetValue(True)
        self.audio_output_toggle_btn.SetToolTip("音声合成・再生の ON / OFF を切り替えます")
        self.audio_output_toggle_btn.Bind(wx.EVT_TOGGLEBUTTON, self.on_audio_output_toggle)
        out_top_row.Add(self.audio_output_toggle_btn, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=8)

        stop_button = wx.Button(out_parent, label="再生停止")
        stop_button.SetToolTip("再生中の音声を停止し、待機中のキューをクリアします (Ctrl+Shift+X)")
        stop_button.Bind(wx.EVT_BUTTON, self.on_stop_playback)
        out_top_row.Add(stop_button, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=8)

        out_top_row.AddStretchSpacer()
        out_top_row.Add(wx.StaticText(out_parent, label="話速:"), flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=4)

        self.speed_display = wx.TextCtrl(
            out_parent,
            value=self._format_speed(self._speed_tenths),
            size=(54, -1),
            style=wx.TE_READONLY | wx.TE_CENTER,
        )
        self.speed_display.SetToolTip("上下ボタンで 0.1 倍ずつ話速を調整します")
        out_top_row.Add(self.speed_display, flag=wx.ALIGN_CENTER_VERTICAL)

        self.speed_spin = wx.SpinButton(out_parent, style=wx.SP_VERTICAL)
        self.speed_spin.SetRange(self.SPEED_MIN_TENTHS, self.SPEED_MAX_TENTHS)
        self.speed_spin.SetValue(self._speed_tenths)
        self.speed_spin.Bind(wx.EVT_SPIN, self.on_speed_spin)
        out_top_row.Add(self.speed_spin, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=6)

        speed_reset_btn = wx.Button(out_parent, label="1.0x", size=(44, -1))
        speed_reset_btn.SetToolTip("話速を 1.0x に戻します")
        speed_reset_btn.Bind(wx.EVT_BUTTON, self.on_speed_reset)
        out_top_row.Add(speed_reset_btn, flag=wx.ALIGN_CENTER_VERTICAL)

        audio_out_box.Add(out_top_row, flag=wx.EXPAND | wx.ALL, border=6)

        # Model & Voice row
        voice_row = wx.BoxSizer(wx.HORIZONTAL)
        voice_row.Add(wx.StaticText(out_parent, label="モデル:"), flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=4)
        self.model_choice = wx.Choice(out_parent)
        self.model_choice.Bind(wx.EVT_CHOICE, self.on_model_choice)
        voice_row.Add(self.model_choice, proportion=1, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=10)

        voice_row.Add(wx.StaticText(out_parent, label="話者:"), flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=4)
        self.voice_choice = wx.Choice(out_parent)
        self.voice_choice.SetMinSize((120, -1))
        self.voice_choice.Bind(wx.EVT_CHOICE, self.on_voice_choice)
        voice_row.Add(self.voice_choice, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=8)

        refresh_models_btn = wx.Button(out_parent, label="モデル更新")
        refresh_models_btn.SetToolTip("models/tts/ フォルダを再スキャンして追加ボイスモデルを反映します")
        refresh_models_btn.Bind(wx.EVT_BUTTON, self.on_refresh_models)
        voice_row.Add(refresh_models_btn, flag=wx.ALIGN_CENTER_VERTICAL)
        audio_out_box.Add(voice_row, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=6)

        # Device header & list
        device_header_row = wx.BoxSizer(wx.HORIZONTAL)
        device_header_row.Add(wx.StaticText(out_parent, label="出力デバイス:"), flag=wx.ALIGN_CENTER_VERTICAL)
        device_header_row.AddStretchSpacer()
        configure_devices_button = wx.Button(out_parent, label="デバイス設定...")
        configure_devices_button.Bind(wx.EVT_BUTTON, self.on_configure_audio_devices)
        device_header_row.Add(configure_devices_button, flag=wx.ALIGN_CENTER_VERTICAL)
        audio_out_box.Add(device_header_row, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=6)

        self.audio_device_list_parent = out_parent
        self.audio_device_list_sizer = wx.BoxSizer(wx.VERTICAL)
        audio_out_box.Add(self.audio_device_list_sizer, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=6)

        root.Add(audio_out_box, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=8)
        self.refresh_audio_device_checkboxes()

        # =====================================================
        # 4. 音声入力
        # =====================================================
        asr_box = wx.StaticBoxSizer(wx.StaticBox(panel, label="音声入力"), wx.VERTICAL)
        asr_parent = asr_box.GetStaticBox()
        asr_top_row = wx.BoxSizer(wx.HORIZONTAL)

        self.mic_toggle_btn = wx.ToggleButton(asr_parent, label="音声入力: OFF", size=(124, -1))
        self.mic_toggle_btn.Bind(wx.EVT_TOGGLEBUTTON, self.on_mic_toggle)
        asr_top_row.Add(self.mic_toggle_btn, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=8)

        asr_top_row.Add(wx.StaticText(asr_parent, label="モード:"), flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=4)
        self.asr_mode_choice = wx.Choice(
            asr_parent,
            choices=["自動送信 (VAD)", "PTT (キー押下)", "下書き (入力欄へ)"],
        )
        self.asr_mode_choice.Bind(wx.EVT_CHOICE, self.on_asr_mode_change)
        asr_top_row.Add(self.asr_mode_choice, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=8)

        self.ptt_hold_btn = wx.Button(asr_parent, label="PTT録音")
        self.ptt_hold_btn.Bind(wx.EVT_LEFT_DOWN, self.on_ptt_btn_down)
        self.ptt_hold_btn.Bind(wx.EVT_LEFT_UP, self.on_ptt_btn_up)
        self.ptt_hold_btn.Bind(wx.EVT_LEAVE_WINDOW, self.on_ptt_btn_leave)
        self.ptt_hold_btn.Bind(wx.EVT_MOUSE_CAPTURE_LOST, self.on_ptt_btn_cancel)
        self.ptt_hold_btn.Bind(wx.EVT_KILL_FOCUS, self.on_ptt_btn_cancel)
        asr_top_row.Add(self.ptt_hold_btn, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=8)

        asr_top_row.AddStretchSpacer()
        asr_settings_btn = wx.Button(asr_parent, label="音声入力設定...")
        asr_settings_btn.Bind(wx.EVT_BUTTON, self.on_configure_asr)
        asr_top_row.Add(asr_settings_btn, flag=wx.ALIGN_CENTER_VERTICAL)
        asr_box.Add(asr_top_row, flag=wx.EXPAND | wx.ALL, border=6)

        asr_bottom_row = wx.BoxSizer(wx.HORIZONTAL)
        asr_bottom_row.Add(wx.StaticText(asr_parent, label="音量:"), flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=4)
        self.asr_level_gauge = wx.Gauge(asr_parent, range=100, size=(84, 14))
        asr_bottom_row.Add(self.asr_level_gauge, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=4)

        self.asr_rms_label = wx.StaticText(asr_parent, label="0.000", size=(42, -1))
        asr_bottom_row.Add(self.asr_rms_label, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=8)

        asr_bottom_row.Add(wx.StaticText(asr_parent, label="ゲイン:"), flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=4)
        self.asr_gain_spin = wx.SpinCtrlDouble(asr_parent, min=0.5, max=10.0, inc=0.5, size=(58, -1))
        self.asr_gain_spin.SetDigits(1)
        self.asr_gain_spin.SetToolTip("マイク入力のソフトウェア増幅倍率（0.5〜10.0倍）")
        self.asr_gain_spin.Bind(wx.EVT_SPINCTRLDOUBLE, self.on_asr_gain_change)
        asr_bottom_row.Add(self.asr_gain_spin, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=8)

        self.asr_state_label = wx.StaticText(asr_parent, label="音声: 停止", size=(76, -1))
        asr_bottom_row.Add(self.asr_state_label, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=8)

        self.asr_partial_ctrl = wx.TextCtrl(asr_parent, style=wx.TE_READONLY)
        self.asr_partial_ctrl.SetHint("発話中のリアルタイム認識プレビュー...")
        asr_bottom_row.Add(self.asr_partial_ctrl, proportion=1, flag=wx.EXPAND)
        asr_box.Add(asr_bottom_row, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=6)

        root.Add(asr_box, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=8)
        self._sync_asr_ui_from_settings()

        # =====================================================
        # 5. ステータス
        # =====================================================
        self.status_row = wx.BoxSizer(wx.HORIZONTAL)
        self.tts_status_label = wx.StaticText(panel, label="音声出力: 読込中...")
        self.asr_status_label = wx.StaticText(panel, label="音声入力: 未読込")
        self.playback_label = wx.StaticText(panel, label="状態: 待機中")
        self.queue_label = wx.StaticText(panel, label="Queue: 0")
        self.status_row.Add(self.tts_status_label, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=16)
        self.status_row.Add(self.asr_status_label, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=16)
        self.status_row.Add(self.playback_label, flag=wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, border=16)
        self.status_row.Add(self.queue_label, flag=wx.ALIGN_CENTER_VERTICAL)
        root.Add(self.status_row, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=8)

        # =====================================================
        # 6. ログ
        # =====================================================
        self.log_area = wx.TextCtrl(panel, style=wx.TE_MULTILINE | wx.TE_READONLY)
        self.log_area.SetMinSize((-1, 80))
        root.Add(self.log_area, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=8)

        panel.SetSizer(root)
        self.refresh_model_and_voice_choices()
        root.SetSizeHints(self)

        self.Bind(wx.EVT_CLOSE, self.on_close)
        self.update_text_count()

    def _setup_accelerators(self) -> None:
        send_id = wx.NewIdRef()
        partial_send_id = wx.NewIdRef()
        clear_id = wx.NewIdRef()
        stop_id = wx.NewIdRef()

        self.Bind(wx.EVT_MENU, lambda evt: self.send_text(clear_input=True), id=send_id)
        self.Bind(wx.EVT_MENU, lambda evt: self.send_text(clear_input=False), id=partial_send_id)
        self.Bind(wx.EVT_MENU, self.on_clear, id=clear_id)
        self.Bind(wx.EVT_MENU, self.on_stop_playback, id=stop_id)

        self.SetAcceleratorTable(
            wx.AcceleratorTable(
                [
                    (wx.ACCEL_CTRL, wx.WXK_RETURN, send_id),
                    (wx.ACCEL_CTRL, wx.WXK_NUMPAD_ENTER, send_id),
                    (wx.ACCEL_CTRL | wx.ACCEL_SHIFT, wx.WXK_RETURN, partial_send_id),
                    (wx.ACCEL_CTRL | wx.ACCEL_SHIFT, wx.WXK_NUMPAD_ENTER, partial_send_id),
                    (wx.ACCEL_CTRL | wx.ACCEL_SHIFT, wx.WXK_BACK, clear_id),
                    (wx.ACCEL_CTRL | wx.ACCEL_SHIFT, ord("X"), stop_id),
                ]
            )
        )

    def _load_icon(self) -> None:
        if getattr(sys, "frozen", False):
            self.SetIcon(wx.Icon(sys.executable, wx.BITMAP_TYPE_ICO))
            return

        icon_path = get_assets_dir() / "icon.ico"
        if icon_path.exists():
            self.SetIcon(wx.Icon(str(icon_path), wx.BITMAP_TYPE_ICO))

    # --- Model & Voice management ---

    def refresh_model_and_voice_choices(self) -> None:
        models = self.tts_service.engine.refresh_models()
        self._model_entries = models
        selected_model, selected_voice = self.tts_service.engine.get_selected_model_and_voice()

        self.model_choice.Clear()
        self.voice_choice.Clear()

        if not models:
            self.model_choice.Append("(モデル未検出)")
            self.model_choice.SetSelection(0)
            self.model_choice.Enable(False)
            self.voice_choice.Append("-")
            self.voice_choice.SetSelection(0)
            self.voice_choice.Enable(False)
            return

        self.model_choice.Enable(True)
        self.voice_choice.Enable(True)
        self.model_choice.AppendItems([m.display_label for m in models])
        model_idx = next(
            (i for i, m in enumerate(models) if selected_model is not None and m.model_id == selected_model.model_id),
            0,
        )
        self.model_choice.SetSelection(model_idx)
        chosen_model = models[model_idx]

        self.voice_choice.AppendItems(list(chosen_model.voices))
        voice_idx = (
            chosen_model.voices.index(selected_voice)
            if selected_voice and selected_voice in chosen_model.voices
            else 0
        )
        self.voice_choice.SetSelection(voice_idx)

        tts_cfg = self.config.setdefault("tts", {})
        tts_cfg["model"] = chosen_model.model_id
        tts_cfg["voice"] = chosen_model.voices[voice_idx]

    def on_model_choice(self, _event: wx.Event) -> None:
        idx = self.model_choice.GetSelection()
        if idx < 0 or idx >= len(self._model_entries):
            return
        entry = self._model_entries[idx]
        prev_voice = str(self.config.get("tts", {}).get("voice") or "")
        next_voice = (
            prev_voice
            if prev_voice in entry.voices
            else ("torano" if "torano" in entry.voices else entry.voices[0])
        )

        self.voice_choice.Clear()
        self.voice_choice.AppendItems(list(entry.voices))
        self.voice_choice.SetSelection(entry.voices.index(next_voice))

        tts_cfg = self.config.setdefault("tts", {})
        tts_cfg["model"] = entry.model_id
        tts_cfg["voice"] = next_voice
        self.tts_service.update_config(self.config, clear_cache=True)
        self._save_config_to_disk()
        self.append_log(f"モデルを切替中: {entry.model_id} / 話者: {next_voice}")
        self._load_tts_model_async(warmup=False)

    def on_voice_choice(self, _event: wx.Event) -> None:
        voice = self.voice_choice.GetStringSelection().strip()
        if not voice:
            return
        tts_cfg = self.config.setdefault("tts", {})
        tts_cfg["voice"] = voice
        self.tts_service.update_config(self.config, clear_cache=False)
        self._save_config_to_disk()
        self._update_tts_status_ready()
        self.append_log(f"話者を変更しました: {voice}")

    def on_refresh_models(self, _event: wx.Event) -> None:
        self.refresh_model_and_voice_choices()
        self.tts_service.update_config(self.config, clear_cache=True)
        self.append_log(f"モデル一覧を更新しました ({len(self._model_entries)} 件)")
        self._load_tts_model_async(warmup=False)

    def _set_status_label(self, label_ctrl: wx.StaticText, text: str) -> None:
        if self._closing or not self or not label_ctrl:
            return
        if label_ctrl.GetLabel() == text:
            return
        label_ctrl.SetLabel(text)
        label_ctrl.InvalidateBestSize()
        if hasattr(self, "status_row") and self.status_row is not None:
            self.status_row.Layout()
        if hasattr(self, "main_panel") and self.main_panel is not None:
            self.main_panel.Layout()

    def _load_tts_model_async(self, *, warmup: bool) -> None:
        self._tts_load_generation += 1
        gen = self._tts_load_generation
        self._set_status_label(self.tts_status_label, "音声出力: 読込中...")

        def _worker() -> None:
            try:
                entry = self.tts_service.engine.ensure_loaded()
                if warmup and not self._closing:
                    self.tts_service.warmup()
                if not self._closing and gen == self._tts_load_generation:
                    wx.CallAfter(self._on_tts_load_done, entry.model_id, self.tts_service.engine.load_time_sec, None)
            except Exception as exc:  # noqa: BLE001
                if not self._closing and gen == self._tts_load_generation:
                    wx.CallAfter(self._on_tts_load_done, None, 0.0, str(exc))

        threading.Thread(target=_worker, name="tts-model-loader", daemon=True).start()

    def _on_tts_load_done(self, model_id: str | None, elapsed: float, error: str | None) -> None:
        if self._closing or not self:
            return
        if error is not None:
            self._set_status_label(self.tts_status_label, "音声出力: 読込エラー")
            self.append_log(f"音声出力モデル読込エラー: {error}")
            return
        self._update_tts_status_ready()
        if elapsed > 0.0:
            self.append_log(
                f"音声出力 準備完了: {model_id} / 話者={self.tts_service.engine.active_voice} ({elapsed:.2f}s)"
            )

    def _update_tts_status_ready(self) -> None:
        if self._closing or not self or not hasattr(self, "tts_status_label"):
            return
        if self.tts_service.engine.is_ready:
            voice = self.tts_service.engine.active_voice
            self._set_status_label(self.tts_status_label, f"音声出力: 準備完了 ({voice})")
        elif self.tts_service.engine.is_loading:
            self._set_status_label(self.tts_status_label, "音声出力: 読込中...")
        else:
            self._set_status_label(self.tts_status_label, "音声出力: 未読込")

    def _refresh_asr_status_label(self) -> None:
        if self._closing or not self or not hasattr(self, "asr_status_label"):
            return
        eng = self.voice_changer.asr_engine
        if eng.is_loading:
            self._set_status_label(self.asr_status_label, "音声入力: 読込中...")
        elif eng.is_loaded:
            self._set_status_label(self.asr_status_label, "音声入力: 準備完了")
        elif eng.has_model_files():
            self._set_status_label(self.asr_status_label, "音声入力: 待機中")
        else:
            self._set_status_label(self.asr_status_label, "音声入力: モデル未検出")

    def _preload_asr_async(self) -> None:
        if not self.voice_changer.asr_engine.has_model_files():
            self._refresh_asr_status_label()
            return
        self._set_status_label(self.asr_status_label, "音声入力: 読込中...")

        def _worker() -> None:
            try:
                self.voice_changer.ensure_model_loaded()
                if not self._closing:
                    wx.CallAfter(self._on_asr_preload_done, None)
            except Exception as exc:  # noqa: BLE001
                if not self._closing:
                    wx.CallAfter(self._on_asr_preload_done, str(exc))

        threading.Thread(target=_worker, name="asr-model-preloader", daemon=True).start()

    def _on_asr_preload_done(self, error: str | None) -> None:
        if self._closing or not self:
            return
        self._refresh_asr_status_label()
        if error:
            self.append_log(f"音声入力モデルの先読みに失敗しました: {error}")
        else:
            self.append_log(f"音声入力 準備完了 ({self.voice_changer.asr_engine.load_time_sec:.2f}s)")

    # --- Basic actions ---

    def on_audio_output_toggle(self, _event: wx.Event) -> None:
        enabled = bool(self.audio_output_toggle_btn.GetValue())
        self.audio_output_toggle_btn.SetLabel("音声出力: ON" if enabled else "音声出力: OFF")
        self.append_log("音声出力を ON にしました" if enabled else "音声出力を OFF にしました")

    def on_send(self, _event: wx.Event) -> None:
        self.send_text(clear_input=True)

    def on_partial_send(self, _event: wx.Event) -> None:
        self.send_text(clear_input=False)

    def on_stop_playback(self, _event: wx.Event) -> None:
        self.speech_queue.cancel_all()
        self.append_log("再生停止 / キューをクリアしました")

    def on_clear(self, _event: wx.Event) -> None:
        self.text_input.Clear()
        self.stop_typing_signal()

    def on_paste(self, _event: wx.Event) -> None:
        if not wx.TheClipboard.Open():
            self.append_log("clipboard open failed")
            return
        try:
            text_data = wx.TextDataObject()
            if wx.TheClipboard.GetData(text_data):
                self.text_input.SetValue(text_data.GetText())
            else:
                self.append_log("clipboard has no text")
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"clipboard error: {exc}")
        finally:
            wx.TheClipboard.Close()

    def on_reload_config(self, _event: wx.Event) -> None:
        config_path = self.config_path
        try:
            with config_path.open("r", encoding="utf-8") as handle:
                new_config = json.load(handle)
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"config reload error: {exc}")
            return

        try:
            self.apply_runtime_config(new_config)
            self.append_log("設定を再読込しました")
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"config apply error: {exc}")

    def on_fixed_phrase_click(self, index: int) -> None:
        if index < 0 or index >= len(self.fixed_phrase_values):
            return
        phrase = self.fixed_phrase_values[index]
        if phrase:
            self.send_text(text_override=phrase, clear_input=False)

    def on_audio_device_toggle(self, _event: wx.Event) -> None:
        self.update_enabled_audio_devices()

    @classmethod
    def _clamp_speed_tenths(cls, tenths: int) -> int:
        return max(cls.SPEED_MIN_TENTHS, min(cls.SPEED_MAX_TENTHS, int(tenths)))

    @staticmethod
    def _format_speed(tenths: int) -> str:
        return f"{tenths / 10.0:.1f}x"

    def _resolve_default_speed_tenths(self) -> int:
        try:
            raw = self.config.get("tts", {}).get("speed", 1.0)
            return self._clamp_speed_tenths(int(round(float(raw if raw is not None else 1.0) * 10)))
        except (TypeError, ValueError):
            return 10

    def get_speech_speed(self) -> float:
        return round(self._speed_tenths / 10.0, 1)

    def set_speech_speed_tenths(self, tenths: int) -> None:
        clamped = self._clamp_speed_tenths(tenths)
        self._speed_tenths = clamped
        if hasattr(self, "speed_spin"):
            self.speed_spin.SetValue(clamped)
        if hasattr(self, "speed_display"):
            self.speed_display.SetValue(self._format_speed(clamped))

    def on_speed_spin(self, _event: wx.SpinEvent) -> None:
        self.set_speech_speed_tenths(self.speed_spin.GetValue())

    def on_speed_reset(self, _event: wx.Event) -> None:
        self.set_speech_speed_tenths(10)

    def on_configure_audio_devices(self, _event: wx.Event) -> None:
        dialog = AudioDeviceDialog(self, self.get_configured_audio_device_names())
        try:
            if dialog.ShowModal() != wx.ID_OK:
                return
            selected_specs = dialog.get_selected_device_specs()
        finally:
            dialog.Destroy()

        self.config.setdefault("audio", {})["device_names"] = selected_specs
        self.tts_service.audio_player.clear_device_cache()
        self.refresh_audio_device_checkboxes()

        if self._save_config_to_disk():
            self.append_log(f"音声出力デバイス設定を保存しました ({len(selected_specs)} 台)")

    def send_text(
        self,
        *,
        clear_input: bool,
        text_override: str | None = None,
        display_text_override: str | None = None,
    ) -> None:
        text = text_override if text_override is not None else self.text_input.GetValue().strip()
        if not text:
            return
        display_text = display_text_override
        if self.text_limit is not None:
            if text_override is None and len(text) > self.text_limit:
                self.append_log(f"text too long: {len(text)}/{self.text_limit}")
                return
            if len(text) > self.text_limit:
                text = text[: self.text_limit]
            if display_text is not None and len(display_text) > self.text_limit:
                display_text = display_text[: self.text_limit]

        tts_cfg = self.config.get("tts", {})
        job = SpeechJob(
            text=text,
            send_osc=self.send_osc_checkbox.GetValue(),
            tts_enabled=self.audio_output_toggle_btn.GetValue(),
            tts_options={
                "model": tts_cfg.get("model"),
                "voice": tts_cfg.get("voice"),
                "speed": self.get_speech_speed(),
            },
            display_text=display_text,
        )
        self.speech_queue.enqueue(job)

        if clear_input:
            self.text_input.Clear()
            self._sync_typing_signal()

    def on_send_osc_toggle(self, _event: wx.Event) -> None:
        self._sync_typing_signal()

    def _sync_typing_signal(self) -> None:
        if not self.typing_enabled:
            return
        text_has_content = len(self.text_input.GetValue()) > 0 if hasattr(self, "text_input") else False
        should_send_typing = (text_has_content or self._asr_speaking) and self.send_osc_checkbox.GetValue()

        if should_send_typing != self.is_typing:
            self.is_typing = should_send_typing
            try:
                if self.tts_service.osc_service is not None:
                    self.tts_service.osc_service.set_typing(self.is_typing)
            except Exception as exc:  # noqa: BLE001
                self.append_log(f"typing osc error: {exc}")

            if self.is_typing:
                resend_sec = float(self.config.get("osc", {}).get("typing_resend_interval_sec", 3.0))
                self.typing_timer.Start(max(250, int(resend_sec * 1000)))
            else:
                if self.typing_timer.IsRunning():
                    self.typing_timer.Stop()

    def on_text_change(self, _event: wx.Event) -> None:
        text = self.text_input.GetValue()
        self.update_text_count(len(text))
        self._sync_typing_signal()

    def on_typing_timer(self, _event: wx.Event) -> None:
        if not self.is_typing or not self.send_osc_checkbox.GetValue():
            if self.typing_timer.IsRunning():
                self.typing_timer.Stop()
            return

        try:
            if self.tts_service.osc_service is not None:
                self.tts_service.osc_service.set_typing(True)
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"typing keepalive error: {exc}")

    def stop_typing_signal(self) -> None:
        self._asr_speaking = False
        if not self.is_typing:
            return
        self.is_typing = False
        if self.typing_timer.IsRunning():
            self.typing_timer.Stop()
        try:
            if self.tts_service.osc_service is not None:
                self.tts_service.osc_service.set_typing(False)
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"typing stop error: {exc}")

    def _save_config_to_disk(self) -> bool:
        config_path = self.config_path
        try:
            config_path.parent.mkdir(parents=True, exist_ok=True)
            with config_path.open("w", encoding="utf-8") as handle:
                json.dump(self.config, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            return True
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"設定の保存に失敗しました: {exc}")
            return False

    # --- ASR / Voice Changer UI ---

    def _sync_asr_ui_from_settings(self) -> None:
        settings = self.voice_changer.settings
        mode_map = {"auto": 0, "ptt": 1, "draft": 2}
        self.asr_mode_choice.SetSelection(mode_map.get(settings.mode, 0))
        if hasattr(self, "asr_gain_spin"):
            self.asr_gain_spin.SetValue(float(settings.input_gain))
        if hasattr(self, "asr_rms_label"):
            self.asr_rms_label.SetToolTip(
                f"現在の入力 RMS（ゲイン適用後）。VAD開始しきい値: {settings.vad_start_threshold:.3f}"
            )
        is_ptt = settings.mode == "ptt"
        self.ptt_hold_btn.Enable(is_ptt)
        self.ptt_hold_btn.SetLabel(f"PTT ({settings.ptt_key})" if is_ptt else "PTT録音")
        self.ptt_hold_btn.InvalidateBestSize()
        self.ptt_hold_btn.SetToolTip(
            f"押している間だけ録音します（またはグローバルキー [{settings.ptt_key}]）。離すと認識・送信します。"
            if is_ptt
            else "モードを「PTT (キー押下)」にすると有効になります"
        )
        parent = self.ptt_hold_btn.GetParent()
        if parent is not None and parent.GetSizer() is not None:
            parent.Layout()
        self.Layout()
        self._sync_ptt_ui_timer()

    def _sync_ptt_ui_timer(self) -> None:
        should_run = self.voice_changer.is_running and self.voice_changer.settings.mode == "ptt"
        if should_run:
            if not self.ptt_ui_timer.IsRunning():
                self.ptt_ui_timer.Start(25)
        else:
            if self.ptt_ui_timer.IsRunning():
                self.ptt_ui_timer.Stop()
            self.voice_changer.set_ui_hotkey_ptt(False)

    def on_ptt_ui_timer(self, _event: wx.Event) -> None:
        if self._closing or not self.voice_changer.is_running or self.voice_changer.settings.mode != "ptt":
            self._sync_ptt_ui_timer()
            return
        wxk_map = {
            "F9": wx.WXK_F9,
            "F10": wx.WXK_F10,
            "F11": wx.WXK_F11,
            "F12": wx.WXK_F12,
            "Pause": wx.WXK_PAUSE,
        }
        wxk = wxk_map.get(self.voice_changer.settings.ptt_key)
        pressed = bool(wx.GetKeyState(wxk)) if wxk is not None else False
        self.voice_changer.set_ui_hotkey_ptt(pressed)

    def _set_ptt_active_ui(self, active: bool) -> None:
        if self._closing or not self or not hasattr(self, "ptt_hold_btn"):
            return
        if active:
            self.ptt_hold_btn.SetBackgroundColour(wx.Colour(235, 110, 110))
        else:
            self.ptt_hold_btn.SetBackgroundColour(wx.NullColour)
        self.ptt_hold_btn.Refresh()

    def on_mic_toggle(self, _event: wx.Event) -> None:
        want_on = self.mic_toggle_btn.GetValue()
        if want_on:
            if self._asr_starting:
                return
            self._asr_starting = True
            self.mic_toggle_btn.Enable(False)
            self.mic_toggle_btn.SetLabel("音声入力 読込中...")
            self._set_status_label(self.asr_status_label, "音声入力: 読込中...")

            def _start_worker() -> None:
                try:
                    self.voice_changer.start()
                    if not self._closing:
                        wx.CallAfter(self._on_mic_start_done, None)
                except Exception as exc:  # noqa: BLE001
                    if not self._closing:
                        wx.CallAfter(self._on_mic_start_done, str(exc))

            threading.Thread(target=_start_worker, name="asr-start-worker", daemon=True).start()
        else:
            self.voice_changer.stop()
            self.mic_toggle_btn.SetLabel("音声入力: OFF")
            self._sync_ptt_ui_timer()
            self._refresh_asr_status_label()
            self.append_log("音声入力を停止しました")

    def _on_mic_start_done(self, error: str | None) -> None:
        if self._closing or not self:
            return
        self._asr_starting = False
        self.mic_toggle_btn.Enable(True)
        self._refresh_asr_status_label()
        if error is not None:
            self.mic_toggle_btn.SetValue(False)
            self.mic_toggle_btn.SetLabel("音声入力: OFF")
            self._sync_ptt_ui_timer()
            self.append_log(f"マイク開始失敗: {error}")
            return
        self.mic_toggle_btn.SetValue(True)
        self.mic_toggle_btn.SetLabel("音声入力: ON")
        self._sync_ptt_ui_timer()
        dev = self.voice_changer.settings.input_device or "(既定のマイク)"
        self.append_log(f"音声入力を開始しました: {dev} [{self.voice_changer.settings.mode}]")

    def on_asr_mode_change(self, _event: wx.Event) -> None:
        modes = ["auto", "ptt", "draft"]
        idx = self.asr_mode_choice.GetSelection()
        mode = modes[idx] if 0 <= idx < len(modes) else "auto"
        self.config.setdefault("asr", {})["mode"] = mode
        self.voice_changer.update_settings(VoiceChangerSettings.from_config(self.config))
        self._sync_asr_ui_from_settings()

    def on_asr_gate_toggle(self, _event: wx.Event) -> None:
        self.config.setdefault("asr", {})["pause_during_playback"] = bool(self.asr_gate_checkbox.GetValue())
        self.voice_changer.update_settings(VoiceChangerSettings.from_config(self.config))

    def on_asr_gain_change(self, _event: wx.Event) -> None:
        gain = round(float(self.asr_gain_spin.GetValue()), 2)
        self.config.setdefault("asr", {})["input_gain"] = gain
        self.voice_changer.update_settings(VoiceChangerSettings.from_config(self.config))

    def on_ptt_btn_down(self, event: wx.MouseEvent) -> None:
        if not self.voice_changer.is_running:
            self.append_log("先に「音声入力: ON」にしてから PTT を使用してください")
            event.Skip()
            return
        self._ptt_button_held = True
        self.voice_changer.set_manual_ptt(True)
        event.Skip()

    def on_ptt_btn_up(self, event: wx.MouseEvent) -> None:
        if self._ptt_button_held:
            self._ptt_button_held = False
            self.voice_changer.set_manual_ptt(False)
        event.Skip()

    def on_ptt_btn_leave(self, event: wx.MouseEvent) -> None:
        if self._ptt_button_held and not event.LeftIsDown():
            self._ptt_button_held = False
            self.voice_changer.set_manual_ptt(False)
        event.Skip()

    def on_ptt_btn_cancel(self, event: wx.Event) -> None:
        if self._ptt_button_held:
            self._ptt_button_held = False
            self.voice_changer.set_manual_ptt(False)
        event.Skip()

    def on_configure_asr(self, _event: wx.Event) -> None:
        dialog = ASRSettingsDialog(self, self.config.get("asr", {}))
        try:
            if dialog.ShowModal() != wx.ID_OK:
                return
            updated_asr = dialog.get_updated_asr_config()
        finally:
            dialog.Destroy()

        self.config["asr"] = updated_asr
        try:
            self.voice_changer.update_settings(VoiceChangerSettings.from_config(self.config))
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"音声入力設定の適用に失敗しました: {exc}")
            if self.mic_toggle_btn.GetValue():
                self.voice_changer.stop()
                self.mic_toggle_btn.SetValue(False)
                self.mic_toggle_btn.SetLabel("音声入力: OFF")
        self._sync_asr_ui_from_settings()
        self._refresh_asr_status_label()
        if self._save_config_to_disk():
            self.append_log("音声入力設定を保存して適用しました")

    def _on_asr_level(self, rms: float, is_speaking: bool) -> None:
        if self._closing:
            return
        now = time.monotonic()
        if rms > 0.0 and (now - self._last_level_ui_update) < 0.05:
            return
        self._last_level_ui_update = now
        if rms <= 1e-5:
            level = 0
        else:
            db = 20.0 * math.log10(rms)
            level = min(100, max(0, int(round(((db + 55.0) / 49.0) * 100.0))))
        wx.CallAfter(self._update_asr_level_ui, level, rms, is_speaking)

    def _update_asr_level_ui(self, level: int, rms: float, _is_speaking: bool) -> None:
        if self._closing or not self or not hasattr(self, "asr_level_gauge"):
            return
        self.asr_level_gauge.SetValue(level)
        if hasattr(self, "asr_rms_label"):
            self.asr_rms_label.SetLabel(f"{rms:.3f}")

    def _set_asr_partial_text(self, text: str) -> None:
        if self._closing or not self or not hasattr(self, "asr_partial_ctrl"):
            return
        self.asr_partial_ctrl.SetValue(text)

    def _set_asr_state_label(self, state: str) -> None:
        if self._closing or not self or not hasattr(self, "asr_state_label"):
            return
        self.asr_state_label.SetLabel(f"音声: {state}")

    def _on_asr_speech_activity(self, active: bool) -> None:
        if self._closing or not self:
            return
        self._asr_speaking = bool(active)
        self._sync_typing_signal()

    def _on_asr_final_submit(self, speech_text: str, display_text: str, result: ASRResult) -> None:
        if self._closing or not self:
            return
        self.send_text(
            clear_input=False,
            text_override=speech_text,
            display_text_override=display_text,
        )
        suffix = f" -> 読み:{speech_text}" if speech_text != display_text else ""
        self.append_log(f"[音声入力 {result.elapsed_ms:.0f}ms] {display_text}{suffix}")

    def _on_asr_final_draft(self, _speech_text: str, display_text: str, result: ASRResult) -> None:
        if self._closing or not self:
            return
        existing = self.text_input.GetValue().strip()
        combined = f"{existing}\n{display_text}" if existing else display_text
        if self.text_limit is not None and len(combined) > self.text_limit:
            combined = combined[: self.text_limit]
        self.text_input.SetValue(combined)
        self.text_input.SetInsertionPointEnd()
        self.append_log(f"[音声入力 下書き {result.elapsed_ms:.0f}ms] {display_text}")

    def on_char_hook(self, event: wx.KeyEvent) -> None:
        key_code = event.GetKeyCode()
        if key_code == wx.WXK_BACK:
            focused = wx.Window.FindFocus()
            if focused is self.text_input:
                sel_from, sel_to = self.text_input.GetSelection()
                if self.text_input.GetLastPosition() == 0 and sel_from == sel_to:
                    return
        event.Skip()

    def set_playback_status(self, status_text: str) -> None:
        if self._closing or not self:
            return
        self._set_status_label(self.playback_label, f"状態: {status_text}")

    def set_queue_size(self, size: int) -> None:
        if self._closing or not self:
            return
        self._set_status_label(self.queue_label, f"Queue: {size}")

    def append_log(self, message: str) -> None:
        if not message or self._closing:
            return
        if hasattr(self, "log_area") and self.log_area:
            self.log_area.AppendText(f"{message}{os.linesep}")
            line_count = self.log_area.GetNumberOfLines()
            if line_count > self.MAX_LOG_LINES:
                excess = line_count - self.MAX_LOG_LINES
                remove_end = sum(self.log_area.GetLineLength(i) + 1 for i in range(excess))
                if remove_end > 0:
                    self.log_area.Remove(0, min(remove_end, self.log_area.GetLastPosition()))
        else:
            print(message)

    def load_fixed_phrases(self) -> list[str]:
        phrases: list[str] = []
        csv_path = get_config_dir() / "preset_messages.csv"
        max_phrases = int(self.config.get("ui", {}).get("max_fixed_phrases", 8))

        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle)
                for row in reader:
                    for value in row:
                        phrase = value.strip()
                        if phrase:
                            phrases.append(phrase)
                            if len(phrases) >= max_phrases:
                                return phrases
        except FileNotFoundError:
            self.append_log(f"preset csv not found: {csv_path}")
        except Exception as exc:  # noqa: BLE001
            self.append_log(f"preset csv read error: {exc}")

        return phrases

    def to_button_label(self, phrase: str) -> str:
        one_line = phrase.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ")
        max_chars = int(self.config.get("ui", {}).get("fixed_button_label_max_chars", 16))
        return one_line if len(one_line) <= max_chars else one_line[:max_chars] + "..."

    def on_close(self, event: wx.CloseEvent) -> None:
        self._closing = True
        if self.ptt_ui_timer.IsRunning():
            self.ptt_ui_timer.Stop()
        self.voice_changer.close()
        self.stop_typing_signal()
        if self.typing_timer.IsRunning():
            self.typing_timer.Stop()
        self.speech_queue.stop()
        self.tts_service.close()
        event.Skip()

    def apply_runtime_config(self, new_config: dict) -> None:
        self.config = new_config

        audio = self.config.get("audio", {})
        self.tts_service.audio_player.update_settings(
            pre_silence_sec=float(audio.get("pre_silence_sec", 0.1)),
            post_silence_sec=float(audio.get("post_silence_sec", 0.1)),
            normalize_audio=bool(audio.get("normalize_audio", True)),
            output_gain=float(audio.get("output_gain", 1.0)),
            clear_cache=True,
        )
        self.refresh_audio_device_checkboxes()

        self.tts_service.update_config(
            self.config,
            osc_service=OSCService(self.config.get("osc", {})),
            clear_cache=True,
        )
        self.refresh_model_and_voice_choices()
        self._load_tts_model_async(warmup=False)

        base_title = self.config.get("ui", {}).get("window_title", "ToraSpeech")
        self.SetTitle(base_title)

        self.voice_changer.update_settings(VoiceChangerSettings.from_config(self.config))
        self._sync_asr_ui_from_settings()
        self._refresh_asr_status_label()

        self.text_limit = self._resolve_text_limit()
        if self.text_limit is None:
            self.text_input.SetMaxLength(0)
        else:
            self.text_input.SetMaxLength(self.text_limit)
        self.update_text_count()

        self.send_osc_checkbox.SetValue(bool(self.config.get("osc", {}).get("enabled_by_default", True)))
        self.set_speech_speed_tenths(self._resolve_default_speed_tenths())

        self.refresh_fixed_phrase_buttons()

    def _resolve_text_limit(self) -> int | None:
        tts_cfg = self.config.get("tts", {})
        raw = tts_cfg.get("text_limit", 100) if isinstance(tts_cfg, dict) else 100
        try:
            limit = int(raw)
        except (TypeError, ValueError):
            return 100
        return None if limit < 1 else limit

    def update_text_count(self, char_count: int | None = None) -> None:
        if not hasattr(self, "text_count_label"):
            return
        if char_count is None:
            current = len(self.text_input.GetValue()) if hasattr(self, "text_input") else 0
        else:
            current = char_count
        if self.text_limit is None:
            self.text_count_label.SetLabel(f"文字数: {current}")
        else:
            self.text_count_label.SetLabel(f"文字数: {current}/{self.text_limit}")

    def refresh_fixed_phrase_buttons(self) -> None:
        phrases = self.load_fixed_phrases()
        max_buttons = len(getattr(self, "fixed_phrase_buttons", []))
        self.fixed_phrase_values = phrases[:max_buttons]

        for i, button in enumerate(self.fixed_phrase_buttons):
            if i < len(self.fixed_phrase_values):
                phrase = self.fixed_phrase_values[i]
                button.SetLabel(self.to_button_label(phrase))
                button.SetToolTip(phrase)
                button.Enable(True)
            else:
                button.SetLabel("(未設定)")
                button.SetToolTip("")
                button.Enable(False)

    def get_configured_audio_device_names(self) -> list[str]:
        names = []
        for name in self.config.get("audio", {}).get("device_names", []):
            if name:
                names.append(str(name))
        return names

    def refresh_audio_device_checkboxes(self) -> None:
        if not hasattr(self, "audio_device_list_sizer"):
            return

        self.audio_device_list_sizer.Clear(delete_windows=True)
        self.audio_device_checkboxes = []

        device_names = self.get_configured_audio_device_names()
        if not device_names:
            self.audio_device_list_sizer.Add(
                wx.StaticText(
                    self.audio_device_list_parent,
                    label="出力デバイス未設定（「デバイス設定...」から選択してください）",
                ),
                flag=wx.EXPAND,
            )
            self.tts_service.audio_player.device_names = []
        else:
            for device_name in device_names:
                checkbox = wx.CheckBox(self.audio_device_list_parent, label=device_name)
                checkbox.SetToolTip(device_name)
                checkbox.SetValue(True)
                checkbox.Bind(wx.EVT_CHECKBOX, self.on_audio_device_toggle)
                self.audio_device_checkboxes.append((device_name, checkbox))
                self.audio_device_list_sizer.Add(checkbox, flag=wx.EXPAND | wx.BOTTOM, border=4)

            self.update_enabled_audio_devices()

        self.audio_device_list_sizer.Layout()
        if self.audio_device_list_parent.GetSizer() is not None:
            self.audio_device_list_parent.Layout()
        if hasattr(self, "main_panel") and self.main_panel is not None:
            self.main_panel.Layout()
        self.Layout()
        best_size = self.GetBestSize()
        cur_size = self.GetSize()
        if cur_size.width < best_size.width or cur_size.height < best_size.height:
            self.SetSize((max(cur_size.width, best_size.width), max(cur_size.height, best_size.height)))

    def update_enabled_audio_devices(self) -> None:
        self.tts_service.audio_player.device_names = [
            device_name for device_name, checkbox in self.audio_device_checkboxes if checkbox.GetValue()
        ]
