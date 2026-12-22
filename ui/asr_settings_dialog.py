from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import wx

from services.audio_input import AudioInputDeviceEntry, list_input_devices, resolve_input_device_index
from services.voice_changer import DEFAULT_PTT_KEY, PTT_KEY_VK_MAP

ALL_HOSTAPIS_LABEL = "すべて"
DEFAULT_DEVICE_LABEL = "(既定のマイク入力)"


@dataclass(frozen=True)
class _InputDeviceChoice:
    spec: str
    label: str
    is_loopback_like: bool = False


class ASRSettingsDialog(wx.Dialog):
    def __init__(self, parent: wx.Window | None, asr_config: dict[str, Any]) -> None:
        super().__init__(
            parent=parent,
            title="音声入力設定",
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER,
        )
        self._asr_config = dict(asr_config)
        self._all_devices: list[AudioInputDeviceEntry] = []
        self._visible_choices: list[_InputDeviceChoice] = []
        self._selected_spec: str = str(self._asr_config.get("input_device", "") or "")

        self._build_ui()
        self._reload_devices(initial_spec=self._selected_spec)
        self._load_values()
        self.Fit()
        best = self.GetBestSize()
        min_w = max(600, best.width)
        min_h = max(best.height + 12, 520)
        self.SetMinSize((min_w, min_h))
        self.SetSize((max(640, min_w + 20), min_h + 12))
        self.CentreOnParent()

    def _build_ui(self) -> None:
        panel = wx.Panel(self)
        root = wx.BoxSizer(wx.VERTICAL)

        # --- Microphone selection ---
        mic_box = wx.StaticBoxSizer(wx.StaticBox(panel, label="マイク入力デバイス"), wx.VERTICAL)
        mic_parent = mic_box.GetStaticBox()
        filter_row = wx.BoxSizer(wx.HORIZONTAL)
        filter_row.Add(wx.StaticText(mic_parent, label="HostAPI:"), flag=wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, border=6)
        self.hostapi_choice = wx.Choice(mic_parent)
        self.hostapi_choice.Bind(wx.EVT_CHOICE, self._on_hostapi_change)
        filter_row.Add(self.hostapi_choice, proportion=1, flag=wx.EXPAND | wx.RIGHT, border=8)

        refresh_btn = wx.Button(mic_parent, label="一覧更新")
        refresh_btn.Bind(wx.EVT_BUTTON, self._on_refresh_devices)
        filter_row.Add(refresh_btn, flag=wx.ALIGN_CENTER_VERTICAL)
        mic_box.Add(filter_row, flag=wx.EXPAND | wx.ALL, border=8)

        self.device_choice = wx.Choice(mic_parent)
        self.device_choice.Bind(wx.EVT_CHOICE, self._on_device_change)
        mic_box.Add(self.device_choice, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=8)

        self.loopback_warning = wx.StaticText(mic_parent, label="")
        self.loopback_warning.SetForegroundColour(wx.Colour(190, 60, 20))
        mic_box.Add(self.loopback_warning, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=6)

        root.Add(mic_box, flag=wx.EXPAND | wx.ALL, border=8)

        # --- Mode & behavior ---
        behavior_box = wx.StaticBoxSizer(wx.StaticBox(panel, label="認識・送信動作"), wx.VERTICAL)
        beh_parent = behavior_box.GetStaticBox()
        grid = wx.FlexGridSizer(cols=2, vgap=8, hgap=12)
        grid.AddGrowableCol(1, 1)

        grid.Add(wx.StaticText(beh_parent, label="入力モード:"), flag=wx.ALIGN_CENTER_VERTICAL)
        self.mode_choice = wx.Choice(beh_parent, choices=["自動送信 (VAD)", "PTT (キー押下)", "下書き (入力欄へ)"])
        grid.Add(self.mode_choice, flag=wx.EXPAND)

        grid.Add(wx.StaticText(beh_parent, label="PTT キー (グローバル):"), flag=wx.ALIGN_CENTER_VERTICAL)
        self._ptt_keys = list(PTT_KEY_VK_MAP.keys())
        self.ptt_key_choice = wx.Choice(beh_parent, choices=self._ptt_keys)
        grid.Add(self.ptt_key_choice, flag=wx.EXPAND)

        grid.Add(wx.StaticText(beh_parent, label="読み上げ元:"), flag=wx.ALIGN_CENTER_VERTICAL)
        self.tts_source_choice = wx.Choice(
            beh_parent,
            choices=["表示テキスト (推奨)", "カタカナ読み (誤読回避)"],
        )
        grid.Add(self.tts_source_choice, flag=wx.EXPAND)

        behavior_box.Add(grid, flag=wx.EXPAND | wx.ALL, border=8)

        chk_grid = wx.GridSizer(rows=2, cols=2, vgap=6, hgap=12)
        self.pause_playback_chk = wx.CheckBox(beh_parent, label="音声出力中はマイク入力をゲート（エコー防止）")
        self.streaming_preview_chk = wx.CheckBox(beh_parent, label="発話中の途中認識プレビュー")
        self.osc_typing_chk = wx.CheckBox(beh_parent, label="発話検知時に VRChat タイピング通知を送る")
        self.preload_chk = wx.CheckBox(beh_parent, label="起動時に音声入力モデルを先読みする")
        chk_grid.Add(self.pause_playback_chk)
        chk_grid.Add(self.streaming_preview_chk)
        chk_grid.Add(self.osc_typing_chk)
        chk_grid.Add(self.preload_chk)
        behavior_box.Add(chk_grid, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=8)

        root.Add(behavior_box, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=8)

        # --- VAD tuning ---
        vad_box = wx.StaticBoxSizer(wx.StaticBox(panel, label="VAD（発話区間検出）調整"), wx.VERTICAL)
        vad_parent = vad_box.GetStaticBox()
        vad_grid = wx.FlexGridSizer(cols=4, vgap=8, hgap=10)
        vad_grid.AddGrowableCol(1, 1)
        vad_grid.AddGrowableCol(3, 1)

        vad_grid.Add(wx.StaticText(vad_parent, label="VAD 方式:"), flag=wx.ALIGN_CENTER_VERTICAL)
        self.vad_engine_choice = wx.Choice(vad_parent, choices=["RMS (標準・軽量)", "Silero VAD (未導入時はRMS)"])
        vad_grid.Add(self.vad_engine_choice, flag=wx.EXPAND)

        vad_grid.Add(wx.StaticText(vad_parent, label="終了無音 (秒):"), flag=wx.ALIGN_CENTER_VERTICAL)
        self.silence_spin = wx.SpinCtrlDouble(vad_parent, min=0.20, max=2.00, inc=0.05)
        self.silence_spin.SetDigits(2)
        vad_grid.Add(self.silence_spin, flag=wx.EXPAND)

        vad_grid.Add(wx.StaticText(vad_parent, label="開始しきい値 (RMS):"), flag=wx.ALIGN_CENTER_VERTICAL)
        self.start_th_spin = wx.SpinCtrlDouble(vad_parent, min=0.002, max=0.500, inc=0.005)
        self.start_th_spin.SetDigits(3)
        vad_grid.Add(self.start_th_spin, flag=wx.EXPAND)

        vad_grid.Add(wx.StaticText(vad_parent, label="継続しきい値 (RMS):"), flag=wx.ALIGN_CENTER_VERTICAL)
        self.stop_th_spin = wx.SpinCtrlDouble(vad_parent, min=0.001, max=0.500, inc=0.005)
        self.stop_th_spin.SetDigits(3)
        vad_grid.Add(self.stop_th_spin, flag=wx.EXPAND)

        vad_grid.Add(wx.StaticText(vad_parent, label="入力ゲイン (倍):"), flag=wx.ALIGN_CENTER_VERTICAL)
        self.input_gain_spin = wx.SpinCtrlDouble(vad_parent, min=0.5, max=10.0, inc=0.5)
        self.input_gain_spin.SetDigits(1)
        vad_grid.Add(self.input_gain_spin, flag=wx.EXPAND)

        vad_grid.Add(wx.StaticText(vad_parent, label="長話分割 (秒):"), flag=wx.ALIGN_CENTER_VERTICAL)
        self.max_utt_spin = wx.SpinCtrlDouble(vad_parent, min=3.0, max=20.0, inc=1.0)
        self.max_utt_spin.SetDigits(1)
        vad_grid.Add(self.max_utt_spin, flag=wx.EXPAND)

        vad_grid.Add(wx.StaticText(vad_parent, label="プリロール (秒):"), flag=wx.ALIGN_CENTER_VERTICAL)
        self.preroll_spin = wx.SpinCtrlDouble(vad_parent, min=0.00, max=1.00, inc=0.05)
        self.preroll_spin.SetDigits(2)
        vad_grid.Add(self.preroll_spin, flag=wx.EXPAND)

        vad_box.Add(vad_grid, flag=wx.EXPAND | wx.ALL, border=8)
        root.Add(vad_box, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=8)

        # --- Buttons ---
        btn_row = wx.BoxSizer(wx.HORIZONTAL)
        btn_row.AddStretchSpacer()
        ok_btn = wx.Button(panel, id=wx.ID_OK, label="保存して適用")
        cancel_btn = wx.Button(panel, id=wx.ID_CANCEL, label="キャンセル")
        ok_btn.SetDefault()
        btn_row.Add(ok_btn, flag=wx.RIGHT, border=10)
        btn_row.Add(cancel_btn)
        root.Add(btn_row, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=10)

        panel.SetSizer(root)
        outer = wx.BoxSizer(wx.VERTICAL)
        outer.Add(panel, proportion=1, flag=wx.EXPAND)
        self.SetSizer(outer)

    def _reload_devices(self, *, initial_spec: str | None = None) -> None:
        target_spec = initial_spec if initial_spec is not None else self._selected_spec
        try:
            self._all_devices = list_input_devices()
        except Exception as exc:  # noqa: BLE001
            self._all_devices = []
            self.loopback_warning.SetLabel(f"入力デバイス一覧の取得に失敗しました: {exc}")

        matched_api: str | None = None
        if target_spec:
            by_spec = {dev.spec.lower(): dev for dev in self._all_devices}
            matched = by_spec.get(target_spec.lower())
            if matched is None:
                idx = resolve_input_device_index(target_spec)
                if idx is not None:
                    matched = next((d for d in self._all_devices if d.index == idx), None)
            if matched is not None:
                target_spec = matched.spec
                matched_api = matched.hostapi_name
        self._selected_spec = target_spec

        api_names: list[str] = []
        for dev in self._all_devices:
            if dev.hostapi_name not in api_names:
                api_names.append(dev.hostapi_name)
        api_names.sort(key=lambda name: (0 if name.upper() == "MME" else 1, name.lower()))
        choices = [*api_names, ALL_HOSTAPIS_LABEL]

        prev_api = self.hostapi_choice.GetStringSelection()
        self.hostapi_choice.Clear()
        self.hostapi_choice.AppendItems(choices)
        if initial_spec is None and prev_api in choices:
            self.hostapi_choice.SetStringSelection(prev_api)
        elif matched_api and matched_api in choices:
            self.hostapi_choice.SetStringSelection(matched_api)
        elif "MME" in choices:
            self.hostapi_choice.SetStringSelection("MME")
        elif choices:
            self.hostapi_choice.SetSelection(0)

        self._refresh_device_choices()

    def _refresh_device_choices(self) -> None:
        selected_api = self.hostapi_choice.GetStringSelection()
        rows: list[_InputDeviceChoice] = [_InputDeviceChoice(spec="", label=DEFAULT_DEVICE_LABEL)]

        found_selected = self._selected_spec == ""
        for dev in self._all_devices:
            if selected_api != ALL_HOSTAPIS_LABEL and dev.hostapi_name != selected_api:
                continue
            rows.append(
                _InputDeviceChoice(
                    spec=dev.spec,
                    label=dev.display_label,
                    is_loopback_like=dev.is_loopback_like,
                )
            )
            if dev.spec == self._selected_spec:
                found_selected = True

        if not found_selected and self._selected_spec:
            rows.append(
                _InputDeviceChoice(
                    spec=self._selected_spec,
                    label=f"{self._selected_spec} (現在の設定 / 別HostAPIまたは未検出)",
                    is_loopback_like=False,
                )
            )

        self._visible_choices = rows
        self.device_choice.Clear()
        self.device_choice.AppendItems([row.label for row in rows])
        sel_idx = next((i for i, row in enumerate(rows) if row.spec == self._selected_spec), 0)
        self.device_choice.SetSelection(sel_idx)
        self._update_loopback_warning()

    def _update_loopback_warning(self) -> None:
        idx = self.device_choice.GetSelection()
        if 0 <= idx < len(self._visible_choices) and self._visible_choices[idx].is_loopback_like:
            self.loopback_warning.SetLabel(
                "注意: 仮想/ループバック系入力が選択されています。音声出力を拾って無限ループする恐れがあります。"
            )
        else:
            self.loopback_warning.SetLabel("")

    def _on_hostapi_change(self, _event: wx.Event) -> None:
        self._refresh_device_choices()

    def _on_refresh_devices(self, _event: wx.Event) -> None:
        self._reload_devices(initial_spec=None)

    def _on_device_change(self, _event: wx.Event) -> None:
        idx = self.device_choice.GetSelection()
        if 0 <= idx < len(self._visible_choices):
            self._selected_spec = self._visible_choices[idx].spec
        self._update_loopback_warning()

    def _load_values(self) -> None:
        cfg = self._asr_config
        mode_map = {"auto": 0, "ptt": 1, "draft": 2}
        self.mode_choice.SetSelection(mode_map.get(str(cfg.get("mode", "auto")).lower(), 0))

        ptt_key = str(cfg.get("ptt_key", DEFAULT_PTT_KEY))
        if ptt_key in self._ptt_keys:
            self.ptt_key_choice.SetStringSelection(ptt_key)
        elif DEFAULT_PTT_KEY in self._ptt_keys:
            self.ptt_key_choice.SetStringSelection(DEFAULT_PTT_KEY)
        else:
            self.ptt_key_choice.SetSelection(0)

        tts_src = str(cfg.get("tts_text_source", "text")).lower()
        self.tts_source_choice.SetSelection(1 if tts_src == "kana" else 0)

        self.pause_playback_chk.SetValue(bool(cfg.get("pause_during_playback", False)))
        self.streaming_preview_chk.SetValue(bool(cfg.get("streaming_preview", True)))
        self.osc_typing_chk.SetValue(bool(cfg.get("send_osc_typing", True)))
        self.preload_chk.SetValue(bool(cfg.get("preload_on_startup", False)))

        vad_engine = str(cfg.get("vad_engine", "rms")).lower()
        self.vad_engine_choice.SetSelection(1 if vad_engine == "silero" else 0)

        self.silence_spin.SetValue(float(cfg.get("silence_sec", 0.55)))
        self.start_th_spin.SetValue(float(cfg.get("vad_start_threshold", 0.025)))
        self.stop_th_spin.SetValue(float(cfg.get("vad_stop_threshold", 0.015)))
        self.input_gain_spin.SetValue(float(cfg.get("input_gain", 1.0)))
        self.preroll_spin.SetValue(float(cfg.get("pre_roll_sec", 0.25)))
        self.max_utt_spin.SetValue(float(cfg.get("max_utterance_sec", 10.0)))

    def get_updated_asr_config(self) -> dict[str, Any]:
        updated = dict(self._asr_config)
        modes = ["auto", "ptt", "draft"]
        mode_idx = self.mode_choice.GetSelection()
        updated["input_device"] = self._selected_spec
        updated["mode"] = modes[mode_idx] if 0 <= mode_idx < len(modes) else "auto"
        ptt_idx = self.ptt_key_choice.GetSelection()
        updated["ptt_key"] = self._ptt_keys[ptt_idx] if 0 <= ptt_idx < len(self._ptt_keys) else DEFAULT_PTT_KEY
        updated["tts_text_source"] = "kana" if self.tts_source_choice.GetSelection() == 1 else "text"
        updated["pause_during_playback"] = bool(self.pause_playback_chk.GetValue())
        updated["streaming_preview"] = bool(self.streaming_preview_chk.GetValue())
        updated["send_osc_typing"] = bool(self.osc_typing_chk.GetValue())
        updated["preload_on_startup"] = bool(self.preload_chk.GetValue())
        updated["vad_engine"] = "silero" if self.vad_engine_choice.GetSelection() == 1 else "rms"
        start_th = round(float(self.start_th_spin.GetValue()), 4)
        stop_th = round(min(start_th, float(self.stop_th_spin.GetValue())), 4)
        updated["vad_start_threshold"] = start_th
        updated["vad_stop_threshold"] = stop_th
        updated["input_gain"] = round(float(self.input_gain_spin.GetValue()), 2)
        updated["silence_sec"] = round(float(self.silence_spin.GetValue()), 2)
        updated["pre_roll_sec"] = round(float(self.preroll_spin.GetValue()), 2)
        updated["max_utterance_sec"] = round(float(self.max_utt_spin.GetValue()), 1)
        return updated
