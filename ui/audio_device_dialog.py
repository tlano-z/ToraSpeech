from __future__ import annotations

import threading
from dataclasses import dataclass

import wx

from services.audio_player import AudioDeviceEntry, AudioPlayer

ALL_HOSTAPIS_LABEL = "すべて"


@dataclass(frozen=True)
class _DialogRow:
    spec: str
    label: str
    hostapi_name: str | None
    available: bool


class AudioDeviceDialog(wx.Dialog):
    def __init__(self, parent: wx.Window | None, configured_device_names: list[str]) -> None:
        super().__init__(
            parent=parent,
            title="音声出力デバイス設定",
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER,
        )

        self._all_devices: list[AudioDeviceEntry] = []
        self._unresolved_specs: list[str] = []
        self._selected_specs: list[str] = []
        self._visible_rows: list[_DialogRow] = []
        self._test_in_flight = False

        self._build_ui()
        self._reload_devices(initial_configured=configured_device_names)
        self.SetMinSize((560, 420))
        self.SetSize((620, 460))
        self.CentreOnParent()

    def _build_ui(self) -> None:
        root = wx.BoxSizer(wx.VERTICAL)

        desc = wx.StaticText(
            self,
            label="音声を出力するデバイスをチェックしてください（複数選択可・通常は MME 推奨）。\n※ 未接続の仮想デバイス（Oculus 等）にチェックが入っていると再生開始が遅くなる場合があります。",
        )
        root.Add(desc, flag=wx.EXPAND | wx.ALL, border=10)

        filter_row = wx.BoxSizer(wx.HORIZONTAL)
        filter_row.Add(wx.StaticText(self, label="HostAPI:"), flag=wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, border=6)
        self.hostapi_choice = wx.Choice(self)
        self.hostapi_choice.Bind(wx.EVT_CHOICE, self._on_filter_change)
        filter_row.Add(self.hostapi_choice, proportion=1, flag=wx.EXPAND | wx.RIGHT, border=10)

        refresh_btn = wx.Button(self, label="一覧更新")
        refresh_btn.Bind(wx.EVT_BUTTON, self._on_refresh)
        filter_row.Add(refresh_btn, flag=wx.ALIGN_CENTER_VERTICAL)
        root.Add(filter_row, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=10)

        self.device_checklist = wx.CheckListBox(self)
        self.device_checklist.Bind(wx.EVT_CHECKLISTBOX, self._on_check_toggle)
        root.Add(self.device_checklist, proportion=1, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=10)

        action_row = wx.BoxSizer(wx.HORIZONTAL)
        self.summary_label = wx.StaticText(self, label="選択中: 0 台")
        action_row.Add(self.summary_label, proportion=1, flag=wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, border=10)

        self.test_button = wx.Button(self, label="チェック中をテスト再生")
        self.test_button.SetToolTip("チェックを入れた出力デバイスすべてにテスト音を再生します（未チェック時は選択中の1台）")
        self.test_button.Bind(wx.EVT_BUTTON, self._on_test_tone)
        action_row.Add(self.test_button, flag=wx.ALIGN_CENTER_VERTICAL)
        root.Add(action_row, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=6)

        self.feedback_label = wx.StaticText(self, label="")
        root.Add(self.feedback_label, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=10)

        btn_row = wx.BoxSizer(wx.HORIZONTAL)
        btn_row.AddStretchSpacer()
        ok_btn = wx.Button(self, id=wx.ID_OK, label="保存して適用")
        cancel_btn = wx.Button(self, id=wx.ID_CANCEL, label="キャンセル")
        ok_btn.SetDefault()
        btn_row.Add(ok_btn, flag=wx.RIGHT, border=10)
        btn_row.Add(cancel_btn)
        root.Add(btn_row, flag=wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, border=10)

        self.SetSizer(root)

    def _reload_devices(self, initial_configured: list[str] | None = None) -> None:
        source_names = initial_configured if initial_configured is not None else list(self._selected_specs)

        try:
            self._all_devices = AudioPlayer.list_output_devices()
        except Exception as exc:  # noqa: BLE001
            self._all_devices = []
            self.feedback_label.SetLabel(f"デバイス一覧の取得に失敗しました: {exc}")

        devices_by_index = {dev.index: dev for dev in self._all_devices}
        devices_by_spec = {dev.spec.lower(): dev for dev in self._all_devices}

        new_selected: list[str] = []
        unresolved: list[str] = []
        seen: set[str] = set()

        for raw_name in source_names:
            if not raw_name:
                continue
            matched = devices_by_spec.get(raw_name.lower())
            if matched is None:
                resolved_idx = AudioPlayer.resolve_device_index(raw_name)
                if resolved_idx is not None:
                    matched = devices_by_index.get(resolved_idx)

            if matched is not None:
                spec = matched.spec
                if spec not in seen:
                    seen.add(spec)
                    new_selected.append(spec)
            else:
                if raw_name not in seen:
                    seen.add(raw_name)
                    new_selected.append(raw_name)
                    unresolved.append(raw_name)

        self._selected_specs = new_selected
        self._unresolved_specs = unresolved

        self._populate_hostapi_choices(prefer_default=(initial_configured is not None))
        self._refresh_checklist()
        self._update_summary()

    def _populate_hostapi_choices(self, *, prefer_default: bool) -> None:
        current_selection = self.hostapi_choice.GetStringSelection()

        api_names: list[str] = []
        for dev in self._all_devices:
            if dev.hostapi_name not in api_names:
                api_names.append(dev.hostapi_name)

        # Put MME first for highest compatibility on Windows.
        api_names.sort(key=lambda name: (0 if name.upper() == "MME" else 1, name.lower()))
        choices = [*api_names, ALL_HOSTAPIS_LABEL]

        self.hostapi_choice.Clear()
        self.hostapi_choice.AppendItems(choices)

        if not prefer_default and current_selection in choices:
            self.hostapi_choice.SetStringSelection(current_selection)
            return

        selected_apis: set[str] = set()
        devices_by_spec = {dev.spec: dev for dev in self._all_devices}
        for spec in self._selected_specs:
            dev = devices_by_spec.get(spec)
            if dev is not None:
                selected_apis.add(dev.hostapi_name)

        if len(selected_apis) == 1:
            only_api = next(iter(selected_apis))
            if only_api in choices:
                self.hostapi_choice.SetStringSelection(only_api)
                return
        elif len(selected_apis) > 1 or self._unresolved_specs:
            self.hostapi_choice.SetStringSelection(ALL_HOSTAPIS_LABEL)
            return

        if "MME" in choices:
            self.hostapi_choice.SetStringSelection("MME")
        elif choices:
            self.hostapi_choice.SetSelection(0)

    def _refresh_checklist(self) -> None:
        selected_api = self.hostapi_choice.GetStringSelection()
        rows: list[_DialogRow] = []

        for dev in self._all_devices:
            if selected_api != ALL_HOSTAPIS_LABEL and dev.hostapi_name != selected_api:
                continue
            rows.append(
                _DialogRow(
                    spec=dev.spec,
                    label=dev.display_label,
                    hostapi_name=dev.hostapi_name,
                    available=True,
                )
            )

        for spec in self._unresolved_specs:
            rows.append(
                _DialogRow(
                    spec=spec,
                    label=f"{spec} (現在未検出)",
                    hostapi_name=None,
                    available=False,
                )
            )

        self._visible_rows = rows
        self.device_checklist.Clear()
        if rows:
            self.device_checklist.AppendItems([row.label for row in rows])
            selected_set = set(self._selected_specs)
            for idx, row in enumerate(rows):
                if row.spec in selected_set:
                    self.device_checklist.Check(idx, True)

    def _update_summary(self) -> None:
        self.summary_label.SetLabel(f"選択中: {len(self._selected_specs)} 台")

    def _on_filter_change(self, _event: wx.Event) -> None:
        self._refresh_checklist()

    def _on_refresh(self, _event: wx.Event) -> None:
        self.feedback_label.SetLabel("デバイス一覧を更新しました。")
        self._reload_devices(initial_configured=None)

    def _on_check_toggle(self, event: wx.CommandEvent) -> None:
        idx = event.GetInt()
        if idx < 0 or idx >= len(self._visible_rows):
            return
        row = self._visible_rows[idx]
        if self.device_checklist.IsChecked(idx):
            if row.spec not in self._selected_specs:
                self._selected_specs.append(row.spec)
        else:
            self._selected_specs = [spec for spec in self._selected_specs if spec != row.spec]
        self._update_summary()

    def _resolve_test_targets(self) -> list[_DialogRow]:
        # Prefer all checked devices (across all HostAPIs) so users can verify their checked devices before saving.
        by_spec = {dev.spec: dev for dev in self._all_devices}
        checked_targets: list[_DialogRow] = []
        for spec in self._selected_specs:
            dev = by_spec.get(spec)
            if dev is not None:
                checked_targets.append(
                    _DialogRow(
                        spec=dev.spec,
                        label=dev.display_label,
                        hostapi_name=dev.hostapi_name,
                        available=True,
                    )
                )
        if checked_targets:
            return checked_targets

        sel = self.device_checklist.GetSelection()
        if sel != wx.NOT_FOUND and 0 <= sel < len(self._visible_rows):
            row = self._visible_rows[sel]
            return [row] if row.available else []
        return []

    def _on_test_tone(self, _event: wx.Event) -> None:
        if self._test_in_flight:
            return
        targets = self._resolve_test_targets()
        if not targets:
            self.feedback_label.SetLabel("テスト再生するデバイスにチェックを入れるか選択してください。")
            return

        self._test_in_flight = True
        self.test_button.Enable(False)
        specs = [t.spec for t in targets]
        preview = specs[0] if len(specs) == 1 else f"{len(specs)} 台のデバイス"
        self.feedback_label.SetLabel(f"テスト再生中: {preview}")

        def _run() -> None:
            errors: list[str] = []
            threads: list[threading.Thread] = []
            err_lock = threading.Lock()

            def _play_one(spec: str) -> None:
                err = AudioPlayer.play_test_tone(spec)
                if err is not None:
                    with err_lock:
                        errors.append(f"{spec}: {err}")

            if len(specs) == 1:
                _play_one(specs[0])
            else:
                for spec in specs:
                    th = threading.Thread(target=_play_one, args=(spec,), daemon=True)
                    threads.append(th)
                    th.start()
                for th in threads:
                    th.join()

            wx.CallAfter(self._on_test_tone_done, specs, errors)

        threading.Thread(target=_run, name="audio-test-tone", daemon=True).start()

    def _on_test_tone_done(self, specs: list[str], errors: list[str]) -> None:
        if not self:
            return
        self._test_in_flight = False
        self.test_button.Enable(True)
        summary = specs[0] if len(specs) == 1 else f"{len(specs)} 台"
        if not errors:
            self.feedback_label.SetLabel(f"テスト再生完了: {summary}")
        else:
            self.feedback_label.SetLabel(f"テスト再生一部失敗 ({len(errors)}/{len(specs)}): {errors[0]}")

    def get_selected_device_specs(self) -> list[str]:
        return list(self._selected_specs)
