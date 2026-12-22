#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GUI tkinter pour le démodulateur DVB-S2.

La GUI ne duplique pas la chaîne radio/FEC : elle lance le CLI dans un
processus worker, puis affiche ses sorties.  Ainsi constellation, métadonnées
et octets sont exactement ceux produits par ``demodulate_dvbs2.py``.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Optional

import numpy as np

from dvbs2_specs import get_constellation, get_modcod, legal_frame_keys
from synthetic_signal import (
    SyntheticConfig,
    generate_synthetic_signal,
    validate_synthetic_config,
)
from demodulate_dvbs2 import (
    GOLD_PERIOD,
    HEADER_LEN,
    compute_psd,
    encode_pls,
    estimate_cyclostationary,
    estimate_psd_parameters,
    load_acquisition,
    validate_sampling_ratio as check_sampling_ratio,
)


# Fonds lisibles pour les trames du vidage.  Les DUMMY restent dans une
# famille de gris, avec une nuance différente à chaque trame consécutive.
_DUMMY_FRAME_BACKGROUNDS = ("#E6E6E6", "#CFCFCF", "#B8B8B8", "#DADADA")
_DUMMY_SYMBOL_COLORS = ("#555555", "#777777", "#999999", "#666666")
_USEFUL_SYMBOL_COLORS = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#7A5195", "#EF5675",
)
_USEFUL_FRAME_BACKGROUNDS = (
    "#DCEEFF", "#E2F5E9", "#FFF0D9", "#F3E5F5",
    "#E0F7FA", "#FCE4EC",
)


def _pls_word_hex(modcod: int, short: bool, pilots: bool) -> str:
    """Mot PLS (64,7) après entrelacement et brouillage, en hexadecimal."""
    value = 0
    for bit in encode_pls(modcod, short, pilots):
        value = (value << 1) | int(bit)
    return f"0x{value:016X}"


def _sample_frame_symbols(
    symbols: np.ndarray, frame: dict[str, Any], max_count: int,
) -> np.ndarray:
    """Échantillonne une trame sans perdre ses limites ni ses offsets."""
    if max_count <= 0 or "symbol_offset" not in frame or "symbol_count" not in frame:
        return np.asarray([], dtype=symbols.dtype)
    start = int(frame.get("symbol_offset", 0) or 0)
    count = int(frame.get("symbol_count", 0) or 0)
    available = max(0, min(count, symbols.size - start))
    take = min(available, int(max_count))
    if take <= 0:
        return np.asarray([], dtype=symbols.dtype)
    if take == count and start + count <= symbols.size:
        return symbols[start:start + count]
    indices = np.linspace(0, available - 1, take, dtype=np.int64)
    return symbols[start + indices]


class DemodulatorGUI:
    """Fenêtre principale et contrôle du processus de démodulation."""

    def __init__(self, root: tk.Tk, initial_iq: Optional[Path] = None,
                 initial_descriptor: Optional[Path] = None):
        self.root = root
        self.root.title("DVB-S2 — démodulateur")
        self.root.geometry("1500x900")
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.process: Optional[subprocess.Popen[str]] = None
        self.worker: Optional[threading.Thread] = None
        self.synthetic_worker: Optional[threading.Thread] = None
        self.synthetic_running = False
        self.running = False
        self._cancel_requested = False
        self._started_at: Optional[float] = None
        self.script = Path(__file__).with_name("demodulate_dvbs2.py")
        self.iq_path = tk.StringVar(value=str(initial_iq or ""))
        self.descriptor_path = tk.StringVar(value=str(initial_descriptor or ""))
        self.outdir = tk.StringVar(value=str(Path.cwd() / "demod_output_gui"))
        self.gold_code = tk.StringVar(value="")
        self.symbol_rate = tk.StringVar(value="")
        self.sample_rate = tk.StringVar(value="")
        self.rolloff = tk.StringVar(value="")
        self.center_offset = tk.StringVar(value="")
        self.cfo_estimate = tk.StringVar(value="")
        self.residual_cfo = tk.StringVar(value="")
        self.timing_offset = tk.StringVar(value="")
        self.no_fec = tk.BooleanVar(value=False)
        self.bch_backend = tk.StringVar(value="auto")
        self.ldpc_iterations = tk.IntVar(value=50)
        self.sps = tk.IntVar(value=8)
        self.span = tk.IntVar(value=0)  # 0 = longueur adaptative selon le roll-off
        self.pfa = tk.StringVar(value="1e-6")
        self.max_candidates = tk.IntVar(value=512)
        self.llr_scale = tk.StringVar(value="8")
        self.llr_clip = tk.StringVar(value="20")
        self.plot = tk.BooleanVar(value=False)
        self.text_outputs = tk.BooleanVar(value=True)
        self.max_symbols = tk.StringVar(value="")
        self.max_symbols_hint = tk.StringVar(
            value="Le maximum sera calculé à partir du fichier I/Q sélectionné."
        )
        self.file_symbol_count: Optional[int] = None
        self._limit_iq_path: Optional[str] = None
        self._limit_descriptor_path: Optional[str] = None

        # Onglet de génération synthétique.  Les champs numériques sont des
        # StringVar afin de pouvoir afficher une erreur de saisie dans la GUI
        # plutôt qu'une exception Tk au moment de la validation.
        self.synthetic_iq_path = tk.StringVar(
            value=str(Path.cwd() / "synthetic_signal.iq")
        )
        self.synthetic_descriptor_hint = tk.StringVar(value="")
        self.synthetic_fs = tk.StringVar(value="4000000")
        self.synthetic_rs = tk.StringVar(value="1000000")
        self.synthetic_rolloff = tk.StringVar(value="0.35")
        self.synthetic_duration = tk.StringVar(value="0.2")
        self.synthetic_pl = tk.StringVar(value="0")
        self.synthetic_modcod = tk.StringVar(value="14")
        self._synthetic_modcod_values: dict[str, int] = {}
        self.synthetic_short = tk.BooleanVar(value=False)
        self.synthetic_pilots = tk.BooleanVar(value=False)
        self.synthetic_dummy_probability = tk.StringVar(value="0.1")
        self.synthetic_content_mode = tk.StringVar(value="random")
        self.synthetic_text = tk.StringVar(value="DVB-S2")
        self.synthetic_encode_fec = tk.BooleanVar(value=True)
        self.synthetic_seed = tk.StringVar(value="0")
        self.synthetic_esn0 = tk.StringVar(value="15")
        self.synthetic_status = tk.StringVar(
            value="Configurez le signal puis lancez sa génération."
        )

        self.status = tk.StringVar(value="Sélectionnez un fichier I/Q et son descripteur JSON.")
        self.progress_text = tk.StringVar(value="En attente du traitement.")
        self.log_text = tk.StringVar(value="")
        self._build_widgets()
        self.root.after(100, self._poll_events)
        if initial_iq is None and initial_descriptor is not None:
            self._set_iq_from_descriptor(str(initial_descriptor))
        if self.iq_path.get():
            self._autodetect_descriptor()
            self._refresh_symbol_limit()

    # ------------------------------------------------------------------ widgets
    def _build_widgets(self) -> None:
        outer = ttk.Frame(self.root, padding=8)
        outer.pack(fill=tk.BOTH, expand=True)

        files = ttk.LabelFrame(outer, text="Capture", padding=6)
        files.pack(fill=tk.X)
        files.columnconfigure(1, weight=1)
        self._file_row(files, 0, "Signal I/Q", self.iq_path, self._choose_iq)
        self._file_row(files, 1, "Descripteur JSON", self.descriptor_path, self._choose_descriptor)
        actions = ttk.Frame(files)
        actions.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        self.run_button = ttk.Button(actions, text="Démoduler", command=self.start)
        self.run_button.pack(side="left", padx=4)
        self.cancel_button = ttk.Button(actions, text="Annuler", command=self.cancel, state=tk.DISABLED)
        self.cancel_button.pack(side="left", padx=4)
        ttk.Label(actions, text="Paramètres détaillés : onglet Paramètres").pack(side="right", padx=4)

        self.progress = ttk.Progressbar(outer, mode="indeterminate")
        self.progress.pack(fill=tk.X, pady=(8, 2))
        ttk.Label(outer, textvariable=self.progress_text, wraplength=1450).pack(anchor="w")
        ttk.Label(outer, textvariable=self.status, wraplength=1450).pack(anchor="w")

        notebook = ttk.Notebook(outer)
        notebook.pack(fill=tk.BOTH, expand=True, pady=(8, 4))
        self.notebook = notebook
        view_tab = ttk.Frame(notebook, padding=4)
        self.view_tab = view_tab
        synthetic_tab = self._build_synthetic_tab(notebook)
        self.synthetic_tab = synthetic_tab
        parameters_tab = self._build_parameters_tab(notebook)
        self.parameters_tab = parameters_tab
        info_tab = ttk.Frame(notebook, padding=4)
        notebook.add(view_tab, text="Vue démodulateur")
        notebook.add(synthetic_tab, text="Signal synthétique")
        notebook.add(parameters_tab, text="Paramètres")
        notebook.add(info_tab, text="Informations / journal")

        panes = ttk.PanedWindow(view_tab, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True)
        left = ttk.Frame(panes, padding=4)
        right = ttk.Frame(panes, padding=4)
        panes.add(left, weight=1)
        panes.add(right, weight=1)
        ttk.Label(left, text="Constellation synchronisée").pack(anchor="w")
        self.figure = self._make_figure()
        self.canvas = self._make_canvas(self.figure, left)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        ttk.Label(
            right, text="Octets finaux — vidage hexadécimal / ASCII (16 octets par ligne)",
        ).grid(row=0, column=0, columnspan=2, sticky="w")
        self.bytes_text = tk.Text(
            right, height=30, wrap=tk.NONE, state=tk.DISABLED,
            font=("Monospace", 9), undo=False,
        )
        yscroll = ttk.Scrollbar(right, orient=tk.VERTICAL, command=self.bytes_text.yview)
        xscroll = ttk.Scrollbar(right, orient=tk.HORIZONTAL, command=self.bytes_text.xview)
        self.bytes_text.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.bytes_text.grid(row=1, column=0, sticky="nsew")
        yscroll.grid(row=1, column=1, sticky="ns")
        xscroll.grid(row=2, column=0, sticky="ew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        info_panes = ttk.PanedWindow(info_tab, orient=tk.HORIZONTAL)
        info_panes.pack(fill=tk.BOTH, expand=True)
        metadata_frame = ttk.LabelFrame(info_panes, text="Paramètres de démodulation / PLS", padding=5)
        log_frame = ttk.LabelFrame(info_panes, text="Journal", padding=5)
        info_panes.add(metadata_frame, weight=1)
        info_panes.add(log_frame, weight=1)
        self.metadata_text = tk.Text(metadata_frame, height=12, width=70, wrap=tk.W, state=tk.DISABLED)
        self.metadata_text.pack(fill=tk.BOTH, expand=True)
        self.log = tk.Text(log_frame, height=12, width=70, wrap=tk.W, state=tk.DISABLED)
        self.log.pack(fill=tk.BOTH, expand=True)

    def _build_synthetic_tab(self, notebook: ttk.Notebook) -> ttk.Frame:
        """Construit l'onglet de génération d'une capture DVB-S2 synthétique."""
        tab = ttk.Frame(notebook, padding=8)
        tab.columnconfigure(0, weight=1)

        files = ttk.LabelFrame(tab, text="Fichiers générés", padding=6)
        files.pack(fill=tk.X)
        files.columnconfigure(1, weight=1)
        ttk.Label(files, text="Fichier I/Q de sortie").grid(
            row=0, column=0, sticky="w", padx=(0, 6), pady=2,
        )
        ttk.Entry(files, textvariable=self.synthetic_iq_path).grid(
            row=0, column=1, sticky="ew", pady=2,
        )
        ttk.Button(
            files, text="Parcourir…", command=self._choose_synthetic_iq,
        ).grid(row=0, column=2, sticky="e", padx=(6, 0), pady=2)
        ttk.Label(
            files, textvariable=self.synthetic_descriptor_hint,
            wraplength=1400,
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=2)

        radio = ttk.LabelFrame(tab, text="Paramètres du signal", padding=6)
        radio.pack(fill=tk.X, pady=(8, 0))
        fields = (
            ("Fs (Éch/s)", self.synthetic_fs, 0, 0),
            ("Rs (sym/s)", self.synthetic_rs, 0, 2),
            ("Roll-off", self.synthetic_rolloff, 1, 0),
            ("Durée (s)", self.synthetic_duration, 1, 2),
            ("PL / Gold", self.synthetic_pl, 2, 0),
            ("Probabilité DUMMY", self.synthetic_dummy_probability, 3, 0),
            ("Graine aléatoire", self.synthetic_seed, 3, 2),
            ("Es/N0 (dB)", self.synthetic_esn0, 4, 0),
        )
        for label, variable, row, column in fields:
            ttk.Label(radio, text=label).grid(
                row=row, column=column, sticky="w", padx=(0, 6), pady=2,
            )
            ttk.Entry(radio, textvariable=variable, width=18).grid(
                row=row, column=column + 1, sticky="ew", padx=(0, 18), pady=2,
            )
        ttk.Label(radio, text="MODCOD / PLS").grid(
            row=2, column=2, sticky="w", padx=(0, 6), pady=2,
        )
        self.synthetic_modcod_menu = ttk.Combobox(
            radio, textvariable=self.synthetic_modcod, state="readonly", width=58,
        )
        self.synthetic_modcod_menu.grid(
            row=2, column=3, sticky="ew", padx=(0, 18), pady=2,
        )
        radio.columnconfigure(1, weight=1)
        radio.columnconfigure(3, weight=1)
        ttk.Checkbutton(
            radio, text="FEC court (sinon normal)", variable=self.synthetic_short,
            command=self._update_synthetic_modcod_menu,
        ).grid(row=5, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Checkbutton(
            radio, text="Pilotes", variable=self.synthetic_pilots,
            command=self._update_synthetic_modcod_menu,
        ).grid(row=5, column=2, columnspan=2, sticky="w", pady=2)
        ttk.Checkbutton(
            radio, text="Encoder BCH/LDPC avec AFF3CT (sinon bits directs)",
            variable=self.synthetic_encode_fec,
        ).grid(row=6, column=0, columnspan=4, sticky="w", pady=2)

        content = ttk.LabelFrame(tab, text="Contenu des trames utiles", padding=6)
        content.pack(fill=tk.X, pady=(8, 0))
        ttk.Radiobutton(
            content, text="Aléatoire", value="random",
            variable=self.synthetic_content_mode,
            command=self._update_synthetic_content_state,
        ).grid(row=0, column=0, sticky="w", padx=(0, 18), pady=2)
        ttk.Radiobutton(
            content, text="Compteur sur 1 octet", value="counter",
            variable=self.synthetic_content_mode,
            command=self._update_synthetic_content_state,
        ).grid(row=0, column=1, sticky="w", padx=(0, 18), pady=2)
        ttk.Radiobutton(
            content, text="Chaîne répétée", value="text",
            variable=self.synthetic_content_mode,
            command=self._update_synthetic_content_state,
        ).grid(row=0, column=2, sticky="w", pady=2)
        ttk.Label(content, text="Caractères (UTF-8)").grid(
            row=1, column=0, sticky="w", padx=(0, 6), pady=2,
        )
        self.synthetic_text_entry = ttk.Entry(
            content, textvariable=self.synthetic_text, width=60,
        )
        self.synthetic_text_entry.grid(
            row=1, column=1, columnspan=2, sticky="ew", pady=2,
        )
        content.columnconfigure(1, weight=1)
        content.columnconfigure(2, weight=1)

        actions = ttk.Frame(tab)
        actions.pack(fill=tk.X, pady=(10, 4))
        self.synthetic_generate_button = ttk.Button(
            actions, text="Générer le signal", command=self.start_synthetic_generation,
        )
        self.synthetic_generate_button.pack(side="left", padx=(0, 8))
        self.synthetic_progress = ttk.Progressbar(
            actions, mode="indeterminate", length=240,
        )
        self.synthetic_progress.pack(side="left", padx=4)
        ttk.Label(
            tab, textvariable=self.synthetic_status, wraplength=1450,
        ).pack(anchor="w", pady=(2, 0))

        self.synthetic_iq_path.trace_add(
            "write", lambda *_: self._update_synthetic_descriptor_hint()
        )
        self._update_synthetic_descriptor_hint()
        self._update_synthetic_content_state()
        self._update_synthetic_modcod_menu()
        return tab

    def _update_synthetic_descriptor_hint(self) -> None:
        raw = self.synthetic_iq_path.get().strip()
        if not raw:
            self.synthetic_descriptor_hint.set("Le descripteur sera écrit à côté du I/Q.")
            return
        path = Path(raw).expanduser()
        self.synthetic_descriptor_hint.set(
            f"Descripteur associé : {path}.json — le champ I/Q sera rechargé automatiquement."
        )

    @staticmethod
    def _synthetic_pls_label(modcod: int, short: bool, pilots: bool) -> str:
        spec = get_modcod(modcod)
        return (
            f"{modcod}D — {spec.name} — {spec.bits_per_symbol} bits/sym — "
            f"FEC {'courte' if short else 'normale'} — "
            f"{'avec pilotes' if pilots else 'sans pilotes'} — "
            f"PLS {_pls_word_hex(modcod, short, pilots)}"
        )

    def _synthetic_modcod_number(self) -> int:
        raw = self.synthetic_modcod.get().strip()
        if raw in self._synthetic_modcod_values:
            return self._synthetic_modcod_values[raw]
        try:
            return int(raw)
        except ValueError:
            # Compatibilité avec une valeur numérique saisie par programme.
            return int(raw.split("D", 1)[0].strip())

    def _update_synthetic_modcod_menu(self) -> None:
        short = bool(self.synthetic_short.get())
        pilots = bool(self.synthetic_pilots.get())
        selected = self._synthetic_modcod_number()
        valid = sorted({
            key[0] for key in legal_frame_keys()
            if key[0] > 0 and key[1] == int(short) and key[2] == int(pilots)
        })
        if selected not in valid:
            selected = valid[0]
        labels: list[str] = []
        values: dict[str, int] = {}
        for modcod in valid:
            label = self._synthetic_pls_label(modcod, short, pilots)
            labels.append(label)
            values[label] = modcod
        self._synthetic_modcod_values = values
        self.synthetic_modcod_menu.configure(values=labels)
        self.synthetic_modcod.set(
            next(label for label in labels if values[label] == selected)
        )

    def _update_synthetic_content_state(self) -> None:
        state = tk.NORMAL if self.synthetic_content_mode.get() == "text" else tk.DISABLED
        self.synthetic_text_entry.configure(state=state)

    def _choose_synthetic_iq(self) -> None:
        name = filedialog.asksaveasfilename(
            title="Fichier I/Q synthétique",
            defaultextension=".iq",
            filetypes=(("I/Q", "*.iq"), ("Tous", "*")),
            initialfile=Path(self.synthetic_iq_path.get()).name or "synthetic_signal.iq",
        )
        if name:
            self.synthetic_iq_path.set(name)

    @staticmethod
    def _synthetic_float(variable: tk.StringVar, label: str) -> float:
        raw = variable.get().strip()
        try:
            value = float(raw)
        except ValueError as error:
            raise ValueError(f"{label} doit être un nombre.") from error
        if not math.isfinite(value):
            raise ValueError(f"{label} doit être fini.")
        return value

    @staticmethod
    def _synthetic_int(variable: tk.StringVar, label: str) -> int:
        raw = variable.get().strip()
        try:
            return int(raw)
        except ValueError as error:
            raise ValueError(f"{label} doit être un entier.") from error

    def _synthetic_config_from_widgets(self) -> tuple[SyntheticConfig, Path]:
        raw_output = self.synthetic_iq_path.get().strip()
        if not raw_output:
            raise ValueError("Choisissez un fichier I/Q de sortie.")
        output = Path(raw_output).expanduser()
        if output.exists() and output.is_dir():
            raise ValueError("Le chemin de sortie I/Q désigne un répertoire.")
        seed = self._synthetic_int(self.synthetic_seed, "La graine aléatoire")
        if seed < 0:
            raise ValueError("La graine aléatoire doit être positive ou nulle.")
        config = SyntheticConfig(
            fs=self._synthetic_float(self.synthetic_fs, "Fs"),
            rs=self._synthetic_float(self.synthetic_rs, "Rs"),
            rolloff=self._synthetic_float(self.synthetic_rolloff, "Le roll-off"),
            duration=self._synthetic_float(self.synthetic_duration, "La durée"),
            pl=self._synthetic_int(self.synthetic_pl, "PL / Gold"),
            modcod=self._synthetic_modcod_number(),
            short=bool(self.synthetic_short.get()),
            pilots=bool(self.synthetic_pilots.get()),
            dummy_probability=self._synthetic_float(
                self.synthetic_dummy_probability, "La probabilité DUMMY",
            ),
            content_mode=self.synthetic_content_mode.get(),
            text=self.synthetic_text.get(),
            encode_fec=bool(self.synthetic_encode_fec.get()),
            seed=seed,
            esn0_db=self._synthetic_float(self.synthetic_esn0, "Es/N0"),
        )
        validate_synthetic_config(config)
        return config, output

    def start_synthetic_generation(self) -> None:
        if self.synthetic_running:
            return
        if self.running:
            messagebox.showinfo(
                "Génération synthétique",
                "Attendez la fin de la démodulation en cours.",
            )
            return
        try:
            config, output = self._synthetic_config_from_widgets()
        except (ValueError, tk.TclError) as error:
            messagebox.showerror("Paramètres synthétiques", str(error))
            return
        self.synthetic_running = True
        self.synthetic_generate_button.configure(state=tk.DISABLED)
        self.synthetic_progress.start(12)
        self.synthetic_status.set(f"Génération de {output}…")
        self._append_log(f"Génération synthétique : {config} -> {output}")
        self.synthetic_worker = threading.Thread(
            target=self._synthetic_worker, args=(config, output), daemon=True,
        )
        self.synthetic_worker.start()

    def _synthetic_worker(self, config: SyntheticConfig, output: Path) -> None:
        try:
            result = generate_synthetic_signal(config, output)
        except Exception as error:  # le thread ne doit pas rester bloqué
            self.events.put(("synthetic_error", {"error": str(error)}))
        else:
            self.events.put(("synthetic_done", result))

    def _finish_synthetic_success(self, result: dict[str, Any]) -> None:
        self.synthetic_running = False
        self.synthetic_progress.stop()
        self.synthetic_generate_button.configure(state=tk.NORMAL)
        self.iq_path.set(result["iq_path"])
        self.descriptor_path.set(result["descriptor_path"])
        self._limit_iq_path = None
        self._limit_descriptor_path = None
        self._clear_radio_parameters()
        self.gold_code.set("")
        self._refresh_symbol_limit()
        for variable, key in (
            (self.sample_rate, "fs"),
            (self.symbol_rate, "rs"),
            (self.rolloff, "rolloff"),
        ):
            variable.set(str(result[key]))
        self.center_offset.set("0" if result["cfo_hz"] == 0 else "")
        self.cfo_estimate.set(str(result["cfo_hz"]))
        self.residual_cfo.set("")
        # Le calage tiré est une information de génération, pas une correction
        # forcée : le démodulateur doit le retrouver par acquisition.
        self.timing_offset.set("")
        self.gold_code.set(str(result["pl"]))
        self.synthetic_esn0.set(str(result["esn0_db"]))
        self.no_fec.set(not bool(result["encode_fec"]))
        message = (
            f"Signal généré : {result['n_samples']} samples, "
            f"{result['frames_generated']} trames, "
            f"{result['complete_useful_frames']} trames utiles complètes ; "
            f"calage {result['timing_offset_s']:.6g} s, "
            f"CFO {result['cfo_hz']:.6g} Hz, Es/N0 {result['esn0_db']:.6g} dB."
        )
        self.synthetic_status.set(message)
        self.status.set("Capture synthétique chargée dans le démodulateur.")
        self._append_log(message + "\n" + json.dumps(result, ensure_ascii=False))
        self.notebook.select(self.view_tab)

    def _finish_synthetic_error(self, payload: dict[str, Any]) -> None:
        error = str(payload.get("error", "Erreur inconnue"))
        self.synthetic_running = False
        self.synthetic_progress.stop()
        self.synthetic_generate_button.configure(state=tk.NORMAL)
        self.synthetic_status.set("Échec de la génération — voir le journal.")
        self._append_log("Erreur de génération synthétique : " + error)
        messagebox.showerror("Génération synthétique", error)

    def _build_parameters_tab(self, notebook: ttk.Notebook) -> ttk.Frame:
        """Construit les paramètres regroupés selon les étapes du traitement."""
        tab = ttk.Frame(notebook, padding=4)
        canvas = tk.Canvas(tab, highlightthickness=0)
        scrollbar = ttk.Scrollbar(tab, orient=tk.VERTICAL, command=canvas.yview)
        content = ttk.Frame(canvas)
        window = canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        canvas.bind(
            "<MouseWheel>",
            lambda event: canvas.yview_scroll(-1 if event.delta > 0 else 1, "units"),
        )

        def section(title: str) -> ttk.LabelFrame:
            frame = ttk.LabelFrame(content, text=title, padding=6)
            frame.pack(fill=tk.X, pady=(0, 6))
            return frame

        step1 = section("Étape 1 — Lecture I/Q")
        ttk.Label(step1, text="Nb symboles à traiter").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
        self._max_symbols_validate = self.root.register(self._validate_max_symbols)
        self.max_symbols_entry = ttk.Entry(
            step1, textvariable=self.max_symbols, width=16,
            validate="key", validatecommand=(self._max_symbols_validate, "%P"),
        )
        self.max_symbols_entry.grid(row=0, column=1, sticky="w", pady=2)
        ttk.Button(step1, text="Recalculer", command=self._refresh_symbol_limit).grid(row=0, column=2, sticky="e", pady=2)
        ttk.Label(step1, textvariable=self.max_symbols_hint, wraplength=850).grid(
            row=1, column=0, columnspan=3, sticky="w", pady=2,
        )

        step2 = section("Étape 2 — Estimation spectrale")
        self._parameter_row(step2, 0, "Rs (sym/s)", self.symbol_rate)
        self._parameter_row(step2, 1, "Fs (Éch/s)", self.sample_rate)
        self._parameter_row(step2, 2, "Roll-off", self.rolloff)
        self._parameter_row(step2, 3, "Centre grossier (Hz)", self.center_offset)
        self._parameter_row(step2, 4, "Calage (s)", self.timing_offset)

        step3 = section("Étape 3 — Filtrage adapté SRRC")
        self._parameter_row(step3, 0, "Échantillons/symbole (sps)", self.sps)
        self._parameter_row(step3, 1, "Demi-longueur filtre (0 = auto)", self.span)

        step4 = section("Étape 4 — Acquisition SOF/PLS/CFO")
        self._parameter_row(step4, 0, "Pfa SOF", self.pfa)
        self._parameter_row(step4, 1, "Candidats max", self.max_candidates)
        self._parameter_row(step4, 2, "CFO estimé (Hz)", self.cfo_estimate, readonly=True)
        self._parameter_row(step4, 3, "CFO résiduel (Hz)", self.residual_cfo, readonly=True)

        step5 = section("Étape 5 — Gold et synchronisation")
        self._parameter_row(step5, 0, "Code Gold (vide = auto)", self.gold_code)

        step6 = section("Étape 6 — Démappage / LLR")
        self._parameter_row(step6, 0, "Échelle LLR", self.llr_scale)
        self._parameter_row(step6, 1, "Limitation LLR", self.llr_clip)

        step7 = section("Étape 7 — FEC LDPC/BCH")
        self._parameter_row(step7, 0, "Itérations LDPC", self.ldpc_iterations)
        ttk.Label(step7, text="Backend BCH").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Combobox(
            step7, textvariable=self.bch_backend, values=("auto", "python", "aff3ct"),
            state="readonly", width=12,
        ).grid(row=1, column=1, sticky="ew", pady=2)
        ttk.Checkbutton(
            step7, text="Arrêter au démappage (--no-fec)", variable=self.no_fec,
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=2)

        step8 = section("Étape 8 — Sorties")
        ttk.Label(step8, text="Répertoire de sortie").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(step8, textvariable=self.outdir).grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Button(step8, text="Parcourir…", command=self._choose_outdir).grid(row=0, column=2, sticky="e", pady=2)
        ttk.Checkbutton(
            step8, text="Générer constellation.png (--plot)", variable=self.plot,
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Checkbutton(
            step8, text="Écrire les dumps bits/flux texte",
            variable=self.text_outputs,
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=2)
        return tab

    @staticmethod
    def _parameter_row(
        parent: ttk.Frame, row: int, label: str, variable, width: int = 18,
        readonly: bool = False,
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 6), pady=2)
        ttk.Entry(
            parent, textvariable=variable, width=width,
            state="readonly" if readonly else "normal",
        ).grid(row=row, column=1, sticky="ew", pady=2)
        parent.columnconfigure(1, weight=1)

    @staticmethod
    def _file_row(parent: ttk.Frame, row: int, label: str, variable: tk.StringVar, command) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 4))
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=4)
        ttk.Button(parent, text="Parcourir…", command=command).grid(row=row, column=2, sticky="e")

    @staticmethod
    def _make_figure():
        from matplotlib.figure import Figure
        figure = Figure(figsize=(5, 5), dpi=100)
        figure.subplots_adjust(left=0.10, right=0.72, bottom=0.12, top=0.90)
        return figure

    @staticmethod
    def _make_canvas(figure, parent):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        return FigureCanvasTkAgg(figure, master=parent)

    @staticmethod
    def _set_iq_legend(axis) -> None:
        """Place une légende externe courte, sans masquer la constellation."""
        from matplotlib.lines import Line2D

        handles, labels = axis.get_legend_handles_labels()
        unique_handles = []
        unique_labels = []
        seen = set()
        for handle, label in zip(handles, labels):
            label = str(label)
            if not label or label.startswith("_") or label in seen:
                continue
            seen.add(label)
            unique_handles.append(handle)
            unique_labels.append(label)
        if not unique_labels:
            return
        max_entries = 6
        if len(unique_labels) > max_entries:
            hidden = len(unique_labels) - max_entries + 1
            unique_handles = unique_handles[:max_entries - 1]
            unique_labels = unique_labels[:max_entries - 1]
            unique_handles.append(Line2D(
                [], [], color="gray", marker="+", linestyle="None", markersize=6,
            ))
            unique_labels.append(f"+ {hidden} autres")
        axis.figure.subplots_adjust(right=0.72)
        axis.legend(
            unique_handles, unique_labels,
            loc="upper left", bbox_to_anchor=(1.02, 1.0),
            fontsize=7, frameon=False, borderaxespad=0.0,
            handlelength=1.4, labelspacing=0.3,
        )

    # ------------------------------------------------------------------ file dialogs
    def _set_iq_from_descriptor(self, descriptor_name: str) -> bool:
        """Renseigne le I/Q à partir de ``iq_file`` ou ``signal_file`` du JSON."""
        if not descriptor_name.strip():
            return False
        descriptor = Path(descriptor_name).expanduser()
        try:
            data = json.loads(descriptor.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return False
        if not isinstance(data, dict):
            return False
        for key in ("iq_file", "signal_file"):
            value = data.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            iq = Path(value.strip()).expanduser()
            if not iq.is_absolute():
                iq = descriptor.parent / iq
            self.iq_path.set(str(iq))
            return True
        return False

    def _choose_iq(self) -> None:
        name = filedialog.askopenfilename(title="Fichier I/Q", filetypes=(("I/Q", "*.iq"), ("Tous", "*")))
        if name:
            self.iq_path.set(name)
            self._autodetect_descriptor()
            self._refresh_symbol_limit()

    def _choose_descriptor(self) -> None:
        name = filedialog.askopenfilename(title="Descripteur JSON", filetypes=(("JSON", "*.json"), ("Tous", "*")))
        if name:
            self.descriptor_path.set(name)
            self._set_iq_from_descriptor(name)
            if self.iq_path.get():
                self._refresh_symbol_limit()

    def _choose_outdir(self) -> None:
        name = filedialog.askdirectory(title="Répertoire de sortie")
        if name:
            self.outdir.set(name)

    @staticmethod
    def _validate_sampling_ratio(fs: float, symbol_rate: float) -> float:
        return check_sampling_ratio(fs, symbol_rate)

    def _fs_for_file(self, acquisition) -> float:
        """Fs forcée dans la GUI, ou Fs du descripteur si le champ est vide."""
        raw = self.sample_rate.get().strip()
        if not raw:
            return float(acquisition.fs)
        try:
            value = float(raw)
        except ValueError as error:
            raise ValueError("La fréquence d'échantillonnage Fs doit être numérique.") from error
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("La fréquence d'échantillonnage Fs doit être positive.")
        return value

    def _symbol_rate_for_file(self, acquisition) -> float:
        """Rs forcé, Rs du descripteur, ou estimation sur un préfixe borné."""
        fs = self._fs_for_file(acquisition)
        forced = self.symbol_rate.get().strip()
        if forced:
            try:
                value = float(forced)
            except ValueError as error:
                raise ValueError("Le rythme symbole forcé doit être numérique.") from error
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("Le rythme symbole forcé doit être positif.")
            return self._validate_sampling_ratio(fs, value)
        for key in ("symbol_rate_hz", "symbol_rate", "rs_hz", "requested_symbol_rate_hz"):
            if acquisition.descriptor.get(key) is not None:
                try:
                    value = float(acquisition.descriptor[key])
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Champ {key} du descripteur invalide.") from error
                if math.isfinite(value) and value > 0.0:
                    return self._validate_sampling_ratio(fs, value)
        iq = acquisition.iq[:1_000_000]
        bandwidth = float(acquisition.descriptor.get("bandwidth_hz") or min(fs, 4.0e6))
        bandwidth = min(max(bandwidth, 1.0), fs)
        f, psd = compute_psd(iq, fs)
        psd_parameters = estimate_psd_parameters(f, psd, bandwidth)
        coarse_rate = float(psd_parameters["symbol_rate_hz"])
        cyclo = estimate_cyclostationary(iq, fs, coarse_rate)
        if cyclo.get("success") and cyclo.get("prominence_db", -math.inf) >= 10.0:
            return self._validate_sampling_ratio(fs, float(cyclo["symbol_rate_hz"]))
        return self._validate_sampling_ratio(fs, coarse_rate)

    def _validate_max_symbols(self, proposed: str) -> bool:
        """Autorise la saisie d'un entier positif borné par le fichier courant."""
        if proposed == "":
            return True  # permet d'effacer puis de retaper la valeur
        if not proposed.isdigit():
            return False
        try:
            value = int(proposed)
        except ValueError:
            return False
        if value <= 0:
            return False
        return self.file_symbol_count is None or value <= self.file_symbol_count

    def _clear_radio_parameters(self) -> None:
        """Efface les paramètres radio avant de changer de capture."""
        for variable in (
            self.symbol_rate, self.sample_rate, self.rolloff, self.center_offset,
            self.cfo_estimate, self.residual_cfo, self.timing_offset,
        ):
            variable.set("")

    def _refresh_symbol_limit(self) -> None:
        """Met à jour la valeur par défaut et le maximum pour le fichier courant."""
        iq = self.iq_path.get().strip()
        descriptor = self.descriptor_path.get().strip() or (iq + ".json" if iq else "")
        changed_capture = self._limit_iq_path != iq or self._limit_descriptor_path != descriptor
        if changed_capture:
            self._clear_radio_parameters()
            self.gold_code.set("")
        self._limit_iq_path = iq or None
        self._limit_descriptor_path = descriptor or None
        self.file_symbol_count = None
        if not iq:
            self.max_symbols.set("")
            self.max_symbols_hint.set("Sélectionnez un fichier I/Q pour calculer le nombre de symboles.")
            return
        try:
            acquisition = load_acquisition(Path(iq), Path(descriptor))
            if changed_capture:
                # Un descripteur auto-suffisant (notamment celui du générateur
                # synthétique) renseigne les champs vides.  Un recalcul sur le
                # même fichier ne remplace pas une valeur forcée par l'utilisateur.
                for variable, keys in (
                    (self.symbol_rate, ("symbol_rate_hz", "symbol_rate", "rs_hz", "requested_symbol_rate_hz")),
                    (self.rolloff, ("rolloff",)),
                    (self.center_offset, ("baseband_center_offset_hz", "center_offset_hz")),
                    (self.timing_offset, ("timing_offset_s",)),
                ):
                    if variable.get().strip():
                        continue
                    for key in keys:
                        if acquisition.descriptor.get(key) is not None:
                            variable.set(str(acquisition.descriptor[key]))
                            break
                if not self.gold_code.get().strip() and acquisition.descriptor.get("gold_code") is not None:
                    self.gold_code.set(str(acquisition.descriptor["gold_code"]))
            if not self.sample_rate.get().strip():
                self.sample_rate.set(str(acquisition.fs))
            fs = self._fs_for_file(acquisition)
            symbol_rate = self._symbol_rate_for_file(acquisition)
            if not math.isfinite(symbol_rate) or symbol_rate <= 0.0:
                raise ValueError("Le rythme symbole estimé est invalide.")
            # Les samples I/Q ne sont pas des symboles : on convertit la
            # durée en symboles.  ceil évite de tronquer le dernier symbole
            # à cause d'une estimation de Rs légèrement inférieure au réel.
            count = int(math.ceil(acquisition.iq.size * symbol_rate / fs))
            if count < 1:
                raise ValueError("Le fichier ne contient aucun symbole complet.")
            self.file_symbol_count = count
            self.max_symbols.set(str(count))
            self.max_symbols_hint.set(
                f"Maximum : {count} symboles ; Fs = {fs:.3f} Éch/s ; Rs = {symbol_rate:.3f} sym/s."
            )
        except Exception as error:
            self.max_symbols.set("")
            self.max_symbols_hint.set(
                f"Impossible de calculer le nombre de symboles : {error}"
            )

    def _autodetect_descriptor(self) -> None:
        iq = self.iq_path.get().strip()
        descriptor = self.descriptor_path.get().strip()
        if iq and not descriptor:
            candidate = Path(iq + ".json")
            if candidate.exists():
                self.descriptor_path.set(str(candidate))
        elif descriptor and not iq:
            self._set_iq_from_descriptor(descriptor)

    # ------------------------------------------------------------------ process control
    def _command(self) -> list[str]:
        iq = self.iq_path.get().strip()
        if not iq:
            raise ValueError("Choisissez un fichier I/Q.")
        descriptor = self.descriptor_path.get().strip() or iq + ".json"
        if self._limit_iq_path != iq or self._limit_descriptor_path != descriptor:
            self._refresh_symbol_limit()
        if not self.sample_rate.get().strip():
            self._refresh_symbol_limit()
        raw_limit = self.max_symbols.get().strip()
        if not raw_limit:
            raise ValueError(
                self.max_symbols_hint.get()
                or "Calculez le nombre de symboles du fichier I/Q."
            )
        try:
            limit = int(raw_limit)
        except ValueError as error:
            raise ValueError("Le nombre de symboles doit être un entier positif.") from error
        if limit <= 0:
            raise ValueError("Le nombre de symboles doit être un entier positif.")
        if limit < HEADER_LEN:
            raise ValueError(f"Il faut au moins {HEADER_LEN} symboles pour un PLHEADER.")
        if self.file_symbol_count is None:
            raise ValueError("Le nombre maximal de symboles du fichier est inconnu.")
        if limit > self.file_symbol_count:
            raise ValueError(
                f"Le maximum autorisé est {self.file_symbol_count} symboles "
                "pour le fichier I/Q sélectionné."
            )
        command = [
            sys.executable, str(self.script), iq,
            "--descriptor", descriptor, "--outdir", self.outdir.get().strip(),
            "--bch-backend", self.bch_backend.get(),
            "--ldpc-iterations", str(self.ldpc_iterations.get()),
            "--max-symbols", str(limit),
        ]
        gold = self.gold_code.get().strip()
        if gold:
            try:
                gold_value = int(gold)
            except ValueError as error:
                raise ValueError("Le code Gold doit être un entier.") from error
            if not 0 <= gold_value < GOLD_PERIOD:
                raise ValueError(f"Le code Gold doit être dans [0, {GOLD_PERIOD - 1}].")
            command.extend(("--gold-code", str(gold_value)))
        else:
            # Un champ Gold vide demande toujours la déduction automatique,
            # même si le JSON synthétique contient sa valeur de génération.
            command.append("--auto-gold")
        for option, value in (
            ("--symbol-rate-hz", self.symbol_rate.get()),
            ("--sample-rate-hz", self.sample_rate.get()),
            ("--rolloff", self.rolloff.get()),
            ("--center-offset-hz", self.center_offset.get()),
            ("--timing-offset-s", self.timing_offset.get()),
            ("--sps", str(self.sps.get())),
            ("--span", str(self.span.get())),
            ("--pfa", self.pfa.get()),
            ("--max-candidates", str(self.max_candidates.get())),
            ("--llr-scale", self.llr_scale.get()),
            ("--llr-clip", self.llr_clip.get()),
        ):
            if value.strip():
                command.extend((option, value.strip()))
        if self.no_fec.get():
            command.append("--no-fec")
        if self.plot.get():
            command.append("--plot")
        if not self.text_outputs.get():
            command.append("--no-text-outputs")
        return command

    def start(self) -> None:
        if self.running:
            return
        if self.synthetic_running:
            messagebox.showinfo(
                "Démodulation",
                "Attendez la fin de la génération du signal synthétique.",
            )
            return
        self._autodetect_descriptor()
        try:
            command = self._command()
        except (ValueError, tk.TclError) as error:
            messagebox.showerror("Paramètres", str(error))
            return
        self.running = True
        self._cancel_requested = False
        self._started_at = time.monotonic()
        self.process = None
        self.run_button.configure(state=tk.DISABLED)
        self.cancel_button.configure(state=tk.NORMAL)
        self.progress.configure(mode="indeterminate", maximum=100, value=0)
        self.progress_text.set("Initialisation du traitement…")
        self.progress.start(12)
        self.status.set("Démodulation en cours… 0 s")
        self._append_log(" ".join(command))
        self.worker = threading.Thread(target=self._worker, args=(command,), daemon=True)
        self.worker.start()

    def _read_output(self, stream, name: str, output_parts: dict[str, list[str]], lock: threading.Lock) -> None:
        """Lit un flux sans bloquer et transmet les événements PROGRESS."""
        try:
            for line in stream:
                if line.startswith("PROGRESS "):
                    try:
                        payload = json.loads(line[len("PROGRESS "):])
                        if isinstance(payload, dict) and all(
                            key in payload for key in ("step", "total", "label")
                        ):
                            self.events.put(("progress", payload))
                    except (json.JSONDecodeError, TypeError, ValueError):
                        pass
                    continue
                with lock:
                    output_parts[name].append(line)
        except Exception as error:
            with lock:
                output_parts["stderr"].append(f"\nLecture de {name} : {error}\n")
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _worker(self, command: list[str]) -> None:
        process: Optional[subprocess.Popen[str]] = None
        output_parts: dict[str, list[str]] = {"stdout": [], "stderr": []}
        lock = threading.Lock()
        readers: list[threading.Thread] = []
        try:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
            )
            self.process = process
            readers = [
                threading.Thread(
                    target=self._read_output,
                    args=(process.stdout, "stdout", output_parts, lock),
                    daemon=True,
                ),
                threading.Thread(
                    target=self._read_output,
                    args=(process.stderr, "stderr", output_parts, lock),
                    daemon=True,
                ),
            ]
            for reader in readers:
                reader.start()
            if self._cancel_requested and process.poll() is None:
                process.terminate()
            while True:
                try:
                    returncode = process.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    if not self._cancel_requested:
                        continue
                    # Un décodeur natif peut ne pas réagir à SIGTERM.
                    if process.poll() is None:
                        process.terminate()
                    try:
                        returncode = process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        returncode = process.wait()
                    break
            for reader in readers:
                reader.join(timeout=2)
            with lock:
                stdout = "".join(output_parts["stdout"])
                stderr = "".join(output_parts["stderr"])
            cancelled = self._cancel_requested
            self.events.put(("done" if returncode == 0 and not cancelled else "error", {
                "returncode": returncode,
                "stdout": stdout, "stderr": stderr, "cancelled": cancelled,
            }))
        except Exception as error:  # le thread ne doit pas rester bloqué
            if process is not None:
                try:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=2)
                except Exception:
                    pass
            self.events.put(("error", {
                "returncode": -1, "stdout": "", "stderr": str(error),
                "cancelled": self._cancel_requested,
            }))

    def cancel(self) -> None:
        if not self.running:
            return
        self._cancel_requested = True
        process = self.process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
        self.status.set("Annulation demandée…")

    def _update_progress(self, payload: dict[str, Any]) -> None:
        step = max(1, int(payload["step"]))
        total = max(step, int(payload["total"]))
        label = str(payload["label"])
        self.progress.stop()
        self.progress.configure(
            mode="determinate", maximum=total, value=min(step, total),
        )
        self.progress_text.set(f"Étape {step}/{total} — {label}")

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "done":
                    self._finish_success(payload)
                elif kind == "synthetic_done":
                    self._finish_synthetic_success(payload)
                elif kind == "synthetic_error":
                    self._finish_synthetic_error(payload)
                elif kind == "progress":
                    self._update_progress(payload)
                    # Une étape par cycle Tk : même un backend très rapide
                    # ne fait pas sauter les valeurs intermédiaires à l'écran.
                    break
                else:
                    self._finish_error(payload)
        except queue.Empty:
            pass
        if self.running:
            if self._cancel_requested:
                self.status.set("Annulation en cours…")
            elif self._started_at is not None:
                elapsed = max(0, int(time.monotonic() - self._started_at))
                self.status.set(f"Démodulation en cours… {elapsed} s")
        elif self.synthetic_running:
            self.synthetic_status.set("Génération du signal synthétique en cours…")
        # Toujours replanifier : le premier passage a souvent lieu avant le
        # clic sur « Démoduler », alors que ``running`` est encore faux.
        self.root.after(100, self._poll_events)

    def _finish_success(self, payload: dict[str, Any]) -> None:
        self._append_log(payload.get("stdout", ""))
        if payload.get("stderr"):
            self._append_log(payload["stderr"])
        self.running = False
        self._started_at = None
        self._cancel_requested = False
        self.progress.stop()
        self.progress.configure(mode="determinate", value=self.progress.cget("maximum"))
        self.progress_text.set("Terminé")
        self.run_button.configure(state=tk.NORMAL)
        self.cancel_button.configure(state=tk.DISABLED)
        try:
            metadata = self._display_results()
            if metadata.get("sync", {}).get("dummy_only"):
                self.status.set("Capture DUMMY uniquement — SLOTs affichés, aucun décodage FEC.")
            elif metadata.get("sync", {}).get("dummy_frames"):
                self.status.set("Trames utiles colorées et DUMMY gris affichés.")
            else:
                self.status.set("Décodage terminé.")
        except Exception as error:
            self._finish_error({"stderr": f"Lecture des sorties : {error}"})

    def _finish_error(self, payload: dict[str, Any]) -> None:
        self._append_log(payload.get("stdout", ""))
        self._append_log(payload.get("stderr", "Erreur inconnue"))
        cancelled = bool(payload.get("cancelled")) or self._cancel_requested
        self.running = False
        self._started_at = None
        self._cancel_requested = False
        self.progress.stop()
        self.run_button.configure(state=tk.NORMAL)
        self.cancel_button.configure(state=tk.DISABLED)
        if cancelled:
            self.status.set("Annulation terminée.")
            self.progress_text.set("Annulation terminée.")
        else:
            self.status.set(f"Échec du décodage (code {payload.get('returncode', '?')}).")
            self.progress_text.set("Échec du traitement — voir le journal.")

    def _append_log(self, text: str) -> None:
        if not text:
            return
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, text.rstrip() + "\n")
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)

    # ------------------------------------------------------------------ results
    def _apply_metadata_parameters(self, metadata: dict[str, Any]) -> None:
        """Reproduit dans les champs les paramètres utilisés pour le décodage."""
        acquisition = metadata.get("acquisition_estimation") or {}
        for variable, key in (
            (self.symbol_rate, "symbol_rate_hz"),
            (self.rolloff, "rolloff"),
            (self.center_offset, "center_offset_hz"),
            (self.timing_offset, "timing_offset_s"),
        ):
            value = acquisition.get(key)
            if value is not None:
                variable.set(str(value))
        total_cfo = acquisition.get("total_initial_cfo_hz")
        if total_cfo is not None:
            self.cfo_estimate.set(str(total_cfo))

        input_info = metadata.get("input") or {}
        sample_rate = input_info.get("sample_rate_hz")
        if sample_rate is not None:
            self.sample_rate.set(str(sample_rate))

        processing = metadata.get("processing") or {}
        for variable, key in (
            (self.sps, "sps"), (self.span, "span"), (self.pfa, "pfa"),
            (self.max_candidates, "max_candidates"),
            (self.llr_scale, "llr_scale"), (self.llr_clip, "llr_clip"),
        ):
            value = processing.get(key)
            if value is not None:
                variable.set(str(value))
        if "plot" in processing:
            self.plot.set(bool(processing["plot"]))
        # Les métadonnées antérieures ne connaissaient pas cette option :
        # leur comportement par défaut reste l'écriture des dumps texte.
        self.text_outputs.set(bool(processing.get("text_outputs", True)))

        sync = metadata.get("sync") or {}
        residual_cfo = sync.get("residual_cfo_hz")
        if residual_cfo is not None:
            self.residual_cfo.set(str(residual_cfo))
        gold_code = sync.get("gold_code")
        if gold_code is not None:
            self.gold_code.set(str(int(gold_code)))

        fec = metadata.get("fec") or {}
        iterations = fec.get("ldpc_iterations")
        if iterations is not None:
            self.ldpc_iterations.set(int(iterations))
        backend = fec.get("bch_backend")
        if backend in ("auto", "python", "aff3ct"):
            self.bch_backend.set(backend)

    @staticmethod
    def _normal_frame_ranges(
        outdir: Path, payload: bytes,
    ) -> Optional[list[dict[str, Any]]]:
        """Retrouve les limites byte-alignées des DATA FIELD FEC."""
        path = outdir / "bbheaders.json"
        if not path.exists():
            return None
        try:
            reports = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        ranges: list[dict[str, Any]] = []
        offset = 0
        for report in reports:
            count = int(report.get("data_field_bytes", 0) or 0)
            if count <= 0:
                continue
            ranges.append({
                "byte_offset": offset,
                "byte_count": count,
                "dummy": False,
                "frame_index": report.get("frame_index", len(ranges)),
            })
            offset += count
        # Si les DATA FIELD ne sont pas alignés sur les octets, ne pas
        # inventer des limites : le vidage reste sans code de trame.
        return ranges if offset == len(payload) else None

    def _display_results(self) -> dict[str, Any]:
        outdir = Path(self.outdir.get().strip())
        metadata = json.loads((outdir / "metadata.json").read_text(encoding="utf-8"))
        self._apply_metadata_parameters(metadata)
        dummy_only = bool(metadata.get("sync", {}).get("dummy_only"))
        display_info = metadata.get("display") or {}
        symbols: Optional[np.ndarray] = None
        payload: Optional[bytes] = None
        detected_frames: Optional[list[dict[str, Any]]] = None
        display_loaded = False

        # Les sorties mixtes et DUMMY portent leurs propres fichiers d'affichage.
        if display_info:
            symbols_path = outdir / str(display_info.get("symbols_file", ""))
            bytes_path = outdir / str(display_info.get("bytes_file", ""))
            frames_path = outdir / str(display_info.get("frames_file", ""))
            if (
                display_info.get("symbols_file")
                and display_info.get("bytes_file")
                and display_info.get("frames_file")
                and symbols_path.exists() and bytes_path.exists() and frames_path.exists()
            ):
                symbols = np.fromfile(symbols_path, dtype="<c8").astype(np.complex128)
                payload = bytes_path.read_bytes()
                detected_frames = json.loads(frames_path.read_text(encoding="utf-8"))
                display_loaded = True

        if not display_loaded:
            frames_path = outdir / "frames.json"
            detected_frames = (
                json.loads(frames_path.read_text(encoding="utf-8"))
                if frames_path.exists() else None
            )
            if dummy_only:
                payload_path = outdir / "dummy_bytes.bin"
                if not payload_path.exists():
                    payload_path = outdir / "payload.bin"
            else:
                payload_path = outdir / "payload.bin"
                if not payload_path.exists():
                    payload_path = outdir / "bbframes_clear.bin"
                if not payload_path.exists():
                    payload_path = outdir / "bbframes.bin"
            payload = payload_path.read_bytes() if payload_path.exists() else b""
            symbols = np.fromfile(
                outdir / "data_symbols.iq", dtype="<c8"
            ).astype(np.complex128)

        frame_ranges: Optional[list[dict[str, Any]]] = None
        symbol_ranges: Optional[list[dict[str, Any]]] = None
        if detected_frames is not None:
            symbol_ranges = detected_frames
            if display_loaded or dummy_only:
                frame_ranges = detected_frames
        if not dummy_only and not display_loaded:
            frame_ranges = self._normal_frame_ranges(outdir, payload or b"")

        assert symbols is not None and payload is not None
        self._draw_constellation(symbols, metadata, frame_ranges, symbol_ranges)
        self._show_bytes(payload, frame_ranges)
        if not payload:
            message = (
                "Aucune donnée DUMMY disponible dans les sorties."
                if dummy_only else
                "Aucune charge utile à afficher."
            )
            self.bytes_text.configure(state=tk.NORMAL)
            self.bytes_text.insert("1.0", message)
            self.bytes_text.configure(state=tk.DISABLED)
        self._show_metadata(metadata)
        return metadata

    def _draw_constellation(
        self, symbols: np.ndarray, metadata: dict[str, Any],
        frame_ranges: Optional[list[dict[str, Any]]] = None,
        symbol_ranges: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        self.figure.clear()
        axis = self.figure.add_subplot(111)
        if metadata.get("sync", {}).get("dummy_only"):
            entries = list(frame_ranges or [])
            if entries:
                per_frame = max(1, 20000 // len(entries))
                for frame_index, frame in enumerate(entries):
                    chunk = _sample_frame_symbols(symbols, frame, per_frame)
                    if not chunk.size:
                        continue
                    axis.scatter(
                        chunk.real, chunk.imag, s=5,
                        c=_DUMMY_SYMBOL_COLORS[frame_index % len(_DUMMY_SYMBOL_COLORS)],
                        alpha=0.50,
                        label="SLOTs DUMMY" if frame_index == 0 else "_nolegend_",
                    )
            elif symbols.size:
                chunk = symbols[:20000]
                axis.scatter(
                    chunk.real, chunk.imag, s=5, c="gray", alpha=0.50,
                    label="SLOTs DUMMY",
                )
            constellation = get_constellation(1)
            axis.scatter(
                constellation.points.real, constellation.points.imag,
                c="dimgray", marker="+", s=45, label="QPSK indicatif",
            )
            axis.set_aspect("equal", adjustable="box")
            axis.set_xlabel("I")
            axis.set_ylabel("Q")
            axis.set_title(
                f"Symboles DUMMY SLOTs — {metadata['sync'].get('dummy_frames', 0)} trames (gris)"
            )
            self._set_iq_legend(axis)
            axis.grid(True, alpha=0.25)
            self.canvas.draw_idle()
            return
        plotted_symbols = False
        symbol_legend_labels: set[str] = set()
        if symbol_ranges and symbols.size:
            # Répartir le budget entre toutes les trames : avec 20 000 points
            # au maximum, les premiers frames utiles ne masquent plus les
            # DUMMY qui apparaissent plus loin dans le flux.
            entries = list(symbol_ranges)
            per_frame = max(1, 20000 // len(entries))
            for frame_index, frame in enumerate(entries):
                chunk = _sample_frame_symbols(symbols, frame, per_frame)
                if not chunk.size:
                    continue
                is_dummy = bool(frame.get("dummy", False))
                palette = (
                    _DUMMY_SYMBOL_COLORS if is_dummy else _USEFUL_SYMBOL_COLORS
                )
                color = palette[frame_index % len(palette)]
                category = "DUMMY" if is_dummy else "Trames utiles"
                if category not in symbol_legend_labels:
                    label = category
                    symbol_legend_labels.add(category)
                else:
                    label = "_nolegend_"
                axis.scatter(
                    chunk.real, chunk.imag, s=5, c=color, alpha=0.55,
                    label=label,
                )
                plotted_symbols = True
        if not plotted_symbols:
            count = min(20000, symbols.size)
            if count:
                axis.scatter(
                    symbols[:count].real, symbols[:count].imag,
                    s=3, c="tab:blue", alpha=0.35, label="symboles",
                )
        groups = metadata.get("demapping", {}).get("groups", [])
        if groups:
            colors = ("red", "darkorange", "darkgreen", "purple", "navy")
            for index, group in enumerate(groups):
                constellation = get_constellation(int(group["modcod"]))
                color = colors[index % len(colors)]
                axis.scatter(constellation.points.real, constellation.points.imag,
                             c=color, marker="+", s=45, label=group["name"])
                if len(groups) <= 2:
                    for point, word in zip(constellation.points, constellation.words):
                        axis.annotate(word, (point.real, point.imag), fontsize=6, color=color)
        else:
            modcod = metadata.get("sync", {}).get("modcod", {}).get("modcod")
            if modcod:
                constellation = get_constellation(int(modcod))
                axis.scatter(constellation.points.real, constellation.points.imag,
                             c="red", marker="+", s=45, label=constellation.name)
                for point, word in zip(constellation.points, constellation.words):
                    axis.annotate(word, (point.real, point.imag), fontsize=6, color="darkred")
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("I")
        axis.set_ylabel("Q")
        evm = metadata.get("demapping", {}).get("evm_percent")
        axis.set_title(f"Constellation synchronisée — EVM {evm:.3f} %" if evm is not None else "Constellation synchronisée")
        self._set_iq_legend(axis)
        axis.grid(True, alpha=0.25)
        self.canvas.draw_idle()

    def _show_bytes(
        self, payload: bytes,
        frame_ranges: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        """Affiche tous les octets en offset / hexadécimal / ASCII.

        Une trame peut commencer au milieu d'une ligne de 16 octets.  La
        ligne conserve donc son format classique : son fond de base suit la
        première trame, puis les portions hexadécimales et ASCII suivantes
        reçoivent leurs propres tags.  Aucun octet n'est sous-échantillonné.
        """
        self.bytes_text.configure(state=tk.NORMAL, background="white")
        self.bytes_text.delete("1.0", tk.END)
        for tag in list(self.bytes_text.tag_names()):
            if tag.startswith("frame_"):
                self.bytes_text.tag_delete(tag)
        ranges = sorted(
            (
                frame for frame in (frame_ranges or [])
                if int(frame.get("byte_count", 0) or 0) > 0
            ),
            key=lambda frame: int(frame.get("byte_offset", 0) or 0),
        )

        range_starts = [
            int(frame.get("byte_offset", 0) or 0) for frame in ranges
        ]

        def locate(offset: int) -> tuple[Optional[int], Optional[dict[str, Any]]]:
            # Recherche dichotomique : le vidage exhaustif peut contenir des
            # centaines de milliers d'octets et de nombreuses trames.
            index = bisect.bisect_right(range_starts, offset) - 1
            if index < 0:
                return None, None
            frame = ranges[index]
            start = range_starts[index]
            count = int(frame.get("byte_count", 0) or 0)
            if start <= offset < start + count:
                return index, frame
            return None, None

        def frame_tag(position: int, frame: dict[str, Any]) -> str:
            tag = f"frame_{position}"
            if frame.get("dummy", False):
                background = _DUMMY_FRAME_BACKGROUNDS[
                    position % len(_DUMMY_FRAME_BACKGROUNDS)
                ]
            else:
                background = _USEFUL_FRAME_BACKGROUNDS[
                    position % len(_USEFUL_FRAME_BACKGROUNDS)
                ]
            self.bytes_text.tag_configure(tag, background=background, foreground="black")
            return tag

        def format_line(offset: int, chunk: bytes) -> str:
            hex_bytes = [f"{byte:02X}" for byte in chunk]
            first = " ".join(hex_bytes[:8]).ljust(23)
            second = " ".join(hex_bytes[8:]).ljust(23)
            ascii_text = "".join(
                chr(byte) if 32 <= byte < 127 else "." for byte in chunk
            ).ljust(16)
            return f"{offset:08X}  {first}  {second}  |{ascii_text}|"

        def hex_start(byte_index: int) -> int:
            return 10 + 3 * byte_index if byte_index < 8 else 35 + 3 * (byte_index - 8)

        def tag_portion(tag: str, line_number: int, first: int, last: int) -> None:
            # Les positions sont celles du format 8+8 octets + ASCII.
            segments: list[tuple[int, int]] = []
            if first <= 7:
                segments.append((first, min(last, 7)))
            if last >= 8:
                segments.append((max(first, 8), last))
            for start_byte, end_byte in segments:
                start = hex_start(start_byte)
                end = hex_start(end_byte) + 2
                self.bytes_text.tag_add(
                    tag, f"{line_number}.{start}", f"{line_number}.{end}",
                )
            self.bytes_text.tag_add(
                tag, f"{line_number}.{61 + first}", f"{line_number}.{61 + last + 1}",
            )
            self.bytes_text.tag_raise(tag)

        # Vidage exhaustif : aucune limite de taille ni sous-échantillonnage.
        line_number = 1
        for offset in range(0, len(payload), 16):
            chunk = payload[offset:offset + 16]
            line = format_line(offset, chunk)
            portions: list[list[Any]] = []
            for byte_index in range(len(chunk)):
                position, frame = locate(offset + byte_index)
                if portions and portions[-1][2] == position:
                    portions[-1][1] = byte_index
                else:
                    portions.append([byte_index, byte_index, position, frame])
            base_position, base_frame = portions[0][2], portions[0][3]
            base_tag = (
                frame_tag(base_position, base_frame)
                if base_position is not None and base_frame is not None else None
            )
            if base_tag is None:
                self.bytes_text.insert(tk.END, line + "\n")
            else:
                self.bytes_text.insert(tk.END, line + "\n", (base_tag,))
            for first_byte, last_byte, position, frame in portions[1:]:
                if position is not None and frame is not None:
                    tag = frame_tag(position, frame)
                elif base_frame is not None:
                    # Fond blanc pour une éventuelle zone hors plage.
                    tag = f"frame_blank_{line_number}"
                    self.bytes_text.tag_configure(tag, background="white", foreground="black")
                else:
                    continue
                tag_portion(tag, line_number, first_byte, last_byte)
            line_number += 1
        self.bytes_text.configure(state=tk.DISABLED)
        self.bytes_text.yview_moveto(0)
        self.bytes_text.xview_moveto(0)

    def _show_metadata(self, metadata: dict[str, Any]) -> None:
        acquisition = metadata.get("acquisition_estimation", {})
        sync = metadata.get("sync", {})
        modcod = sync.get("modcod", {})
        fec = metadata.get("fec", {})
        post = fec.get("postprocess", {})
        gold_source = {
            "dummy_retropropagation": "déduit des DUMMY",
            "cli": "forcé",
            "descriptor": "descripteur",
            "default": "défaut 0",
        }.get(sync.get("gold_code_source"), "?")
        lines = [
            f"MODCOD : {modcod.get('modcod', '?')}D — {modcod.get('name', '?')}",
            f"TYPE PLS : {'court' if modcod.get('short_fecframe') else 'normal'} ; pilotes : {'oui' if modcod.get('pilots') else 'non'}",
            "PLS DUMMY (référence) : MODCOD 0D (bits 00000), TYPE 00 "
            "(normale, sans pilotes) ; signe 0000000 ;",
            f"           mot PLS (64,7) brouillé : {_pls_word_hex(0, False, False)}",
            f"Fs : {metadata.get('input', {}).get('sample_rate_hz', '?')} Éch/s",
            f"Rythme symbole : {acquisition.get('symbol_rate_hz', '?')} sym/s",
            f"Roll-off : {acquisition.get('rolloff', '?')}",
            f"Centre grossier : {acquisition.get('center_offset_hz', '?')} Hz",
            f"CFO initial total : {acquisition.get('total_initial_cfo_hz', '?')} Hz",
            f"CFO résiduel pilotes : {sync.get('residual_cfo_hz', '?')} Hz",
            f"Calage temporel : {acquisition.get('timing_offset_s', '?')} s",
            f"Code Gold PL : {sync.get('gold_code', '?')} ({gold_source})",
            f"Cohérence pilots : {sync.get('mean_pilot_coherence', 'n/a')}",
            (
                f"EVM : {metadata.get('demapping', {}).get('evm_percent', '?')} %"
                if not sync.get("dummy_only") else
                "EVM : non applicable (DUMMY)"
            ),
            f"Symboles traités : {sync.get('symbols_processed', '?')}",
            f"Trames complètes : {sync.get('complete_frames', '?')}",
        ]
        if sync.get("dummy_only"):
            lines.insert(2, f"Capture DUMMY uniquement : {sync.get('dummy_frames', 0)} trames détectées")
            lines.insert(3, "Affichage : 36 SLOTs DUMMY/trame, QPSK indicatif, PLHEADER exclu")
            lines.insert(4, "Octets DUMMY = bits des SLOTs packés ; aucune FECFRAME / charge utile FEC")
        elif sync.get("dummy_frames"):
            lines.insert(2, f"Trames DUMMY détectées : {sync.get('dummy_frames')} (affichage gris)")
            lines.insert(3, "Trames utiles : palette colorée par trame ; DUMMY : nuances de gris")
        groups = sync.get("modcod_groups", [])
        if len(groups) > 1:
            for group in groups:
                lines.append(
                    f"PLS {group.get('modcod', '?')}D : {group.get('name', '?')} ; "
                    f"{'court' if group.get('short_fecframe') else 'normal'} ; "
                    f"pilotes {'oui' if group.get('pilots') else 'non'}"
                )
                if group.get("fec"):
                    lines.append(
                        f"FEC {group.get('modcod', '?')}D : "
                        + json.dumps(group["fec"], ensure_ascii=False)
                    )
        if modcod.get("fec"):
            lines.append("FEC : " + json.dumps(modcod["fec"], ensure_ascii=False))
        if fec:
            lines.extend([
                f"LDPC/BCH valides : {fec.get('ldpc_valid_frames', '?')}/{fec.get('bch_valid_frames', '?')} sur {fec.get('n_frames', '?')}",
                f"Backend BCH : {fec.get('bch_backend', '?')}",
                f"CRC-8 BBHEADER : {post.get('crc_valid_frames', '?')}/{post.get('frames', '?')}",
                f"Octets de charge utile : {post.get('payload_bytes', '?')}",
            ])
        self.metadata_text.configure(state=tk.NORMAL)
        self.metadata_text.delete("1.0", tk.END)
        self.metadata_text.insert("1.0", "\n".join(lines))
        self.metadata_text.configure(state=tk.DISABLED)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="GUI tkinter du démodulateur DVB-S2")
    parser.add_argument("iq", nargs="?", help="fichier I/Q initial")
    parser.add_argument("--descriptor", help="descripteur JSON initial")
    args = parser.parse_args(argv)
    root = tk.Tk()
    DemodulatorGUI(
        root,
        initial_iq=Path(args.iq) if args.iq else None,
        initial_descriptor=Path(args.descriptor) if args.descriptor else None,
    )
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
