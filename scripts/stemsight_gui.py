#!/usr/bin/env python3
"""
StemSight Cell Analysis GUI

Combined GUI for:
- Live/Dead Cell Classification (iPSC)
- Cell Confluency Analysis (ccEstimate)

Usage:
    python stemsight_gui.py
"""

import sys
import os
from pathlib import Path

from qtpy.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QPushButton, QLabel, QLineEdit, QFileDialog,
    QProgressBar, QTextEdit, QGroupBox, QCheckBox, QSpinBox,
    QMessageBox, QSplitter, QScrollArea, QComboBox, QTabWidget,
    QDoubleSpinBox
)
from qtpy.QtCore import Qt, QThread, Signal
from qtpy.QtGui import QPixmap, QFont, QImage

import numpy as np
import cv2
from PIL import Image

# Import pipeline components
from run_pipeline import (
    LiveDeadPipeline,
    find_brightfield_images,
    DATASET_CONFIG
)
from confluency import calculate_confluency


# ============================================================================
# WORKER THREADS
# ============================================================================

class LiveDeadWorker(QThread):
    """Worker thread for live/dead classification."""

    progress = Signal(str)
    progress_value = Signal(int)
    finished = Signal(object)
    error = Signal(str)

    def __init__(self, pipeline, input_dir, output_dir, dataset_mode, visualize=True):
        super().__init__()
        self.pipeline = pipeline
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.dataset_mode = dataset_mode
        self.visualize = visualize

    def run(self):
        try:
            import pandas as pd
            all_results = []

            # iPSC mode: pre-cropped single-cell images
            images = find_brightfield_images(self.input_dir)
            if not images:
                self.error.emit("No brightfield images found.")
                return

            self.progress.emit(f"Found {len(images)} cell images")

            for i, (image_name, image_path) in enumerate(images):
                self.progress.emit(f"Processing {image_name}...")
                self.progress_value.emit(int(100 * i / len(images)))
                result = self.pipeline.classify_single_cell_image(image_path)
                result['image_name'] = image_name
                all_results.append(result)
                if self.visualize:
                    vis_path = Path(self.output_dir) / f"{image_name}_annotated.png"
                    self.pipeline.visualize_single_cell(image_path, result, vis_path)

            df = pd.DataFrame(all_results)
            csv_path = Path(self.output_dir) / 'classification_results.csv'
            df.to_csv(csv_path, index=False)

            self.progress_value.emit(100)
            self.progress.emit(f"Complete! Processed {len(all_results)} cells")
            self.finished.emit(df)

        except Exception as e:
            self.error.emit(str(e))


class ConfluencyWorker(QThread):
    """Worker thread for confluency analysis."""

    progress = Signal(str)
    progress_value = Signal(int)
    finished = Signal(object)  # List of (filename, confluency, mask_path)
    error = Signal(str)

    def __init__(self, input_path, output_dir, params):
        super().__init__()
        self.input_path = input_path
        self.output_dir = output_dir
        self.params = params

    def run(self):
        try:
            import pandas as pd
            results = []

            input_path = Path(self.input_path)
            output_path = Path(self.output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            # Get list of images
            if input_path.is_file():
                images = [input_path]
            else:
                extensions = ['.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp']
                images = [f for f in input_path.iterdir()
                         if f.suffix.lower() in extensions]

            if not images:
                self.error.emit("No images found in input path.")
                return

            self.progress.emit(f"Found {len(images)} images for confluency analysis")

            for i, img_path in enumerate(images):
                self.progress.emit(f"Analyzing {img_path.name}...")
                self.progress_value.emit(int(100 * i / len(images)))

                # Calculate confluency
                confluency, mask = calculate_confluency(
                    str(img_path),
                    reduced_size=self.params['reduced_size'],
                    sharpen_filter_size=self.params['sharpen_filter_size'],
                    contrast=self.params['contrast'],
                    brush_size=self.params['brush_size'],
                    spot_size=self.params['spot_size'],
                    n_samples=self.params['n_samples']
                )

                # Save mask image
                mask_filename = f"{img_path.stem}_mask.png"
                mask_path = output_path / mask_filename
                cv2.imwrite(str(mask_path), mask)

                # Copy original with confluency overlay
                overlay_filename = f"{img_path.stem}_overlay.png"
                overlay_path = output_path / overlay_filename
                self._create_overlay(str(img_path), mask, confluency, str(overlay_path))

                results.append({
                    'image': img_path.name,
                    'confluency': confluency,
                    'confluency_pct': f"{confluency * 100:.1f}%",
                    'mask_path': str(mask_path)
                })

            # Save CSV
            df = pd.DataFrame(results)
            csv_path = output_path / 'confluency_results.csv'
            df.to_csv(csv_path, index=False)

            self.progress_value.emit(100)
            self.progress.emit(f"Complete! Analyzed {len(results)} images")
            self.finished.emit(results)

        except Exception as e:
            import traceback
            self.error.emit(f"{str(e)}\n{traceback.format_exc()}")

    def _create_overlay(self, image_path, mask, confluency, output_path):
        """Create an overlay image showing original + mask + confluency text."""
        img = cv2.imread(image_path)
        if img is None:
            return

        h, w = img.shape[:2]
        mask_h, mask_w = mask.shape[:2]

        # Resize mask to match original if needed (due to cropping)
        if mask_h != h or mask_w != w:
            # Calculate padding to center the mask
            pad_h = (h - mask_h) // 2
            pad_w = (w - mask_w) // 2
            full_mask = np.zeros((h, w), dtype=np.uint8)
            full_mask[pad_h:pad_h+mask_h, pad_w:pad_w+mask_w] = mask
            mask = full_mask

        # Create colored overlay (teal for cells)
        overlay = img.copy()
        mask_colored = np.zeros_like(img)
        mask_colored[mask > 127] = [201, 184, 26]  # Teal color (BGR)

        # Blend
        alpha = 0.3
        overlay = cv2.addWeighted(overlay, 1-alpha, mask_colored, alpha, 0)

        # Add text
        text = f"Confluency: {confluency * 100:.1f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.5, min(w, h) / 500)
        thickness = max(1, int(font_scale * 2))

        # Text background
        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
        cv2.rectangle(overlay, (10, 10), (20 + text_w, 20 + text_h), (255, 255, 255), -1)
        cv2.putText(overlay, text, (15, 15 + text_h), font, font_scale, (26, 107, 26), thickness)

        cv2.imwrite(output_path, overlay)


# ============================================================================
# MAIN GUI
# ============================================================================

class StemSightGUI(QMainWindow):
    """Main GUI window with tabs for different analysis modes."""

    def __init__(self):
        super().__init__()
        self.pipeline = None
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("StemSight Cell Analysis - Defined Bioscience")
        self.setMinimumSize(1000, 800)

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # Title
        title = QLabel("StemSight Cell Analysis")
        title.setFont(QFont("Poppins", 22, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("""
            color: #1a6b7c;
            padding: 20px;
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #ffffff, stop:0.5 #f0f8fa, stop:1 #ffffff);
            border-radius: 10px;
            border: 1px solid #d0e4e8;
            margin-bottom: 10px;
        """)
        main_layout.addWidget(title)

        # Tab widget
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #d0e4e8;
                border-radius: 8px;
                background: white;
            }
            QTabBar::tab {
                background: #e8f4f6;
                color: #1a6b7c;
                padding: 12px 24px;
                margin-right: 4px;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                font-family: 'Poppins', sans-serif;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background: white;
                border: 1px solid #d0e4e8;
                border-bottom: none;
            }
            QTabBar::tab:hover:!selected {
                background: #d0e8ec;
            }
        """)

        # Create tabs
        self.live_dead_tab = self._create_live_dead_tab()
        self.confluency_tab = self._create_confluency_tab()

        self.tabs.addTab(self.live_dead_tab, "Live/Dead Classification")
        self.tabs.addTab(self.confluency_tab, "Confluency Analysis")

        main_layout.addWidget(self.tabs)

        # Load default model for live/dead
        self._load_default_model()

    # ========================================================================
    # LIVE/DEAD TAB
    # ========================================================================

    def _create_live_dead_tab(self):
        """Create the live/dead classification tab."""
        tab = QWidget()
        layout = QHBoxLayout(tab)

        # Left panel - Controls
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        # Info section
        info_group = QGroupBox("iPSC Live/Dead Classification")
        info_layout = QVBoxLayout(info_group)
        info_label = QLabel("Classifies pre-cropped iPSC cell images as live or dead\nbased on cell morphology using a trained ResNet-18 model.")
        info_label.setStyleSheet("color: #4fb8c9; font-style: italic;")
        info_layout.addWidget(info_label)
        left_layout.addWidget(info_group)

        # Model
        model_group = QGroupBox("Model")
        model_layout = QGridLayout(model_group)
        self.ld_model_edit = QLineEdit()
        self.ld_model_edit.setPlaceholderText("Path to classifier model (.pth)")
        model_layout.addWidget(QLabel("Model:"), 0, 0)
        model_layout.addWidget(self.ld_model_edit, 0, 1)
        model_browse = QPushButton("Browse")
        model_browse.clicked.connect(self._browse_model)
        model_layout.addWidget(model_browse, 0, 2)
        self.ld_model_status = QLabel("No model loaded")
        self.ld_model_status.setStyleSheet("color: red;")
        model_layout.addWidget(self.ld_model_status, 1, 0, 1, 3)
        left_layout.addWidget(model_group)

        # Input/Output
        io_group = QGroupBox("Input / Output")
        io_layout = QGridLayout(io_group)
        self.ld_input_edit = QLineEdit()
        default_input = Path(__file__).parent.parent / "data" / "ipsc_test_small"
        if default_input.exists():
            self.ld_input_edit.setText(str(default_input))
        io_layout.addWidget(QLabel("Input:"), 0, 0)
        io_layout.addWidget(self.ld_input_edit, 0, 1)
        input_browse = QPushButton("Browse")
        input_browse.clicked.connect(lambda: self._browse_dir(self.ld_input_edit))
        io_layout.addWidget(input_browse, 0, 2)

        self.ld_output_edit = QLineEdit()
        default_output = Path(__file__).parent.parent / "data" / "test_output"
        default_output.mkdir(parents=True, exist_ok=True)
        self.ld_output_edit.setText(str(default_output))
        io_layout.addWidget(QLabel("Output:"), 1, 0)
        io_layout.addWidget(self.ld_output_edit, 1, 1)
        output_browse = QPushButton("Browse")
        output_browse.clicked.connect(lambda: self._browse_dir(self.ld_output_edit))
        io_layout.addWidget(output_browse, 1, 2)
        left_layout.addWidget(io_group)

        # Options
        options_group = QGroupBox("Options")
        options_layout = QVBoxLayout(options_group)
        self.ld_visualize_check = QCheckBox("Generate annotated images")
        self.ld_visualize_check.setChecked(True)
        options_layout.addWidget(self.ld_visualize_check)
        left_layout.addWidget(options_group)

        # Run button
        self.ld_run_btn = QPushButton("Run Classification")
        self.ld_run_btn.setFont(QFont("Poppins", 13, QFont.Bold))
        self.ld_run_btn.setMinimumHeight(50)
        self.ld_run_btn.clicked.connect(self._run_live_dead)
        self.ld_run_btn.setStyleSheet(self._get_run_button_style())
        left_layout.addWidget(self.ld_run_btn)

        # Progress
        self.ld_progress = QProgressBar()
        left_layout.addWidget(self.ld_progress)

        # Log
        log_group = QGroupBox("Log")
        log_layout = QVBoxLayout(log_group)
        self.ld_log = QTextEdit()
        self.ld_log.setReadOnly(True)
        self.ld_log.setMaximumHeight(120)
        log_layout.addWidget(self.ld_log)
        left_layout.addWidget(log_group)

        left_layout.addStretch()
        layout.addWidget(left_panel, 1)

        # Right panel - Results
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        results_group = QGroupBox("Results")
        results_layout = QVBoxLayout(results_group)

        self.ld_results_label = QLabel("No results yet")
        self.ld_results_label.setAlignment(Qt.AlignCenter)
        self.ld_results_label.setFont(QFont("Poppins", 11))
        self.ld_results_label.setStyleSheet("color: #1a6b7c; padding: 10px; background-color: #f0f8fa; border-radius: 6px;")
        results_layout.addWidget(self.ld_results_label)

        self.ld_image_label = QLabel()
        self.ld_image_label.setAlignment(Qt.AlignCenter)
        self.ld_image_label.setMinimumSize(400, 350)
        self.ld_image_label.setStyleSheet("border: 2px solid #b8d4da; border-radius: 10px; background: #f8fafb;")
        scroll = QScrollArea()
        scroll.setWidget(self.ld_image_label)
        scroll.setWidgetResizable(True)
        results_layout.addWidget(scroll)

        # Navigation
        nav_layout = QHBoxLayout()
        self.ld_prev_btn = QPushButton("< Previous")
        self.ld_prev_btn.clicked.connect(self._ld_show_prev)
        self.ld_prev_btn.setEnabled(False)
        nav_layout.addWidget(self.ld_prev_btn)
        self.ld_image_name = QLabel("")
        self.ld_image_name.setAlignment(Qt.AlignCenter)
        nav_layout.addWidget(self.ld_image_name)
        self.ld_next_btn = QPushButton("Next >")
        self.ld_next_btn.clicked.connect(self._ld_show_next)
        self.ld_next_btn.setEnabled(False)
        nav_layout.addWidget(self.ld_next_btn)
        results_layout.addLayout(nav_layout)

        self.ld_open_btn = QPushButton("Open Output Folder")
        self.ld_open_btn.clicked.connect(lambda: self._open_folder(self.ld_output_edit.text()))
        self.ld_open_btn.setEnabled(False)
        results_layout.addWidget(self.ld_open_btn)

        right_layout.addWidget(results_group)
        layout.addWidget(right_panel, 1)

        return tab

    # ========================================================================
    # CONFLUENCY TAB
    # ========================================================================

    def _create_confluency_tab(self):
        """Create the confluency analysis tab."""
        tab = QWidget()
        layout = QHBoxLayout(tab)

        # Left panel - Controls
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        # Input/Output
        io_group = QGroupBox("Input / Output")
        io_layout = QGridLayout(io_group)

        self.cf_input_edit = QLineEdit()
        self.cf_input_edit.setPlaceholderText("Image file or folder")
        # Default to sample images if available
        sample_path = Path(__file__).parent.parent / "data" / "confluency_samples"
        if sample_path.exists():
            self.cf_input_edit.setText(str(sample_path))
        io_layout.addWidget(QLabel("Input:"), 0, 0)
        io_layout.addWidget(self.cf_input_edit, 0, 1)

        input_file_btn = QPushButton("File")
        input_file_btn.clicked.connect(self._cf_browse_file)
        io_layout.addWidget(input_file_btn, 0, 2)
        input_dir_btn = QPushButton("Folder")
        input_dir_btn.clicked.connect(lambda: self._browse_dir(self.cf_input_edit))
        io_layout.addWidget(input_dir_btn, 0, 3)

        self.cf_output_edit = QLineEdit()
        default_cf_output = Path(__file__).parent.parent / "data" / "confluency_output"
        self.cf_output_edit.setText(str(default_cf_output))
        io_layout.addWidget(QLabel("Output:"), 1, 0)
        io_layout.addWidget(self.cf_output_edit, 1, 1)
        output_browse = QPushButton("Browse")
        output_browse.clicked.connect(lambda: self._browse_dir(self.cf_output_edit))
        io_layout.addWidget(output_browse, 1, 2, 1, 2)

        left_layout.addWidget(io_group)

        # Parameters
        params_group = QGroupBox("Parameters")
        params_layout = QGridLayout(params_group)

        self.cf_reduced_size = QDoubleSpinBox()
        self.cf_reduced_size.setRange(0.5, 1.0)
        self.cf_reduced_size.setValue(0.8)
        self.cf_reduced_size.setSingleStep(0.05)
        params_layout.addWidget(QLabel("Crop ratio:"), 0, 0)
        params_layout.addWidget(self.cf_reduced_size, 0, 1)
        params_layout.addWidget(QLabel("(center region to analyze)"), 0, 2)

        self.cf_contrast = QDoubleSpinBox()
        self.cf_contrast.setRange(1.0, 5.0)
        self.cf_contrast.setValue(2.0)
        self.cf_contrast.setSingleStep(0.5)
        params_layout.addWidget(QLabel("Contrast:"), 1, 0)
        params_layout.addWidget(self.cf_contrast, 1, 1)

        self.cf_brush_size = QSpinBox()
        self.cf_brush_size.setRange(1, 20)
        self.cf_brush_size.setValue(5)
        params_layout.addWidget(QLabel("Dilation brush:"), 2, 0)
        params_layout.addWidget(self.cf_brush_size, 2, 1)

        self.cf_n_samples = QSpinBox()
        self.cf_n_samples.setRange(10, 500)
        self.cf_n_samples.setValue(100)
        params_layout.addWidget(QLabel("Sample count:"), 3, 0)
        params_layout.addWidget(self.cf_n_samples, 3, 1)

        left_layout.addWidget(params_group)

        # Run button
        self.cf_run_btn = QPushButton("Analyze Confluency")
        self.cf_run_btn.setFont(QFont("Poppins", 13, QFont.Bold))
        self.cf_run_btn.setMinimumHeight(50)
        self.cf_run_btn.clicked.connect(self._run_confluency)
        self.cf_run_btn.setStyleSheet(self._get_run_button_style())
        left_layout.addWidget(self.cf_run_btn)

        # Progress
        self.cf_progress = QProgressBar()
        left_layout.addWidget(self.cf_progress)

        # Log
        log_group = QGroupBox("Log")
        log_layout = QVBoxLayout(log_group)
        self.cf_log = QTextEdit()
        self.cf_log.setReadOnly(True)
        self.cf_log.setMaximumHeight(120)
        log_layout.addWidget(self.cf_log)
        left_layout.addWidget(log_group)

        left_layout.addStretch()
        layout.addWidget(left_panel, 1)

        # Right panel - Results
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        results_group = QGroupBox("Results")
        results_layout = QVBoxLayout(results_group)

        self.cf_results_label = QLabel("No results yet")
        self.cf_results_label.setAlignment(Qt.AlignCenter)
        self.cf_results_label.setFont(QFont("Poppins", 11))
        self.cf_results_label.setStyleSheet("color: #1a6b7c; padding: 10px; background-color: #f0f8fa; border-radius: 6px;")
        results_layout.addWidget(self.cf_results_label)

        self.cf_image_label = QLabel()
        self.cf_image_label.setAlignment(Qt.AlignCenter)
        self.cf_image_label.setMinimumSize(400, 350)
        self.cf_image_label.setStyleSheet("border: 2px solid #b8d4da; border-radius: 10px; background: #f8fafb;")
        scroll = QScrollArea()
        scroll.setWidget(self.cf_image_label)
        scroll.setWidgetResizable(True)
        results_layout.addWidget(scroll)

        # Navigation
        nav_layout = QHBoxLayout()
        self.cf_prev_btn = QPushButton("< Previous")
        self.cf_prev_btn.clicked.connect(self._cf_show_prev)
        self.cf_prev_btn.setEnabled(False)
        nav_layout.addWidget(self.cf_prev_btn)
        self.cf_image_name = QLabel("")
        self.cf_image_name.setAlignment(Qt.AlignCenter)
        nav_layout.addWidget(self.cf_image_name)
        self.cf_next_btn = QPushButton("Next >")
        self.cf_next_btn.clicked.connect(self._cf_show_next)
        self.cf_next_btn.setEnabled(False)
        nav_layout.addWidget(self.cf_next_btn)
        results_layout.addLayout(nav_layout)

        self.cf_open_btn = QPushButton("Open Output Folder")
        self.cf_open_btn.clicked.connect(lambda: self._open_folder(self.cf_output_edit.text()))
        self.cf_open_btn.setEnabled(False)
        results_layout.addWidget(self.cf_open_btn)

        right_layout.addWidget(results_group)
        layout.addWidget(right_panel, 1)

        return tab

    # ========================================================================
    # COMMON METHODS
    # ========================================================================

    def _get_run_button_style(self):
        return """
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #1a6b7c, stop:1 #4fb8c9);
                color: white;
                border-radius: 8px;
                border: none;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #237d8f, stop:1 #5ec9da);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #155a69, stop:1 #3fa7b8);
            }
            QPushButton:disabled {
                background-color: #b8d4da;
                color: #7a9da5;
            }
        """

    def _browse_dir(self, line_edit):
        path = QFileDialog.getExistingDirectory(self, "Select Directory")
        if path:
            line_edit.setText(path)

    def _open_folder(self, path):
        if path and Path(path).exists():
            import subprocess
            if sys.platform == 'darwin':
                subprocess.run(['open', path])
            elif sys.platform == 'win32':
                subprocess.run(['explorer', path])
            else:
                subprocess.run(['xdg-open', path])

    # ========================================================================
    # LIVE/DEAD METHODS
    # ========================================================================

    def _load_default_model(self):
        config = DATASET_CONFIG['ipsc']
        script_dir = Path(__file__).parent

        possible_paths = [
            script_dir.parent / config['model_path'],
            script_dir / config['model_path'],
            Path(config['model_path']),
        ]

        for path in possible_paths:
            if path.exists():
                self.ld_model_edit.setText(str(path))
                self._load_model(str(path))
                return

        self.ld_model_status.setText("Model not found: live_dead_classifier_ipsc.pth")
        self.ld_model_status.setStyleSheet("color: red;")

    def _load_model(self, path):
        config = DATASET_CONFIG['ipsc']

        try:
            self.pipeline = LiveDeadPipeline(
                path,
                crop_size=config['crop_size'],
                resize=config['resize']
            )
            self.ld_model_status.setText("Model loaded (iPSC mode)")
            self.ld_model_status.setStyleSheet("color: #1a6b7c; font-weight: bold;")
            self.ld_log.append(f"Loaded model from {path}")
        except Exception as e:
            self.ld_model_status.setText(f"Error: {str(e)}")
            self.ld_model_status.setStyleSheet("color: red;")
            self.pipeline = None

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Model", "", "PyTorch Model (*.pth);;All Files (*)"
        )
        if path:
            self.ld_model_edit.setText(path)
            self._load_model(path)

    def _run_live_dead(self):
        if not self.pipeline:
            QMessageBox.warning(self, "Error", "Please load a model first")
            return

        input_dir = self.ld_input_edit.text()
        if not input_dir or not Path(input_dir).exists():
            QMessageBox.warning(self, "Error", "Please select a valid input directory")
            return

        output_dir = self.ld_output_edit.text()
        if not output_dir:
            QMessageBox.warning(self, "Error", "Please select an output directory")
            return

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.ld_run_btn.setEnabled(False)
        self.ld_progress.setValue(0)

        self.ld_log.append("Starting iPSC classification...")

        self.ld_worker = LiveDeadWorker(
            self.pipeline, input_dir, output_dir, 'ipsc',
            visualize=self.ld_visualize_check.isChecked()
        )
        self.ld_worker.progress.connect(self.ld_log.append)
        self.ld_worker.progress_value.connect(self.ld_progress.setValue)
        self.ld_worker.finished.connect(self._on_ld_finished)
        self.ld_worker.error.connect(self._on_ld_error)
        self.ld_worker.start()

    def _on_ld_finished(self, df):
        self.ld_run_btn.setEnabled(True)
        self.ld_open_btn.setEnabled(True)

        total = len(df)
        live_count = (df['prediction'] == 'live').sum()
        dead_count = (df['prediction'] == 'dead').sum()
        self.ld_results_label.setText(f"Processed {total} cells\nLive: {live_count} | Dead: {dead_count}")

        # Load images
        output_dir = Path(self.ld_output_edit.text())
        self.ld_images = list(output_dir.glob("*_annotated.png"))
        if self.ld_images:
            self.ld_image_idx = 0
            self._ld_show_image(0)
            self.ld_prev_btn.setEnabled(len(self.ld_images) > 1)
            self.ld_next_btn.setEnabled(len(self.ld_images) > 1)

    def _on_ld_error(self, msg):
        self.ld_run_btn.setEnabled(True)
        self.ld_log.append(f"Error: {msg}")
        QMessageBox.critical(self, "Error", msg)

    def _ld_show_image(self, idx):
        if 0 <= idx < len(self.ld_images):
            self.ld_image_idx = idx
            path = self.ld_images[idx]
            pixmap = QPixmap(str(path))
            scaled = pixmap.scaled(
                self.ld_image_label.size() * 0.95,
                Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.ld_image_label.setPixmap(scaled)
            self.ld_image_name.setText(f"{path.stem} ({idx+1}/{len(self.ld_images)})")

    def _ld_show_prev(self):
        if hasattr(self, 'ld_image_idx'):
            self._ld_show_image((self.ld_image_idx - 1) % len(self.ld_images))

    def _ld_show_next(self):
        if hasattr(self, 'ld_image_idx'):
            self._ld_show_image((self.ld_image_idx + 1) % len(self.ld_images))

    # ========================================================================
    # CONFLUENCY METHODS
    # ========================================================================

    def _cf_browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "",
            "Images (*.jpg *.jpeg *.png *.tif *.tiff *.bmp);;All Files (*)"
        )
        if path:
            self.cf_input_edit.setText(path)

    def _run_confluency(self):
        input_path = self.cf_input_edit.text()
        if not input_path or not Path(input_path).exists():
            QMessageBox.warning(self, "Error", "Please select a valid input file or folder")
            return

        output_dir = self.cf_output_edit.text()
        if not output_dir:
            QMessageBox.warning(self, "Error", "Please select an output directory")
            return

        self.cf_run_btn.setEnabled(False)
        self.cf_progress.setValue(0)
        self.cf_log.append("Starting confluency analysis...")

        params = {
            'reduced_size': self.cf_reduced_size.value(),
            'sharpen_filter_size': 15,
            'contrast': self.cf_contrast.value(),
            'brush_size': self.cf_brush_size.value(),
            'spot_size': 50,
            'n_samples': self.cf_n_samples.value()
        }

        self.cf_worker = ConfluencyWorker(input_path, output_dir, params)
        self.cf_worker.progress.connect(self.cf_log.append)
        self.cf_worker.progress_value.connect(self.cf_progress.setValue)
        self.cf_worker.finished.connect(self._on_cf_finished)
        self.cf_worker.error.connect(self._on_cf_error)
        self.cf_worker.start()

    def _on_cf_finished(self, results):
        self.cf_run_btn.setEnabled(True)
        self.cf_open_btn.setEnabled(True)

        # Summary
        if results:
            avg_conf = sum(r['confluency'] for r in results) / len(results)
            self.cf_results_label.setText(
                f"Analyzed {len(results)} images\nAverage Confluency: {avg_conf*100:.1f}%"
            )

        # Load overlay images
        output_dir = Path(self.cf_output_edit.text())
        self.cf_images = list(output_dir.glob("*_overlay.png"))
        self.cf_results = results

        if self.cf_images:
            self.cf_image_idx = 0
            self._cf_show_image(0)
            self.cf_prev_btn.setEnabled(len(self.cf_images) > 1)
            self.cf_next_btn.setEnabled(len(self.cf_images) > 1)

    def _on_cf_error(self, msg):
        self.cf_run_btn.setEnabled(True)
        self.cf_log.append(f"Error: {msg}")
        QMessageBox.critical(self, "Error", msg)

    def _cf_show_image(self, idx):
        if 0 <= idx < len(self.cf_images):
            self.cf_image_idx = idx
            path = self.cf_images[idx]
            pixmap = QPixmap(str(path))
            scaled = pixmap.scaled(
                self.cf_image_label.size() * 0.95,
                Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.cf_image_label.setPixmap(scaled)

            # Show confluency value
            if hasattr(self, 'cf_results') and idx < len(self.cf_results):
                conf = self.cf_results[idx]['confluency_pct']
                self.cf_image_name.setText(f"{path.stem} - {conf} ({idx+1}/{len(self.cf_images)})")
            else:
                self.cf_image_name.setText(f"{path.stem} ({idx+1}/{len(self.cf_images)})")

    def _cf_show_prev(self):
        if hasattr(self, 'cf_image_idx'):
            self._cf_show_image((self.cf_image_idx - 1) % len(self.cf_images))

    def _cf_show_next(self):
        if hasattr(self, 'cf_image_idx'):
            self._cf_show_image((self.cf_image_idx + 1) % len(self.cf_images))


# ============================================================================
# MAIN
# ============================================================================

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    # Defined Bioscience styling
    app.setStyleSheet("""
        QMainWindow {
            background-color: #f8fafb;
        }
        QGroupBox {
            font-weight: bold;
            font-family: 'Poppins', 'Segoe UI', sans-serif;
            border: 1px solid #d0e4e8;
            border-radius: 8px;
            margin-top: 14px;
            padding-top: 12px;
            background-color: white;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 12px;
            padding: 0 8px;
            color: #1a6b7c;
        }
        QLineEdit, QSpinBox, QDoubleSpinBox {
            padding: 8px;
            border: 1px solid #b8d4da;
            border-radius: 6px;
            background-color: white;
            font-family: 'Poppins', 'Segoe UI', sans-serif;
        }
        QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
            border-color: #4fb8c9;
            border-width: 2px;
        }
        QPushButton {
            padding: 8px 16px;
            border: 1px solid #b8d4da;
            border-radius: 6px;
            background-color: #fff;
            font-family: 'Poppins', 'Segoe UI', sans-serif;
            color: #1a6b7c;
        }
        QPushButton:hover {
            background-color: #e8f4f6;
            border-color: #4fb8c9;
        }
        QPushButton:pressed {
            background-color: #d0e8ec;
        }
        QComboBox {
            padding: 8px;
            border: 1px solid #b8d4da;
            border-radius: 6px;
            background-color: white;
            font-family: 'Poppins', 'Segoe UI', sans-serif;
            color: #1a6b7c;
        }
        QProgressBar {
            border: 1px solid #b8d4da;
            border-radius: 6px;
            text-align: center;
            height: 22px;
            background-color: #e8f4f6;
        }
        QProgressBar::chunk {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #1a6b7c, stop:1 #4fb8c9);
            border-radius: 5px;
        }
        QTextEdit {
            border: 1px solid #b8d4da;
            border-radius: 6px;
            background-color: #fafcfd;
            font-family: 'Monaco', 'Consolas', monospace;
            font-size: 11px;
            color: #2c5f6a;
        }
        QCheckBox {
            spacing: 8px;
            font-family: 'Poppins', 'Segoe UI', sans-serif;
            color: #1a6b7c;
        }
        QLabel {
            color: #1a6b7c;
            font-family: 'Poppins', 'Segoe UI', sans-serif;
        }
    """)

    window = StemSightGUI()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
