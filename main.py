# ==============================================================================
# Application Professionnelle de Chiffrement Vidéo par Réseaux de Neurones
# Architecture : Modèle-Vue-Contrôleur (MVC)
# ==============================================================================

import sys
import os
import threading
import time
from pathlib import Path
from datetime import datetime
import traceback

# Imports GUI
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import tkinter.font as tkFont

# Imports scientifiques
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model, save_model
from tensorflow.keras.layers import Input, Flatten, Reshape, Layer
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import seaborn as sns

from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from PIL import Image, ImageTk

# Configuration TensorFlow
tf.config.experimental.set_memory_growth(tf.config.list_physical_devices('GPU')[0], True) if tf.config.list_physical_devices('GPU') else None
tf.get_logger().setLevel('ERROR')

# ==============================================================================
# MODÈLE - Couches personnalisées et métriques
# ==============================================================================

class HybridActivation(Layer):
    """Fonction d'activation hybride personnalisée."""
    def __init__(self, alpha=0.5, **kwargs):
        super(HybridActivation, self).__init__(**kwargs)
        self.alpha = alpha

    def call(self, inputs):
        return self.alpha * tf.nn.relu(inputs) + (1 - self.alpha) * tf.nn.sigmoid(inputs)
    
    def get_config(self):
        config = super().get_config()
        config.update({"alpha": self.alpha})
        return config

class CustomDense(Layer):
    """Couche dense personnalisée."""
    def __init__(self, units, **kwargs):
        super(CustomDense, self).__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        self.w = self.add_weight(
            shape=(input_shape[-1], self.units),
            initializer='random_normal',
            trainable=True,
            name='kernel'
        )
        self.b = self.add_weight(
            shape=(self.units,),
            initializer='random_normal',
            trainable=True,
            name='bias'
        )

    def call(self, inputs):
        return tf.matmul(inputs, self.w) + self.b
    
    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config

class VideoEncryptionModel:
    """Modèle métier pour le chiffrement vidéo."""
    
    def __init__(self):
        self.model = None
        self.training_history = {'loss': [], 'accuracy': [], 'epoch': []}
        self.metrics_history = {
            'psnr': [], 'ssim': [], 'entropy': [], 
            'correlation': [], 'vif': []
        }
        self.is_training = False
        
    def create_model(self, input_shape=(128, 128, 5)):
        """Création du réseau de neurones personnalisé."""
        inputs = Input(shape=input_shape, name='features_input')
        x = Flatten(name='flatten_features')(inputs)
        
        # Couches denses personnalisées
        x = CustomDense(512, name='dense_512')(x)
        x = HybridActivation(alpha=0.5, name='hybrid_activation_1')(x)
        
        x = CustomDense(256, name='dense_256')(x)
        x = HybridActivation(alpha=0.3, name='hybrid_activation_2')(x)
        
        x = CustomDense(128, name='dense_128')(x)
        x = HybridActivation(alpha=0.7, name='hybrid_activation_3')(x)
        
        # Sortie pour la clé de chiffrement
        x = CustomDense(128 * 128 * 3, name='encryption_key_dense')(x)
        outputs = Reshape((128, 128, 3), name='encryption_key_output')(x)
        
        self.model = Model(inputs, outputs, name='VideoEncryptionModel')
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='mean_squared_error',
            metrics=['accuracy']
        )
        
        return self.model
    
    def save_model(self, filepath):
        """Sauvegarde du modèle."""
        if self.model:
            self.model.save(filepath, save_format='tf')
            return True
        return False
    
    def load_model(self, filepath):
        """Chargement du modèle."""
        try:
            # Enregistrement des couches personnalisées
            custom_objects = {
                'HybridActivation': HybridActivation,
                'CustomDense': CustomDense
            }
            self.model = load_model(filepath, custom_objects=custom_objects)
            return True
        except Exception as e:
            print(f"Erreur lors du chargement du modèle : {e}")
            return False

class VideoProcessor:
    """Processeur vidéo avec transformations mathématiques."""
    
    @staticmethod
    def apply_fourier_transform(img_gray):
        """Transformation de Fourier 2D."""
        f_transform = np.fft.fft2(img_gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = 20 * np.log(np.abs(f_shift) + 1)
        phase = np.angle(f_shift)
        return magnitude, phase
    
    @staticmethod
    def apply_riesz_transform(img_gray):
        """Transformation de Riesz."""
        # Calcul des gradients
        gradient_x, gradient_y = np.gradient(img_gray.astype(np.float64))
        magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
        angle = np.arctan2(gradient_y, gradient_x)
        
        # Redimensionnement
        magnitude_resized = cv2.resize(magnitude, (128, 128))
        angle_resized = cv2.resize(angle, (128, 128))
        
        return magnitude_resized, angle_resized
    
    @staticmethod
    def xor_encryption(frame, key):
        """Chiffrement XOR pixel à pixel."""
        key_uint8 = np.uint8(np.clip(key * 255, 0, 255))
        return np.bitwise_xor(frame, key_uint8)
    
    @staticmethod
    def extract_features(frame):
        """Extraction des caractéristiques multi-modales."""
        # Redimensionnement et conversion
        resized = cv2.resize(frame, (128, 128))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        
        # Transformations mathématiques
        fourier_mag, fourier_phase = VideoProcessor.apply_fourier_transform(gray)
        riesz_mag, riesz_angle = VideoProcessor.apply_riesz_transform(gray)
        
        # Normalisation
        fourier_mag = cv2.resize(fourier_mag, (128, 128))
        fourier_phase = cv2.resize(fourier_phase, (128, 128))
        
        # Bruit aléatoire pour la robustesse
        noise = np.random.rand(128, 128)
        
        # Empilement des caractéristiques
        features = np.stack([
            fourier_mag, fourier_phase, 
            riesz_mag, riesz_angle, noise
        ], axis=-1)
        
        # Normalisation finale
        features = features / (np.max(features) + 1e-8)
        
        return features, resized

class MetricsCalculator:
    """Calculateur de métriques de qualité."""
    
    @staticmethod
    def calculate_psnr(original, processed):
        """Peak Signal-to-Noise Ratio."""
        mse = np.mean((original - processed) ** 2)
        if mse == 0:
            return float('inf')
        max_pixel = 255.0
        psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
        return psnr
    
    @staticmethod
    def calculate_ssim(original, processed):
        """Structural Similarity Index."""
        # Conversion en niveaux de gris
        if len(original.shape) == 3:
            original = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        if len(processed.shape) == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        
        # Paramètres SSIM
        mu1 = np.mean(original)
        mu2 = np.mean(processed)
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = np.var(original)
        sigma2_sq = np.var(processed)
        sigma12 = np.mean((original - mu1) * (processed - mu2))
        
        # Constantes
        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2
        
        ssim = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / \
               ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
        
        return ssim
    
    @staticmethod
    def calculate_entropy(image):
        """Entropie de Shannon."""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        hist, _ = np.histogram(image, bins=256, range=(0, 256))
        hist = hist / np.sum(hist)  # Normalisation
        hist = hist[hist > 0]  # Suppression des zéros
        entropy = -np.sum(hist * np.log2(hist))
        return entropy
    
    @staticmethod
    def calculate_correlation(original, processed):
        """Coefficient de corrélation."""
        original_flat = original.flatten()
        processed_flat = processed.flatten()
        correlation = np.corrcoef(original_flat, processed_flat)[0, 1]
        return correlation if not np.isnan(correlation) else 0.0
    
    @staticmethod
    def calculate_vif(original, processed):
        """Visual Information Fidelity (approximation)."""
        if len(original.shape) == 3:
            original = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        if len(processed.shape) == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        
        # Approximation VIF basée sur la variance
        var_original = np.var(original)
        var_processed = np.var(processed)
        mse = np.mean((original - processed) ** 2)
        
        if var_original == 0:
            return 0.0
        
        vif = var_processed / (var_original + mse + 1e-8)
        return np.clip(vif, 0, 1)

# ==============================================================================
# VUE - Interface Graphique Professionnelle
# ==============================================================================

class ModernStyle:
    """Style moderne pour l'interface."""
    
    # Palette de couleurs professionnelle
    COLORS = {
        'primary': '#2C3E50',      # Bleu foncé
        'secondary': '#3498DB',    # Bleu clair
        'accent': '#E74C3C',       # Rouge
        'success': '#27AE60',      # Vert
        'warning': '#F39C12',      # Orange
        'background': '#ECF0F1',   # Gris clair
        'surface': '#FFFFFF',      # Blanc
        'text': '#2C3E50',         # Texte foncé
        'text_light': '#7F8C8D'    # Texte clair
    }
    
    @classmethod
    def configure_ttk_style(cls):
        """Configuration du style TTK."""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configuration des styles personnalisés
        style.configure('Modern.TButton',
                       background=cls.COLORS['secondary'],
                       foreground='white',
                       borderwidth=0,
                       focuscolor='none',
                       padding=(10, 5))
        
        style.configure('Accent.TButton',
                       background=cls.COLORS['accent'],
                       foreground='white',
                       borderwidth=0,
                       focuscolor='none',
                       padding=(10, 5))
        
        style.configure('Success.TButton',
                       background=cls.COLORS['success'],
                       foreground='white',
                       borderwidth=0,
                       focuscolor='none',
                       padding=(10, 5))

class VideoEncryptionGUI:
    """Interface graphique principale."""
    
    def __init__(self, controller):
        self.controller = controller
        self.root = tk.Tk()
        self.setup_main_window()
        self.create_widgets()
        self.setup_matplotlib_style()
        
        # AJOUT : Affichage automatique d'une vidéo par défaut
        self.load_default_video()

    def load_default_video(self):
        """Charge et affiche automatiquement les 3 vidéos (originale, chiffrée, déchiffrée) au démarrage."""
        
        # Chemins possibles pour les vidéos
        video_paths = {
            'original': None,
            'encrypted': None,
            'decrypted': None
        }
        
        # Option 1: Chemins spécifiques
        default_paths = {
            'original': r'D:\Doc Master\M2\Réseaux de neurones\evaluation\test_video.mp4',  # Votre vidéo originale
            'encrypted': r'D:\Doc Master\M2\Réseaux de neurones\evaluation\output\encrypted_video.mp4',  # Vidéo chiffrée
            'decrypted': r'D:\Doc Master\M2\Réseaux de neurones\evaluation\output\decrypted_video.mp4'   # Vidéo déchiffrée
        }
        
        # Vérifier les chemins spécifiques
        for video_type, path in default_paths.items():
            if os.path.exists(path):
                video_paths[video_type] = path
                print(f"✅ {video_type.capitalize()} trouvée : {path}")
        
        # Option 2: Recherche dans les dossiers
        search_folders = {
            'original': ['videos', '.'],  # Chercher dans 'videos' puis répertoire courant
            'encrypted': ['output'],
            'decrypted': ['output']
        }
        
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
        
        # Recherche automatique si pas trouvé avec chemins spécifiques
        for video_type, folders in search_folders.items():
            if video_paths[video_type] is None:  # Si pas encore trouvé
                for folder in folders:
                    if os.path.exists(folder):
                        try:
                            for file in os.listdir(folder):
                                file_path = os.path.join(folder, file)
                                if any(file.lower().endswith(ext) for ext in video_extensions):
                                    # Logique de sélection par nom de fichier
                                    file_lower = file.lower()
                                    if video_type == 'original' and not any(keyword in file_lower for keyword in ['encrypt', 'decrypt', 'cipher']):
                                        video_paths['original'] = file_path
                                        break
                                    elif video_type == 'encrypted' and any(keyword in file_lower for keyword in ['encrypt', 'cipher']):
                                        video_paths['encrypted'] = file_path
                                        break
                                    elif video_type == 'decrypted' and any(keyword in file_lower for keyword in ['decrypt']):
                                        video_paths['decrypted'] = file_path
                                        break
                            if video_paths[video_type]:  # Si trouvé, sortir de la boucle des dossiers
                                break
                        except Exception as e:
                            print(f"Erreur lors de la recherche dans {folder}: {e}")
        
        # Afficher les résultats de la recherche
        found_videos = []
        for video_type, path in video_paths.items():
            if path:
                found_videos.append(f"{video_type}: {os.path.basename(path)}")
        
        if found_videos:
            print(f"Vidéos trouvées : {', '.join(found_videos)}")
            
            # Afficher toutes les vidéos trouvées
            self.display_videos(
                original_path=video_paths['original'],
                encrypted_path=video_paths['encrypted'],
                decrypted_path=video_paths['decrypted']
            )
            
            # Mettre à jour les variables d'interface
            if video_paths['original']:
                self.input_video_var.set(os.path.basename(video_paths['original']))
                if self.controller:
                    self.controller.input_video_path = video_paths['original']
            
            # Messages de log
            status_messages = []
            for video_type, path in video_paths.items():
                if path:
                    status_messages.append(f"{video_type}")
                    self.add_log(f"✅ Vidéo {video_type} : {os.path.basename(path)}")
            
            self.status_var.set(f"Vidéos chargées : {', '.join(status_messages)}")
            
            # Basculer automatiquement vers l'onglet aperçu vidéo
            if hasattr(self, 'notebook'):
                for i in range(self.notebook.index("end")):
                    if "Aperçu" in self.notebook.tab(i, "text"):
                        self.notebook.select(i)
                        break
        else:
            print("Aucune vidéo trouvée.")
            self.add_log("ℹ️ Aucune vidéo par défaut trouvée.")
            self.status_var.set("Prêt - Aucune vidéo chargée")
        
    def create_action_section(self, parent):
        """Section des actions principales."""
        action_frame = ttk.LabelFrame(parent, text="🚀 Actions", padding="5")
        action_frame.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        action_frame.columnconfigure(0, weight=1)
        action_frame.columnconfigure(1, weight=1)
        
        # Boutons principaux - Ligne 1
        ttk.Button(action_frame, text="🧠 Nouvel Entraînement", 
                command=self.controller.start_new_training,
                style='Modern.TButton').grid(row=0, column=0, sticky="ew", padx=(0, 5), pady=2)
        
        ttk.Button(action_frame, text="📁 Charger Modèle", 
                command=self.controller.load_existing_model,
                style='Modern.TButton').grid(row=0, column=1, sticky="ew", padx=(5, 0), pady=2)
        
        # Boutons principaux - Ligne 2
        ttk.Button(action_frame, text="🔐 Chiffrer Vidéo", 
                command=self.controller.encrypt_video,
                style='Accent.TButton').grid(row=1, column=0, sticky="ew", padx=(0, 5), pady=2)
        
        ttk.Button(action_frame, text="🔓 Déchiffrer Vidéo", 
                command=self.controller.decrypt_video,
                style='Success.TButton').grid(row=1, column=1, sticky="ew", padx=(5, 0), pady=2)
        
        # NOUVEAU : Bouton pour afficher toutes les vidéos - Ligne 3
        ttk.Button(action_frame, text="🎥 Afficher Toutes les Vidéos", 
                command=self.controller.display_all_videos,
                style='Modern.TButton').grid(row=2, column=0, columnspan=2, sticky="ew", pady=2)
        
        # Barre de progression
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(action_frame, variable=self.progress_var, mode='determinate')
        self.progress_bar.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 5))
        
        self.progress_label_var = tk.StringVar(value="Prêt")
        ttk.Label(action_frame, textvariable=self.progress_label_var).grid(row=4, column=0, columnspan=2)

    def load_specific_videos(self, original_path=None, encrypted_path=None, decrypted_path=None):
        """Méthode utilitaire pour charger des vidéos spécifiques."""
        paths_to_check = {}
        if original_path:
            paths_to_check['original'] = original_path
        if encrypted_path:
            paths_to_check['encrypted'] = encrypted_path  
        if decrypted_path:
            paths_to_check['decrypted'] = decrypted_path
        
        valid_paths = {}
        for video_type, path in paths_to_check.items():
            if os.path.exists(path):
                valid_paths[video_type] = path
                self.add_log(f"✅ Chargement {video_type} : {os.path.basename(path)}")
            else:
                self.add_log(f"❌ Fichier non trouvé {video_type} : {path}")
        
        if valid_paths:
            self.display_videos(
                original_path=valid_paths.get('original'),
                encrypted_path=valid_paths.get('encrypted'),
                decrypted_path=valid_paths.get('decrypted')
            )
            return True
        return False

    def add_log(self, message):
        """Ajoute un message dans la section des logs avec timestamp."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_message = f"[{timestamp}] {message}\n"
        self.logs_text.insert(tk.END, log_message)
        self.logs_text.see(tk.END)  # Faire défiler vers le bas



    def encrypt_video(self):
        original_path, encrypted_path = self.controller.encrypt_video()
        if original_path and encrypted_path:
            self.display_videos(original_path=original_path, encrypted_path=encrypted_path)
            self.calculate_metrics(original_path, encrypted_path)

    def setup_detailed_metrics_plots(self):
        """Configuration des graphiques pour les métriques détaillées."""
        # Exemple de configuration pour les métriques détaillées
        ax1 = self.metrics_fig.add_subplot(2, 2, 1)
        ax1.set_title("Histogramme des Entropies")
        ax1.set_xlabel("Valeur")
        ax1.set_ylabel("Fréquence")
        ax1.grid(True)

        ax2 = self.metrics_fig.add_subplot(2, 2, 2)
        ax2.set_title("Corrélation")
        ax2.set_xlabel("Échantillons")
        ax2.set_ylabel("Valeur")
        ax2.grid(True)

        ax3 = self.metrics_fig.add_subplot(2, 2, 3)
        ax3.set_title("VIF (Visual Information Fidelity)")
        ax3.set_xlabel("Échantillons")
        ax3.set_ylabel("Valeur")
        ax3.grid(True)

        ax4 = self.metrics_fig.add_subplot(2, 2, 4)
        ax4.set_title("Autres métriques")
        ax4.set_xlabel("Échantillons")
        ax4.set_ylabel("Valeur")
        ax4.grid(True)

    def clear_logs(self):
        """Efface le contenu de la section des logs."""
        self.logs_text.delete('1.0', tk.END)

    def update_time(self):
        """Met à jour l'horloge affichée dans l'en-tête."""
        current_time = time.strftime("%H:%M:%S")
        self.time_var.set(f"Heure actuelle : {current_time}")
        # Planifie une mise à jour toutes les secondes
        self.root.after(1000, self.update_time)
        
    def setup_main_window(self):
        """Configuration de la fenêtre principale."""
        self.root.title("Application Professionnelle de Chiffrement Vidéo - v1.0")
        self.root.geometry("1400x900")
        self.root.minsize(1200, 800)
        
        # Configuration du style
        ModernStyle.configure_ttk_style()
        self.root.configure(bg=ModernStyle.COLORS['background'])
        
        # Icône (optionnel)
        try:
            # self.root.iconbitmap('icon.ico')  # Décommentez si vous avez une icône
            pass
        except:
            pass
    
    def create_widgets(self):
        """Création des widgets principaux."""
        # Frame principal avec padding
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky="nsew")
        
        # Configuration de la grille
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # En-tête
        self.create_header(main_frame)
        
        # Contenu principal
        content_frame = ttk.Frame(main_frame)
        content_frame.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(10, 0))
        content_frame.columnconfigure(0, weight=1)
        content_frame.columnconfigure(1, weight=1)
        content_frame.rowconfigure(0, weight=1)
        
        # Panneau de contrôle (gauche)
        self.create_control_panel(content_frame)
        
        # Panneau de visualisation (droite)
        self.create_visualization_panel(content_frame)
        
        # Barre de statut
        self.create_status_bar(main_frame)
    
    def create_header(self, parent):
        """Création de l'en-tête."""
        header_frame = ttk.Frame(parent)
        header_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        
        # Titre principal
        title_font = tkFont.Font(family="Arial", size=16, weight="bold")
        title_label = ttk.Label(header_frame, 
                               text="🔐 Chiffrement Vidéo par Réseaux de Neurones",
                               font=title_font)
        title_label.grid(row=0, column=0, sticky="w")
        
        # Informations système
        info_frame = ttk.Frame(header_frame)
        info_frame.grid(row=0, column=1, sticky="e")
        
        # Status du modèle
        self.model_status_var = tk.StringVar(value="⚪ Modèle: Non chargé")
        model_status_label = ttk.Label(info_frame, textvariable=self.model_status_var)
        model_status_label.grid(row=0, column=0, padx=(0, 20))
        
        # Horloge
        self.time_var = tk.StringVar()
        time_label = ttk.Label(info_frame, textvariable=self.time_var)
        time_label.grid(row=0, column=1)
        self.update_time()
    
    def create_control_panel(self, parent):
        """Création du panneau de contrôle."""
        control_frame = ttk.LabelFrame(parent, text="🎛️ Contrôles", padding="10")
        control_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        control_frame.columnconfigure(0, weight=1)
        
        # Section fichiers
        self.create_file_section(control_frame)
        
        # Section actions
        self.create_action_section(control_frame)
        
        # Section métriques
        self.create_metrics_section(control_frame)
        
        # Section logs
        self.create_logs_section(control_frame)
    
    def create_file_section(self, parent):
        """Section de gestion des fichiers."""
        file_frame = ttk.LabelFrame(parent, text="📁 Fichiers", padding="5")
        file_frame.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        file_frame.columnconfigure(1, weight=1)
        
        # Sélection vidéo d'entrée
        ttk.Label(file_frame, text="Vidéo source:").grid(row=0, column=0, sticky="w", pady=2)
        self.input_video_var = tk.StringVar(value="Aucune vidéo sélectionnée")
        ttk.Label(file_frame, textvariable=self.input_video_var, 
                 foreground=ModernStyle.COLORS['text_light']).grid(row=0, column=1, sticky="ew", padx=(10, 0))
        
        ttk.Button(file_frame, text="Parcourir", 
                  command=self.controller.select_input_video,
                  style='Modern.TButton').grid(row=0, column=2, padx=(10, 0))
        
        # Dossier de sortie
        ttk.Label(file_frame, text="Dossier sortie:").grid(row=1, column=0, sticky="w", pady=2)
        self.output_dir_var = tk.StringVar(value="./output/")
        ttk.Label(file_frame, textvariable=self.output_dir_var,
                 foreground=ModernStyle.COLORS['text_light']).grid(row=1, column=1, sticky="ew", padx=(10, 0))
        
        ttk.Button(file_frame, text="Changer", 
                  command=self.controller.select_output_directory,
                  style='Modern.TButton').grid(row=1, column=2, padx=(10, 0))
    
    def create_action_section(self, parent):
        """Section des actions principales."""
        action_frame = ttk.LabelFrame(parent, text="🚀 Actions", padding="5")
        action_frame.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        action_frame.columnconfigure(0, weight=1)
        action_frame.columnconfigure(1, weight=1)
        
        # Boutons principaux
        ttk.Button(action_frame, text="🧠 Nouvel Entraînement", 
                  command=self.controller.start_new_training,
                  style='Modern.TButton').grid(row=0, column=0, sticky="ew", padx=(0, 5), pady=2)
        
        ttk.Button(action_frame, text="📁 Charger Modèle", 
                  command=self.controller.load_existing_model,
                  style='Modern.TButton').grid(row=0, column=1, sticky="ew", padx=(5, 0), pady=2)
        
        ttk.Button(action_frame, text="🔐 Chiffrer Vidéo", 
                  command=self.controller.encrypt_video,
                  style='Accent.TButton').grid(row=1, column=0, sticky="ew", padx=(0, 5), pady=2)
        
        ttk.Button(action_frame, text="🔓 Déchiffrer Vidéo", 
                  command=self.controller.decrypt_video,
                  style='Success.TButton').grid(row=1, column=1, sticky="ew", padx=(5, 0), pady=2)
        
        # Barre de progression
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(action_frame, variable=self.progress_var, mode='determinate')
        self.progress_bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 5))
        
        self.progress_label_var = tk.StringVar(value="Prêt")
        ttk.Label(action_frame, textvariable=self.progress_label_var).grid(row=3, column=0, columnspan=2)
    
    def create_metrics_section(self, parent):
        """Section d'affichage des métriques."""
        metrics_frame = ttk.LabelFrame(parent, text="📊 Métriques en Temps Réel", padding="5")
        metrics_frame.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        metrics_frame.columnconfigure(1, weight=1)

        # Variables pour les métriques
        self.metrics_vars = {
            'psnr': tk.StringVar(value="--"),
            'ssim': tk.StringVar(value="--"),
            'entropy': tk.StringVar(value="--"),
            'correlation': tk.StringVar(value="--"),
            'vif': tk.StringVar(value="--")
        }

        metrics_labels = {
            'psnr': 'PSNR (dB):',
            'ssim': 'SSIM:',
            'entropy': 'Entropie:',
            'correlation': 'Corrélation:',
            'vif': 'VIF:'
        }

        row = 0
        for metric, label in metrics_labels.items():
            ttk.Label(metrics_frame, text=label).grid(row=row, column=0, sticky="w", pady=1)
            ttk.Label(metrics_frame, textvariable=self.metrics_vars[metric],
                      foreground=ModernStyle.COLORS['secondary']).grid(row=row, column=1, sticky="e", pady=1)
            row += 1

        # Bouton pour simuler une mise à jour des métriques (à des fins de test)
        ttk.Button(metrics_frame, text="Mettre à jour les métriques",
                   command=self.update_metrics).grid(row=row, column=0, columnspan=2, pady=(10, 0))

    def update_performance_plots(self, loss_values, accuracy_values):
        """Met à jour les graphiques de performance."""
        self.loss_ax.clear()
        self.loss_ax.plot(loss_values, label="Perte")
        self.loss_ax.set_title("Perte (Loss)")
        self.loss_ax.set_xlabel("Épochs")
        self.loss_ax.set_ylabel("Valeur de la perte")
        self.loss_ax.legend()

        self.accuracy_ax.clear()
        self.accuracy_ax.plot(accuracy_values, label="Précision")
        self.accuracy_ax.set_title("Précision (Accuracy)")
        self.accuracy_ax.set_xlabel("Épochs")
        self.accuracy_ax.set_ylabel("Précision (%)")
        self.accuracy_ax.legend()

        self.perf_canvas.draw()

    def update_metrics(self):
        """Met à jour les métriques affichées."""
        # Exemple de mise à jour des métriques avec des valeurs fictives
        self.metrics_vars['psnr'].set(f"{np.random.uniform(30, 50):.2f}")
        self.metrics_vars['ssim'].set(f"{np.random.uniform(0.8, 1.0):.3f}")
        self.metrics_vars['entropy'].set(f"{np.random.uniform(7, 8):.2f}")
        self.metrics_vars['correlation'].set(f"{np.random.uniform(0.9, 1.0):.3f}")
        self.metrics_vars['vif'].set(f"{np.random.uniform(0.5, 1.0):.3f}")
    
    def create_logs_section(self, parent):
        """Section des logs."""
        logs_frame = ttk.LabelFrame(parent, text="📝 Journal", padding="5")
        logs_frame.grid(row=3, column=0, sticky="nsew", pady=(0, 10))
        logs_frame.columnconfigure(0, weight=1)
        logs_frame.rowconfigure(0, weight=1)
        
        # Zone de texte avec scrollbar
        self.logs_text = scrolledtext.ScrolledText(logs_frame, height=8, width=50)
        self.logs_text.grid(row=0, column=0, sticky="nsew")
        
        # Bouton pour effacer les logs
        ttk.Button(logs_frame, text="Effacer", 
                  command=self.clear_logs).grid(row=1, column=0, pady=(5, 0))
    
    def create_visualization_panel(self, parent):
        """Création du panneau de visualisation."""
        viz_frame = ttk.LabelFrame(parent, text="📈 Visualisation et Analyse", padding="10")
        viz_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        viz_frame.columnconfigure(0, weight=1)
        viz_frame.rowconfigure(0, weight=1)
        
        # Notebook pour les onglets
        self.notebook = ttk.Notebook(viz_frame)
        self.notebook.grid(row=0, column=0, sticky="nsew")
        
        # Onglet graphiques de performance
        self.create_performance_tab()
        
        # Onglet métriques détaillées
        self.create_detailed_metrics_tab()
        
        # Onglet aperçu vidéo
        self.create_video_preview_tab()
    
    def create_performance_tab(self):
        """Onglet des graphiques de performance."""
        perf_frame = ttk.Frame(self.notebook)
        self.notebook.add(perf_frame, text="📊 Performance")
        perf_frame.columnconfigure(0, weight=1)
        perf_frame.rowconfigure(0, weight=1)
        
        # Figure matplotlib
        self.perf_fig = Figure(figsize=(10, 6), dpi=100)
        self.perf_canvas = FigureCanvasTkAgg(self.perf_fig, perf_frame)
        self.perf_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        
        # Initialisation des sous-graphiques
        self.loss_ax = self.perf_fig.add_subplot(2, 2, 1)
        self.accuracy_ax = self.perf_fig.add_subplot(2, 2, 2)
        self.psnr_ax = self.perf_fig.add_subplot(2, 2, 3)
        self.ssim_ax = self.perf_fig.add_subplot(2, 2, 4)
        
        self.setup_performance_plots()
        
    def create_detailed_metrics_tab(self):
        """Onglet des métriques détaillées."""
        metrics_frame = ttk.Frame(self.notebook)
        self.notebook.add(metrics_frame, text="🔍 Métriques Détaillées")
        metrics_frame.columnconfigure(0, weight=1)
        metrics_frame.rowconfigure(0, weight=1)
        
        # Figure pour métriques détaillées
        self.metrics_fig = Figure(figsize=(10, 8), dpi=100)
        self.metrics_canvas = FigureCanvasTkAgg(self.metrics_fig, metrics_frame)
        self.metrics_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        
        # Configuration des métriques
        self.setup_detailed_metrics_plots()
    
    def create_video_preview_tab(self):
        """Onglet d'aperçu vidéo."""
        preview_frame = ttk.Frame(self.notebook)
        self.notebook.add(preview_frame, text="🎥 Aperçu Vidéo")
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.columnconfigure(1, weight=1)
        preview_frame.columnconfigure(2, weight=1)
        preview_frame.rowconfigure(1, weight=1)

        # Labels pour les types de vidéos
        ttk.Label(preview_frame, text="Originale", font=('Arial', 12, 'bold')).grid(row=0, column=0, pady=5)
        ttk.Label(preview_frame, text="Chiffrée", font=('Arial', 12, 'bold')).grid(row=0, column=1, pady=5)
        ttk.Label(preview_frame, text="Déchiffrée", font=('Arial', 12, 'bold')).grid(row=0, column=2, pady=5)

        # Zones d'affichage des frames
        self.original_frame_label = ttk.Label(preview_frame, text="Aucune vidéo", background='black', foreground='white')
        self.original_frame_label.grid(row=1, column=0, sticky="nsew", padx=2)

        self.encrypted_frame_label = ttk.Label(preview_frame, text="Aucune vidéo", background='black', foreground='white')
        self.encrypted_frame_label.grid(row=1, column=1, sticky="nsew", padx=2)

        self.decrypted_frame_label = ttk.Label(preview_frame, text="Aucune vidéo", background='black', foreground='white')
        self.decrypted_frame_label.grid(row=1, column=2, sticky="nsew", padx=2)
        
    def display_videos(self, original_path=None, encrypted_path=None, decrypted_path=None):
        """Affiche les vidéos originale, chiffrée et déchiffrée dans l'interface."""
        
        def update_frame(cap, label, video_type=""):
            try:
                ret, frame = cap.read()
                if ret:
                    # Convertir en RGB pour tkinter
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # Redimensionner pour l'affichage (maintenir le ratio)
                    frame = cv2.resize(frame, (200, 200))
                    
                    # Créer l'image tkinter
                    img = ImageTk.PhotoImage(image=Image.fromarray(frame))
                    label.config(image=img, text="")  # Supprimer le texte par défaut
                    label.image = img  # Garder une référence
                    
                    # Programmer la prochaine frame (30 FPS = ~33ms)
                    label.after(33, lambda: update_frame(cap, label, video_type))
                else:
                    # Fin de la vidéo - redémarrer en boucle
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Revenir au début
                    update_frame(cap, label, video_type)  # Redémarrer
            except Exception as e:
                print(f"Erreur lors de la lecture de la vidéo {video_type}: {e}")
                label.config(text=f"Erreur {video_type}", background='red', foreground='white')
                cap.release()

        # Charger et afficher la vidéo originale
        if original_path and os.path.exists(original_path):
            print(f"Chargement de la vidéo originale : {original_path}")
            cap_original = cv2.VideoCapture(original_path)
            if cap_original.isOpened():
                update_frame(cap_original, self.original_frame_label, "originale")
                self.add_log(f"✅ Vidéo originale chargée")
            else:
                print("Erreur : Impossible d'ouvrir la vidéo originale.")
                self.original_frame_label.config(text="Erreur\nVidéo originale", background='red', foreground='white')
                self.add_log("❌ Erreur lors du chargement de la vidéo originale")

        # Charger et afficher la vidéo chiffrée
        if encrypted_path and os.path.exists(encrypted_path):
            print(f"Chargement de la vidéo chiffrée : {encrypted_path}")
            cap_encrypted = cv2.VideoCapture(encrypted_path)
            if cap_encrypted.isOpened():
                update_frame(cap_encrypted, self.encrypted_frame_label, "chiffrée")
                self.add_log(f"✅ Vidéo chiffrée chargée")
            else:
                print("Erreur : Impossible d'ouvrir la vidéo chiffrée.")
                self.encrypted_frame_label.config(text="Erreur\nVidéo chiffrée", background='red', foreground='white')
                self.add_log("❌ Erreur lors du chargement de la vidéo chiffrée")

        # Charger et afficher la vidéo déchiffrée
        if decrypted_path and os.path.exists(decrypted_path):
            print(f"Chargement de la vidéo déchiffrée : {decrypted_path}")
            cap_decrypted = cv2.VideoCapture(decrypted_path)
            if cap_decrypted.isOpened():
                update_frame(cap_decrypted, self.decrypted_frame_label, "déchiffrée")
                self.add_log(f"✅ Vidéo déchiffrée chargée")
            else:
                print("Erreur : Impossible d'ouvrir la vidéo déchiffrée.")
                self.decrypted_frame_label.config(text="Erreur\nVidéo déchiffrée", background='red', foreground='white')
                self.add_log("❌ Erreur lors du chargement de la vidéo déchiffrée")

    def create_status_bar(self, parent):
        """Création de la barre de statut."""
        status_frame = ttk.Frame(parent)
        status_frame.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        status_frame.columnconfigure(1, weight=1)
        
        # Statut général
        self.status_var = tk.StringVar(value="Application initialisée - Prêt")
        ttk.Label(status_frame, textvariable=self.status_var).grid(row=0, column=0, sticky="w")
        
        # Informations de version
        version_label = ttk.Label(status_frame, text="v1.0 | Neural Network Video Encryption", 
                                 foreground=ModernStyle.COLORS['text_light'])
        version_label.grid(row=0, column=1, sticky="e")
    
    def setup_matplotlib_style(self):
        """Configuration du style matplotlib."""
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def setup_performance_plots(self):
        """Configuration des graphiques de performance."""
        # Configuration pour la perte
        self.loss_ax.set_title("Perte (Loss)")
        self.loss_ax.set_xlabel("Épochs")
        self.loss_ax.set_ylabel("Valeur de la perte")
        self.loss_ax.grid(True)

        # Configuration pour la précision
        self.accuracy_ax.set_title("Précision (Accuracy)")
        self.accuracy_ax.set_xlabel("Épochs")
        self.accuracy_ax.set_ylabel("Précision (%)")
        self.accuracy_ax.grid(True)

        # Configuration pour PSNR
        self.psnr_ax.set_title("PSNR (dB)")
        self.psnr_ax.set_xlabel("Épochs")
        self.psnr_ax.set_ylabel("Valeur PSNR")
        self.psnr_ax.grid(True)

        # Configuration pour SSIM
        self.ssim_ax.set_title("SSIM")
        self.ssim_ax.set_xlabel("Épochs")
        self.ssim_ax.set_ylabel("Valeur SSIM")
        self.ssim_ax.grid(True)

import cv2
import os
import numpy as np
from tkinter import filedialog, messagebox
from tensorflow.keras.models import load_model
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

class Controller:
    """Contrôleur pour gérer les actions de l'interface."""

    def __init__(self, gui):
        self.gui = gui  # Référence à l'interface graphique
        self.input_video_path = None
        self.output_directory = None
        self.model = None
        
        # Définir un dossier de sortie par défaut
        self.set_default_output_directory()

    # Ajoutez ces méthodes à votre classe Controller

    def display_all_videos(self):
        """Force l'affichage de toutes les vidéos disponibles."""
        if not hasattr(self.gui, 'display_videos'):
            return
        
        # Chemins des vidéos
        original_path = self.input_video_path
        encrypted_path = os.path.join(self.output_directory, "encrypted_video.avi") if self.output_directory else None
        decrypted_path = os.path.join(self.output_directory, "decrypted_video.avi") if self.output_directory else None
        
        # Vérifier quelles vidéos existent
        videos_found = []
        paths = {
            'original': original_path,
            'encrypted': encrypted_path,
            'decrypted': decrypted_path
        }
        
        valid_paths = {}
        for video_type, path in paths.items():
            if path and os.path.exists(path):
                valid_paths[video_type] = path
                videos_found.append(video_type)
        
        if valid_paths:
            print(f"Affichage des vidéos : {', '.join(videos_found)}")
            self.gui.display_videos(
                original_path=valid_paths.get('original'),
                encrypted_path=valid_paths.get('encrypted'),
                decrypted_path=valid_paths.get('decrypted')
            )
            
            if hasattr(self.gui, 'add_log'):
                self.gui.add_log(f"🎥 Affichage : {', '.join(videos_found)}")
            
            # Basculer vers l'onglet aperçu
            if hasattr(self.gui, 'notebook'):
                for i in range(self.gui.notebook.index("end")):
                    if "Aperçu" in self.gui.notebook.tab(i, "text"):
                        self.gui.notebook.select(i)
                        break
            
            return True
        else:
            print("Aucune vidéo à afficher.")
            if hasattr(self.gui, 'add_log'):
                self.gui.add_log("ℹ️ Aucune vidéo disponible pour l'affichage")
            return False

    def check_available_videos(self):
        """Vérifie quelles vidéos sont disponibles."""
        status = {
            'original': False,
            'encrypted': False,
            'decrypted': False
        }
        
        # Vérifier vidéo originale
        if self.input_video_path and os.path.exists(self.input_video_path):
            status['original'] = True
        
        # Vérifier vidéos dans le dossier output
        if self.output_directory:
            encrypted_path = os.path.join(self.output_directory, "encrypted_video.avi")
            decrypted_path = os.path.join(self.output_directory, "decrypted_video.avi")
            
            if os.path.exists(encrypted_path):
                status['encrypted'] = True
            if os.path.exists(decrypted_path):
                status['decrypted'] = True
        
        return status

    def set_default_output_directory(self):
        """Définit un dossier de sortie par défaut si aucun n'est sélectionné."""
        if not self.output_directory:
            # Créer un dossier 'output' dans le répertoire du script
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.output_directory = os.path.join(script_dir, "output")
            
            # Créer le dossier s'il n'existe pas
            if not os.path.exists(self.output_directory):
                os.makedirs(self.output_directory)
                print(f"Dossier de sortie créé : {self.output_directory}")
            
            # Mettre à jour l'interface
            if hasattr(self.gui, 'output_dir_var'):
                self.gui.output_dir_var.set(self.output_directory)

    def select_input_video(self):
        """Sélectionne une vidéo d'entrée."""
        print("Sélection de la vidéo source...")
        filepath = filedialog.askopenfilename(
            title="Sélectionnez une vidéo",
            filetypes=[("Fichiers vidéo", "*.mp4 *.avi *.mov"), ("Tous les fichiers", "*.*")]
        )
        if filepath:
            self.input_video_path = filepath
            print(f"Vidéo sélectionnée : {filepath}")
            
            # Mettre à jour l'interface
            if hasattr(self.gui, 'input_video_var'):
                self.gui.input_video_var.set(os.path.basename(filepath))
            
            # Afficher la vidéo sélectionnée
            if hasattr(self.gui, 'display_videos'):
                self.gui.display_videos(original_path=filepath)
            
            if hasattr(self.gui, 'add_log'):
                self.gui.add_log(f"📁 Vidéo source sélectionnée : {os.path.basename(filepath)}")
        else:
            print("Aucune vidéo sélectionnée.")

    def select_output_directory(self):
        """Sélectionne un dossier de sortie."""
        print("Sélection du dossier de sortie...")
        directory = filedialog.askdirectory(title="Sélectionnez un dossier de sortie")
        if directory:
            self.output_directory = directory
            print(f"Dossier sélectionné : {directory}")
            
            # Mettre à jour l'interface
            if hasattr(self.gui, 'output_dir_var'):
                self.gui.output_dir_var.set(directory)
            
            if hasattr(self.gui, 'add_log'):
                self.gui.add_log(f"📂 Dossier de sortie : {directory}")
        else:
            print("Aucun dossier sélectionné.")

    def start_new_training(self):
        """Démarre un nouvel entraînement."""
        print("Démarrage d'un nouvel entraînement avec des données synthétiques...")
        
        if hasattr(self.gui, 'add_log'):
            self.gui.add_log("🧠 Démarrage de l'entraînement...")
        
        try:
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import Conv2D, MaxPooling2D, UpSampling2D

            # Mise à jour de l'interface
            self.update_gui_status("Initialisation du modèle...", 10)

            # Initialisation du modèle
            print("Initialisation d'un autoencodeur...")
            model = Sequential([
                Conv2D(16, (3, 3), activation='relu', padding='same', input_shape=(64, 64, 1)),
                MaxPooling2D((2, 2), padding='same'),
                Conv2D(8, (3, 3), activation='relu', padding='same'),
                MaxPooling2D((2, 2), padding='same'),
                Conv2D(8, (3, 3), activation='relu', padding='same'),
                UpSampling2D((2, 2)),
                Conv2D(8, (3, 3), activation='relu', padding='same'),
                UpSampling2D((2, 2)),
                Conv2D(1, (3, 3), activation='sigmoid', padding='same')
            ])
            model.compile(optimizer='adam', loss='binary_crossentropy')

            self.update_gui_status("Génération des données d'entraînement...", 30)

            # Génération de données synthétiques
            print("Génération de données synthétiques...")
            x_train = np.random.rand(100, 64, 64, 1)
            y_train = x_train

            self.update_gui_status("Entraînement en cours...", 50)

            # Entraînement du modèle
            print("Entraînement du modèle...")
            history = model.fit(x_train, y_train, epochs=10, batch_size=16, verbose=0)
            
            self.update_gui_status("Entraînement terminé", 100)
            
            print("✅ Entraînement terminé.")
            self.model = model
            
            if hasattr(self.gui, 'add_log'):
                self.gui.add_log("✅ Modèle entraîné avec succès")
            
            if hasattr(self.gui, 'model_status_var'):
                self.gui.model_status_var.set("🟢 Modèle: Prêt")
            
            messagebox.showinfo("Succès", "Modèle entraîné avec succès.")
            
        except Exception as e:
            print(f"Erreur lors de l'entraînement : {e}")
            if hasattr(self.gui, 'add_log'):
                self.gui.add_log(f"❌ Erreur d'entraînement : {str(e)}")
            messagebox.showerror("Erreur", f"Erreur lors de l'entraînement : {str(e)}")

    def load_existing_model(self):
        """Charge un modèle existant."""
        print("Chargement d'un modèle existant...")
        model_path = filedialog.askopenfilename(
            title="Sélectionnez un fichier .h5 du modèle",
            filetypes=[("Fichier modèle Keras", "*.h5")]
        )
        if model_path:
            try:
                self.model = load_model(model_path)
                print(f"Modèle chargé depuis : {model_path}")
                
                if hasattr(self.gui, 'add_log'):
                    self.gui.add_log(f"📂 Modèle chargé : {os.path.basename(model_path)}")
                
                if hasattr(self.gui, 'model_status_var'):
                    self.gui.model_status_var.set("🟢 Modèle: Chargé")
                
                messagebox.showinfo("Succès", "Modèle chargé avec succès.")
            except Exception as e:
                print(f"Erreur lors du chargement : {e}")
                if hasattr(self.gui, 'add_log'):
                    self.gui.add_log(f"❌ Erreur de chargement : {str(e)}")
                messagebox.showerror("Erreur", f"Erreur lors du chargement : {str(e)}")
        else:
            print("Aucun modèle chargé.")

    def encrypt_video(self):
        """Chiffre la vidéo et affiche le résultat automatiquement."""
        print("Chiffrement de la vidéo...")

        if not self.input_video_path or not self.output_directory or self.model is None:
            messagebox.showwarning("Erreur", "Veuillez charger une vidéo, un dossier de sortie et un modèle.")
            return None, None

        # Mise à jour de l'interface - début du chiffrement
        self.update_gui_status("Chiffrement en cours...", 0)

        cap = cv2.VideoCapture(self.input_video_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Créer le dossier de sortie s'il n'existe pas
        if not os.path.exists(self.output_directory):
            os.makedirs(self.output_directory)

        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        output_path = os.path.join(self.output_directory, "encrypted_video.avi")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height), False)

        print(f"Début du chiffrement vidéo (sortie : {output_path})...")
        
        # Ajout de logs dans l'interface
        if hasattr(self.gui, 'add_log'):
            self.gui.add_log(f"🔐 Début du chiffrement de {os.path.basename(self.input_video_path)}")
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (64, 64)) / 255.0
            input_frame = resized.reshape(1, 64, 64, 1)

            predicted = self.model.predict(input_frame, verbose=0)[0]
            predicted_resized = cv2.resize(predicted.squeeze(), (64, 64))
            xor_encrypted = np.bitwise_xor((resized * 255).astype(np.uint8), (predicted_resized * 255).astype(np.uint8))

            encrypted_resized = cv2.resize(xor_encrypted, (width, height))
            out.write(encrypted_resized)
            
            # Mise à jour de la barre de progression
            frame_count += 1
            if total_frames > 0:
                progress = (frame_count / total_frames) * 100
                self.update_gui_status("Chiffrement en cours...", progress)
                if frame_count % 10 == 0:
                    if hasattr(self.gui, 'root'):
                        self.gui.root.update()

        cap.release()
        out.release()
        
        print("✅ Vidéo chiffrée avec succès.")
        
        # Mise à jour finale de l'interface
        self.update_gui_status("Chiffrement terminé", 100)
        
        if hasattr(self.gui, 'add_log'):
            self.gui.add_log(f"✅ Vidéo chiffrée : {os.path.basename(output_path)}")
        
        # IMPORTANT : Affichage automatique des vidéos originale ET chiffrée
        if hasattr(self.gui, 'display_videos'):
            print("Affichage des vidéos originale et chiffrée...")
            self.gui.display_videos(
                original_path=self.input_video_path,
                encrypted_path=output_path
            )
            
            # Switcher vers l'onglet aperçu vidéo
            if hasattr(self.gui, 'notebook'):
                for i in range(self.gui.notebook.index("end")):
                    if "Aperçu" in self.gui.notebook.tab(i, "text"):
                        self.gui.notebook.select(i)
                        break
        
        messagebox.showinfo("Succès", f"Vidéo chiffrée avec succès !\nFichier sauvé : {os.path.basename(output_path)}")
        
        return self.input_video_path, output_path

    def decrypt_video(self):
        """Déchiffre la vidéo et affiche le résultat automatiquement."""
        print("Déchiffrement de la vidéo...")

        # Sélection de la vidéo chiffrée
        encrypted_path = filedialog.askopenfilename(
            title="Sélectionnez la vidéo chiffrée",
            filetypes=[("Fichiers vidéo", "*.avi *.mp4"), ("Tous les fichiers", "*.*")]
        )

        if not encrypted_path or not self.output_directory or self.model is None:
            messagebox.showwarning("Erreur", "Veuillez sélectionner une vidéo chiffrée, un dossier de sortie et charger un modèle.")
            return

        # Mise à jour de l'interface - début du déchiffrement
        self.update_gui_status("Déchiffrement en cours...", 0)

        cap = cv2.VideoCapture(encrypted_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        output_path = os.path.join(self.output_directory, "decrypted_video.avi")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height), isColor=False)

        print(f"Début du déchiffrement vidéo (sortie : {output_path})...")
        
        if hasattr(self.gui, 'add_log'):
            self.gui.add_log(f"🔓 Début du déchiffrement de {os.path.basename(encrypted_path)}")
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_resized = cv2.resize(gray, (64, 64))
            gray_normalized = gray_resized / 255.0
            input_frame = gray_normalized.reshape(1, 64, 64, 1)

            predicted = self.model.predict(input_frame, verbose=0)[0]
            if predicted.ndim == 3:
                predicted = np.squeeze(predicted, axis=-1)
            decrypted = np.bitwise_xor((gray_normalized * 255).astype(np.uint8), (predicted * 255).astype(np.uint8))

            decrypted_resized = cv2.resize(decrypted, (width, height))
            if decrypted_resized.ndim == 3:
                decrypted_resized = cv2.cvtColor(decrypted_resized, cv2.COLOR_BGR2GRAY)

            out.write(decrypted_resized)
            
            frame_count += 1
            if total_frames > 0:
                progress = (frame_count / total_frames) * 100
                self.update_gui_status("Déchiffrement en cours...", progress)
                if frame_count % 10 == 0:
                    if hasattr(self.gui, 'root'):
                        self.gui.root.update()

        cap.release()
        out.release()
        
        print("✅ Vidéo déchiffrée avec succès.")
        
        self.update_gui_status("Déchiffrement terminé", 100)
        
        if hasattr(self.gui, 'add_log'):
            self.gui.add_log(f"✅ Vidéo déchiffrée : {os.path.basename(output_path)}")

        # Affichage automatique des trois vidéos
        if hasattr(self.gui, 'display_videos'):
            print("Affichage des vidéos...")
            self.gui.display_videos(
                original_path=self.input_video_path if self.input_video_path else None,
                encrypted_path=encrypted_path,
                decrypted_path=output_path
            )
            
            if hasattr(self.gui, 'notebook'):
                for i in range(self.gui.notebook.index("end")):
                    if "Aperçu" in self.gui.notebook.tab(i, "text"):
                        self.gui.notebook.select(i)
                        break

        messagebox.showinfo("Succès", f"Vidéo déchiffrée avec succès !\nFichier sauvé : {os.path.basename(output_path)}")

    def update_gui_status(self, message, progress=None):
        """Met à jour le statut et la progression dans l'interface."""
        if hasattr(self.gui, 'status_var'):
            self.gui.status_var.set(message)
        
        if hasattr(self.gui, 'progress_label_var'):
            self.gui.progress_label_var.set(message)
        
        if progress is not None and hasattr(self.gui, 'progress_var'):
            self.gui.progress_var.set(progress)
        
        if hasattr(self.gui, 'root'):
            self.gui.root.update()

    def calculate_metrics(self, original_path, processed_path):
        """Calcule les métriques entre la vidéo originale et la vidéo traitée."""
        try:
            cap_original = cv2.VideoCapture(original_path)
            cap_processed = cv2.VideoCapture(processed_path)

            psnr_values = []
            ssim_values = []

            while True:
                ret1, frame_original = cap_original.read()
                ret2, frame_processed = cap_processed.read()

                if not ret1 or not ret2:
                    break

                gray_original = cv2.cvtColor(frame_original, cv2.COLOR_BGR2GRAY)
                gray_processed = cv2.cvtColor(frame_processed, cv2.COLOR_BGR2GRAY)

                psnr_value = psnr(gray_original, gray_processed, data_range=255)
                ssim_value = ssim(gray_original, gray_processed, data_range=255)

                psnr_values.append(psnr_value)
                ssim_values.append(ssim_value)

            cap_original.release()
            cap_processed.release()

            avg_psnr = np.mean(psnr_values)
            avg_ssim = np.mean(ssim_values)

            print(f"PSNR moyen : {avg_psnr:.2f} dB")
            print(f"SSIM moyen : {avg_ssim:.3f}")

            # Mettre à jour les métriques dans l'interface
            if hasattr(self.gui, 'metrics_vars'):
                self.gui.metrics_vars['psnr'].set(f"{avg_psnr:.2f}")
                self.gui.metrics_vars['ssim'].set(f"{avg_ssim:.3f}")
            
            if hasattr(self.gui, 'add_log'):
                self.gui.add_log(f"📊 PSNR: {avg_psnr:.2f} dB, SSIM: {avg_ssim:.3f}")
                
        except Exception as e:
            print(f"Erreur lors du calcul des métriques : {e}")
            if hasattr(self.gui, 'add_log'):
                self.gui.add_log(f"❌ Erreur métriques : {str(e)}")

if __name__ == "__main__":
    try:
        controller = Controller(None)  # Create controller with no GUI yet
        app = VideoEncryptionGUI(controller)  # Pass controller to GUI
        controller.gui = app  # Link GUI back to controller
        app.controller = controller  # Link controller to GUI
        app.root.mainloop()
    except Exception as e:
        print("Une erreur s'est produite :", e)
        traceback.print_exc()
