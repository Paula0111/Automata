# Paula Andrea Chinchilla
# Oliver Daniel Villamizar
# Einer Alvear 
# Dayson Santiago Guerrero

import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle, FancyArrowPatch, Circle
import matplotlib.patches as mpatches

# ==================== MODELO DEL PROCESO (CORREGIDO) ====================
class HeatExchanger:
    def __init__(self):
        self.T1_base = 25.0
        self.T1 = 25.0
        self.T_vapor = 150.0  # ← Vapor a 150°C para permitir alcanzar 100°C
        self.T_mean = 25.0
        self.T2 = 25.0
        self.U_A = 200.0  # ← Mayor transferencia de calor
        self.h_loss = 8.0  # ← Pérdidas reducidas
        self.T_ambient = 25.0
        self.m_cp = 450.0  # ← Menor inercia térmica
        self.valve = 0.0
        self.tau_out = 3.5  # ← Respuesta más rápida
        self.time = 0.0

    def update(self, dt):
        self.time += dt
        # Perturbación realista en T1 (onda suave)
        self.T1 = self.T1_base + 2.5 * np.sin(0.03 * self.time)

        # Transferencia de calor del vapor (proporcional a apertura de válvula)
        Q_vapor = self.U_A * self.valve * (self.T_vapor - self.T_mean)
        Q_loss = self.h_loss * (self.T_mean - self.T_ambient)

        # Balance energético en el serpentín (influencia de T1)
        dT_mean = (Q_vapor - Q_loss + (self.T1 - self.T_mean) * 5) / self.m_cp * dt
        self.T_mean += dT_mean

        # Salida: dinámica de mezcla entre T_mean y T1
        dT2 = ((self.T_mean + self.T1) / 2 - self.T2) / self.tau_out * dt
        self.T2 += dT2

        # Límites físicos más realistas
        self.T_mean = np.clip(self.T_mean, 0, 150)
        self.T2 = np.clip(self.T2, 0, 150)

# ==================== CONTROLADOR PID (AJUSTADO) ====================
class PIDController:
    def __init__(self, Kp=3.5, Ki=0.25, Kd=1.2):  # ← Parámetros más agresivos para alcanzar setpoint
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_output = 0.0
        self.max_integral = 80.0  # ← Mayor acumulación permitida
        self.output_min = 0.0
        self.output_max = 1.0
        self.derivative_filter = 0.0
        self.alpha = 0.3  # ← Filtro para derivada

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.prev_output = 0.0
        self.derivative_filter = 0.0

    def compute(self, sp, meas, dt):
        error = sp - meas
        
        # Término proporcional
        P = self.Kp * error
        
        # Término integral con anti-windup mejorado
        self.integral += error * dt
        
        # Anti-windup: no acumular si estamos saturados
        if self.prev_output >= self.output_max and error > 0:
            self.integral -= error * dt
        elif self.prev_output <= self.output_min and error < 0:
            self.integral -= error * dt
        
        self.integral = np.clip(self.integral, -self.max_integral, self.max_integral)
        I = self.Ki * self.integral
        
        # Término derivativo con filtro para suavizar
        if dt > 1e-9:
            raw_derivative = (error - self.prev_error) / dt
            self.derivative_filter = self.alpha * raw_derivative + (1 - self.alpha) * self.derivative_filter
            D = self.Kd * self.derivative_filter
        else:
            D = 0.0
        
        self.prev_error = error
        
        # Salida total del PID (convertir a 0..1)
        output = (P + I + D) / 100.0
        output = float(np.clip(output, self.output_min, self.output_max))
        
        self.prev_output = output
        
        return output

# ==================== APLICACIÓN ====================
class SimulatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Simulador de Intercambiador de Calor - ISA 5.1")
        self.root.geometry("1600x900")
        self.root.configure(bg='#f0f4f8')

        self.hex = HeatExchanger()
        self.pid = PIDController()
        self.running = False

        self.t = 0.0
        self.dt = 0.2  # ← Paso de simulación más rápido
        self.time_data = []
        self.T1_data = []
        self.T2_data = []
        self.SP_data = []

        self.create_ui()
        self.update_process_diagram()
        self.draw_blocks()

    def create_ui(self):
        # ========== HEADER ==========
        header_frame = tk.Frame(self.root, bg='#1e3a8a', height=80)
        header_frame.pack(side=tk.TOP, fill=tk.X)
        header_frame.pack_propagate(False)

        title = tk.Label(
            header_frame,
            text="🏭 SIMULADOR DE INTERCAMBIADOR DE CALOR - NORMA ISA 5.1",
            font=('Arial', 20, 'bold'),
            bg='#1e3a8a',
            fg='white'
        )
        title.pack(expand=True)

        # ========== PANEL DE CONTROLES ==========
        control_frame = tk.Frame(self.root, bg='#f0f4f8')
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)

        ctrl_left = tk.LabelFrame(control_frame, text="⚙️ CONTROLES", font=('Arial', 11, 'bold'),
                                  bg='white', fg='#1e40af', relief=tk.RIDGE, bd=2)
        ctrl_left.pack(side=tk.LEFT, padx=5, pady=5, fill=tk.BOTH, expand=True)

        btn_frame = tk.Frame(ctrl_left, bg='white')
        btn_frame.pack(padx=10, pady=10)

        self.btn_start = tk.Button(
            btn_frame, text="▶ INICIAR", command=self.start,
            bg='#22c55e', fg='white', font=('Arial', 10, 'bold'),
            width=10, height=2, cursor='hand2'
        )
        self.btn_start.pack(side=tk.LEFT, padx=5)

        self.btn_stop = tk.Button(
            btn_frame, text="⏸ DETENER", command=self.stop,
            bg='#ef4444', fg='white', font=('Arial', 10, 'bold'),
            width=10, height=2, cursor='hand2'
        )
        self.btn_stop.pack(side=tk.LEFT, padx=5)

        self.btn_reset = tk.Button(
            btn_frame, text="🔄 RESET", command=self.reset,
            bg='#6b7280', fg='white', font=('Arial', 10, 'bold'),
            width=10, height=2, cursor='hand2'
        )
        self.btn_reset.pack(side=tk.LEFT, padx=5)

        sp_frame = tk.Frame(ctrl_left, bg='white')
        sp_frame.pack(padx=10, pady=5, fill=tk.X)

        tk.Label(sp_frame, text="🎯 Setpoint T₂:", font=('Arial', 10, 'bold'), bg='white').pack(anchor='w')
        self.sp_var = tk.DoubleVar(value=70.0)
        self.sp_label = tk.Label(sp_frame, text="70.0 °C", font=('Arial', 12, 'bold'),
                                 fg='#16a34a', bg='white')
        self.sp_label.pack(anchor='w')
        sp_scale = tk.Scale(
            sp_frame, from_=20, to=100, resolution=0.5,
            variable=self.sp_var, orient='horizontal',
            command=self.update_sp_label, bg='white', length=200
        )
        sp_scale.pack(fill=tk.X, padx=5)

        mode_frame = tk.Frame(ctrl_left, bg='white')
        mode_frame.pack(padx=10, pady=5, fill=tk.X)

        tk.Label(mode_frame, text="Modo de Control:", font=('Arial', 10, 'bold'), bg='white').pack(anchor='w')
        self.mode_var = tk.StringVar(value="Auto")
        mode_combo = ttk.Combobox(mode_frame, textvariable=self.mode_var,
                                  values=["Auto", "Manual"], state="readonly", width=15)
        mode_combo.pack(anchor='w', padx=5)
        mode_combo.bind('<<ComboboxSelected>>', self.toggle_manual)

        self.manual_frame = tk.Frame(ctrl_left, bg='white')
        self.manual_frame.pack(padx=10, pady=5, fill=tk.X)

        tk.Label(self.manual_frame, text="Apertura Manual:", font=('Arial', 10, 'bold'),
                bg='white').pack(anchor='w')
        self.valve_manual_var = tk.DoubleVar(value=0.0)
        self.valve_label = tk.Label(self.manual_frame, text="0.0 %", font=('Arial', 11, 'bold'),
                                    fg='#a855f7', bg='white')
        self.valve_label.pack(anchor='w')
        valve_scale = tk.Scale(
            self.manual_frame, from_=0, to=100, resolution=0.1,
            variable=self.valve_manual_var, orient='horizontal',
            command=self.update_valve_label, bg='white', length=200
        )
        valve_scale.pack(fill=tk.X, padx=5)
        self.manual_frame.pack_forget()

        pid_frame = tk.LabelFrame(control_frame, text="⚙️ PARÁMETROS PID", font=('Arial', 11, 'bold'),
                                  bg='white', fg='#1e40af', relief=tk.RIDGE, bd=2)
        pid_frame.pack(side=tk.LEFT, padx=5, pady=5, fill=tk.BOTH, expand=True)

        self.kp_var = tk.DoubleVar(value=3.5)
        self.ki_var = tk.DoubleVar(value=0.25)
        self.kd_var = tk.DoubleVar(value=1.2)

        for label, var in [("Kp (Proporcional):", self.kp_var),
                          ("Ki (Integral):", self.ki_var),
                          ("Kd (Derivativo):", self.kd_var)]:
            frame = tk.Frame(pid_frame, bg='white')
            frame.pack(padx=10, pady=5, fill=tk.X)
            tk.Label(frame, text=label, font=('Arial', 10, 'bold'), bg='white').pack(side=tk.LEFT)
            entry = tk.Entry(frame, textvariable=var, width=10, font=('Arial', 10))
            entry.pack(side=tk.RIGHT, padx=5)

        ind_frame = tk.LabelFrame(control_frame, text="📊 INDICADORES", font=('Arial', 11, 'bold'),
                                  bg='white', fg='#1e40af', relief=tk.RIDGE, bd=2)
        ind_frame.pack(side=tk.LEFT, padx=5, pady=5, fill=tk.BOTH, expand=True)

        indicators = [
            ("🌡️ T₁ Entrada:", 'indT1', '#2563eb'),
            ("🔥 T₂ Salida:", 'indT2', '#dc2626'),
            ("🌡️ T Media:", 'indTmean', '#f97316'),
            ("🎚️ Válvula:", 'indValve', '#a855f7', '0.0 %'),
            ("⚡ Señal TT:", 'indMA', '#6b7280', '4.00 mA')
        ]

        for label, name, color, *initial_value in indicators:
            frame = tk.Frame(ind_frame, bg='#f0f9ff', relief=tk.RAISED, bd=2)
            frame.pack(padx=5, pady=3, fill=tk.X)
            tk.Label(frame, text=label, font=('Arial', 9, 'bold'), bg='#f0f9ff').pack(side=tk.LEFT, padx=5)
            initial = initial_value[0] if initial_value else "25.00°C"
            lbl = tk.Label(frame, text=initial, font=('Arial', 11, 'bold'), fg=color, bg='#f0f9ff')
            lbl.pack(side=tk.RIGHT, padx=5)
            setattr(self, name, lbl)

        # ========== CONTENIDO PRINCIPAL ==========
        main_frame = tk.Frame(self.root, bg='#f0f4f8')
        main_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)

        left_panel = tk.LabelFrame(main_frame, text="🏭 DIAGRAMA P&ID - ISA 5.1", 
                                   font=('Arial', 12, 'bold'), bg='white', 
                                   fg='#1f2937', relief=tk.RIDGE, bd=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        self.fig_process, self.ax_process = plt.subplots(figsize=(9, 6))
        self.canvas_process = FigureCanvasTkAgg(self.fig_process, master=left_panel)
        self.canvas_process.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.canvas_blocks = tk.Canvas(left_panel, width=800, height=160, bg="#f8f8f8", bd=1, relief=tk.GROOVE)
        self.canvas_blocks.pack(fill=tk.X, padx=10, pady=(0,10))

        right_panel = tk.LabelFrame(main_frame, text="📈 GRÁFICA DE TEMPERATURAS", 
                                    font=('Arial', 12, 'bold'), bg='white',
                                    fg='#1f2937', relief=tk.RIDGE, bd=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)

        self.fig_chart, self.ax_chart = plt.subplots(figsize=(6, 6))
        self.canvas_chart = FigureCanvasTkAgg(self.fig_chart, master=right_panel)
        self.canvas_chart.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.setup_chart()

    def setup_chart(self):
        self.ax_chart.set_title("Temperaturas vs Tiempo", fontsize=12, fontweight='bold')
        self.ax_chart.set_xlabel("Tiempo (s)", fontsize=10, fontweight='bold')
        self.ax_chart.set_ylabel("Temperatura (°C)", fontsize=10, fontweight='bold')
        self.ax_chart.grid(True, alpha=0.3)

        self.line_T1, = self.ax_chart.plot([], [], 'b-', linewidth=2, label='T₁ Entrada')
        self.line_T2, = self.ax_chart.plot([], [], 'r-', linewidth=2, label='T₂ Salida')
        self.line_SP, = self.ax_chart.plot([], [], 'g--', linewidth=2.5, label='Setpoint')

        self.ax_chart.legend(loc='upper right', fontsize=9)
        self.ax_chart.set_xlim(0, 60)
        self.ax_chart.set_ylim(15, 85)

    def get_fluid_color(self, temp):
        # Normalizar color entre 20..120°C (más realista)
        norm = np.clip((temp - 20) / 100, 0, 1)
        r = 80 + 175 * norm
        g = 80 + 40 * (1 - abs(norm - 0.5) * 2)
        b = 200 - 180 * norm
        return (r/255, g/255, b/255)

    def update_process_diagram(self):
        self.ax_process.clear()
        self.ax_process.set_xlim(0, 100)
        self.ax_process.set_ylim(0, 70)
        self.ax_process.axis('off')

        # ===== TUBERÍA ENTRADA ==============================================================================================================================
        inlet_rect = Rectangle((5, 32), 44, 4, facecolor=self.get_fluid_color(self.hex.T1),
                               edgecolor='#333', linewidth=2)
        self.ax_process.add_patch(inlet_rect)
        
        self.ax_process.text(12.5, 29, 'FLUIDO FRÍO', ha='center', fontsize=9,
                             fontweight='bold', color='#1e40af')
        self.ax_process.text(12.5, 26, f'T₁={self.hex.T1:.1f}°C', ha='center',
                             fontsize=10, fontweight='bold', color='#2563eb')

        # ===== TANQUE (CHAQUETA) ===========================================================================================================================
        tank_ellipse_top = Ellipse((50, 48), 28, 8, facecolor='#fee',
                                   edgecolor='#991b1b', linewidth=3)
        self.ax_process.add_patch(tank_ellipse_top)

        tank_body = Rectangle((36, 20), 28, 28, facecolor='#fee',
                             edgecolor='#991b1b', linewidth=3)
        self.ax_process.add_patch(tank_body)

        tank_ellipse_bottom = Ellipse((50, 20), 28, 8, facecolor='#fcc',
                                     edgecolor='#991b1b', linewidth=3)
        self.ax_process.add_patch(tank_ellipse_bottom)


        # ===== SERPENTÍN =====
        coil_color = self.get_fluid_color(self.hex.T_mean)
        for i in range(5):
            y = 44 - i * 5
            x_start, x_end = 38, 62
            curve_x = np.linspace(x_start, x_end, 50)
            curve_y = y - 2 * np.sin((curve_x - x_start) / (x_end - x_start) * np.pi)
            self.ax_process.plot(curve_x, curve_y, color=coil_color, linewidth=6)

        serp_box = FancyBboxPatch((25, 8), 16, 5, boxstyle="round,pad=0.1",
                                 facecolor='white', edgecolor=coil_color, linewidth=2)
        self.ax_process.add_patch(serp_box)
        self.ax_process.text(33, 10.5, f'SERPENTÍN\nT={self.hex.T_mean:.1f}°C',
                         ha='center', va='center', fontsize=7, fontweight='bold',
                         color=coil_color)

        # ===== ENTRADA DE VAPOR ====================================================================================
        valve_x, valve_y = 50, 62
        self.ax_process.plot([valve_x, valve_x], [68, valve_y + 12], 
                             color='#8b0000', linewidth=4) #Tuberia de entrada del valor válvula
        self.ax_process.text(valve_x - 4, 62, 'VAPOR', fontsize=7, 
                             fontweight='bold', color='#8b0000', rotation=90)

        # ===== VÁLVULA TCV-101 =====
        v = self.hex.valve
        valve_color = '#22c55e' if v > 0.001 > 0 else '#ef4444' #Color Valcula
        valve_size = 2

        triangle1 = plt.Polygon([
            (valve_x, valve_y + valve_size),
            (valve_x - valve_size, valve_y - valve_size),
            (valve_x + valve_size, valve_y - valve_size)
        ], facecolor=valve_color, edgecolor='black', linewidth=2) #Triangulo inferior
        
        triangle2 = plt.Polygon([
            (valve_x, valve_y + 2),
            (valve_x + valve_size, valve_y + 6),
            (valve_x - valve_size, valve_y + 6)
        ], facecolor=valve_color, edgecolor='black', linewidth=2) #Triangulo superior
        
        self.ax_process.add_patch(triangle1)
        self.ax_process.add_patch(triangle2)

        self.ax_process.plot([valve_x, valve_x], [valve_y - valve_size, 48], 
                             color='#7c2d12', linewidth=4)

        # ===== TUBERÍA SALIDA ==========================================================================
        outlet_rect = Rectangle((64, 32), 30, 4, facecolor=self.get_fluid_color(self.hex.T2),
                                edgecolor='#333', linewidth=2)
        self.ax_process.add_patch(outlet_rect)
        
        self.ax_process.text(82.5, 29, 'FLUIDO CALIENTE', ha='center', fontsize=9,
                             fontweight='bold', color='#991b1b')
        self.ax_process.text(82.5, 26, f'T₂={self.hex.T2:.1f}°C', ha='center',
                             fontsize=10, fontweight='bold', color="#991b1b")

        # ===== TRANSMISOR TT-101 ======================================================================
        tt_circle = Circle((84, 43), 3.5, facecolor='white', edgecolor='#374151', linewidth=2.5)
        self.ax_process.add_patch(tt_circle)
        
        self.ax_process.text(84, 44.5, 'TT', ha='center', va='center', 
                             fontsize=9, fontweight='bold', color='black')
        self.ax_process.text(84, 41.5, '101', ha='center', va='center', 
                             fontsize=7, fontweight='bold', color='#374151')
        
        self.ax_process.plot([84, 84], [39.5, 36], color='#666', linewidth=2.5)

        mA = 4 + (np.clip(self.hex.T2, 15, 100) - 15) / 85 * 16
        self.ax_process.text(78, 50, f'{mA:.2f}mA', ha='center', va='center', 
                             fontsize=7, fontweight='bold', color='#374151',
                             bbox=dict(boxstyle='round,pad=0.2', facecolor='lightyellow', edgecolor='gray'))

        # ===== CONTROLADOR TIC-101 =====
        tc_circle = Circle((93, 54), 4.5, facecolor='#dbeafe', edgecolor='#1e40af', linewidth=3)
        self.ax_process.add_patch(tc_circle)
        
        self.ax_process.plot([88.5, 97.5], [54, 54], color='#1e40af', linewidth=3)
        
        self.ax_process.text(93, 56, 'TIC', ha='center', va='center', 
                             fontsize=9, fontweight='bold', color='#1e40af')
        self.ax_process.text(93, 52, '101', ha='center', va='center', 
                             fontsize=7, fontweight='bold', color='#1e40af')
        
        self.ax_process.text(93, 60, f'SP={self.sp_var.get():.0f}°C', ha='center', 
                             fontsize=7, fontweight='bold', color='#16a34a',
                             bbox=dict(boxstyle='round,pad=0.2', facecolor='lightgreen', edgecolor='green'))

        # ===== LÍNEAS DE SEÑAL =====
        self.ax_process.plot([84, 84, 90], [46.5, 50, 50], color='#9333ea', 
                             linewidth=2.5, linestyle='-')
        self.ax_process.text(86, 48, '4-20mA', fontsize=6, color='#9333ea', 
                             fontweight='bold', rotation=0)

        self.ax_process.plot([93, 93, 50], [58.5, 64, 64], color='#ea580c', 
                             linewidth=2.5, linestyle='-')
        self.ax_process.plot([50, 50], [64, 62+valve_size], color='#ea580c', 
                             linewidth=2.5, linestyle='-')
        self.ax_process.text(70, 65, 'Señal Control', fontsize=6, color='#ea580c', 
                             fontweight='bold')

        # ===== CONDENSADO =====
        self.ax_process.plot([50, 50], [20, 12], color='#2563eb', linewidth=3)
        arrow_cond = FancyArrowPatch((50, 12), (50, 10), arrowstyle='->',
                                    mutation_scale=15, color='#2563eb', linewidth=2)
        self.ax_process.add_patch(arrow_cond)
        self.ax_process.text(50, 8, 'CONDENSADO', ha='center', fontsize=7, 
                             fontweight='bold', color='#1e40af')
        self.ax_process.text(50, 5, 'T≈25°C', ha='center', fontsize=6, 
                             fontweight='bold', color='#1e40af')

        # ===== LEYENDA ISA 5.1 =====
        legend_x = 5
        legend_y = 70
        self.ax_process.text(legend_x, legend_y, 'SIMBOLOGÍA ISA 5.1:', 
                             fontsize=10, fontweight='bold', color='#1f2937')
        self.ax_process.text(legend_x, legend_y-3, '○ sin división: Instrumento en campo', 
                             fontsize=9, color='#374151')
        self.ax_process.text(legend_x, legend_y-5, '⊖ con división: Instrumento en sala control', 
                             fontsize=9, color='#374151')
        self.ax_process.text(legend_x, legend_y-7, '▽ Válvula de control', 
                             fontsize=9, color='#374151')
        self.ax_process.text(legend_x, legend_y-9, '━━ línea continua: Señal eléctrica', 
                             fontsize=9, color='#374151') 

        self.canvas_process.draw_idle()

    def draw_blocks(self):
        cb = self.canvas_blocks
        cb.delete("all")
        w = int(cb.winfo_width() or 800)
        h = int(cb.winfo_height() or 160)

        x0 = 30
        y0 = h // 2

        # SP
        cb.create_rectangle(x0, y0-28, x0+80, y0+28, fill="#e8f7e8", outline="#000")
        cb.create_text(x0+40, y0-10, text="SP", font=("Arial",10,"bold"))
        cb.create_text(x0+40, y0+10, text=f"{self.sp_var.get():.1f}°C", font=("Arial",8))

        # Sumador
        sx = x0 + 100
        cb.create_oval(sx-16, y0-16, sx+16, y0+16, fill="#fff2cc", outline="#000", width=2)
        cb.create_text(sx, y0-6, text="+", font=("Arial",10,"bold"))
        cb.create_text(sx, y0+6, text="-", font=("Arial",10,"bold"))

        # Controlador TIC-101
        cx = sx + 80
        cb.create_rectangle(cx-45, y0-28, cx+45, y0+28, fill="#ffe6e6", outline="#000", width=2)
        cb.create_text(cx, y0-12, text="TIC-101", font=("Arial",9,"bold"))
        cb.create_text(cx, y0+4, text="Controlador", font=("Arial",8))
        cb.create_text(cx, y0+14, text="PID", font=("Arial",8,"bold"))

        # Válvula TCV-101
        vx = cx + 140
        cb.create_rectangle(vx-40, y0-28, vx+40, y0+28, fill="#ffdfe6", outline="#000", width=2)
        cb.create_text(vx, y0-10, text="TCV-101", font=("Arial",9,"bold"))
        cb.create_text(vx, y0+6, text="Válvula", font=("Arial",8))
        cb.create_text(vx, y0+38, text=f"{int(self.hex.valve*100)}%", font=("Arial",8,"bold"))

        # Proceso
        px = vx + 140
        cb.create_rectangle(px-60, y0-28, px+60, y0+28, fill="#fff0e6", outline="#000", width=2)
        cb.create_text(px, y0-8, text="PROCESO", font=("Arial",9,"bold"))
        cb.create_text(px, y0+8, text="Intercambiador", font=("Arial",8))

        # Sensor TT-101
        sx2 = px + 130
        cb.create_rectangle(sx2-36, y0-22, sx2+36, y0+22, fill="#f0f0f0", outline="#000", width=2)
        cb.create_text(sx2, y0-8, text="TT-101", font=("Arial",9,"bold"))
        cb.create_text(sx2, y0+8, text="(4-20 mA)", font=("Arial",7))

        # Flechas
        cb.create_line(x0+80, y0, sx-16, y0, arrow=tk.LAST, width=2)
        cb.create_line(sx+16, y0, cx-45, y0, arrow=tk.LAST, width=2)
        cb.create_line(cx+45, y0, vx-40, y0, arrow=tk.LAST, width=2)
        cb.create_line(vx+40, y0, px-60, y0, arrow=tk.LAST, width=2)
        cb.create_line(px+60, y0, sx2-36, y0, arrow=tk.LAST, width=2)

        # Retroalimentación
        cb.create_line(sx2+36, y0, sx2+36, y0-50, sx-30, y0-50, sx-30, y0-16, 
                      arrow=tk.LAST, width=2, smooth=True)
        cb.create_text(sx+30, y0-55, text="Señal de medición", font=("Arial",7))

        # Parámetros PID
        cb.create_text(cx, y0+44, 
                      text=f"Kp={self.kp_var.get():.2f} Ki={self.ki_var.get():.3f} Kd={self.kd_var.get():.2f}", 
                      font=("Arial",8))

    # ===== CALLBACKS UI =====
    def update_sp_label(self, val):
        self.sp_label.config(text=f"{float(val):.1f} °C")

    def update_valve_label(self, val):
        self.valve_label.config(text=f"{float(val):.1f} %")

    def toggle_manual(self, event=None):
        if self.mode_var.get() == "Manual":
            self.manual_frame.pack(padx=10, pady=5, fill=tk.X)
        else:
            self.manual_frame.pack_forget()

    def update_indicators(self):
        self.indT1.config(text=f"{self.hex.T1:.2f} °C")
        self.indT2.config(text=f"{self.hex.T2:.2f} °C")
        self.indTmean.config(text=f"{self.hex.T_mean:.2f} °C")
        self.indValve.config(text=f"{self.hex.valve*100:.1f} %")
        mA = 4 + (np.clip(self.hex.T2, 15, 100) - 15) / 85 * 16
        self.indMA.config(text=f"{mA:.2f} mA")

    # ===== SIMULACIÓN =====
    def step(self):
        try:
            self.pid.Kp = float(self.kp_var.get())
            self.pid.Ki = float(self.ki_var.get())
            self.pid.Kd = float(self.kd_var.get())
        except Exception:
            pass

        sp = float(self.sp_var.get())
        mode = self.mode_var.get()

        if mode == "Auto":
            valve_position = self.pid.compute(sp, self.hex.T2, self.dt)
            self.hex.valve = float(valve_position)
        else:
            self.hex.valve = float(self.valve_manual_var.get()) / 100.0

        self.hex.update(self.dt)

        self.time_data.append(self.t)
        self.T1_data.append(self.hex.T1)
        self.T2_data.append(self.hex.T2)
        self.SP_data.append(sp)

        self.line_T1.set_data(self.time_data, self.T1_data)
        self.line_T2.set_data(self.time_data, self.T2_data)
        self.line_SP.set_data(self.time_data, self.SP_data)
        self.ax_chart.set_xlim(max(0, self.t - 60), self.t + 2)
        self.ax_chart.set_ylim(10, max(100, sp + 10))
        self.canvas_chart.draw_idle()

        self.update_indicators()
        self.update_process_diagram()
        self.draw_blocks()

        self.t += self.dt

        if self.running:
            self.root.after(int(self.dt * 1000), self.step)

    def start(self):
        if not self.running:
            self.running = True
            self.step()

    def stop(self):
        self.running = False

    def reset(self):
        self.running = False
        self.t = 0.0
        self.hex = HeatExchanger()
        self.pid.reset()

        self.time_data.clear()
        self.T1_data.clear()
        self.T2_data.clear()
        self.SP_data.clear()

        self.line_T1.set_data([], [])
        self.line_T2.set_data([], [])
        self.line_SP.set_data([], [])
        self.ax_chart.set_xlim(0, 60)
        self.ax_chart.set_ylim(0, 100)
        self.canvas_chart.draw_idle()

        self.update_indicators()
        self.update_process_diagram()
        self.draw_blocks()


# ==================== EJECUTAR ====================
if __name__ == "__main__":
    root = tk.Tk()
    app = SimulatorApp(root)
    root.mainloop()